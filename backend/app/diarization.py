"""Speaker diarization module using pyannote.audio — Dialogist.

Robust, fully-offline pipeline:
  1. Audio preprocessing (DC offset, loudness normalisation)
  2. Pyannote diarization with constrained clustering
  3. Overlap-aware segment extraction
  4. Post-clustering refinement (short-segment merging, label smoothing)
  5. Optional second-stage agglomerative re-clustering via speaker embeddings
  6. Word-level speaker attribution (aligns Whisper words to diarization)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from pyannote.audio import Pipeline as PyannotePipeline
from pyannote.core import Segment

from .config import DiarizationSettings
from .errors import (
    DialogistError,
    HuggingFaceLicenseError,
    HuggingFaceTokenMissingError,
    ModelDownloadError,
    ModelInitializationError,
)
from .gpu import get_device
from .models import DiarizedSegment, WordTimestamp

logger = logging.getLogger(__name__)
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

# ══════════════════════════════════════════════════════════════════════════
# Audio preprocessing for diarization
# ══════════════════════════════════════════════════════════════════════════

def preprocess_audio_for_diarization(audio_path: str, output_path: str) -> str:
    """Preprocess audio before diarization.

    1. Read as float32 mono 16 kHz (assumed from prior FFmpeg normalisation)
    2. Remove DC offset
    3. Normalise loudness (peak-normalise to −1 dBFS)
    4. Trim leading/trailing silence below threshold
    5. Write back as 16 kHz mono WAV float32

    Returns path to the preprocessed file.
    """
    data, sr = sf.read(audio_path, dtype="float32")

    # Ensure mono
    if data.ndim > 1:
        data = data.mean(axis=1)

    # Remove DC offset
    data = data - np.mean(data)

    # Peak-normalise to −1 dBFS (≈ 0.891)
    peak = np.max(np.abs(data))
    if peak > 0:
        target_peak = 10 ** (-1.0 / 20)  # −1 dBFS
        data = data * (target_peak / peak)

    # Trim excessive silence at head/tail (energy threshold)
    _TRIM_THRESHOLD = 0.005
    above = np.where(np.abs(data) > _TRIM_THRESHOLD)[0]
    if len(above) > 0:
        margin = int(0.1 * sr)
        start_idx = max(0, above[0] - margin)
        end_idx = min(len(data), above[-1] + margin)
        data = data[start_idx:end_idx]

    data = data.astype(np.float32)

    sf.write(output_path, data, sr, subtype="FLOAT")
    logger.info(
        f"[Diarization][Preprocess] {audio_path} → {output_path}  "
        f"({len(data) / sr:.1f}s, peak={np.max(np.abs(data)):.3f})"
    )
    return output_path


# ══════════════════════════════════════════════════════════════════════════
# Post-clustering refinement helpers
# ══════════════════════════════════════════════════════════════════════════

def refine_segments(
    segments: List[DiarizedSegment],
    min_segment_s: float = 0.3,
    smooth_window_s: float = 0.5,
) -> List[DiarizedSegment]:
    """Refine diarization output to reduce jitter.

    1. Merge segments shorter than *min_segment_s* into their neighbours.
    2. Smooth rapid A→B→A flips shorter than *smooth_window_s*.
    3. Merge adjacent segments with the same speaker.
    """
    if len(segments) < 2:
        return segments

    segs = sorted(segments, key=lambda s: s.start)

    # ── Pass 1: absorb micro-segments into neighbours ──
    merged: List[DiarizedSegment] = []
    for seg in segs:
        if seg.duration < min_segment_s and merged:
            prev = merged[-1]
            merged[-1] = DiarizedSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                speaker=prev.speaker,
                overlap=prev.overlap or seg.overlap,
            )
        else:
            merged.append(seg)

    # ── Pass 2: smooth rapid A→B→A flips ──
    smoothed: List[DiarizedSegment] = list(merged)
    changed = True
    max_passes = 3
    while changed and max_passes > 0:
        changed = False
        max_passes -= 1
        new_list: List[DiarizedSegment] = []
        i = 0
        while i < len(smoothed):
            if (
                i > 0
                and i < len(smoothed) - 1
                and smoothed[i].duration < smooth_window_s
                and smoothed[i - 1].speaker == smoothed[i + 1].speaker
                and smoothed[i].speaker != smoothed[i - 1].speaker
            ):
                new_list.append(
                    DiarizedSegment(
                        start=smoothed[i].start,
                        end=smoothed[i].end,
                        speaker=smoothed[i - 1].speaker,
                        overlap=smoothed[i].overlap,
                    )
                )
                changed = True
            else:
                new_list.append(smoothed[i])
            i += 1
        smoothed = new_list

    # ── Pass 3: merge consecutive same-speaker segments ──
    final: List[DiarizedSegment] = [smoothed[0]] if smoothed else []
    for seg in smoothed[1:]:
        prev = final[-1]
        if seg.speaker == prev.speaker:
            final[-1] = DiarizedSegment(
                start=prev.start,
                end=seg.end,
                speaker=prev.speaker,
                overlap=prev.overlap or seg.overlap,
            )
        else:
            final.append(seg)

    logger.info(
        f"[Diarization][Refine] {len(segments)} → {len(final)} segments "
        f"(min={min_segment_s}s, smooth={smooth_window_s}s)"
    )
    return final


# ══════════════════════════════════════════════════════════════════════════
# Optional second-stage re-clustering
# ══════════════════════════════════════════════════════════════════════════

def recluster_speakers(
    segments: List[DiarizedSegment],
    audio_path: str,
    threshold: float = 0.65,
) -> List[DiarizedSegment]:
    """Re-cluster speakers using MFCC-based embeddings + agglomerative clustering.

    Extracts a simple embedding (mean MFCC vector) for each speaker, then
    merges speakers whose cosine similarity exceeds *threshold*.

    Uses only numpy — no extra neural model required.
    """
    try:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist
    except ImportError:
        logger.warning("[Diarization][Recluster] scipy not available — skipping re-clustering")
        return segments

    unique_speakers = sorted(set(s.speaker for s in segments))
    if len(unique_speakers) < 2:
        return segments

    data, sr = sf.read(audio_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)

    embeddings: Dict[str, np.ndarray] = {}
    for spk in unique_speakers:
        spk_audio = []
        for seg in segments:
            if seg.speaker == spk:
                s_start = int(seg.start * sr)
                s_end = int(seg.end * sr)
                spk_audio.append(data[s_start:s_end])
        if spk_audio:
            combined = np.concatenate(spk_audio)
            embeddings[spk] = _compute_mfcc_embedding(combined, sr)

    if len(embeddings) < 2:
        return segments

    spk_list = list(embeddings.keys())
    emb_matrix = np.array([embeddings[s] for s in spk_list])

    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_matrix = emb_matrix / norms

    dist = pdist(emb_matrix, metric="cosine")
    Z = linkage(dist, method="average")
    distance_threshold = 1.0 - threshold
    labels = fcluster(Z, t=distance_threshold, criterion="distance")

    merge_map: Dict[str, str] = {}
    cluster_groups: Dict[int, List[str]] = {}
    for spk, label in zip(spk_list, labels):
        cluster_groups.setdefault(int(label), []).append(spk)

    for group in cluster_groups.values():
        if len(group) > 1:
            durations = {
                spk: sum(s.duration for s in segments if s.speaker == spk)
                for spk in group
            }
            canonical = max(durations, key=durations.get)  # type: ignore[arg-type]
            for spk in group:
                if spk != canonical:
                    merge_map[spk] = canonical
                    logger.info(
                        f"[Diarization][Recluster] Merging '{spk}' → '{canonical}' "
                        f"(cosine sim > {threshold})"
                    )

    if not merge_map:
        logger.info("[Diarization][Recluster] No speakers merged")
        return segments

    result = []
    for seg in segments:
        new_speaker = merge_map.get(seg.speaker, seg.speaker)
        result.append(
            DiarizedSegment(
                start=seg.start, end=seg.end,
                speaker=new_speaker, overlap=seg.overlap,
            )
        )
    return result


def _compute_mfcc_embedding(audio: np.ndarray, sr: int, n_mfcc: int = 20) -> np.ndarray:
    """Compute a simple MFCC-like embedding using only numpy."""
    frame_len = int(0.025 * sr)
    hop_len = int(0.010 * sr)
    n_fft = frame_len
    n_mels = 40

    if len(audio) < frame_len:
        return np.zeros(n_mfcc)

    num_frames = 1 + (len(audio) - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(num_frames, frame_len),
        strides=(audio.strides[0] * hop_len, audio.strides[0]),
    ).copy()

    window = np.hanning(frame_len).astype(np.float32)
    frames *= window

    spectrum = np.fft.rfft(frames, n=n_fft)
    power = np.abs(spectrum) ** 2

    mel_fb = _mel_filterbank(sr, n_fft, n_mels)
    mel_spec = np.dot(power, mel_fb.T)
    mel_spec = np.maximum(mel_spec, 1e-10)
    log_mel = np.log(mel_spec)

    n_filters = log_mel.shape[1]
    dct_matrix = np.zeros((n_mfcc, n_filters))
    for k in range(n_mfcc):
        for n in range(n_filters):
            dct_matrix[k, n] = np.cos(np.pi * k * (2 * n + 1) / (2 * n_filters))
    mfccs = np.dot(log_mel, dct_matrix.T)
    return mfccs.mean(axis=0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int) -> np.ndarray:
    """Build a mel-scale filterbank matrix."""
    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low_mel = _hz_to_mel(0)
    high_mel = _hz_to_mel(sr / 2)
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points])

    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins))

    for m in range(n_mels):
        f_left = bin_points[m]
        f_center = bin_points[m + 1]
        f_right = bin_points[m + 2]
        for k in range(f_left, f_center):
            if f_center != f_left:
                fb[m, k] = (k - f_left) / (f_center - f_left)
        for k in range(f_center, f_right):
            if f_right != f_center:
                fb[m, k] = (f_right - k) / (f_right - f_center)

    return fb


# ══════════════════════════════════════════════════════════════════════════
# Word-level speaker attribution
# ══════════════════════════════════════════════════════════════════════════

def assign_speakers_to_words(
    words: List[WordTimestamp],
    diarized: List[DiarizedSegment],
) -> List[WordTimestamp]:
    """Assign a speaker label to each word based on diarization overlap.

    For each word, find the diarization segment with the greatest temporal
    overlap and assign that segment's speaker label to the word.
    """
    if not words or not diarized:
        return words

    sorted_diar = sorted(diarized, key=lambda s: s.start)

    result: List[WordTimestamp] = []
    for w in words:
        best_speaker = ""
        best_overlap = 0.0

        for seg in sorted_diar:
            if seg.start >= w.end:
                break
            ov_start = max(w.start, seg.start)
            ov_end = min(w.end, seg.end)
            overlap = max(0.0, ov_end - ov_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = seg.speaker

        if not best_speaker:
            best_speaker = _find_nearest_speaker_for_word(w, sorted_diar)

        result.append(
            WordTimestamp(
                word=w.word, start=w.start, end=w.end,
                probability=w.probability, speaker=best_speaker,
            )
        )

    return result


def _find_nearest_speaker_for_word(
    word: WordTimestamp,
    segments: List[DiarizedSegment],
) -> str:
    """Find the speaker of the temporally nearest diarization segment."""
    best_speaker = segments[0].speaker if segments else ""
    best_dist = float("inf")

    for seg in segments:
        if seg.end <= word.start:
            dist = word.start - seg.end
        elif seg.start >= word.end:
            dist = seg.start - word.end
        else:
            dist = 0.0
        if dist < best_dist:
            best_dist = dist
            best_speaker = seg.speaker

    return best_speaker


def build_speaker_turns(
    words: List[WordTimestamp],
    max_turn_gap: float = 1.5,
    max_turn_length: float = 30.0,
) -> List[DiarizedSegment]:
    """Group consecutive same-speaker words into speaker turns.

    A new turn is started when the speaker changes, the gap exceeds
    *max_turn_gap*, or the turn would exceed *max_turn_length*.
    """
    if not words:
        return []

    turns: List[DiarizedSegment] = []
    turn_start = words[0].start
    turn_end = words[0].end
    turn_speaker = words[0].speaker

    for w in words[1:]:
        gap = w.start - turn_end
        turn_duration = w.end - turn_start

        if (
            w.speaker != turn_speaker
            or gap > max_turn_gap
            or turn_duration > max_turn_length
        ):
            turns.append(DiarizedSegment(
                start=turn_start, end=turn_end,
                speaker=turn_speaker, overlap=False,
            ))
            turn_start = w.start
            turn_end = w.end
            turn_speaker = w.speaker
        else:
            turn_end = w.end

    turns.append(DiarizedSegment(
        start=turn_start, end=turn_end,
        speaker=turn_speaker, overlap=False,
    ))

    return turns


# ══════════════════════════════════════════════════════════════════════════
# Main diarizer class
# ══════════════════════════════════════════════════════════════════════════

class SpeakerDiarizer:
    """Speaker diarization using pyannote.audio pipeline.

    Uses **pyannote/speaker-diarization-community-1** by default (fully
    offline after first download).  Supports constrained clustering,
    overlap detection, post-clustering refinement, and optional
    second-stage MFCC re-clustering.
    """

    def __init__(
        self,
        hf_token: str = "",
        gpu_enabled: bool = True,
        diar_settings: Optional[DiarizationSettings] = None,
    ):
        self.hf_token = hf_token
        self.device, _ = get_device(gpu_enabled)
        self.pipeline: Optional[PyannotePipeline] = None
        self._loaded = False

        if diar_settings is None:
            diar_settings = DiarizationSettings()
        self.cfg = diar_settings

        logger.info(
            f"[Diarization] Initialized (device={self.device}, "
            f"model={DIARIZATION_MODEL}, "
            f"cuda_available={torch.cuda.is_available()})"
        )

    # ── Model loading ─────────────────────────────────────────────────────

    def _load_pipeline(self):
        """Lazy-load the diarization pipeline with clean error handling."""
        if self._loaded:
            return

        if not self.hf_token:
            logger.error(
                "[Dialogist][ERROR] HuggingFace token missing.\n"
                "  Set HF_TOKEN in .env and press Retry."
            )
            raise HuggingFaceTokenMissingError()

        logger.info(f"[Dialogist][Init] Loading diarization model: {DIARIZATION_MODEL}")

        try:
            self.pipeline = self._load_from_pretrained()
            self.pipeline.to(torch.device(self.device))
            self._loaded = True
            logger.info("[Dialogist][Init] Model ready.")
        except DialogistError:
            raise
        except Exception as e:
            error_msg = str(e).lower()
            if "gated" in error_msg or "license" in error_msg or "403" in error_msg or "access" in error_msg:
                logger.error("[Dialogist][Init][ERROR] Model access denied.")
                raise HuggingFaceLicenseError() from e
            if "connection" in error_msg or "resolve" in error_msg or "timeout" in error_msg:
                logger.error("[Dialogist][Init][ERROR] Model download failed.")
                raise ModelDownloadError(message=f"Model download failed: {e}") from e
            if self.device == "cuda":
                logger.warning("[Diarization] GPU load failed, falling back to CPU...")
                self.device = "cpu"
                try:
                    self.pipeline = self._load_from_pretrained()
                    self._loaded = True
                    logger.info("[Diarization] Pipeline loaded (CPU fallback)")
                except DialogistError:
                    raise
                except Exception as cpu_err:
                    logger.error("[Dialogist][Init][ERROR] Model initialization failed.")
                    raise ModelInitializationError(
                        message=f"Model initialization failed: {cpu_err}"
                    ) from cpu_err
            else:
                logger.error("[Dialogist][Init][ERROR] Model initialization failed.")
                raise ModelInitializationError(
                    message=f"Model initialization failed: {e}"
                ) from e

    def _load_from_pretrained(self) -> PyannotePipeline:
        """Load the pretrained pipeline from the configured model name.

        Uses ``DIARIZATION_MODEL`` constant
        (``pyannote/speaker-diarization-community-1``).
        """
        logger.info(f"[Dialogist][Init] Downloading model: {DIARIZATION_MODEL} (first launch)...")
        try:
            pipeline = PyannotePipeline.from_pretrained(
                DIARIZATION_MODEL,
                token=self.hf_token,
            )
        except AttributeError as e:
            if "'NoneType'" in str(e):
                raise HuggingFaceLicenseError(
                    message=(
                        "Failed to load a gated sub-model. "
                        "Accept ALL required model licenses on HuggingFace and press Retry."
                    ),
                ) from e
            raise
        except Exception as e:
            error_msg = str(e).lower()
            if "gated" in error_msg or "403" in error_msg or "access" in error_msg or "license" in error_msg:
                raise HuggingFaceLicenseError() from e
            if "connection" in error_msg or "resolve" in error_msg or "timeout" in error_msg:
                raise ModelDownloadError(message=f"Model download failed: {e}") from e
            raise

        if pipeline is None:
            raise HuggingFaceLicenseError(
                message=(
                    "Model load returned None — verify your HF_TOKEN is valid "
                    "and you have accepted all model licenses on HuggingFace."
                ),
            )
        return pipeline

    # ── Main diarization entry point ──────────────────────────────────────

    def diarize(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> List[DiarizedSegment]:
        """Run the full diarization pipeline on an audio file.

        Pipeline:
          1. (Optional) Preprocess audio for diarization
          2. Run pyannote inference with speaker constraints
          3. Extract segments with speaker labels
          4. Detect overlapping speech
          5. (Optional) Refine short segments / smooth label flips
          6. (Optional) Re-cluster speakers via embeddings
        """
        self._load_pipeline()

        # ── Log device info ──
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                logger.info(
                    f"[Diarization] Model loaded ({self.device}, {total / 1024**3:.0f}GB VRAM)"
                )
            except Exception:
                logger.info(f"[Diarization] Model loaded ({self.device})")
        else:
            logger.info(f"[Diarization] Model loaded ({self.device})")

        # ── Step 1: Preprocess audio ──
        effective_path = audio_path
        if self.cfg.preprocess_audio:
            preprocessed = audio_path.replace(".wav", "_diar_prep.wav")
            try:
                effective_path = preprocess_audio_for_diarization(audio_path, preprocessed)
            except Exception as e:
                logger.warning(f"[Diarization][Preprocess] Failed ({e}), using original audio")
                effective_path = audio_path

        # ── Step 2: Build inference kwargs ──
        kwargs: dict = {}
        effective_num = num_speakers or self.cfg.num_speakers
        if effective_num is not None:
            kwargs["num_speakers"] = effective_num
            logger.info(f"[Diarization] Forced speaker count: {effective_num}")
        else:
            effective_min = min_speakers if min_speakers is not None else self.cfg.min_speakers
            effective_max = max_speakers if max_speakers is not None else self.cfg.max_speakers
            kwargs["min_speakers"] = effective_min
            kwargs["max_speakers"] = effective_max
            logger.info(
                f"[Diarization] Speaker bounds: min={effective_min}, max={effective_max}"
            )

        # ── Step 3: Run pyannote inference ──
        logger.info(f"[Diarization] Starting inference on {effective_path}")
        t0 = time.time()
        diarize_output = self.pipeline(effective_path, **kwargs)
        elapsed = time.time() - t0
        logger.info(f"[Diarization] Inference completed in {self._format_duration(elapsed)}")

        # ── Step 4: Extract segments with speaker labels ──
        # pyannote.audio 4.x returns DiarizeOutput with .speaker_diarization
        # yielding (Segment, speaker_label) tuples.
        raw_segments: List[DiarizedSegment] = []
        speaker_map: Dict[str, str] = {}
        speaker_counter = 0

        for turn, speaker in diarize_output.speaker_diarization:
            if speaker not in speaker_map:
                speaker_counter += 1
                speaker_map[speaker] = f"Speaker {speaker_counter}"

            raw_segments.append(
                DiarizedSegment(
                    start=turn.start,
                    end=turn.end,
                    speaker=speaker_map[speaker],
                    overlap=False,
                )
            )

        # ── Step 5: Detect overlapping speech ──
        segments = self._detect_overlaps(raw_segments)

        # ── Step 6: Post-clustering refinement ──
        if self.cfg.refine_short_segments:
            segments = refine_segments(
                segments,
                min_segment_s=self.cfg.min_segment_ms / 1000.0,
                smooth_window_s=self.cfg.smooth_window_ms / 1000.0,
            )

        # ── Step 7: Optional re-clustering ──
        if self.cfg.recluster:
            segments = recluster_speakers(
                segments,
                effective_path,
                threshold=self.cfg.recluster_threshold,
            )
            segments = self._relabel_speakers(segments)

        # ── Cleanup preprocessed file ──
        if effective_path != audio_path:
            try:
                os.remove(effective_path)
            except OSError:
                pass

        # ── Summary log ──
        unique_speakers = set(s.speaker for s in segments)
        overlap_count = sum(1 for s in segments if s.overlap)
        logger.info(
            f"[Diarization] {len(segments)} segments, "
            f"{len(unique_speakers)} speakers, "
            f"{overlap_count} overlaps"
        )

        return segments

    # ── Overlap detection ─────────────────────────────────────────────────

    def _detect_overlaps(self, segments: List[DiarizedSegment]) -> List[DiarizedSegment]:
        """Detect and mark overlapping speech segments."""
        if not segments:
            return segments

        sorted_segs = sorted(segments, key=lambda s: s.start)

        for i in range(len(sorted_segs)):
            for j in range(i + 1, len(sorted_segs)):
                seg_a = sorted_segs[i]
                seg_b = sorted_segs[j]

                if seg_b.start >= seg_a.end:
                    break
                if seg_a.speaker != seg_b.speaker:
                    seg_a.overlap = True
                    seg_b.overlap = True

        return sorted_segs

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _relabel_speakers(segments: List[DiarizedSegment]) -> List[DiarizedSegment]:
        """Re-label speakers sequentially (Speaker 1, 2, …) after merging."""
        unique = sorted(set(s.speaker for s in segments))
        label_map = {old: f"Speaker {i + 1}" for i, old in enumerate(unique)}
        return [
            DiarizedSegment(
                start=s.start, end=s.end,
                speaker=label_map[s.speaker], overlap=s.overlap,
            )
            for s in segments
        ]

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format seconds as a human-readable duration string."""
        secs = int(seconds)
        if secs >= 3600:
            h, remainder = divmod(secs, 3600)
            m, s = divmod(remainder, 60)
            return f"{h}h {m}m {s}s"
        if secs >= 60:
            m, s = divmod(secs, 60)
            return f"{m}m {s}s"
        return f"{secs}s"

    def release(self):
        """Release pipeline from memory."""
        if self._loaded:
            del self.pipeline
            self.pipeline = None
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("[Diarization] Pipeline released")
