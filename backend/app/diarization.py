"""Speaker diarization module using pyannote.audio — Dialogist."""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import torch
from pyannote.audio import Pipeline as PyannotePipeline
from pyannote.core import Annotation, Segment

from .errors import (
    DialogistError,
    HuggingFaceLicenseError,
    HuggingFaceTokenMissingError,
    ModelDownloadError,
    ModelInitializationError,
)
from .gpu import get_device
from .models import DiarizedSegment

logger = logging.getLogger(__name__)


class SpeakerDiarizer:
    """Speaker diarization using pyannote.audio pipeline."""

    def __init__(self, hf_token: str = "", gpu_enabled: bool = True):
        self.hf_token = hf_token
        self.device, _ = get_device(gpu_enabled)
        self.pipeline: Optional[PyannotePipeline] = None
        self._loaded = False

        # Hardcoded diarization safety bounds — speaker count is set from the UI
        self.max_speakers: int = 6
        self.min_speakers: int = 1
        self.clustering_threshold: float = 0.7
        self.min_speaker_duration: float = 30.0
        self.interview_mode_enabled: bool = True

        logger.info(
            f"[Diarization] Initialized (device={self.device}, "
            f"cuda_available={torch.cuda.is_available()})"
        )

    def _load_pipeline(self):
        """Lazy-load the diarization pipeline with clean error handling.

        Raises DialogistError subclasses so the caller gets structured
        errors instead of raw stack traces.
        """
        if self._loaded:
            return

        if not self.hf_token:
            logger.error(
                "[Dialogist][ERROR] HuggingFace token missing.\n"
                "  Set HF_TOKEN in .env and press Retry."
            )
            raise HuggingFaceTokenMissingError()

        logger.info("[Dialogist][Init] Loading diarization model...")

        try:
            self.pipeline = self._load_from_pretrained()
            self.pipeline.to(torch.device(self.device))
            self._loaded = True
            logger.info("[Dialogist][Init] Model ready.")
        except DialogistError:
            # Already a structured error — propagate as-is
            raise
        except Exception as e:
            error_msg = str(e).lower()
            if "gated" in error_msg or "license" in error_msg or "403" in error_msg or "access" in error_msg:
                logger.error("[Dialogist][Init][ERROR] Model access denied.")
                raise HuggingFaceLicenseError() from e
            if "connection" in error_msg or "resolve" in error_msg or "timeout" in error_msg:
                logger.error("[Dialogist][Init][ERROR] Model download failed.")
                raise ModelDownloadError(
                    message=f"Model download failed: {e}"
                ) from e
            # Fallback: try without GPU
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
        """Load and validate the pretrained pipeline.

        Translates low-level errors into DialogistError subclasses.
        """
        logger.info("[Dialogist][Init] Downloading model (first launch)...")
        try:
            pipeline = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
        except AttributeError as e:
            if "'NoneType'" in str(e):
                raise HuggingFaceLicenseError(
                    message=(
                        "Failed to load a gated sub-model (likely pyannote/segmentation-3.0). "
                        "Accept ALL required model licenses on HuggingFace and press Retry."
                    ),
                ) from e
            raise
        except Exception as e:
            error_msg = str(e).lower()
            if "gated" in error_msg or "403" in error_msg or "access" in error_msg or "license" in error_msg:
                raise HuggingFaceLicenseError() from e
            if "connection" in error_msg or "resolve" in error_msg or "timeout" in error_msg:
                raise ModelDownloadError(
                    message=f"Model download failed: {e}"
                ) from e
            raise

        if pipeline is None:
            raise HuggingFaceLicenseError(
                message=(
                    "Model load returned None — verify your HF_TOKEN is valid "
                    "and you have accepted all model licenses on HuggingFace."
                ),
            )
        return pipeline

    def diarize(
        self,
        audio_path: str,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> List[DiarizedSegment]:
        """
        Run speaker diarization on audio file.

        Args:
            audio_path: Path to 16kHz mono WAV file
            num_speakers: Exact speaker count (overrides min/max if set)
            min_speakers: Minimum speakers (falls back to self.min_speakers)
            max_speakers: Maximum speakers (falls back to self.max_speakers)

        Returns:
            List of DiarizedSegment with speaker labels and overlap flags
        """
        self._load_pipeline()

        # ── Structured log: model loaded with device info ──
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                total_gb = total / 1024**3
                logger.info(
                    f"[Diarization] Model loaded ({self.device}, {total_gb:.0f}GB VRAM available)"
                )
            except Exception:
                logger.info(f"[Diarization] Model loaded ({self.device})")
        else:
            logger.info(f"[Diarization] Model loaded ({self.device})")

        # ── Determine speaker bounds ──
        kwargs = {}
        is_interview = False
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers
            is_interview = self.interview_mode_enabled and num_speakers <= 3
        else:
            effective_min = min_speakers if min_speakers is not None else self.min_speakers
            effective_max = max_speakers if max_speakers is not None else self.max_speakers
            kwargs["min_speakers"] = effective_min
            kwargs["max_speakers"] = effective_max
            logger.info(
                f"[Diarization] Speaker bounds: min={effective_min}, max={effective_max}"
            )

        # ── Interview mode: tighter clustering ──
        if is_interview:
            logger.info("[Diarization] Interview mode active (≤3 speakers)")
            self._apply_interview_params()

        # ── Run inference ──
        logger.info(f"[Diarization] Starting inference on {audio_path}")

        t0 = time.time()
        diarization: Annotation = self.pipeline(audio_path, **kwargs)
        elapsed = time.time() - t0
        logger.info(f"[Diarization] Inference completed in {self._format_duration(elapsed)}")

        # ── Extract segments with speaker labels ──
        raw_segments: List[DiarizedSegment] = []
        speaker_map = {}
        speaker_counter = 0

        for turn, _, speaker in diarization.itertracks(yield_label=True):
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

        # ── Detect overlapping speech ──
        segments = self._detect_overlaps(raw_segments)

        # ── Post-processing: merge short speakers ──
        segments = self._merge_short_speakers(segments)

        # ── Structured summary log ──
        unique_speakers = set(s.speaker for s in segments)
        overlap_count = sum(1 for s in segments if s.overlap)
        logger.info(
            f"[Diarization] {len(segments)} segments, "
            f"{len(unique_speakers)} speakers, "
            f"{overlap_count} overlaps"
        )

        return segments

    def _detect_overlaps(self, segments: List[DiarizedSegment]) -> List[DiarizedSegment]:
        """Detect and mark overlapping speech segments."""
        if not segments:
            return segments

        # Sort by start time
        sorted_segs = sorted(segments, key=lambda s: s.start)

        for i in range(len(sorted_segs)):
            for j in range(i + 1, len(sorted_segs)):
                seg_a = sorted_segs[i]
                seg_b = sorted_segs[j]

                # If seg_b starts after seg_a ends, no more overlaps for seg_a
                if seg_b.start >= seg_a.end:
                    break

                # Overlap detected
                if seg_a.speaker != seg_b.speaker:
                    seg_a.overlap = True
                    seg_b.overlap = True

        return sorted_segs

    # ── Post-processing helpers ───────────────────────────────────────────────

    def _merge_short_speakers(
        self, segments: List[DiarizedSegment]
    ) -> List[DiarizedSegment]:
        """Merge speakers whose total speaking time is below the threshold.

        If a speaker's total duration < ``min_speaker_duration``, all their
        segments are reassigned to the temporally nearest main speaker.
        """
        if not segments:
            return segments

        # Calculate total duration per speaker
        speaker_durations: dict[str, float] = {}
        for seg in segments:
            speaker_durations[seg.speaker] = (
                speaker_durations.get(seg.speaker, 0.0) + seg.duration
            )

        speakers_to_merge = {
            speaker
            for speaker, dur in speaker_durations.items()
            if dur < self.min_speaker_duration
        }

        if not speakers_to_merge:
            return segments

        main_speakers = set(speaker_durations.keys()) - speakers_to_merge
        if not main_speakers:
            # All speakers are short — nothing to merge into
            return segments

        for spk in speakers_to_merge:
            logger.info(
                f"[Diarization] Merging short speaker '{spk}' "
                f"({speaker_durations[spk]:.1f}s < {self.min_speaker_duration}s threshold)"
            )

        merged: List[DiarizedSegment] = []
        for seg in segments:
            if seg.speaker in speakers_to_merge:
                nearest = self._find_nearest_speaker(seg, segments, main_speakers)
                merged.append(
                    DiarizedSegment(
                        start=seg.start,
                        end=seg.end,
                        speaker=nearest,
                        overlap=seg.overlap,
                    )
                )
            else:
                merged.append(seg)

        return merged

    @staticmethod
    def _find_nearest_speaker(
        target: DiarizedSegment,
        all_segments: List[DiarizedSegment],
        candidates: set[str],
    ) -> str:
        """Return the candidate speaker whose segments are temporally closest."""
        best_speaker = None
        best_distance = float("inf")

        for seg in all_segments:
            if seg.speaker not in candidates:
                continue
            if seg.end <= target.start:
                distance = target.start - seg.end
            elif seg.start >= target.end:
                distance = seg.start - target.end
            else:
                distance = 0.0  # overlapping

            if distance < best_distance:
                best_distance = distance
                best_speaker = seg.speaker

        return best_speaker or next(iter(candidates))

    def _apply_interview_params(self) -> None:
        """Apply tighter clustering for interview mode (≤3 speakers).

        Uses a lower clustering threshold which reduces speaker fragmentation
        and avoids creating spurious extra speakers.
        """
        if self.pipeline is None:
            return
        try:
            # pyannote 3.1 exposes clustering through internal attributes
            clustering = (
                getattr(self.pipeline, "clustering", None)
                or getattr(self.pipeline, "_clustering", None)
                or getattr(self.pipeline, "klustering", None)
            )
            if clustering is not None and hasattr(clustering, "threshold"):
                original = clustering.threshold
                interview_threshold = min(
                    self.clustering_threshold - 0.1, original - 0.05
                )
                clustering.threshold = max(interview_threshold, 0.4)
                logger.info(
                    f"[Diarization] Clustering threshold: "
                    f"{original:.3f} → {clustering.threshold:.3f}"
                )
            else:
                logger.debug("[Diarization] Could not access clustering.threshold")
        except Exception as e:
            logger.warning(f"[Diarization] Could not apply interview params: {e}")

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
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("[Diarization] Pipeline released")
