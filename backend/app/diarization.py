"""Speaker diarization module using pyannote.audio — Dialogist.

Robust, fully-offline pipeline:
  1. Audio preprocessing (DC offset, loudness normalisation)
  2. Pyannote diarization with constrained clustering
  3. Overlap-aware segment extraction
  4. Segment deduplication (remove near-identical overlapping segments)
  5. Post-clustering refinement (context-aware short-segment handling,
     transition-protected smoothing)
  6. Optional second-stage agglomerative re-clustering via speaker embeddings
  7. Word-level speaker attribution (aligns Whisper words to diarization)
  8. Word-level majority voting to prevent speaker dominance bias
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

from .config import DiarizationConfig
from .errors import (
    DialogistError,
    HuggingFaceLicenseError,
    HuggingFaceRateLimitError,
    HuggingFaceTokenMissingError,
    ModelDownloadError,
    ModelInitializationError,
)
from .gpu import get_device
from .models import DiarizedSegment, WordTimestamp

logger = logging.getLogger(__name__)
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def _is_debug() -> bool:
    """Check if diarization debug mode is active from config."""
    from .config import settings
    return settings.diarization.debug


def _debug(msg: str) -> None:
    """Log a debug message only when diarization debug mode is active."""
    if _is_debug():
        logger.info(f"[Diarization][DEBUG] {msg}")

# ══════════════════════════════════════════════════════════════════════════
# Audio preprocessing for diarization
# ══════════════════════════════════════════════════════════════════════════

def preprocess_audio_for_diarization(
    audio_path: str, output_path: str
) -> Tuple[str, float]:
    """Preprocess audio before diarization.

    1. Read as float32 mono 16 kHz (assumed from prior FFmpeg normalisation)
    2. Remove DC offset
    3. Normalise loudness (peak-normalise to −1 dBFS)
    4. Trim leading/trailing silence below threshold
    5. Write back as 16 kHz mono WAV float32

    Returns:
        (path_to_preprocessed_file, trim_offset_seconds)
        trim_offset_seconds is the amount of audio trimmed from the start,
        which must be ADDED BACK to diarization timestamps to align them
        with the original audio timeline.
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
    trim_offset_seconds = 0.0
    above = np.where(np.abs(data) > _TRIM_THRESHOLD)[0]
    if len(above) > 0:
        margin = int(0.1 * sr)
        start_idx = max(0, above[0] - margin)
        end_idx = min(len(data), above[-1] + margin)
        trim_offset_seconds = start_idx / sr
        data = data[start_idx:end_idx]

    data = data.astype(np.float32)

    sf.write(output_path, data, sr, subtype="FLOAT")
    logger.info(
        f"[Diarization][Preprocess] {audio_path} → {output_path}  "
        f"({len(data) / sr:.1f}s, peak={np.max(np.abs(data)):.3f}, "
        f"trim_offset={trim_offset_seconds:.3f}s)"
    )
    return output_path, trim_offset_seconds


# ══════════════════════════════════════════════════════════════════════════
# Post-clustering refinement helpers
# ══════════════════════════════════════════════════════════════════════════

def deduplicate_segments(
    segments: List[DiarizedSegment],
    overlap_ratio: float = 0.70,
) -> List[DiarizedSegment]:
    """Remove near-duplicate overlapping segments.

    Two segments are considered duplicates when their temporal overlap
    exceeds *overlap_ratio* of the shorter segment's duration.  The
    longer segment is kept.
    """
    if len(segments) < 2:
        return segments

    segs = sorted(segments, key=lambda s: s.start)
    keep = [True] * len(segs)

    for i in range(len(segs)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(segs)):
            if not keep[j]:
                continue
            if segs[j].start >= segs[i].end:
                break  # no more possible overlaps

            ov_start = max(segs[i].start, segs[j].start)
            ov_end = min(segs[i].end, segs[j].end)
            overlap = max(0.0, ov_end - ov_start)
            shorter_dur = min(segs[i].duration, segs[j].duration)

            if shorter_dur > 0 and overlap / shorter_dur >= overlap_ratio:
                # Keep the longer segment
                if segs[i].duration >= segs[j].duration:
                    _debug(
                        f"Dedup: dropping seg j={j} ({segs[j].start:.2f}-{segs[j].end:.2f} "
                        f"{segs[j].speaker}) — overlaps with i={i} by {overlap:.3f}s"
                    )
                    keep[j] = False
                else:
                    _debug(
                        f"Dedup: dropping seg i={i} ({segs[i].start:.2f}-{segs[i].end:.2f} "
                        f"{segs[i].speaker}) — overlaps with j={j} by {overlap:.3f}s"
                    )
                    keep[i] = False
                    break  # i is gone, move on

    result = [s for s, k in zip(segs, keep) if k]
    removed = len(segs) - len(result)
    if removed:
        logger.info(f"[Diarization][Dedup] Removed {removed} duplicate segments")
    return result


def refine_segments(
    segments: List[DiarizedSegment],
    min_segment_s: float = 0.25,
    smooth_window_s: float = 0.5,
) -> List[DiarizedSegment]:
    """Refine diarization output while preserving natural turn-taking.

    Strategy:
    1. **Context-aware short-segment handling** — segments shorter than
       *min_segment_s* are NOT blindly absorbed into the previous speaker.
       Instead, they are assigned using local-window majority voting
       (±2 neighbours) so that genuine short responses are preserved.
    2. **Transition-protected smoothing** — rapid A→B→A flips are only
       smoothed when the middle segment is VERY short (< min_segment_s)
       AND both neighbours share a speaker AND the B-segment speaker has
       no other nearby segments supporting it.
    3. **Merge adjacent same-speaker segments** — consecutive segments
       with the same speaker are merged.
    """
    if len(segments) < 2:
        return segments

    segs = sorted(segments, key=lambda s: s.start)

    # ── Pass 1: context-aware short-segment handling ──
    # For each micro-segment, look at ±2 neighbours and use majority
    # voting rather than blindly absorbing into the previous speaker.
    handled: List[DiarizedSegment] = []
    for idx, seg in enumerate(segs):
        if seg.duration >= min_segment_s:
            handled.append(seg)
            continue

        # Gather speakers from ±2 neighbours
        window_speakers: List[str] = []
        for offset in (-2, -1, 1, 2):
            ni = idx + offset
            if 0 <= ni < len(segs):
                window_speakers.append(segs[ni].speaker)

        if not window_speakers:
            handled.append(seg)
            continue

        # Count support for the segment's own speaker
        own_count = sum(1 for s in window_speakers if s == seg.speaker)
        total = len(window_speakers)

        # If the segment's own speaker has ANY support in the window,
        # OR if the segment's speaker differs from both immediate
        # neighbours (genuine short turn), keep the original label.
        prev_spk = segs[idx - 1].speaker if idx > 0 else None
        next_spk = segs[idx + 1].speaker if idx < len(segs) - 1 else None

        if own_count > 0 or (prev_spk != next_spk):
            # Preserve the short segment with its original speaker
            _debug(
                f"Short seg {seg.start:.2f}-{seg.end:.2f} ({seg.speaker}): "
                f"preserved (own_support={own_count}/{total}, "
                f"prev={prev_spk}, next={next_spk})"
            )
            handled.append(seg)
        else:
            # All neighbours are the same speaker AND it's different from this
            # segment — use majority speaker (all neighbours agree)
            majority = window_speakers[0]
            _debug(
                f"Short seg {seg.start:.2f}-{seg.end:.2f} ({seg.speaker}→{majority}): "
                f"reassigned by majority (own_support=0/{total})"
            )
            handled.append(DiarizedSegment(
                start=seg.start, end=seg.end,
                speaker=majority, overlap=seg.overlap,
            ))

    # ── Pass 2: transition-protected A→B→A smoothing ──
    # Only smooth if middle segment is very short AND the middle speaker
    # has NO other support in a wider window.
    smoothed: List[DiarizedSegment] = list(handled)
    changed = True
    max_passes = 2
    while changed and max_passes > 0:
        changed = False
        max_passes -= 1
        new_list: List[DiarizedSegment] = []
        i = 0
        while i < len(smoothed):
            if (
                i > 0
                and i < len(smoothed) - 1
                and smoothed[i].duration < min_segment_s
                and smoothed[i - 1].speaker == smoothed[i + 1].speaker
                and smoothed[i].speaker != smoothed[i - 1].speaker
            ):
                # Check wider context: does the B-speaker have support in ±5 window?
                b_speaker = smoothed[i].speaker
                support = 0
                for offset in range(-5, 6):
                    ni = i + offset
                    if ni == i or ni < 0 or ni >= len(smoothed):
                        continue
                    if smoothed[ni].speaker == b_speaker:
                        support += 1

                if support == 0:
                    # No wider support — safe to smooth
                    _debug(
                        f"Smooth A→B→A: {smoothed[i].start:.2f}-{smoothed[i].end:.2f} "
                        f"({b_speaker}→{smoothed[i - 1].speaker}): no wider support"
                    )
                    new_list.append(DiarizedSegment(
                        start=smoothed[i].start, end=smoothed[i].end,
                        speaker=smoothed[i - 1].speaker, overlap=smoothed[i].overlap,
                    ))
                    changed = True
                else:
                    # B-speaker has support — this is a real transition, protect it
                    _debug(
                        f"Smooth A→B→A: {smoothed[i].start:.2f}-{smoothed[i].end:.2f} "
                        f"({b_speaker}): PROTECTED — {support} supporting segments"
                    )
                    new_list.append(smoothed[i])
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
    threshold: float = 0.80,
) -> List[DiarizedSegment]:
    """Re-cluster speakers using MFCC-based embeddings + agglomerative clustering.

    Extracts a simple embedding (mean MFCC vector) for each speaker, then
    merges speakers whose cosine similarity exceeds *threshold*.

    Uses only numpy — no extra neural model required.

    The threshold is intentionally conservative (0.80) to prevent
    collapsing distinct speakers.  Only merge when very confident.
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
        _debug(f"[Recluster] Cosine distances: {dist.tolist()}")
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
    min_overlap_s: float = 0.015,
) -> List[WordTimestamp]:
    """Assign a speaker label to each word based on diarization overlap.

    For each word, find the diarization segment with the greatest temporal
    overlap and assign that segment's speaker label to the word.

    If the best overlap is below *min_overlap_s* (default 15ms), fall back
    to the nearest diarization segment by midpoint distance.  This prevents
    words in gaps from defaulting to an arbitrary speaker.
    """
    if not words or not diarized:
        return words

    sorted_diar = sorted(diarized, key=lambda s: s.start)

    # Pre-compute total diarization duration for debug logging
    if sorted_diar:
        diar_span = sorted_diar[-1].end - sorted_diar[0].start
        _debug(
            f"assign_speakers_to_words: {len(words)} words, "
            f"{len(sorted_diar)} diar segments spanning {diar_span:.2f}s"
        )
        if words:
            _debug(
                f"  words range: {words[0].start:.2f}-{words[-1].end:.2f}s, "
                f"  diar range: {sorted_diar[0].start:.2f}-{sorted_diar[-1].end:.2f}s"
            )

    result: List[WordTimestamp] = []
    fallback_count = 0
    for w in words:
        best_speaker = ""
        best_overlap = 0.0

        # Collect overlap per speaker (not just best segment)
        speaker_overlaps: Dict[str, float] = {}
        for seg in sorted_diar:
            if seg.start >= w.end:
                break
            ov_start = max(w.start, seg.start)
            ov_end = min(w.end, seg.end)
            overlap = max(0.0, ov_end - ov_start)

            if overlap > 0:
                speaker_overlaps[seg.speaker] = (
                    speaker_overlaps.get(seg.speaker, 0.0) + overlap
                )

        if speaker_overlaps:
            best_speaker = max(speaker_overlaps, key=speaker_overlaps.get)  # type: ignore[arg-type]
            best_overlap = speaker_overlaps[best_speaker]

        # Fall back to nearest segment if overlap is negligible
        if best_overlap < min_overlap_s:
            nearest = _find_nearest_speaker_for_word(w, sorted_diar)
            if best_speaker and best_speaker != nearest:
                _debug(
                    f"Word '{w.word}' @{w.start:.2f}: overlap {best_overlap:.4f}s < "
                    f"{min_overlap_s}s, fallback {best_speaker}→{nearest}"
                )
            best_speaker = nearest
            fallback_count += 1

        result.append(
            WordTimestamp(
                word=w.word, start=w.start, end=w.end,
                probability=w.probability, speaker=best_speaker,
            )
        )

    if fallback_count > 0:
        _debug(f"assign_speakers_to_words: {fallback_count}/{len(words)} words used nearest-speaker fallback")

    # Log speaker distribution before majority voting
    spk_counts: Dict[str, int] = {}
    for w in result:
        spk_counts[w.speaker] = spk_counts.get(w.speaker, 0) + 1
    _debug(f"Speaker distribution (before majority vote): {spk_counts}")

    # ── Word-level majority voting ──
    # Prevents speaker dominance bias by validating each word's assignment
    # against a local window of surrounding words.
    result = _majority_vote_words(result)

    # Log speaker distribution after majority voting
    spk_counts_after: Dict[str, int] = {}
    for w in result:
        spk_counts_after[w.speaker] = spk_counts_after.get(w.speaker, 0) + 1
    _debug(f"Speaker distribution (after majority vote): {spk_counts_after}")

    return result


def _majority_vote_words(
    words: List[WordTimestamp],
    window_size: int = 7,
    threshold: float = 0.85,
) -> List[WordTimestamp]:
    """Apply sliding-window majority voting to word speaker labels.

    For each word, examine a window of ±(window_size//2) surrounding words.
    If *threshold* (e.g. 85%) or more of the window words share a single
    speaker AND the current word is not at a genuine speaker transition,
    assign that speaker to the centre word.

    Speaker transitions are protected: if the word is adjacent to a
    speaker change boundary (e.g., the words immediately before or after
    have a different speaker), the word is preserved to avoid collapsing
    genuine turn changes.
    """
    if len(words) <= 2:
        return words

    half = window_size // 2
    result: List[WordTimestamp] = []

    for i, w in enumerate(words):
        start_idx = max(0, i - half)
        end_idx = min(len(words), i + half + 1)
        window = words[start_idx:end_idx]

        # Count speakers in the window
        speaker_counts: Dict[str, int] = {}
        for ww in window:
            speaker_counts[ww.speaker] = speaker_counts.get(ww.speaker, 0) + 1

        total = len(window)
        majority_speaker = max(speaker_counts, key=speaker_counts.get)  # type: ignore[arg-type]
        majority_ratio = speaker_counts[majority_speaker] / total

        # Protect speaker transitions: if the word's speaker matches
        # either its immediate predecessor or successor, it's likely
        # a genuine turn boundary — don't override it.
        prev_speaker = words[i - 1].speaker if i > 0 else None
        next_speaker = words[i + 1].speaker if i < len(words) - 1 else None
        at_transition = (
            (prev_speaker is not None and prev_speaker == w.speaker and next_speaker != w.speaker)
            or (next_speaker is not None and next_speaker == w.speaker and prev_speaker != w.speaker)
        )

        if (
            majority_ratio >= threshold
            and w.speaker != majority_speaker
            and not at_transition
        ):
            _debug(
                f"MajVote word '{w.word}' @{w.start:.2f}: "
                f"{w.speaker}→{majority_speaker} ({majority_ratio:.0%})"
            )
            result.append(WordTimestamp(
                word=w.word, start=w.start, end=w.end,
                probability=w.probability, speaker=majority_speaker,
            ))
        else:
            result.append(w)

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

    Additionally, each completed turn is validated: if the speaker
    distribution within the turn's words is mixed (the nominal speaker
    has < 70% of words), the turn is split at each speaker change point
    to prevent speaker dominance bias.
    """
    if not words:
        return []

    turns: List[DiarizedSegment] = []
    turn_words: List[WordTimestamp] = [words[0]]
    turn_speaker = words[0].speaker

    def _flush_turn(tw: List[WordTimestamp], spk: str):
        """Validate and flush a turn, splitting if mixed."""
        if not tw:
            return

        # Check speaker distribution within this turn
        speaker_counts: Dict[str, int] = {}
        for w in tw:
            speaker_counts[w.speaker] = speaker_counts.get(w.speaker, 0) + 1

        total = len(tw)
        dominant_ratio = speaker_counts.get(spk, 0) / total if total > 0 else 1.0

        if dominant_ratio >= 0.70 or total <= 2:
            # Homogeneous turn — emit as-is
            turns.append(DiarizedSegment(
                start=tw[0].start, end=tw[-1].end,
                speaker=spk, overlap=False,
            ))
        else:
            # Mixed turn — split at each speaker change
            _debug(
                f"Split mixed turn {tw[0].start:.2f}-{tw[-1].end:.2f} "
                f"({spk} has {dominant_ratio:.0%}, splitting)"
            )
            sub_start = 0
            for j in range(1, len(tw)):
                if tw[j].speaker != tw[sub_start].speaker:
                    turns.append(DiarizedSegment(
                        start=tw[sub_start].start, end=tw[j - 1].end,
                        speaker=tw[sub_start].speaker, overlap=False,
                    ))
                    sub_start = j
            turns.append(DiarizedSegment(
                start=tw[sub_start].start, end=tw[-1].end,
                speaker=tw[sub_start].speaker, overlap=False,
            ))

    for w in words[1:]:
        gap = w.start - turn_words[-1].end
        turn_duration = w.end - turn_words[0].start

        if (
            w.speaker != turn_speaker
            or gap > max_turn_gap
            or turn_duration > max_turn_length
        ):
            _flush_turn(turn_words, turn_speaker)
            turn_words = [w]
            turn_speaker = w.speaker
        else:
            turn_words.append(w)

    _flush_turn(turn_words, turn_speaker)

    _debug(f"Built {len(turns)} speaker turns from {len(words)} words")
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

    Architecture:
        The pyannote pipeline is loaded ONCE and kept as a class-level
        singleton.  ``Pipeline.from_pretrained()`` contacts HuggingFace Hub
        on every call (even with cached models) for ETag validation, which
        quickly exhausts API rate limits.  By loading once and reusing,
        we avoid repeated Hub requests entirely.

        Loading strategy (offline-first):
        1. Try ``local_files_only=True`` — zero network calls.
        2. On failure, try online with exponential backoff + retry.
        3. After successful online load, all subsequent jobs use the
           already-loaded singleton — no further Hub contact.
    """

    # ── Class-level singleton pipeline ────────────────────────────────────
    _shared_pipeline: Optional[PyannotePipeline] = None
    _shared_device: Optional[str] = None
    _shared_lock = False  # simple guard for concurrent access

    def __init__(
        self,
        hf_token: str = "",
        gpu_enabled: bool = True,
        diar_settings: Optional[DiarizationConfig] = None,
    ):
        self.hf_token = hf_token
        self.device, _ = get_device(gpu_enabled)
        self.pipeline: Optional[PyannotePipeline] = None
        self._loaded = False

        if diar_settings is None:
            diar_settings = DiarizationConfig()
        self.cfg = diar_settings

        logger.info(
            f"[Diarization] Initialized (device={self.device}, "
            f"model={DIARIZATION_MODEL}, "
            f"cuda_available={torch.cuda.is_available()})"
        )

    # ── Model loading ─────────────────────────────────────────────────────

    def _load_pipeline(self):
        """Load or reuse the singleton diarization pipeline.

        First call downloads/loads from cache; subsequent calls reuse the
        already-loaded pipeline object.  No Hub requests after first load.
        """
        # Fast path: reuse the class-level singleton
        if SpeakerDiarizer._shared_pipeline is not None:
            target_device = self.device
            # Move to correct device if needed
            if SpeakerDiarizer._shared_device != target_device:
                try:
                    SpeakerDiarizer._shared_pipeline.to(torch.device(target_device))
                    SpeakerDiarizer._shared_device = target_device
                except Exception:
                    pass
            self.pipeline = SpeakerDiarizer._shared_pipeline
            self._loaded = True
            logger.info(
                f"[Diarization] Reusing cached pipeline (device={SpeakerDiarizer._shared_device})"
            )
            return

        if not self.hf_token:
            logger.error(
                "[Dialogist][ERROR] HuggingFace token missing.\n"
                "  Set HF_TOKEN in .env and press Retry."
            )
            raise HuggingFaceTokenMissingError()

        logger.info(f"[Dialogist][Init] Loading diarization model: {DIARIZATION_MODEL}")

        try:
            self.pipeline = self._load_with_offline_fallback()
            self.pipeline.to(torch.device(self.device))

            # Store as class-level singleton
            SpeakerDiarizer._shared_pipeline = self.pipeline
            SpeakerDiarizer._shared_device = self.device
            self._loaded = True
            logger.info("[Dialogist][Init] Model ready (singleton cached).")
        except DialogistError:
            raise
        except Exception as e:
            error_msg = str(e).lower()
            if "rate limit" in error_msg:
                logger.error("[Dialogist][Init][ERROR] HuggingFace rate limit exceeded.")
                raise HuggingFaceRateLimitError() from e
            if "gated" in error_msg or "license" in error_msg or "access" in error_msg:
                logger.error("[Dialogist][Init][ERROR] Model access denied.")
                raise HuggingFaceLicenseError() from e
            if "403" in error_msg:
                # 403 can be rate limit OR license — check more carefully
                if "rate" in error_msg or "limit" in error_msg or "too many" in error_msg:
                    raise HuggingFaceRateLimitError() from e
                raise HuggingFaceLicenseError() from e
            if "connection" in error_msg or "resolve" in error_msg or "timeout" in error_msg:
                logger.error("[Dialogist][Init][ERROR] Model download failed.")
                raise ModelDownloadError(message=f"Model download failed: {e}") from e
            if self.device == "cuda":
                logger.warning("[Diarization] GPU load failed, falling back to CPU...")
                self.device = "cpu"
                try:
                    self.pipeline = self._load_with_offline_fallback()
                    SpeakerDiarizer._shared_pipeline = self.pipeline
                    SpeakerDiarizer._shared_device = self.device
                    self._loaded = True
                    logger.info("[Diarization] Pipeline loaded (CPU fallback, singleton cached)")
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

    def _load_with_offline_fallback(self) -> PyannotePipeline:
        """Try offline-first loading, then fall back to online with retry.

        Strategy:
        1. Try ``local_files_only=True`` — instant, no network.
        2. If that fails (first launch), try online with retries.
        """
        # ── Attempt 1: Offline (cached models) ──
        try:
            logger.info(f"[Dialogist][Init] Loading model from cache (offline)...")
            pipeline = PyannotePipeline.from_pretrained(
                DIARIZATION_MODEL,
                token=self.hf_token,
                cache_dir=self._get_cache_dir(),
                local_files_only=True,
            )
            if pipeline is not None:
                logger.info("[Dialogist][Init] Model loaded from local cache (no network).")
                return pipeline
        except Exception as offline_err:
            logger.info(
                f"[Dialogist][Init] Offline load failed ({type(offline_err).__name__}), "
                f"trying online download..."
            )

        # ── Attempt 2: Online with exponential backoff ──
        return self._load_online_with_retry()

    def _load_online_with_retry(
        self,
        max_retries: int = 3,
        base_delay: float = 5.0,
    ) -> PyannotePipeline:
        """Download model from HuggingFace Hub with exponential backoff.

        Retries on rate limit (HTTP 403 with rate limit message) and
        connection errors.  Does NOT retry on auth/license failures.
        """
        last_exception: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    f"[Dialogist][Init] Downloading model: {DIARIZATION_MODEL} "
                    f"(attempt {attempt}/{max_retries})..."
                )
                pipeline = PyannotePipeline.from_pretrained(
                    DIARIZATION_MODEL,
                    token=self.hf_token,
                    cache_dir=self._get_cache_dir(),
                )
                if pipeline is None:
                    raise HuggingFaceLicenseError(
                        message=(
                            "Model load returned None — verify your HF_TOKEN is valid "
                            "and you have accepted all model licenses on HuggingFace."
                        ),
                    )
                logger.info("[Dialogist][Init] Model downloaded successfully.")
                return pipeline

            except AttributeError as e:
                if "'NoneType'" in str(e):
                    raise HuggingFaceLicenseError(
                        message=(
                            "Failed to load a gated sub-model. "
                            "Accept ALL required model licenses on HuggingFace and press Retry."
                        ),
                    ) from e
                raise

            except DialogistError:
                raise

            except Exception as e:
                last_exception = e
                error_msg = str(e).lower()

                # Non-retryable errors — fail immediately
                if "gated" in error_msg or "license" in error_msg or "access" in error_msg:
                    raise HuggingFaceLicenseError() from e

                # Retryable errors — rate limit, connection
                is_rate_limit = (
                    "rate limit" in error_msg
                    or ("403" in error_msg and ("rate" in error_msg or "limit" in error_msg or "too many" in error_msg))
                )
                is_connection = "connection" in error_msg or "resolve" in error_msg or "timeout" in error_msg
                is_403 = "403" in error_msg

                if is_rate_limit or is_connection or is_403:
                    if attempt < max_retries:
                        delay = base_delay * (2 ** (attempt - 1))
                        logger.warning(
                            f"[Dialogist][Init] {'Rate limited' if is_rate_limit or is_403 else 'Connection error'} "
                            f"(attempt {attempt}/{max_retries}). "
                            f"Retrying in {delay:.0f}s..."
                        )
                        time.sleep(delay)
                        continue
                    else:
                        if is_rate_limit or is_403:
                            # Final attempt failed with rate limit — try offline as last resort
                            logger.warning(
                                "[Dialogist][Init] Rate limit persists after retries. "
                                "Attempting offline load as last resort..."
                            )
                            try:
                                pipeline = PyannotePipeline.from_pretrained(
                                    DIARIZATION_MODEL,
                                    token=self.hf_token,
                                    cache_dir=self._get_cache_dir(),
                                    local_files_only=True,
                                )
                                if pipeline is not None:
                                    logger.info(
                                        "[Dialogist][Init] Loaded from cache after rate limit."
                                    )
                                    return pipeline
                            except Exception:
                                pass
                            raise HuggingFaceRateLimitError() from e
                        raise ModelDownloadError(message=f"Model download failed: {e}") from e
                else:
                    # Unknown error — don't retry
                    raise

        # Should not reach here, but just in case
        raise ModelInitializationError(
            message=f"Model loading failed after {max_retries} attempts: {last_exception}"
        )

    @staticmethod
    def _get_cache_dir() -> Optional[str]:
        """Return the HuggingFace cache directory if it exists."""
        candidates = [
            "/root/.cache/huggingface",
            os.path.expanduser("~/.cache/huggingface"),
        ]
        for path in candidates:
            if os.path.isdir(path):
                return path
        return None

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
        trim_offset = 0.0
        if self.cfg.preprocess_audio:
            preprocessed = audio_path.replace(".wav", "_diar_prep.wav")
            try:
                effective_path, trim_offset = preprocess_audio_for_diarization(
                    audio_path, preprocessed
                )
                if trim_offset > 0:
                    _debug(
                        f"Preprocessing trimmed {trim_offset:.3f}s from start — "
                        f"will shift diarization timestamps to compensate"
                    )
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

            # Compensate for any leading silence trimmed during preprocessing.
            # Diarization ran on the trimmed audio, so timestamps must be
            # shifted back to the original audio timeline.
            seg_start = turn.start + trim_offset
            seg_end = turn.end + trim_offset

            raw_segments.append(
                DiarizedSegment(
                    start=seg_start,
                    end=seg_end,
                    speaker=speaker_map[speaker],
                    overlap=False,
                )
            )

        if trim_offset > 0:
            _debug(
                f"Applied trim_offset={trim_offset:.3f}s to "
                f"{len(raw_segments)} raw diarization segments"
            )

        # Debug: log raw diarization speaker turns
        if raw_segments:
            spk_turn_counts: Dict[str, int] = {}
            spk_turn_dur: Dict[str, float] = {}
            for s in raw_segments:
                spk_turn_counts[s.speaker] = spk_turn_counts.get(s.speaker, 0) + 1
                spk_turn_dur[s.speaker] = spk_turn_dur.get(s.speaker, 0.0) + s.duration
            dur_str = {k: f"{dur:.1f}s" for k, dur in spk_turn_dur.items()}
            _debug(
                f"Raw diarization: {len(raw_segments)} turns, "
                f"counts={spk_turn_counts}, "
                f"durations={dur_str}"
            )
            # Log first few turns for inspection
            for i, s in enumerate(raw_segments[:20]):
                _debug(f"  turn[{i}]: {s.start:.2f}-{s.end:.2f} {s.speaker}")
            if len(raw_segments) > 20:
                _debug(f"  ... and {len(raw_segments) - 20} more turns")

        # ── Step 5: Detect overlapping speech ──
        segments = self._detect_overlaps(raw_segments)

        # ── Step 5b: Deduplicate near-identical overlapping segments ──
        segments = deduplicate_segments(segments)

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
        """Release this instance's reference to the pipeline.

        The singleton pipeline is kept alive for reuse by future jobs.
        Only GPU memory for intermediate tensors is freed.
        """
        self.pipeline = None
        self._loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("[Diarization] Instance released (singleton pipeline retained)")

    @classmethod
    def release_singleton(cls):
        """Destroy the class-level singleton pipeline (e.g. on shutdown).

        This is the only way to force re-downloading the model.
        """
        if cls._shared_pipeline is not None:
            del cls._shared_pipeline
            cls._shared_pipeline = None
            cls._shared_device = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("[Diarization] Singleton pipeline destroyed")
