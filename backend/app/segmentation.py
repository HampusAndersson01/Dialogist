"""Dialogist — Segment processing: merging, padding, and boundary optimization."""

from __future__ import annotations

import logging
from typing import List

from .models import DiarizedSegment, SpeechSegment

logger = logging.getLogger(__name__)


class SegmentProcessor:
    """Process diarized segments: padding, merging, and optimization."""

    def __init__(
        self,
        padding: float = 0.2,
        merge_gap: float = 0.5,
        max_segment_length: float = 30.0,
    ):
        self.padding = padding
        self.merge_gap = merge_gap
        self.max_segment_length = max_segment_length

    def process(
        self,
        diarized_segments: List[DiarizedSegment],
        vad_segments: List[SpeechSegment],
        audio_duration: float,
    ) -> List[DiarizedSegment]:
        """
        Process diarized segments with padding, merging, and boundary refinement.
        
        Pipeline:
        1. Deduplicate near-identical overlapping segments
        2. Clip segments to VAD speech regions
        3. Add padding (±0.2s)
        4. Merge same-speaker segments with small gaps
        5. Enforce maximum segment length
        6. Clamp to audio bounds
        
        Args:
            diarized_segments: Raw diarized segments
            vad_segments: VAD speech segments for boundary refinement
            audio_duration: Total audio duration in seconds
            
        Returns:
            Processed list of DiarizedSegment
        """
        if not diarized_segments:
            return []

        logger.info(f"Processing {len(diarized_segments)} diarized segments")

        # Step 1: Sort by start time
        segments = sorted(diarized_segments, key=lambda s: s.start)

        # Step 1b: Deduplicate overlapping segments
        segments = self._deduplicate(segments)

        # Step 2: Refine boundaries using VAD
        segments = self._refine_with_vad(segments, vad_segments)

        # Step 3: Add padding
        segments = self._add_padding(segments, audio_duration)

        # Step 4: Merge consecutive same-speaker segments
        segments = self._merge_segments(segments)

        # Step 5: Split overly long segments
        segments = self._split_long_segments(segments)

        # Step 6: Final clamp
        segments = self._clamp_boundaries(segments, audio_duration)

        logger.info(f"After processing: {len(segments)} segments")
        return segments

    def _deduplicate(
        self, segments: List[DiarizedSegment], overlap_ratio: float = 0.70
    ) -> List[DiarizedSegment]:
        """Remove near-duplicate overlapping segments at the segment-processing level."""
        if len(segments) < 2:
            return segments

        keep = [True] * len(segments)
        for i in range(len(segments)):
            if not keep[i]:
                continue
            for j in range(i + 1, len(segments)):
                if not keep[j]:
                    continue
                if segments[j].start >= segments[i].end:
                    break

                ov_start = max(segments[i].start, segments[j].start)
                ov_end = min(segments[i].end, segments[j].end)
                overlap = max(0.0, ov_end - ov_start)
                shorter_dur = min(segments[i].duration, segments[j].duration)

                if shorter_dur > 0 and overlap / shorter_dur >= overlap_ratio:
                    if segments[i].duration >= segments[j].duration:
                        keep[j] = False
                    else:
                        keep[i] = False
                        break

        result = [s for s, k in zip(segments, keep) if k]
        removed = len(segments) - len(result)
        if removed:
            logger.info(f"[SegmentProcessor] Deduplicated: removed {removed} overlapping segments")
        return result

    def _refine_with_vad(
        self,
        segments: List[DiarizedSegment],
        vad_segments: List[SpeechSegment],
    ) -> List[DiarizedSegment]:
        """Refine segment boundaries to align with VAD speech regions."""
        if not vad_segments:
            return segments

        refined = []
        for seg in segments:
            # Find overlapping VAD segments
            overlapping_vad = [
                v for v in vad_segments
                if v.start < seg.end and v.end > seg.start
            ]

            if overlapping_vad:
                # Tighten boundaries to VAD speech
                vad_start = min(v.start for v in overlapping_vad)
                vad_end = max(v.end for v in overlapping_vad)

                refined_start = max(seg.start, vad_start)
                refined_end = min(seg.end, vad_end)

                if refined_end > refined_start:
                    refined.append(
                        DiarizedSegment(
                            start=refined_start,
                            end=refined_end,
                            speaker=seg.speaker,
                            overlap=seg.overlap,
                        )
                    )
            else:
                # Keep original if no VAD overlap (may be very soft speech)
                refined.append(seg)

        return refined

    def _add_padding(
        self, segments: List[DiarizedSegment], audio_duration: float
    ) -> List[DiarizedSegment]:
        """Add ±padding to each segment."""
        padded = []
        for seg in segments:
            padded.append(
                DiarizedSegment(
                    start=max(0, seg.start - self.padding),
                    end=min(audio_duration, seg.end + self.padding),
                    speaker=seg.speaker,
                    overlap=seg.overlap,
                )
            )
        return padded

    def _merge_segments(
        self, segments: List[DiarizedSegment]
    ) -> List[DiarizedSegment]:
        """
        Merge consecutive segments when:
        - Same speaker
        - Gap < merge_gap threshold
        - Merged duration < max_segment_length
        """
        if not segments:
            return []

        merged = [segments[0]]

        for seg in segments[1:]:
            prev = merged[-1]

            gap = seg.start - prev.end
            merged_duration = seg.end - prev.start

            if (
                seg.speaker == prev.speaker
                and gap < self.merge_gap
                and merged_duration <= self.max_segment_length
            ):
                # Merge: extend previous segment
                merged[-1] = DiarizedSegment(
                    start=prev.start,
                    end=seg.end,
                    speaker=prev.speaker,
                    overlap=prev.overlap or seg.overlap,
                )
            else:
                merged.append(seg)

        # Log merge stats with per-speaker breakdown
        spk_counts: dict[str, int] = {}
        for seg in merged:
            spk_counts[seg.speaker] = spk_counts.get(seg.speaker, 0) + 1
        logger.info(
            f"Merged {len(segments)} -> {len(merged)} segments "
            f"(gap<{self.merge_gap}s, max_len={self.max_segment_length}s). "
            f"Per speaker: {spk_counts}"
        )
        return merged

    def _split_long_segments(
        self, segments: List[DiarizedSegment]
    ) -> List[DiarizedSegment]:
        """Split segments longer than max_segment_length."""
        result = []
        for seg in segments:
            if seg.duration <= self.max_segment_length:
                result.append(seg)
            else:
                # Split into chunks at max_segment_length boundaries
                current_start = seg.start
                while current_start < seg.end:
                    chunk_end = min(current_start + self.max_segment_length, seg.end)
                    result.append(
                        DiarizedSegment(
                            start=current_start,
                            end=chunk_end,
                            speaker=seg.speaker,
                            overlap=seg.overlap,
                        )
                    )
                    current_start = chunk_end

        return result

    def _clamp_boundaries(
        self, segments: List[DiarizedSegment], audio_duration: float
    ) -> List[DiarizedSegment]:
        """Clamp all segment boundaries to valid audio range."""
        clamped = []
        for seg in segments:
            start = max(0.0, seg.start)
            end = min(audio_duration, seg.end)
            if end > start:
                clamped.append(
                    DiarizedSegment(
                        start=start,
                        end=end,
                        speaker=seg.speaker,
                        overlap=seg.overlap,
                    )
                )
        return clamped
