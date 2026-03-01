"""Speaker diarization module using pyannote.audio."""

from __future__ import annotations

import logging
import time
from typing import List, Optional

import torch
from pyannote.audio import Pipeline as PyannotePipeline
from pyannote.core import Annotation, Segment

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
        logger.info(f"SpeakerDiarizer initialized (device={self.device}, cuda_available={torch.cuda.is_available()})")

    def _load_pipeline(self):
        """Lazy-load the diarization pipeline."""
        if self._loaded:
            return

        if not self.hf_token:
            raise RuntimeError(
                "HF_TOKEN is required for speaker diarization. "
                "pyannote/speaker-diarization-3.1 is a gated model — "
                "visit https://hf.co/pyannote/speaker-diarization-3.1 to accept "
                "the license, then set HF_TOKEN in your .env or docker-compose environment."
            )

        logger.info(f"Loading pyannote diarization pipeline on {self.device}...")

        try:
            self.pipeline = self._load_from_pretrained()
            self.pipeline.to(torch.device(self.device))
            self._loaded = True
            logger.info("Diarization pipeline loaded")
        except Exception as e:
            logger.error(f"Failed to load diarization pipeline: {e}")
            # Fallback: try without GPU
            if self.device == "cuda" and "gated" not in str(e).lower() and "license" not in str(e).lower():
                logger.info("Falling back to CPU for diarization...")
                self.device = "cpu"
                self.pipeline = self._load_from_pretrained()
                self._loaded = True
                logger.info("Diarization pipeline loaded on CPU")
            else:
                raise

    def _load_from_pretrained(self) -> PyannotePipeline:
        """Load and validate the pretrained pipeline."""
        try:
            pipeline = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )
        except AttributeError as e:
            if "'NoneType'" in str(e):
                raise RuntimeError(
                    "Failed to load a gated sub-model (likely pyannote/segmentation-3.0). "
                    "Make sure you have accepted ALL required model licenses:\n"
                    "  1. https://hf.co/pyannote/speaker-diarization-3.1\n"
                    "  2. https://hf.co/pyannote/segmentation-3.0\n"
                    "Then verify your HF_TOKEN is valid."
                ) from e

        if pipeline is None:
            raise RuntimeError(
                "from_pretrained returned None — check that your HF_TOKEN is valid "
                "and you have accepted the model licenses at:\n"
                "  1. https://hf.co/pyannote/speaker-diarization-3.1\n"
                "  2. https://hf.co/pyannote/segmentation-3.0"
            )
        return pipeline

    def diarize(self, audio_path: str, num_speakers: Optional[int] = None) -> List[DiarizedSegment]:
        """
        Run speaker diarization on audio file.
        
        Args:
            audio_path: Path to 16kHz mono WAV file
            num_speakers: Optional number of speakers (auto-detected if None)
            
        Returns:
            List of DiarizedSegment with speaker labels and overlap flags
        """
        self._load_pipeline()

        logger.info(f"Running diarization on {audio_path} (device={self.device})")

        if self.device == "cuda" and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                logger.info(
                    f"GPU memory before diarization: "
                    f"{(total - free) / 1024**2:.0f}/{total / 1024**2:.0f} MB used"
                )
            except Exception:
                pass

        # Run diarization
        kwargs = {}
        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers

        t0 = time.time()
        diarization: Annotation = self.pipeline(audio_path, **kwargs)
        elapsed = time.time() - t0
        logger.info(f"Diarization inference completed in {elapsed:.1f}s")

        # Extract segments with speaker labels
        raw_segments: List[DiarizedSegment] = []
        speaker_map = {}
        speaker_counter = 0

        for turn, _, speaker in diarization.itertracks(yield_label=True):
            # Map internal speaker IDs to friendly names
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

        # Detect overlapping speech
        segments = self._detect_overlaps(raw_segments)

        unique_speakers = set(s.speaker for s in segments)
        overlap_count = sum(1 for s in segments if s.overlap)
        logger.info(
            f"Diarization: {len(segments)} segments, "
            f"{len(unique_speakers)} speakers, "
            f"{overlap_count} overlapping"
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

    def release(self):
        """Release pipeline from memory."""
        if self._loaded:
            del self.pipeline
            self.pipeline = None
            self._loaded = False
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("Diarization pipeline released")
