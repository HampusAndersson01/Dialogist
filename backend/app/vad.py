"""Silero VAD (Voice Activity Detection) module — Dialogist."""

from __future__ import annotations

import logging
from typing import List

import torch
import numpy as np
import soundfile as sf

from .models import SpeechSegment

logger = logging.getLogger(__name__)


class SileroVAD:
    """Silero Voice Activity Detection for removing silence."""

    def __init__(self):
        self.model = None
        self.utils = None
        self._loaded = False

    def _load_model(self):
        """Lazy-load the Silero VAD model."""
        if self._loaded:
            return

        logger.info("[VAD] Loading Silero VAD model...")
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        self.model = model
        self.utils = utils
        self._loaded = True
        logger.info("[VAD] Silero VAD model loaded")

    def detect_speech(
        self,
        audio_path: str,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        window_size_samples: int = 512,
        speech_pad_ms: int = 30,
    ) -> List[SpeechSegment]:
        """
        Detect speech segments in audio file.
        
        Args:
            audio_path: Path to 16kHz mono WAV file
            threshold: VAD probability threshold
            min_speech_duration_ms: Minimum speech segment duration
            min_silence_duration_ms: Minimum silence duration to split
            window_size_samples: Window size for VAD processing
            speech_pad_ms: Padding around speech segments
            
        Returns:
            List of SpeechSegment with start/end times
        """
        self._load_model()

        logger.info(f"[VAD] Running VAD on {audio_path}")

        # Read audio
        audio_data, sample_rate = sf.read(audio_path, dtype="float32")

        if sample_rate != 16000:
            raise ValueError(f"Expected 16kHz audio, got {sample_rate}Hz")

        # Convert to torch tensor
        audio_tensor = torch.from_numpy(audio_data).float()

        # Get speech timestamps
        get_speech_timestamps = self.utils[0]
        speech_timestamps = get_speech_timestamps(
            audio_tensor,
            self.model,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            window_size_samples=window_size_samples,
            speech_pad_ms=speech_pad_ms,
            sampling_rate=sample_rate,
        )

        segments = []
        for ts in speech_timestamps:
            start = ts["start"] / sample_rate
            end = ts["end"] / sample_rate
            segments.append(SpeechSegment(start=start, end=end))

        total_speech = sum(s.duration for s in segments)
        total_audio = len(audio_data) / sample_rate
        logger.info(
            f"VAD: {len(segments)} speech segments, "
            f"{total_speech:.1f}s speech / {total_audio:.1f}s total "
            f"({total_speech / total_audio * 100:.0f}% speech)"
        )

        return segments

    def get_speech_audio(
        self, audio_path: str, segments: List[SpeechSegment]
    ) -> tuple[np.ndarray, int]:
        """
        Extract speech-only audio based on VAD segments.
        
        Returns:
            Tuple of (audio_array, sample_rate)
        """
        audio_data, sample_rate = sf.read(audio_path, dtype="float32")

        speech_chunks = []
        for seg in segments:
            start_sample = int(seg.start * sample_rate)
            end_sample = int(seg.end * sample_rate)
            speech_chunks.append(audio_data[start_sample:end_sample])

        if not speech_chunks:
            return np.array([], dtype=np.float32), sample_rate

        return np.concatenate(speech_chunks), sample_rate

    def release(self):
        """Release model from memory."""
        if self._loaded:
            del self.model
            del self.utils
            self.model = None
            self.utils = None
            self._loaded = False
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            logger.info("[VAD] Silero VAD model released")
