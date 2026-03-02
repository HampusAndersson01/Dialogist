"""Transcription module using faster-whisper — Dialogist.

NOTE:
    This backend uses **faster-whisper**, NOT OpenAI Whisper.
    faster-whisper Segment attributes:
        text, start, end, words, avg_logprob, no_speech_prob, ...
    Do NOT use OpenAI Whisper attributes such as ``avg_log_prob``
    (note: faster-whisper spells it ``avg_logprob`` — no underscore).
"""

from __future__ import annotations

import gc
import logging
from typing import Callable, List, Optional

import numpy as np
import soundfile as sf
import torch
from faster_whisper import WhisperModel

from .config import Settings
from .gpu import get_device
from .job_manager import job_manager
from .languages import get_language_name
from .models import DiarizedSegment, TranscribedSegment, WordTimestamp

logger = logging.getLogger(__name__)


class Transcriber:
    """Speech transcription using faster-whisper with GPU acceleration."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Optional[WhisperModel] = None
        self._loaded = False

        # Determine device via centralized helper
        self.device, self.compute_type = get_device(settings.gpu_enabled)
        logger.info(
            f"[Transcription] Initialized (device={self.device}, compute_type={self.compute_type}, "
            f"cuda_available={torch.cuda.is_available()})"
        )

    def _load_model(self):
        """Lazy-load the Whisper model."""
        if self._loaded:
            return

        logger.info(
            f"[Transcription] Loading faster-whisper model: {self.settings.model_size} "
            f"on {self.device} with {self.compute_type}"
        )
        self.model = WhisperModel(
            self.settings.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        self._loaded = True
        logger.info("[Transcription] Whisper model loaded")

    def transcribe_segments(
        self,
        audio_path: str,
        segments: List[DiarizedSegment],
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        language: Optional[str] = None,
    ) -> List[TranscribedSegment]:
        """
        Transcribe each diarized segment individually.
        
        Processes segments sequentially to avoid GPU memory overflow.
        Extracts audio for each segment, transcribes, and releases memory.
        
        Args:
            audio_path: Path to normalized 16kHz mono WAV
            segments: Diarized segments to transcribe
            progress_callback: Optional callback(current, total, text) for progress
            
        Returns:
            List of TranscribedSegment with transcribed text
        """
        self._load_model()

        # Determine language for this run
        self._run_language = language  # None means auto-detect
        self._detected_language: Optional[str] = None

        if language:
            lang_name = get_language_name(language)
            logger.info(f"[Transcription] Language: {lang_name} ({language}) (manual)")
        else:
            logger.info("[Transcription] Language: Auto-detect")

        # Read full audio once
        audio_data, sample_rate = sf.read(audio_path, dtype="float32")
        total_segments = len(segments)
        results: List[TranscribedSegment] = []

        logger.info(f"[Transcription] Transcribing {total_segments} segments")

        for idx, seg in enumerate(segments):
            # ── Cancellation check inside segment transcription loop ──
            job_manager.check_cancelled()

            try:
                # Extract segment audio
                start_sample = int(seg.start * sample_rate)
                end_sample = int(seg.end * sample_rate)
                segment_audio = audio_data[start_sample:end_sample]

                if len(segment_audio) == 0:
                    logger.warning(f"Segment {idx + 1} is empty, skipping")
                    continue

                # Transcribe segment
                transcribed = self._transcribe_segment(segment_audio, seg)

                if transcribed:
                    results.append(transcribed)

                # Progress callback
                if progress_callback:
                    text_preview = transcribed.text[:80] if transcribed else "(empty)"
                    progress_callback(idx + 1, total_segments, text_preview)

                # Periodic GPU memory cleanup
                if self.device == "cuda" and (idx + 1) % 50 == 0:
                    torch.cuda.empty_cache()

            except Exception as e:
                logger.error(f"Error transcribing segment {idx + 1}: {e}")
                # Continue with next segment instead of failing entirely
                continue

        logger.info(f"[Transcription] Completed {len(results)}/{total_segments} segments")
        return results

    def transcribe_full_audio_words(
        self,
        audio_path: str,
        language: Optional[str] = None,
    ) -> List[WordTimestamp]:
        """Transcribe full audio and return word-level timestamps.

        Runs Whisper on the complete audio file with ``word_timestamps=True``
        and returns a flat list of ``WordTimestamp`` objects.  This is used
        by the pipeline for word-level speaker attribution: each word is
        later assigned a speaker via diarization overlap.

        Args:
            audio_path: Path to normalised 16 kHz mono WAV.
            language: ISO 639-1 language code or None for auto-detect.

        Returns:
            Flat list of WordTimestamp with start/end/word/probability.
        """
        self._load_model()

        self._run_language = language
        self._detected_language: Optional[str] = None

        if language:
            lang_name = get_language_name(language)
            logger.info(f"[Transcription] Full-audio word transcription — language: {lang_name}")
        else:
            logger.info("[Transcription] Full-audio word transcription — auto-detect")

        audio_data, sample_rate = sf.read(audio_path, dtype="float32")

        segments_gen, info = self.model.transcribe(
            audio_data,
            language=self._run_language,
            beam_size=5,
            best_of=5,
            temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            condition_on_previous_text=True,
            vad_filter=True,
            word_timestamps=True,
        )

        if self._detected_language is None and hasattr(info, "language"):
            self._detected_language = info.language
            if not self._run_language:
                det_name = get_language_name(info.language)
                logger.info(f"[Transcription] Detected language: {det_name} ({info.language})")

        words: List[WordTimestamp] = []
        for seg in segments_gen:
            job_manager.check_cancelled()
            seg_words = getattr(seg, "words", None)
            if not seg_words:
                continue
            for w in seg_words:
                word_text = w.word.strip() if hasattr(w, "word") else ""
                if not word_text:
                    continue
                words.append(
                    WordTimestamp(
                        word=word_text,
                        start=w.start,
                        end=w.end,
                        probability=getattr(w, "probability", 1.0) or 1.0,
                    )
                )

        logger.info(f"[Transcription] Full-audio: {len(words)} words extracted")
        return words

    # ── helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _segment_confidence(seg) -> float:
        """Derive a [0, 1] confidence score from a faster-whisper Segment.

        Strategy (best → fallback):
        1. Word-level probabilities  →  arithmetic mean
        2. ``avg_logprob``           →  exp(avg_logprob)   (faster-whisper name)
        3. Default                   →  1.0
        """
        # Option C: word-level probabilities (most accurate)
        words = getattr(seg, "words", None)
        if words:
            probs = [
                w.probability
                for w in words
                if hasattr(w, "probability") and w.probability is not None
            ]
            if probs:
                return float(np.mean(probs))

        # Fallback: avg_logprob (faster-whisper uses this spelling)
        avg_logprob = getattr(seg, "avg_logprob", None)
        if avg_logprob is not None:
            return float(np.exp(avg_logprob))

        return 1.0

    # ── core ──────────────────────────────────────────────────────────────

    def _transcribe_segment(
        self,
        audio: np.ndarray,
        segment: DiarizedSegment,
    ) -> Optional[TranscribedSegment]:
        """Transcribe a single audio segment using faster-whisper."""
        try:
            segments_gen, info = self.model.transcribe(
                audio,
                language=self._run_language,
                beam_size=5,
                best_of=5,
                temperature=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                condition_on_previous_text=False,
                vad_filter=False,  # We already did VAD
                word_timestamps=True,  # enables word-level confidence
            )

            # Capture detected language from the first segment's info
            if self._detected_language is None and hasattr(info, "language"):
                self._detected_language = info.language
                if not self._run_language:
                    det_name = get_language_name(info.language)
                    logger.info(f"[Transcription] Detected language: {det_name} ({info.language})")

            # Runtime guard: make sure we are iterating real segments
            texts: list[str] = []
            confidences: list[float] = []

            for seg in segments_gen:
                # Defensive: reject objects that lack the expected API
                if not hasattr(seg, "text"):
                    logger.warning(
                        "Unexpected segment type from model – missing 'text' attribute. "
                        "Skipping sub-segment."
                    )
                    continue

                text = seg.text.strip()
                if not text:
                    continue

                texts.append(text)
                try:
                    confidences.append(self._segment_confidence(seg))
                except Exception as conf_err:
                    logger.debug(f"Could not compute confidence: {conf_err}")
                    confidences.append(1.0)

            if not texts:
                return None

            full_text = " ".join(texts)
            avg_confidence = float(np.mean(confidences)) if confidences else 1.0

            # Log low-confidence segments but still include them
            if avg_confidence < self.settings.confidence_threshold:
                logger.debug(
                    f"Low confidence ({avg_confidence:.2f}) for segment "
                    f"{segment.start:.1f}-{segment.end:.1f}: {full_text[:50]}"
                )

            return TranscribedSegment(
                start=segment.start,
                end=segment.end,
                speaker=segment.speaker,
                text=full_text,
                confidence=avg_confidence,
                overlap=segment.overlap,
            )

        except Exception as e:
            logger.error(
                f"Transcription error for {segment.start:.1f}-{segment.end:.1f}: {e}",
                exc_info=True,
            )
            return None

    def release(self):
        """Release model from memory."""
        if self._loaded:
            del self.model
            self.model = None
            self._loaded = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("[Transcription] Whisper model released")

    @property
    def detected_language(self) -> Optional[str]:
        """Return the language detected by Whisper during the last run (if auto-detect was used)."""
        return getattr(self, "_detected_language", None)
