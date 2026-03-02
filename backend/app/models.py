"""Dialogist — Data models for the transcription system."""

from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    UPLOADING = "uploading"
    NORMALIZING = "normalizing"
    VAD = "vad"
    DIARIZING = "diarizing"
    SEGMENTING = "segmenting"
    TRANSCRIBING = "transcribing"
    ASSEMBLING = "assembling"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class SpeechSegment:
    """A segment of speech from VAD."""
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class DiarizedSegment:
    """A segment with speaker assignment."""
    start: float
    end: float
    speaker: str
    overlap: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class WordTimestamp:
    """A single word with its timestamp and optional speaker label."""
    word: str
    start: float
    end: float
    probability: float = 1.0
    speaker: str = ""

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class TranscribedSegment:
    """A fully transcribed segment."""
    start: float
    end: float
    speaker: str
    text: str
    confidence: float = 0.0
    overlap: bool = False
    speaker_display: str = ""

    def to_dict(self) -> dict:
        return {
            "speaker": self.speaker_display or self.speaker,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "overlap": self.overlap,
        }


@dataclass
class TranscriptionResult:
    """Complete transcription result."""
    segments: list[TranscribedSegment] = field(default_factory=list)
    duration: float = 0.0
    speakers: list[str] = field(default_factory=list)
    language: str = ""
    detected_language: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "segments": [s.to_dict() for s in self.segments],
            "duration": round(self.duration, 3),
            "speakers": self.speakers,
            "language": self.language,
        }
        if self.detected_language:
            d["detected_language"] = self.detected_language
        return d


def normalize_speakers(result: "TranscriptionResult") -> None:
    """Re-index speaker labels to be sequential with no gaps.

    After filtering / merging some speakers may be removed, leaving
    gaps like Speaker 1, Speaker 3.  This function assigns clean
    sequential labels (Speaker 1, Speaker 2, …) and stores them in
    ``speaker_display``.  The original ``speaker`` field is preserved.

    Also updates ``result.speakers`` to the normalized list.
    """
    unique_speakers = sorted(set(seg.speaker for seg in result.segments))
    speaker_map = {
        original: f"Speaker {i + 1}"
        for i, original in enumerate(unique_speakers)
    }

    for seg in result.segments:
        seg.speaker_display = speaker_map[seg.speaker]

    result.speakers = [speaker_map[s] for s in unique_speakers]

    display_names = ", ".join(result.speakers)
    logger.info(
        f"[Dialogist][Diarization] Normalized {len(unique_speakers)} speakers → {display_names}"
    )


@dataclass
class ProgressUpdate:
    """Progress update sent to frontend."""
    stage: PipelineStage
    progress: float  # 0.0 - 1.0
    message: str
    detail: Optional[str] = None
    meta: Optional[dict] = None

    def to_dict(self) -> dict:
        d = {
            "type": "progress",
            "stage": self.stage.value,
            "progress": round(self.progress, 3),
            "message": self.message,
            "ts": time.time(),
        }
        if self.detail:
            d["detail"] = self.detail
        if self.meta:
            d["meta"] = self.meta
        return d
