"""Dialogist — Data models for the transcription system."""

from __future__ import annotations
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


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
class TranscribedSegment:
    """A fully transcribed segment."""
    start: float
    end: float
    speaker: str
    text: str
    confidence: float = 0.0
    overlap: bool = False

    def to_dict(self) -> dict:
        return {
            "speaker": self.speaker,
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
