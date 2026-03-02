"""Dialogist — Custom error types and system state management.

Provides structured error classes for first-launch and model issues,
plus a simple state machine so the frontend can always query readiness.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger("dialogist")


# ── Custom Exception Hierarchy ────────────────────────────────────────────


class DialogistError(Exception):
    """Base exception for all Dialogist operational errors.

    Attributes:
        code: Machine-readable error code (e.g. ``"HF_TOKEN_MISSING"``).
        message: Human-readable description shown to the end user.
        retryable: Whether the frontend should offer a Retry button.
    """

    code: str = "UNKNOWN_ERROR"
    message: str = "An unexpected error occurred."
    retryable: bool = False

    def __init__(
        self,
        message: Optional[str] = None,
        code: Optional[str] = None,
        retryable: Optional[bool] = None,
    ):
        if message is not None:
            self.message = message
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        super().__init__(self.message)

    def to_dict(self) -> dict:
        """Serialize for JSON API responses."""
        return {
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
        }


class HuggingFaceTokenMissingError(DialogistError):
    """HF_TOKEN environment variable is not set."""

    code = "HF_TOKEN_MISSING"
    message = (
        "HuggingFace token is missing. "
        "Set HF_TOKEN in your .env file and press Retry."
    )
    retryable = True


class HuggingFaceLicenseError(DialogistError):
    """User has not accepted the gated model license on HuggingFace."""

    code = "HF_LICENSE_REQUIRED"
    message = (
        "You must accept the pyannote model license on HuggingFace.\n"
        "1. Visit https://huggingface.co/pyannote/speaker-diarization-community-1\n"
        "2. Visit https://huggingface.co/pyannote/segmentation-3.0\n"
        "Accept the terms, then press Retry."
    )
    retryable = True


class HuggingFaceRateLimitError(DialogistError):
    """HuggingFace API rate limit exceeded."""

    code = "HF_RATE_LIMITED"
    message = (
        "HuggingFace API rate limit exceeded. "
        "Models are cached locally — retrying in offline mode. "
        "If this persists, wait a few minutes and press Retry."
    )
    retryable = True


class ModelDownloadError(DialogistError):
    """Model download failed (network issue, disk space, etc.)."""

    code = "MODEL_DOWNLOAD_FAILED"
    message = (
        "Failed to download the required model. "
        "Check your internet connection and press Retry."
    )
    retryable = True


class ModelInitializationError(DialogistError):
    """Model loaded but failed to initialize (GPU issue, corrupted cache, etc.)."""

    code = "MODEL_INIT_FAILED"
    message = (
        "Model initialization failed. "
        "This may be a GPU driver issue or corrupted cache. Press Retry to try again."
    )
    retryable = True


class InvalidLanguageError(DialogistError):
    """Unsupported language code provided by the user."""

    code = "INVALID_LANGUAGE"
    message = "Unsupported language code"
    retryable = True


# ── System State Machine ─────────────────────────────────────────────────


class SystemStatus(str, Enum):
    STARTING = "starting"
    READY = "ready"
    ERROR = "error"


@dataclass
class SystemState:
    """Tracks the overall readiness of the Dialogist backend.

    The frontend polls ``GET /api/system/status`` to decide whether to
    show the main app, a loading screen, or an error screen with Retry.
    """

    status: SystemStatus = SystemStatus.STARTING
    last_error: Optional[DialogistError] = None

    def set_ready(self) -> None:
        self.status = SystemStatus.READY
        self.last_error = None
        logger.info("[Dialogist][Init] System ready.")

    def set_error(self, error: DialogistError) -> None:
        self.status = SystemStatus.ERROR
        self.last_error = error
        logger.error(f"[Dialogist][Init][ERROR] {error.code}: {error.message}")

    def set_starting(self) -> None:
        self.status = SystemStatus.STARTING
        self.last_error = None

    def to_dict(self) -> dict:
        result: dict = {"status": self.status.value}
        if self.last_error is not None:
            result["error"] = self.last_error.to_dict()
        return result


# Module-level singleton
system_state = SystemState()
