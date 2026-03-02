"""Dialogist — Configuration module.

Strict configuration rules:
    1. config.yaml is the ONLY source of runtime configuration.
    2. .env is used ONLY for HF_TOKEN (secrets).
    3. No environment variables may override values in config.yaml.
    4. Sensible defaults are provided only for values missing from config.yaml.
    5. HF_TOKEN is read strictly from the environment (never from config.yaml).

Architecture:
    AppConfig      — loaded from /app/config.yaml at startup (Pydantic model)
    SecretsConfig  — loaded from environment variables (HF_TOKEN only)
    Settings       — combines AppConfig + SecretsConfig for convenience
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# ── YAML loading ──────────────────────────────────────────────────────────

try:
    import yaml

    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False


def _load_yaml_config() -> dict[str, Any]:
    """Load config.yaml from a fixed set of candidate paths.

    Returns an empty dict on failure so the app can still start with
    built-in defaults (useful for local development without Docker).
    """
    if not _YAML_AVAILABLE:
        logger.warning("PyYAML not installed — running with built-in defaults only")
        return {}

    candidates = [
        Path("/app/config.yaml"),
        Path("config.yaml"),
    ]
    for p in candidates:
        if p.is_file():
            try:
                with open(p) as fh:
                    data = yaml.safe_load(fh) or {}
                logger.info(f"Loaded config from {p}")
                return data
            except Exception as exc:
                logger.warning(f"Failed to parse {p}: {exc}")
    logger.warning("No config.yaml found — running with built-in defaults")
    return {}


# ── Pydantic config models ───────────────────────────────────────────────


class DiarizationConfig(BaseModel):
    """Diarization-specific settings (from config.yaml → diarization section)."""

    num_speakers: Optional[int] = Field(default=None, description="Fixed speaker count (None = auto)")
    min_speakers: int = Field(default=1, ge=1)
    max_speakers: int = Field(default=5, ge=1)
    refine_short_segments: bool = Field(default=True)
    min_segment_ms: int = Field(default=250, ge=0)
    smooth_window_ms: int = Field(default=500, ge=0)
    recluster: bool = Field(default=False)
    recluster_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    preprocess_audio: bool = Field(default=True)
    debug: bool = Field(default=False)


class AppConfig(BaseModel):
    """Application configuration loaded exclusively from config.yaml.

    Every field has a sensible default so the app can start even when a
    key is absent from the YAML file.  Environment variables are **never**
    consulted for these values.
    """

    # Model
    model_size: str = Field(default="medium")
    language: str = Field(default="sv")
    confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    max_segment_length: float = Field(default=30.0, gt=0.0)

    # GPU
    gpu_enabled: bool = Field(default=True)
    max_concurrent_segments: int = Field(default=1, ge=1)

    # Segmentation
    segment_padding: float = Field(default=0.2, ge=0.0)
    merge_gap_threshold: float = Field(default=0.5, ge=0.0)

    # Paths
    jobs_dir: str = Field(default="/data/jobs")

    # Timeouts
    diarization_timeout: int = Field(default=1800, ge=0)

    # Logging
    log_level: str = Field(default="INFO")

    # Diarization sub-config
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        v = v.upper()
        if v not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"Invalid log_level: {v}")
        return v


class SecretsConfig(BaseModel):
    """Secrets loaded exclusively from the environment.

    Only HF_TOKEN is permitted here.  No other environment variables
    should influence runtime behaviour.
    """

    hf_token: str = Field(default="")


# ── Build the global singletons ──────────────────────────────────────────


def _build_app_config() -> AppConfig:
    """Parse the raw YAML dict into a validated AppConfig."""
    raw = _load_yaml_config()

    # Flatten the diarization sub-dict into the model constructor
    diar_raw = raw.pop("diarization", {})
    if diar_raw:
        raw["diarization"] = diar_raw

    return AppConfig(**raw)


def _build_secrets_config() -> SecretsConfig:
    """Read secrets from the environment."""
    return SecretsConfig(hf_token=os.environ.get("HF_TOKEN", "").strip())


class Settings:
    """Unified access object that combines AppConfig + SecretsConfig.

    Usage throughout the codebase remains unchanged:
        from .config import settings
        settings.model_size
        settings.hf_token
        settings.diarization.min_speakers
    """

    def __init__(self, app: AppConfig, secrets: SecretsConfig) -> None:
        self._app = app
        self._secrets = secrets

    # ── Proxy every AppConfig field ───────────────────────────────────

    @property
    def model_size(self) -> str:
        return self._app.model_size

    @property
    def language(self) -> str:
        return self._app.language

    @property
    def confidence_threshold(self) -> float:
        return self._app.confidence_threshold

    @property
    def max_segment_length(self) -> float:
        return self._app.max_segment_length

    @property
    def gpu_enabled(self) -> bool:
        return self._app.gpu_enabled

    @property
    def max_concurrent_segments(self) -> int:
        return self._app.max_concurrent_segments

    @property
    def segment_padding(self) -> float:
        return self._app.segment_padding

    @property
    def merge_gap_threshold(self) -> float:
        return self._app.merge_gap_threshold

    @property
    def jobs_dir(self) -> str:
        return self._app.jobs_dir

    @property
    def diarization_timeout(self) -> int:
        return self._app.diarization_timeout

    @property
    def log_level(self) -> str:
        return self._app.log_level

    @property
    def diarization(self) -> DiarizationConfig:
        return self._app.diarization

    # ── Secrets ───────────────────────────────────────────────────────

    @property
    def hf_token(self) -> str:
        return self._secrets.hf_token

    @hf_token.setter
    def hf_token(self, value: str) -> None:
        """Allow runtime refresh (e.g. system retry endpoint)."""
        self._secrets.hf_token = value

    # ── Helpers ───────────────────────────────────────────────────────

    def log_active_config(self) -> None:
        """Log the active configuration (secrets masked)."""
        logger.info("=" * 60)
        logger.info("  Active configuration")
        logger.info("=" * 60)
        for key, value in self._app.model_dump().items():
            if key == "diarization":
                logger.info("  diarization:")
                for dk, dv in value.items():
                    logger.info(f"    {dk}: {dv}")
            else:
                logger.info(f"  {key}: {value}")
        logger.info(f"  hf_token: {'***' if self._secrets.hf_token else '(not set)'}")
        logger.info("=" * 60)

    def reload_hf_token(self) -> None:
        """Re-read HF_TOKEN from the environment."""
        fresh = os.environ.get("HF_TOKEN", "").strip()
        if fresh:
            self._secrets.hf_token = fresh


# ── Module-level singleton ────────────────────────────────────────────────

_app_config = _build_app_config()
_secrets_config = _build_secrets_config()
settings = Settings(_app_config, _secrets_config)
