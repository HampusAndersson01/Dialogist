"""Dialogist — Configuration module.

Priority (highest -> lowest):
    1. Environment variables
    2. config.yaml values
    3. Built-in defaults
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional

from pydantic import Field
from pydantic_settings import BaseSettings

logger = logging.getLogger(__name__)

try:
    import yaml

    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False


def _load_yaml_config() -> dict[str, Any]:
    """Load config.yaml if present.  Returns empty dict on failure."""
    if not _YAML_AVAILABLE:
        return {}
    candidates = [
        os.getenv("CONFIG_PATH", ""),
        "/app/config.yaml",
        "config.yaml",
        "/data/config.yaml",
    ]
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if p.is_file():
            try:
                with open(p) as fh:
                    data = yaml.safe_load(fh) or {}
                logger.info(f"Loaded config from {p}")
                return data
            except Exception as exc:
                logger.warning(f"Failed to load {p}: {exc}")
    return {}


_yaml = _load_yaml_config()
_diar_yaml: dict[str, Any] = _yaml.get("diarization", {})


def _yd(key: str, fallback: Any) -> Any:
    """YAML default: return value from config.yaml or fallback."""
    return _yaml.get(key, fallback)


def _dd(key: str, fallback: Any) -> Any:
    """Diarization YAML default: return value from diarization section or fallback."""
    return _diar_yaml.get(key, fallback)


class DiarizationSettings(BaseSettings):
    """Diarization-specific settings loaded from config.yaml diarization section."""

    num_speakers: Optional[int] = Field(default=_dd("num_speakers", None))
    min_speakers: int = Field(default=_dd("min_speakers", 1))
    max_speakers: int = Field(default=_dd("max_speakers", 5))
    refine_short_segments: bool = Field(default=_dd("refine_short_segments", True))
    min_segment_ms: int = Field(default=_dd("min_segment_ms", 300))
    smooth_window_ms: int = Field(default=_dd("smooth_window_ms", 500))
    recluster: bool = Field(default=_dd("recluster", False))
    recluster_threshold: float = Field(default=_dd("recluster_threshold", 0.65))
    preprocess_audio: bool = Field(default=_dd("preprocess_audio", True))

    class Config:
        env_prefix = "DIAR_"
        populate_by_name = True


class Settings(BaseSettings):
    """Application settings from env vars, config.yaml, and defaults."""

    # Model settings
    model_size: str = Field(default=_yd("model_size", "medium"), alias="MODEL_SIZE")
    language: str = Field(default=_yd("language", "sv"), alias="LANGUAGE")
    confidence_threshold: float = Field(
        default=_yd("confidence_threshold", 0.6), alias="CONFIDENCE_THRESHOLD"
    )
    max_segment_length: float = Field(
        default=_yd("max_segment_length", 30.0), alias="MAX_SEGMENT_LENGTH"
    )

    # GPU settings
    gpu_enabled: bool = Field(default=_yd("gpu_enabled", True), alias="GPU_ENABLED")
    max_concurrent_segments: int = Field(
        default=_yd("max_concurrent_segments", 1), alias="MAX_CONCURRENT_SEGMENTS"
    )

    # Segmentation settings
    segment_padding: float = Field(
        default=_yd("segment_padding", 0.2), alias="SEGMENT_PADDING"
    )
    merge_gap_threshold: float = Field(
        default=_yd("merge_gap_threshold", 0.5), alias="MERGE_GAP_THRESHOLD"
    )

    # Paths
    jobs_dir: str = Field(default="/data/jobs", alias="JOBS_DIR")

    # Timeouts
    diarization_timeout: int = Field(
        default=_yd("diarization_timeout", 1800), alias="DIARIZATION_TIMEOUT_SECONDS"
    )

    # HuggingFace
    hf_token: str = Field(default="", alias="HF_TOKEN")

    # Diarization sub-config
    diarization: DiarizationSettings = Field(default_factory=DiarizationSettings)

    class Config:
        env_file = ".env"
        populate_by_name = True
        protected_namespaces = ("settings_",)


settings = Settings()
