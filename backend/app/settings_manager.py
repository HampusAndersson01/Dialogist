"""Dialogist — Settings manager with JSON persistence.

Replaces the old YAML-based config system with a JSON-backed settings file
stored at /data/settings.json.

Features:
    - Load from /data/settings.json on startup
    - Generate defaults matching the original config.yaml values
    - Migrate from config.yaml if it exists (one-time)
    - Atomic write (write temp → rename) to prevent corruption
    - Validation via Pydantic
    - Thread-safe runtime updates
    - Distinguishes restart-required vs hot-reloadable settings
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────

SETTINGS_DIR = Path("/data")
SETTINGS_FILE = SETTINGS_DIR / "settings.json"

# Candidate paths for legacy config.yaml migration
_YAML_CANDIDATES = [
    Path("/app/config.yaml"),
    Path("config.yaml"),
]

# Settings that require a container/process restart to take effect
RESTART_REQUIRED_KEYS = {"model_size", "gpu_enabled"}

# Settings that can be hot-reloaded at runtime
HOT_RELOAD_KEYS = {
    "confidence_threshold",
    "max_segment_length",
    "segment_padding",
    "merge_gap_threshold",
    "max_concurrent_segments",
    "diarization_timeout",
    "log_level",
    # Diarization sub-keys (prefixed for API clarity)
    "diarization.min_speakers",
    "diarization.max_speakers",
    "diarization.refine_short_segments",
    "diarization.min_segment_ms",
    "diarization.smooth_window_ms",
    "diarization.recluster",
    "diarization.recluster_threshold",
    "diarization.preprocess_audio",
    "diarization.collapse_detection",
    "diarization.debug",
}


# ── Pydantic models ──────────────────────────────────────────────────────


class DiarizationSettings(BaseModel):
    """Diarization-specific settings."""

    num_speakers: Optional[int] = Field(default=None, description="Fixed speaker count (None = auto)")
    min_speakers: int = Field(default=1, ge=1, le=20)
    max_speakers: int = Field(default=6, ge=1, le=20)
    refine_short_segments: bool = Field(default=True)
    min_segment_ms: int = Field(default=200, ge=0, le=5000)
    smooth_window_ms: int = Field(default=400, ge=0, le=5000)
    recluster: bool = Field(default=False)
    recluster_threshold: float = Field(default=0.70, ge=0.5, le=0.95)
    preprocess_audio: bool = Field(default=True)
    collapse_detection: bool = Field(default=True, description="Auto-detect and recover when speakers are collapsed into one")
    debug: bool = Field(default=False)

    @model_validator(mode="after")
    def _check_speaker_range(self) -> "DiarizationSettings":
        if self.max_speakers < self.min_speakers:
            raise ValueError(
                f"max_speakers ({self.max_speakers}) must be ≥ min_speakers ({self.min_speakers})"
            )
        return self


class AppSettings(BaseModel):
    """Full application settings persisted to /data/settings.json.

    Defaults match the original config.yaml values shipped with Dialogist.
    """

    # ── General ───────────────────────────────────────────────────────
    model_size: str = Field(default="large-v3")
    gpu_enabled: bool = Field(default=True)
    log_level: str = Field(default="INFO")
    language: str = Field(default="sv", description="Default language (ISO 639-1). Overridden per-request.")

    # ── Transcription ─────────────────────────────────────────────────
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    max_segment_length: float = Field(default=30.0, gt=0.0, le=300.0)
    max_concurrent_segments: int = Field(default=1, ge=1, le=16)
    segment_padding: float = Field(default=0.2, ge=0.0, le=5.0)
    merge_gap_threshold: float = Field(default=0.5, ge=0.0, le=10.0)

    # ── Paths (not exposed in UI) ────────────────────────────────────
    jobs_dir: str = Field(default="/data/jobs")

    # ── Timeouts ──────────────────────────────────────────────────────
    diarization_timeout: int = Field(default=2400, ge=60, le=7200)

    # ── Diarization ──────────────────────────────────────────────────
    diarization: DiarizationSettings = Field(default_factory=DiarizationSettings)

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, v: str) -> str:
        v = v.upper()
        if v not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            raise ValueError(f"Invalid log_level: {v}")
        return v

    @field_validator("model_size")
    @classmethod
    def _validate_model_size(cls, v: str) -> str:
        valid = {"tiny", "base", "small", "medium", "large-v2", "large-v3"}
        if v not in valid:
            raise ValueError(f"Invalid model_size: {v}. Must be one of {sorted(valid)}")
        return v


# ── Validation helper ─────────────────────────────────────────────────────


def validate_settings(data: Dict[str, Any]) -> Tuple[Optional[AppSettings], Optional[List[Dict[str, str]]]]:
    """Validate a settings dict.

    Returns (settings, None) on success, or (None, errors) on failure.
    Each error is {"field": "...", "message": "..."}.
    """
    try:
        s = AppSettings(**data)
        return s, None
    except Exception as exc:
        errors = []
        if hasattr(exc, "errors"):
            for err in exc.errors():
                field = ".".join(str(loc) for loc in err["loc"])
                errors.append({"field": field, "message": err["msg"]})
        else:
            errors.append({"field": "_root_", "message": str(exc)})
        return None, errors


# ── YAML migration ────────────────────────────────────────────────────────


def _try_load_yaml() -> Optional[Dict[str, Any]]:
    """Attempt to load legacy config.yaml for one-time migration."""
    try:
        import yaml
    except ImportError:
        return None

    for p in _YAML_CANDIDATES:
        if p.is_file():
            try:
                with open(p) as fh:
                    data = yaml.safe_load(fh) or {}
                logger.info(f"[Settings] Found legacy config.yaml at {p} — will migrate")
                return data
            except Exception as exc:
                logger.warning(f"[Settings] Failed to parse legacy {p}: {exc}")
    return None


def _remove_yaml() -> None:
    """Remove legacy config.yaml files after successful migration."""
    for p in _YAML_CANDIDATES:
        if p.is_file():
            try:
                p.unlink()
                logger.info(f"[Settings] Removed legacy {p}")
            except Exception as exc:
                logger.warning(f"[Settings] Could not remove {p}: {exc}")


# ── Settings Manager ─────────────────────────────────────────────────────


class SettingsManager:
    """Thread-safe settings manager with JSON persistence.

    Usage:
        manager = SettingsManager()
        manager.load()          # call once at startup
        s = manager.settings    # read current settings
        manager.update({...})   # validate + save
    """

    def __init__(self, settings_file: Path = SETTINGS_FILE) -> None:
        self._file = settings_file
        self._lock = threading.Lock()
        self._settings: AppSettings = AppSettings()
        self._loaded = False

    @property
    def settings(self) -> AppSettings:
        """Return the current validated settings (read-only snapshot)."""
        return self._settings

    def load(self) -> None:
        """Load settings from disk, migrating from YAML if needed.

        Call order:
        1. If settings.json exists → load it
        2. Else if config.yaml exists → migrate it → save as JSON → delete YAML
        3. Else → generate defaults → save to disk
        """
        with self._lock:
            if self._file.is_file():
                self._load_from_json()
            else:
                # Try YAML migration
                yaml_data = _try_load_yaml()
                if yaml_data is not None:
                    self._migrate_from_yaml(yaml_data)
                else:
                    logger.info("[Settings] No settings file found — generating defaults")
                    self._settings = AppSettings()
                    self._save_to_disk()

            self._loaded = True
            logger.info(f"[Settings] Active settings loaded from {self._file}")

    def _load_from_json(self) -> None:
        """Load and validate settings.json."""
        try:
            raw = json.loads(self._file.read_text(encoding="utf-8"))
            self._settings = AppSettings(**raw)
        except Exception as exc:
            logger.warning(f"[Settings] Invalid settings.json ({exc}) — falling back to defaults")
            self._settings = AppSettings()
            self._save_to_disk()

    def _migrate_from_yaml(self, yaml_data: Dict[str, Any]) -> None:
        """One-time migration from config.yaml to settings.json."""
        logger.info("[Settings] Migrating config.yaml → settings.json")

        # Flatten the diarization sub-dict
        diar_raw = yaml_data.pop("diarization", {})
        if diar_raw:
            yaml_data["diarization"] = diar_raw

        try:
            self._settings = AppSettings(**yaml_data)
        except Exception as exc:
            logger.warning(f"[Settings] YAML migration validation failed ({exc}) — using defaults")
            self._settings = AppSettings()

        self._save_to_disk()
        _remove_yaml()
        logger.info("[Settings] Migration complete")

    def _save_to_disk(self) -> None:
        """Atomic write: write to temp file then rename."""
        self._file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file.with_suffix(".tmp")
        try:
            data = self._settings.model_dump()
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self._file)
        except Exception as exc:
            logger.error(f"[Settings] Failed to save settings: {exc}")
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    def get_dict(self) -> Dict[str, Any]:
        """Return settings as a plain dict (for API responses)."""
        return self._settings.model_dump()

    def update(self, data: Dict[str, Any]) -> Tuple[AppSettings, List[str]]:
        """Validate and apply new settings.

        Returns (new_settings, changed_restart_keys) where
        changed_restart_keys lists any keys that require a restart.

        Raises ValueError with structured errors on validation failure.
        """
        with self._lock:
            new_settings, errors = validate_settings(data)
            if errors:
                raise ValueError(errors)

            # Detect which restart-required keys actually changed
            old = self._settings.model_dump()
            new = new_settings.model_dump()
            restart_keys = []
            for key in RESTART_REQUIRED_KEYS:
                if old.get(key) != new.get(key):
                    restart_keys.append(key)

            self._settings = new_settings
            self._save_to_disk()
            logger.info(f"[Settings] Updated and saved. Restart-required changes: {restart_keys or 'none'}")
            return new_settings, restart_keys

    def reset_to_defaults(self) -> AppSettings:
        """Reset all settings to factory defaults.

        Clears /data/settings.json and regenerates from AppSettings defaults.
        Returns the fresh default settings.
        """
        with self._lock:
            self._settings = AppSettings()
            self._save_to_disk()
            logger.info("[Settings] Reset to factory defaults")
            return self._settings

    def get_defaults(self) -> Dict[str, Any]:
        """Return the factory-default settings as a plain dict."""
        return AppSettings().model_dump()


# ── Module-level singleton ────────────────────────────────────────────────

settings_manager = SettingsManager()
