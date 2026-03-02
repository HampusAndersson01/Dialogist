"""Dialogist — Configuration module (compatibility shim).

This module now delegates to SettingsManager for all configuration.
It preserves the ``from .config import settings`` import used everywhere
in the codebase so existing modules continue to work unchanged.

Secrets (HF_TOKEN) are still loaded from the environment.
"""

from __future__ import annotations

import logging
import os

from pydantic import BaseModel, Field

from .settings_manager import (
    AppSettings,
    DiarizationSettings,
    settings_manager,
)

logger = logging.getLogger(__name__)

# Re-export for backward compat (diarization.py imports DiarizationConfig)
DiarizationConfig = DiarizationSettings


class SecretsConfig(BaseModel):
    """Secrets loaded exclusively from the environment."""

    hf_token: str = Field(default="")


def _build_secrets_config() -> SecretsConfig:
    return SecretsConfig(hf_token=os.environ.get("HF_TOKEN", "").strip())


class Settings:
    """Unified access object that combines AppSettings + SecretsConfig.

    All attribute access proxies through the live SettingsManager so that
    hot-reloaded values are picked up immediately.
    """

    def __init__(self, secrets: SecretsConfig) -> None:
        self._secrets = secrets

    def _app(self) -> AppSettings:
        return settings_manager.settings

    # ── Proxy every AppSettings field ─────────────────────────────────

    @property
    def model_size(self) -> str:
        return self._app().model_size

    @property
    def language(self) -> str:
        return self._app().language

    @property
    def confidence_threshold(self) -> float:
        return self._app().confidence_threshold

    @property
    def max_segment_length(self) -> float:
        return self._app().max_segment_length

    @property
    def gpu_enabled(self) -> bool:
        return self._app().gpu_enabled

    @property
    def max_concurrent_segments(self) -> int:
        return self._app().max_concurrent_segments

    @property
    def segment_padding(self) -> float:
        return self._app().segment_padding

    @property
    def merge_gap_threshold(self) -> float:
        return self._app().merge_gap_threshold

    @property
    def jobs_dir(self) -> str:
        return self._app().jobs_dir

    @property
    def diarization_timeout(self) -> int:
        return self._app().diarization_timeout

    @property
    def log_level(self) -> str:
        return self._app().log_level

    @property
    def diarization(self) -> DiarizationSettings:
        return self._app().diarization

    # ── Secrets ───────────────────────────────────────────────────────

    @property
    def hf_token(self) -> str:
        return self._secrets.hf_token

    @hf_token.setter
    def hf_token(self, value: str) -> None:
        self._secrets.hf_token = value

    # ── Helpers ───────────────────────────────────────────────────────

    def log_active_config(self) -> None:
        """Log the active configuration (secrets masked)."""
        data = settings_manager.get_dict()
        logger.info("=" * 60)
        logger.info("  Active configuration")
        logger.info("=" * 60)
        for key, value in data.items():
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

# Initialize SettingsManager (loads from /data/settings.json or generates defaults)
settings_manager.load()

_secrets_config = _build_secrets_config()
settings = Settings(_secrets_config)
