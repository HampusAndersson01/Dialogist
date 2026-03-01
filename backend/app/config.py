"""Configuration module for the transcription system."""

import os
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Model settings
    model_size: str = Field(default="medium", alias="MODEL_SIZE")
    language: str = Field(default="sv", alias="LANGUAGE")
    confidence_threshold: float = Field(default=0.6, alias="CONFIDENCE_THRESHOLD")
    max_segment_length: float = Field(default=30.0, alias="MAX_SEGMENT_LENGTH")

    # GPU settings
    gpu_enabled: bool = Field(default=True, alias="GPU_ENABLED")
    max_concurrent_segments: int = Field(default=1, alias="MAX_CONCURRENT_SEGMENTS")

    # Segmentation settings
    segment_padding: float = Field(default=0.2, alias="SEGMENT_PADDING")
    merge_gap_threshold: float = Field(default=0.5, alias="MERGE_GAP_THRESHOLD")

    # Paths
    upload_dir: str = Field(default="/data/uploads", alias="UPLOAD_DIR")
    output_dir: str = Field(default="/data/output", alias="OUTPUT_DIR")

    # Timeouts
    diarization_timeout: int = Field(default=1800, alias="DIARIZATION_TIMEOUT_SECONDS")

    # HuggingFace
    hf_token: str = Field(default="", alias="HF_TOKEN")

    class Config:
        env_file = ".env"
        populate_by_name = True


settings = Settings()
