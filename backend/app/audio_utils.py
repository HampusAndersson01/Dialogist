"""Dialogist — Audio normalization utilities using FFmpeg."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


async def normalize_audio(input_path: str, output_path: str) -> str:
    """
    Normalize audio to 16kHz mono WAV using FFmpeg.
    
    Args:
        input_path: Path to input audio file
        output_path: Path for normalized WAV output
        
    Returns:
        Path to the normalized audio file
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    cmd = [
        "ffmpeg",
        "-i", input_path,
        "-ar", "16000",      # 16kHz sample rate
        "-ac", "1",           # Mono channel
        "-c:a", "pcm_s16le",  # 16-bit PCM
        "-y",                 # Overwrite output
        output_path,
    ]

    logger.info(f"Normalizing audio: {input_path} -> {output_path}")

    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()

    if process.returncode != 0:
        error_msg = stderr.decode("utf-8", errors="replace")
        logger.error(f"FFmpeg error: {error_msg}")
        raise RuntimeError(f"Audio normalization failed: {error_msg}")

    file_size = os.path.getsize(output_path)
    logger.info(f"Normalized audio: {file_size / 1024 / 1024:.1f} MB")

    return output_path


async def get_audio_duration(file_path: str) -> float:
    """Get audio duration in seconds using FFprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]

    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()

    if process.returncode != 0:
        raise RuntimeError(f"FFprobe failed: {stderr.decode()}")

    return float(stdout.decode().strip())
