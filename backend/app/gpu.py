"""Centralized GPU / device utilities for the transcription backend."""

from __future__ import annotations

import logging
import subprocess

import torch

logger = logging.getLogger(__name__)


def get_device(gpu_enabled: bool = True) -> tuple[str, str]:
    """
    Return (device, compute_type) based on actual CUDA availability.

    Args:
        gpu_enabled: Whether the user wants GPU acceleration.

    Returns:
        ("cuda", "float16") when CUDA is available and requested,
        ("cpu", "int8")     otherwise.
    """
    if gpu_enabled and torch.cuda.is_available():
        return "cuda", "float16"

    if gpu_enabled:
        logger.warning("GPU requested but CUDA not available — falling back to CPU")

    return "cpu", "int8"


def log_cuda_status() -> dict:
    """
    Log and return a summary of the CUDA environment.

    Called once at application startup so the operator can immediately see
    whether GPU acceleration is active.
    """
    info: dict = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": None,
        "device_count": 0,
        "device_name": None,
        "nvidia_smi_ok": False,
    }

    if torch.backends.cudnn.is_available():
        info["cudnn_version"] = str(torch.backends.cudnn.version())

    if torch.cuda.is_available():
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)

    # Attempt nvidia-smi
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            info["nvidia_smi_ok"] = True
            info["nvidia_smi_output"] = result.stdout.strip()
    except Exception:
        pass

    # Pretty-print to logs
    logger.info("=" * 60)
    logger.info("  CUDA / GPU status at startup")
    logger.info("=" * 60)
    logger.info(f"  torch.cuda.is_available() = {info['cuda_available']}")
    logger.info(f"  torch version             = {info['torch_version']}")
    logger.info(f"  torch CUDA version        = {info['torch_cuda_version']}")
    logger.info(f"  cuDNN version             = {info['cudnn_version']}")
    logger.info(f"  Device count              = {info['device_count']}")
    logger.info(f"  Device name               = {info['device_name']}")
    logger.info(f"  nvidia-smi reachable      = {info['nvidia_smi_ok']}")
    if info.get("nvidia_smi_output"):
        logger.info(f"  nvidia-smi                = {info['nvidia_smi_output']}")
    logger.info("=" * 60)

    return info
