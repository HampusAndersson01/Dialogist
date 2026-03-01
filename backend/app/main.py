"""Dialogist - FastAPI main application.

Job control:
    Only ONE transcription job can run at a time, guarded by
    ``job_manager.lock`` (asyncio.Lock).  The ``JobManager`` singleton
    lives in ``job_manager.py`` and persists state to
    ``/data/jobs/active_job.json`` so a frontend reload picks up the
    running job.  A container restart marks any in-flight job as
    "error".

Cancellation:
    ``POST /api/job/{job_id}/cancel`` sets ``job.cancelled = True``.
    The pipeline checks the flag at every stage boundary and inside
    long loops, then raises ``JobCancelledException``.  The top-level
    handler releases all models, clears GPU memory, and marks the job
    as "cancelled".

WebSocket reconnect:
    ``/ws/{job_id}`` immediately sends the current job state on
    connect so a reloaded page resumes the progress bar.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Dict

import aiofiles
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import settings
from .errors import (
    DialogistError,
    HuggingFaceLicenseError,
    HuggingFaceTokenMissingError,
    InvalidLanguageError,
    ModelDownloadError,
    ModelInitializationError,
    system_state,
)
from .gpu import get_device, log_cuda_status
from .job_manager import JobCancelledException, JobState, job_manager
from .languages import get_languages_list, is_supported_language
from .models import PipelineStage, ProgressUpdate
from .pipeline import TranscriptionPipeline

# -- Structured logging --------------------------------------------------------
_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="%(asctime)s [Dialogist][%(name)s] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
# Suppress noisy third-party loggers on first launch
for _noisy in (
    "speechbrain",
    "pytorch_lightning",
    "lightning_fabric",
    "pyannote",
    "huggingface_hub",
    "urllib3",
    "filelock",
    "fsspec",
    "tqdm",
    "numba",
    "torch",
    "transformers",
):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

# Suppress torch future / user warnings globally
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", message=".*torch\\.load.*weights_only.*")

logger = logging.getLogger("dialogist")

app = FastAPI(
    title="Dialogist API",
    description="Local-first AI transcription and speaker diarization",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Global exception handlers — never return HTML, always JSON
@app.exception_handler(DialogistError)
async def dialogist_error_handler(request, exc: DialogistError):
    """Return structured error JSON for all DialogistError subclasses."""
    logger.error(f"[Dialogist][ERROR] {exc.code}: {exc.message}")
    return JSONResponse(
        status_code=503 if exc.retryable else 500,
        content={
            "status": "error",
            "error": exc.to_dict(),
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "status": "error",
            "error": {
                "code": "INTERNAL_ERROR",
                "message": str(exc),
                "retryable": False,
            },
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error",
            "error": {
                "code": "HTTP_ERROR",
                "message": exc.detail,
                "retryable": False,
            },
        },
    )


# Global state
jobs: Dict[str, dict] = {}                    # per-job metadata (upload info, result)
websocket_connections: Dict[str, WebSocket] = {}  # active WS connections keyed by job_id

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".opus", ".webm", ".mp4"}
MAX_FILE_SIZE = 10 * 1024 * 1024 * 1024  # 10 GB


@app.on_event("startup")
async def startup_event():
    """Initialize directories, recover persisted job state, and print startup banner."""
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.output_dir, exist_ok=True)

    # Recover any persisted job that was in-flight when we last shut down.
    job_manager.recover_on_startup()

    # -- Startup banner --------------------------------------------------------
    device, compute_type = get_device(settings.gpu_enabled)
    gpu_name = "CPU only"
    gpu_mem = ""
    if device == "cuda" and torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
            _free, total = torch.cuda.mem_get_info()
            gpu_mem = f" ({total / 1024**3:.0f}GB)"
        except Exception:
            gpu_name = "CUDA GPU"

    banner = (
        "\n"
        "\n"
        "  Dialogist v1.0\n"
        "  Local-first AI transcription\n"
        "  -----------------------------------\n"
        f"  GPU:          {gpu_name}{gpu_mem}\n"
        f"  Whisper:      {settings.model_size} ({compute_type})\n"
        "  Diarization:  pyannote 3.1\n"
        "  API:          http://0.0.0.0:8000\n"
        "\n"
    )
    logger.info(banner)

    # GPU / CUDA diagnostics
    if _LOG_LEVEL == "DEBUG":
        log_cuda_status()
    elif device == "cuda":
        logger.info(f"[GPU] {gpu_name}{gpu_mem} — CUDA ready")
    else:
        if settings.gpu_enabled:
            logger.warning("CUDA not available. Falling back to CPU.")
        else:
            logger.info("[GPU] Disabled by configuration — using CPU")

    # -- First-run model cache check -------------------------------------------
    _check_first_run_models()

    # -- System initialization: validate token & attempt model pre-load --------
    await _initialize_system()


def _check_first_run_models():
    """Detect whether models are already cached and log a helpful message."""
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    # Also check the Docker-mounted cache
    docker_cache = Path("/root/.cache/huggingface/hub")
    has_cache = (
        (cache_dir.exists() and any(cache_dir.iterdir()))
        or (docker_cache.exists() and any(docker_cache.iterdir()))
    )
    if not has_cache:
        logger.info(
            "[Dialogist][Init] First launch detected — models will be downloaded.\n"
            "  This may take a few minutes on the first run.\n"
            "  Subsequent launches will use the cached models."
        )


async def _initialize_system():
    """Validate HF token and attempt diarization model pre-load.

    Sets ``system_state`` to *ready* or *error*.  Never raises — the
    backend process stays alive regardless of outcome.
    """
    from .diarization import SpeakerDiarizer

    system_state.set_starting()

    # Step 1: Check HF_TOKEN
    if not settings.hf_token:
        logger.error(
            "[Dialogist][ERROR] HuggingFace token missing.\n"
            "  Set HF_TOKEN in .env and press Retry."
        )
        system_state.set_error(HuggingFaceTokenMissingError())
        return

    # Step 2: Attempt model load (validates license + downloads)
    try:
        logger.info("[Dialogist][Init] Loading diarization model...")
        diarizer = SpeakerDiarizer(
            hf_token=settings.hf_token,
            gpu_enabled=settings.gpu_enabled,
        )
        # Run the blocking load in a thread so we don't block the event loop
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, diarizer._load_pipeline)
        # Release immediately — we only wanted to validate
        diarizer.release()
        _force_gpu_cleanup()
        system_state.set_ready()
        logger.info("Dialogist ready. Open http://localhost:8211")
    except DialogistError as e:
        system_state.set_error(e)
    except Exception as e:
        err = ModelInitializationError(message=f"Unexpected init error: {e}")
        system_state.set_error(err)


# ── System Status & Retry Endpoints ──────────────────────────────────────

@app.get("/api/system/status")
async def get_system_status():
    """Return the current system readiness state.

    The frontend uses this to decide whether to show the main app,
    a loading/spinner screen, or an error screen with Retry.
    """
    return JSONResponse(content=system_state.to_dict())


@app.post("/api/system/retry")
async def system_retry():
    """Re-attempt system initialization after a first-launch error.

    Workflow:
        1. User fixes the issue (adds token, accepts license).
        2. User clicks Retry in the UI.
        3. This endpoint re-reads config and retries model load.
        4. Returns success or a new structured error.
    """
    # Re-read the HF token from environment (user may have set it)
    fresh_token = os.getenv("HF_TOKEN", "").strip()
    if fresh_token:
        settings.hf_token = fresh_token

    await _initialize_system()

    return JSONResponse(content=system_state.to_dict())


@app.get("/api/system/languages")
async def get_supported_languages():
    """Return the list of all Whisper-supported languages.

    Response: ``[{"code": "en", "name": "English"}, ...]``
    Sorted alphabetically by language name.
    """
    return JSONResponse(content=get_languages_list())


@app.get("/health")
@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    import torch
    device, compute_type = get_device(settings.gpu_enabled)
    return {
        "status": "healthy",
        "gpu_enabled": settings.gpu_enabled,
        "cuda_available": torch.cuda.is_available(),
        "device": device,
        "compute_type": compute_type,
    }


@app.get("/debug/gpu")
@app.get("/api/debug/gpu")
async def debug_gpu():
    """Return detailed GPU / CUDA diagnostic information."""
    import subprocess
    import torch

    info = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
        "torch_cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_available": torch.backends.cudnn.is_available(),
        "cudnn_version": str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "nvidia_smi_ok": False,
        "nvidia_smi_output": None,
    }

    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            info["nvidia_smi_ok"] = True
            info["nvidia_smi_output"] = result.stdout.strip()
    except Exception:
        pass

    return info


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload an audio file for transcription. Streams to disk."""
    # Validate file extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {ext}. Supported: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    job_id = str(uuid.uuid4())
    job_dir = Path(settings.upload_dir) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    file_path = job_dir / f"original{ext}"

    # Stream file to disk to handle large files
    total_bytes = 0
    chunk_size = 1024 * 1024  # 1MB chunks
    async with aiofiles.open(file_path, "wb") as out_file:
        while True:
            chunk = await file.read(chunk_size)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_FILE_SIZE:
                # Clean up
                os.remove(file_path)
                raise HTTPException(status_code=413, detail="File too large. Maximum size is 10GB.")
            await out_file.write(chunk)

    jobs[job_id] = {
        "id": job_id,
        "filename": file.filename,
        "file_path": str(file_path),
        "status": PipelineStage.UPLOADING.value,
        "progress": 0.0,
        "result": None,
        "error": None,
    }

    logger.info(f"File uploaded: {file.filename} ({total_bytes / 1024 / 1024:.1f} MB) -> Job {job_id}")

    return {"job_id": job_id, "filename": file.filename, "size_bytes": total_bytes}


@app.post("/api/transcribe/{job_id}")
async def start_transcription(job_id: str, request: Request):
    """Start the transcription pipeline for an uploaded file.

    Accepts optional JSON body: ``{"num_speakers": 2, "language": "en"}``

    Guards:
        • File must exist in ``jobs`` dict (from upload).
        • No other job may be running (HTTP 409).
        • Uses ``job_manager.lock`` to prevent race conditions.
    """
    # ── Parse optional body (num_speakers, language) ─────────────────
    num_speakers = None
    language = None
    try:
        body = await request.json()
        num_speakers = body.get("num_speakers")
        if num_speakers is not None:
            num_speakers = int(num_speakers)
            if not 1 <= num_speakers <= 20:
                raise HTTPException(
                    status_code=400,
                    detail="num_speakers must be between 1 and 20",
                )
        language = body.get("language")
        if language is not None:
            language = str(language).strip().lower()
            if language == "":
                language = None
            elif not is_supported_language(language):
                raise InvalidLanguageError(
                    message=f"Unsupported language code: '{language}'. "
                    f"Use GET /api/system/languages for a list of supported languages.",
                )
    except (json.JSONDecodeError, ValueError, TypeError):
        pass  # no body or non-JSON — auto-detect speakers and language

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    job["num_speakers"] = num_speakers
    job["language"] = language

    if job["status"] not in [PipelineStage.UPLOADING.value, PipelineStage.ERROR.value, PipelineStage.COMPLETE.value]:
        raise HTTPException(status_code=409, detail="Transcription already in progress")

    # ── Acquire lock and check single-job constraint ──────────────────
    async with job_manager.lock:
        if job_manager.is_busy():
            raise HTTPException(
                status_code=409,
                detail="Another job is already running. Cancel it first or wait for completion.",
            )

        # Register with the global job manager
        job_state = JobState(
            id=job_id,
            filename=job.get("filename", ""),
            file_path=job.get("file_path", ""),
        )
        job_manager.start_job(job_state)

    # Start pipeline in background (lock is released; pipeline is async)
    asyncio.create_task(_run_pipeline(job_id))

    return {"job_id": job_id, "status": "started"}


async def _run_pipeline(job_id: str):
    """Run the transcription pipeline and send progress via WebSocket.

    Handles:
        • Normal completion     → status=completed
        • Cancellation          → status=cancelled, GPU freed
        • Unexpected errors     → status=error, GPU freed
    """
    job = jobs[job_id]

    async def progress_callback(update: ProgressUpdate):
        """Send progress updates to WebSocket and update job state."""
        job["status"] = update.stage.value
        job["progress"] = update.progress
        logger.info(f"[{job_id}] {update.stage.value}: {update.message} ({update.progress:.0%})")

        if job_id in websocket_connections:
            try:
                await websocket_connections[job_id].send_json(update.to_dict())
            except Exception:
                pass

    try:
        pipeline = TranscriptionPipeline(settings)
        result = await pipeline.run(
            input_path=job["file_path"],
            job_id=job_id,
            output_dir=str(Path(settings.output_dir) / job_id),
            progress_callback=progress_callback,
            num_speakers=job.get("num_speakers"),
            language=job.get("language"),
        )

        job["result"] = result.to_dict()
        job["status"] = PipelineStage.COMPLETE.value
        job["progress"] = 1.0

        # Update global job manager
        job_manager.complete_job(result.to_dict())

        await progress_callback(
            ProgressUpdate(
                stage=PipelineStage.COMPLETE,
                progress=1.0,
                message="Transcription complete",
            )
        )

    except JobCancelledException:
        # ── Graceful cancellation ─────────────────────────────────────
        logger.info(f"Job {job_id} cancelled — cleaning up models and GPU memory")
        job["status"] = "cancelled"
        job["error"] = "Cancelled by user"
        job_manager.mark_cancelled()
        _force_gpu_cleanup()

        # Notify the frontend
        if job_id in websocket_connections:
            try:
                await websocket_connections[job_id].send_json({
                    "type": "progress",
                    "stage": "cancelled",
                    "progress": 0.0,
                    "message": "Job cancelled by user",
                    "ts": time.time(),
                })
            except Exception:
                pass

    except DialogistError as e:
        # ── Structured error (token missing, license, download) ───────
        logger.error(f"[Dialogist][ERROR] Job {job_id}: {e.code} — {e.message}")
        job["status"] = PipelineStage.ERROR.value
        job["error"] = e.message
        job["error_detail"] = e.to_dict()
        job_manager.fail_job(e.message)
        _force_gpu_cleanup()

        # Send structured error to frontend via WebSocket
        if job_id in websocket_connections:
            try:
                await websocket_connections[job_id].send_json({
                    "type": "error",
                    "stage": "error",
                    "progress": 0.0,
                    "message": e.message,
                    "error": e.to_dict(),
                    "ts": time.time(),
                })
            except Exception:
                pass

    except Exception as e:
        logger.error(f"Pipeline error for job {job_id}: {e}")
        job["status"] = PipelineStage.ERROR.value
        job["error"] = str(e)
        job_manager.fail_job(str(e))
        _force_gpu_cleanup()

        await progress_callback(
            ProgressUpdate(
                stage=PipelineStage.ERROR,
                progress=0.0,
                message=f"Error: {str(e)}",
            )
        )


def _force_gpu_cleanup():
    """Aggressively release GPU memory after cancel or error.

    Deletes any leaked model references, runs garbage collection,
    and empties the CUDA cache.  Safe to call even when no GPU exists.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info(
            f"GPU cleanup done — "
            f"{torch.cuda.memory_allocated() / 1024**2:.0f} MB still allocated"
        )


# ── Active-job endpoint (frontend reload support) ─────────────────────────
# NOTE: This MUST be defined before /api/job/{job_id} so FastAPI does not
#       match the literal "active" as a path parameter.
@app.get("/api/job/active")
async def get_active_job():
    """Return the current active job state, or null if idle.

    The frontend calls this on page load to detect an in-flight job
    and reconnect the progress UI.
    """
    jm = job_manager.current_job
    if jm is None:
        return JSONResponse(content=None)
    return jm.to_dict()


@app.get("/api/job/{job_id}")
async def get_job_status(job_id: str):
    """Get the current status of a transcription job."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


# ── Cancel endpoint ───────────────────────────────────────────────────────
@app.post("/api/job/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Request cancellation of a running job.

    Non-blocking: sets the ``cancelled`` flag and returns immediately.
    The pipeline loop picks it up at the next check point.

    Returns 400 if the job is not currently running.
    """
    jm = job_manager.current_job
    if jm is None or jm.id != job_id:
        raise HTTPException(status_code=404, detail="Job not found")
    if jm.status != "running":
        raise HTTPException(
            status_code=400,
            detail=f"Cannot cancel job with status '{jm.status}'",
        )

    job_manager.cancel_job()
    return {"status": "cancelling"}


@app.get("/api/job/{job_id}/download/{format}")
async def download_result(job_id: str, format: str):
    """Download transcription result in specified format."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job["status"] != PipelineStage.COMPLETE.value:
        raise HTTPException(status_code=409, detail="Transcription not complete")

    output_dir = Path(settings.output_dir) / job_id
    format_map = {
        "txt": ("transcript.txt", "text/plain"),
        "srt": ("transcript.srt", "application/x-subrip"),
        "md": ("transcript.md", "text/markdown"),
        "json": ("transcript.json", "application/json"),
    }

    if format not in format_map:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {format}")

    filename, media_type = format_map[format]
    file_path = output_dir / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Export file not found")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=f"{Path(job['filename']).stem}_{filename}",
    )


@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    """WebSocket endpoint for real-time progress updates.

    Reconnect support:
        On connect, if this job_id matches the active job in
        ``job_manager``, the current state is sent immediately so a
        reloaded page resumes the progress bar from where it left off.
    """
    await websocket.accept()
    websocket_connections[job_id] = websocket
    logger.info(f"WebSocket connected for job {job_id}")

    # ── Reconnect: send current state immediately ─────────────────────
    jm = job_manager.current_job
    if jm is not None and jm.id == job_id:
        try:
            await websocket.send_json({
                "type": "progress",
                "stage": jm.stage or jm.status,
                "progress": jm.progress,
                "message": jm.message,
                "ts": time.time(),
            })
            # If job already finished, send the terminal state too
            if jm.status in ("completed", "cancelled", "error"):
                await websocket.send_json({
                    "type": "progress",
                    "stage": jm.status if jm.status != "completed" else "complete",
                    "progress": jm.progress,
                    "message": jm.message,
                    "ts": time.time(),
                })
        except Exception:
            pass

    async def heartbeat():
        """Send periodic heartbeats to keep the connection alive."""
        try:
            while True:
                await asyncio.sleep(5)
                try:
                    await websocket.send_json({"type": "heartbeat", "ts": time.time()})
                except Exception:
                    break
        except asyncio.CancelledError:
            pass

    heartbeat_task = asyncio.create_task(heartbeat())

    try:
        while True:
            # Keep connection alive, receive any client messages
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for job {job_id}")
    finally:
        heartbeat_task.cancel()
        websocket_connections.pop(job_id, None)
