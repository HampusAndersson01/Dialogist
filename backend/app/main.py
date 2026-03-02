"""Dialogist — FastAPI main application.

Job queue:
    POST /api/jobs creates a job, persists it to /data/jobs/{id}/job.json,
    and enqueues it.  A single background worker picks jobs off the queue
    and runs the transcription pipeline one at a time.

Cancellation:
    POST /api/jobs/{id}/cancel sets the cancel flag.  The pipeline checks
    the flag at every stage boundary and inside long loops, then raises
    ``JobCancelledException``.

Retry:
    POST /api/jobs/{id}/retry creates a new job with the same settings
    (new UUID) without mutating the original.

History:
    GET /api/jobs scans /data/jobs/ and returns all jobs newest-first.

WebSocket:
    /ws/{job_id} streams real-time progress for the active job and sends
    the current state on connect so a reloaded page picks up immediately.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import aiofiles
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .config import settings
from .diarization import DIARIZATION_MODEL
from .errors import (
    DialogistError,
    HuggingFaceLicenseError,
    HuggingFaceRateLimitError,
    HuggingFaceTokenMissingError,
    InvalidLanguageError,
    ModelDownloadError,
    ModelInitializationError,
    system_state,
)
from .gpu import get_device, log_cuda_status
from .job_manager import JobCancelledException, job_manager
from .languages import get_languages_list, is_supported_language
from .models import PipelineStage, ProgressUpdate
from .pipeline import TranscriptionPipeline
from .settings_manager import settings_manager, RESTART_REQUIRED_KEYS

# ── Structured logging ────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.log_level, logging.INFO),
    format="%(asctime)s [Dialogist][%(name)s] %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
for _noisy in (
    "speechbrain", "pytorch_lightning", "lightning_fabric", "pyannote",
    "huggingface_hub", "urllib3", "filelock", "fsspec", "tqdm", "numba",
    "torch", "transformers",
):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", message=".*torch\\.load.*weights_only.*")

logger = logging.getLogger("dialogist")

# Job directory from config (no env var)
JOBS_DIR = Path(settings.jobs_dir)

# ── FastAPI app ───────────────────────────────────────────────────────────
app = FastAPI(
    title="Dialogist API",
    description="Local-first AI transcription and speaker diarization",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global exception handlers ─────────────────────────────────────────────

@app.exception_handler(DialogistError)
async def dialogist_error_handler(request, exc: DialogistError):
    logger.error(f"[Dialogist][ERROR] {exc.code}: {exc.message}")
    return JSONResponse(
        status_code=503 if exc.retryable else 500,
        content={"status": "error", "error": exc.to_dict()},
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "error": {"code": "INTERNAL_ERROR", "message": str(exc), "retryable": False}},
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "error": {"code": "HTTP_ERROR", "message": exc.detail, "retryable": False}},
    )


# ── Constants ─────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".wma", ".aac", ".opus", ".webm", ".mp4"}
MAX_FILE_SIZE = 10 * 1024 * 1024 * 1024  # 10 GB

# Stage ordering for overall-progress calculation
_STAGE_ORDER = ["normalizing", "vad", "diarizing", "segmenting", "transcribing", "assembling"]
_TOTAL_STAGES = len(_STAGE_ORDER)


def _calc_overall_progress(stage: str, stage_progress: float) -> float:
    """Convert per-stage progress to overall 0.0–1.0."""
    try:
        idx = _STAGE_ORDER.index(stage)
    except ValueError:
        return stage_progress
    return round((idx + stage_progress) / _TOTAL_STAGES, 3)


# ── Startup ───────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event():
    """Initialize directories, recover jobs, start worker, print banner."""
    # Ensure directories
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    # Recover persisted jobs
    job_manager.recover_on_startup()

    # Set the pipeline factory so the worker knows how to process jobs
    job_manager._pipeline_factory = _run_pipeline_for_job

    # Start background worker
    job_manager.start_worker()

    # Log active configuration
    settings.log_active_config()

    # Startup banner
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
        "  Dialogist v2.0\n"
        "  Local-first AI transcription\n"
        "  -----------------------------------\n"
        f"  GPU:          {gpu_name}{gpu_mem}\n"
        f"  Whisper:      {settings.model_size} ({compute_type})\n"
        f"  Diarization:  {DIARIZATION_MODEL}\n"
        f"  Jobs dir:     {JOBS_DIR}\n"
        "  API:          http://0.0.0.0:8000\n"
        "\n"
    )
    logger.info(banner)

    if settings.log_level == "DEBUG":
        log_cuda_status()
    elif device == "cuda":
        logger.info(f"[GPU] {gpu_name}{gpu_mem} — CUDA ready")
    else:
        if settings.gpu_enabled:
            logger.warning("CUDA not available. Falling back to CPU.")
        else:
            logger.info("[GPU] Disabled by configuration — using CPU")

    _check_first_run_models()
    await _initialize_system()


def _check_first_run_models():
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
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
    """Load the diarization model once at startup and keep it as a singleton.

    The pipeline is loaded into ``SpeakerDiarizer._shared_pipeline`` and
    reused across all jobs — no further HuggingFace Hub requests are made
    after this point.
    """
    from .diarization import SpeakerDiarizer

    system_state.set_starting()

    if not settings.hf_token:
        logger.error(
            "[Dialogist][ERROR] HuggingFace token missing.\n"
            "  Set HF_TOKEN in .env and press Retry."
        )
        system_state.set_error(HuggingFaceTokenMissingError())
        return

    try:
        logger.info("[Dialogist][Init] Loading diarization model (singleton)...")
        diarizer = SpeakerDiarizer(
            hf_token=settings.hf_token,
            gpu_enabled=settings.gpu_enabled,
            diar_settings=settings.diarization,
        )
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, diarizer._load_pipeline)
        # NOTE: do NOT release — the singleton stays loaded for all jobs.
        _force_gpu_cleanup()
        system_state.set_ready()
        logger.info("Dialogist ready. Open http://localhost:8211")
    except DialogistError as e:
        system_state.set_error(e)
    except Exception as e:
        err = ModelInitializationError(message=f"Unexpected init error: {e}")
        system_state.set_error(err)


# ── Pipeline factory (called by the job worker) ──────────────────────────

async def _run_pipeline_for_job(job: dict, output_dir: str) -> Optional[dict]:
    """Run the full transcription pipeline for a queued job.

    Called by ``job_manager._process_job``.  Returns the result dict on
    success or re-raises on cancel / error.
    """
    job_id = job["id"]
    jid = job_id[:8]

    async def progress_callback(update: ProgressUpdate):
        overall = _calc_overall_progress(update.stage.value, update.progress)
        job_manager.update_job(job_id, progress=overall, message=update.message)
        logger.info(f"[Job {jid}][{update.stage.value}] {update.message} ({update.progress:.0%})")
        ws_data = update.to_dict()
        await job_manager.send_ws_progress(job_id, ws_data)

    try:
        pipeline = TranscriptionPipeline(settings)
        result = await pipeline.run(
            input_path=job["file_path"],
            job_id=job_id,
            output_dir=output_dir,
            progress_callback=progress_callback,
            num_speakers=job.get("num_speakers"),
            language=job.get("language"),
        )
        return result.to_dict()

    except JobCancelledException:
        _force_gpu_cleanup()
        raise

    except DialogistError as e:
        logger.error(f"[Job {jid}] {e.code}: {e.message}")
        _force_gpu_cleanup()
        raise

    except Exception:
        _force_gpu_cleanup()
        raise


def _force_gpu_cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info(
            f"GPU cleanup — {torch.cuda.memory_allocated() / 1024**2:.0f} MB still allocated"
        )


# ══════════════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════

# ── System endpoints ─────────────────────────────────────────────────────

@app.get("/api/system/status")
async def get_system_status():
    return JSONResponse(content=system_state.to_dict())


@app.post("/api/system/retry")
async def system_retry():
    """Retry system initialization (e.g. after fixing HF_TOKEN).

    Destroys the singleton pipeline so it can be reloaded fresh.
    """
    from .diarization import SpeakerDiarizer
    SpeakerDiarizer.release_singleton()
    settings.reload_hf_token()
    await _initialize_system()
    return JSONResponse(content=system_state.to_dict())


@app.get("/api/system/languages")
async def get_supported_languages():
    return JSONResponse(content=get_languages_list())


# ── Settings endpoints ────────────────────────────────────────────────────

@app.get("/api/settings")
async def get_settings():
    """Return current application settings."""
    return JSONResponse(content=settings_manager.get_dict())


@app.put("/api/settings")
async def update_settings(body: dict):
    """Validate and save updated settings.

    Returns the saved settings and a list of keys requiring restart.
    Rejects updates if a transcription job is currently running.
    """
    # Prevent settings changes while a job is active
    if job_manager.active_job_id:
        active = job_manager.get_job(job_manager.active_job_id)
        if active and active["status"] in ("running", "cancelling"):
            return JSONResponse(
                status_code=409,
                content={
                    "status": "error",
                    "error": {
                        "code": "JOB_RUNNING",
                        "message": "Cannot change settings while a transcription job is running.",
                    },
                },
            )

    try:
        new_settings, restart_keys = settings_manager.update(body)
    except ValueError as exc:
        errors = exc.args[0] if exc.args else []
        return JSONResponse(
            status_code=422,
            content={
                "status": "error",
                "errors": errors if isinstance(errors, list) else [{"field": "_root_", "message": str(errors)}],
            },
        )

    return JSONResponse(content={
        "status": "ok",
        "settings": new_settings.model_dump(),
        "restart_required": restart_keys,
    })


@app.post("/api/settings/reset")
async def reset_settings():
    """Reset all settings to factory defaults.

    Clears user overrides and reverts to the built-in AppSettings defaults.
    Rejects the request if a transcription job is currently running.
    """
    if job_manager.active_job_id:
        active = job_manager.get_job(job_manager.active_job_id)
        if active and active["status"] in ("running", "cancelling"):
            return JSONResponse(
                status_code=409,
                content={
                    "status": "error",
                    "error": {
                        "code": "JOB_RUNNING",
                        "message": "Cannot reset settings while a transcription job is running.",
                    },
                },
            )

    defaults = settings_manager.reset_to_defaults()
    return JSONResponse(content={
        "status": "ok",
        "settings": defaults.model_dump(),
        "restart_required": [],
    })


@app.get("/api/settings/defaults")
async def get_default_settings():
    """Return the factory-default settings (without applying them)."""
    return JSONResponse(content=settings_manager.get_defaults())


@app.get("/health")
@app.get("/api/health")
async def health_check():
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
    import subprocess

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


# ── Job endpoints ─────────────────────────────────────────────────────────

@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    num_speakers: Optional[str] = Form(None),
):
    """Upload an audio file and create a queued transcription job.

    Returns ``{"job_id": "...", "status": "queued"}``.
    """
    # Validate extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format: {ext}. Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # Parse optional params
    lang: Optional[str] = None
    if language and language.strip():
        lang = language.strip().lower()
        if not is_supported_language(lang):
            raise InvalidLanguageError(
                message=f"Unsupported language code: '{lang}'. "
                f"Use GET /api/system/languages for supported languages.",
            )

    speakers: Optional[int] = None
    if num_speakers and num_speakers.strip():
        try:
            speakers = int(num_speakers)
            if not 1 <= speakers <= 20:
                raise HTTPException(status_code=400, detail="num_speakers must be between 1 and 20")
        except ValueError:
            raise HTTPException(status_code=400, detail="num_speakers must be a number")

    # Create job directory and stream file to disk
    job_id = str(uuid.uuid4())
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    file_path = job_dir / f"original{ext}"
    total_bytes = 0
    try:
        async with aiofiles.open(file_path, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_FILE_SIZE:
                    raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 GB.")
                await out.write(chunk)
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    # Create and enqueue job
    job = job_manager.create_job(
        job_id=job_id,
        filename=file.filename,
        file_path=str(file_path),
        language=lang,
        num_speakers=speakers,
    )

    logger.info(f"[Job {job_id[:8]}] Uploaded {file.filename} ({total_bytes / 1024 / 1024:.1f} MB)")
    return {"job_id": job_id, "status": "queued", "filename": file.filename}


@app.get("/api/jobs")
async def list_jobs():
    """Return all jobs sorted newest-first (job history)."""
    return job_manager.list_jobs()


# NOTE: /api/jobs/active MUST be before /api/jobs/{job_id} to avoid
#       FastAPI matching "active" as a job_id path parameter.
@app.get("/api/jobs/active")
async def get_active_job():
    """Return the currently running job, or null if idle."""
    if job_manager.active_job_id:
        job = job_manager.get_job(job_manager.active_job_id)
        if job:
            safe = {k: v for k, v in job.items() if k != "file_path"}
            return safe
    return JSONResponse(content=None)


@app.get("/api/jobs/{job_id}")
async def get_job_detail(job_id: str):
    """Return job metadata.  Includes ``result`` for completed jobs."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    response = {k: v for k, v in job.items() if k != "file_path"}

    # Attach transcript result for completed jobs
    if job["status"] == "completed":
        result_path = JOBS_DIR / job_id / "transcript.json"
        if result_path.exists():
            try:
                result_data = json.loads(result_path.read_text(encoding="utf-8"))
                # Migration: normalize speaker labels for old jobs that may have gaps
                _normalize_result_dict(result_data)
                response["result"] = result_data
            except Exception:
                pass

    return response


def _normalize_result_dict(data: dict) -> None:
    """Re-index speaker labels in a raw transcript dict so they are sequential.

    Mutates *data* in place.  Safe to call on already-normalized results.
    """
    segments = data.get("segments")
    if not segments:
        return

    unique_speakers = sorted(set(seg["speaker"] for seg in segments))
    # Check if already sequential (Speaker 1, Speaker 2, …)
    expected = [f"Speaker {i + 1}" for i in range(len(unique_speakers))]
    if unique_speakers == expected:
        return

    speaker_map = {
        original: f"Speaker {i + 1}"
        for i, original in enumerate(unique_speakers)
    }
    for seg in segments:
        seg["speaker"] = speaker_map[seg["speaker"]]
    data["speakers"] = [speaker_map[s] for s in unique_speakers]


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job and all its files."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job_manager.delete_job(job_id):
        raise HTTPException(status_code=409, detail="Cannot delete the active job")
    return {"status": "deleted"}


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Cancel a queued or running job."""
    result = job_manager.cancel_job(job_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"status": result}


@app.post("/api/jobs/{job_id}/retry")
async def retry_job(job_id: str, body: dict = None):
    """Retry a failed, cancelled, or completed job (creates a new job).

    Optional JSON body: {"num_speakers": 2} to override the speaker count.
    """
    num_speakers_override = None
    if body and "num_speakers" in body:
        try:
            num_speakers_override = int(body["num_speakers"])
            if not 1 <= num_speakers_override <= 20:
                raise ValueError
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="num_speakers must be a number between 1 and 20")

    new_job = job_manager.retry_job(job_id, num_speakers_override=num_speakers_override)
    if new_job is None:
        raise HTTPException(
            status_code=400,
            detail="Cannot retry this job (must be error/cancelled/completed with original file intact)",
        )
    return {"job_id": new_job["id"], "status": "queued"}


@app.get("/api/jobs/{job_id}/download/{format}")
async def download_result(job_id: str, format: str):
    """Download a transcript export file."""
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "completed":
        raise HTTPException(status_code=409, detail="Transcription not complete")

    format_map = {
        "txt": ("transcript.txt", "text/plain"),
        "srt": ("transcript.srt", "application/x-subrip"),
        "md": ("transcript.md", "text/markdown"),
        "json": ("transcript.json", "application/json"),
    }
    if format not in format_map:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {format}")

    filename, media_type = format_map[format]
    file_path = JOBS_DIR / job_id / filename

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Export file not found")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=f"{Path(job['filename']).stem}_{filename}",
    )


# ── WebSocket ─────────────────────────────────────────────────────────────

@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    """Real-time progress updates for a job.

    On connect, sends the current job state so a reloaded page can
    resume the progress bar immediately.
    """
    await websocket.accept()
    job_manager.register_ws(job_id, websocket)
    logger.info(f"WebSocket connected for job {job_id[:8]}")

    # Send current state on connect
    job = job_manager.get_job(job_id)
    if job:
        try:
            safe = {k: v for k, v in job.items() if k != "file_path"}
            await websocket.send_json({"type": "job_update", "job": safe})

            # If running, also send a progress message for the ProgressBar
            if job["status"] in ("running", "cancelling"):
                await websocket.send_json({
                    "type": "progress",
                    "stage": "running",
                    "progress": job.get("progress", 0),
                    "message": job.get("message", ""),
                    "ts": time.time(),
                })
            # If terminal, send the terminal stage
            elif job["status"] in ("completed", "cancelled", "error"):
                stage = "complete" if job["status"] == "completed" else job["status"]
                await websocket.send_json({
                    "type": "progress",
                    "stage": stage,
                    "progress": job.get("progress", 0),
                    "message": job.get("message", ""),
                    "ts": time.time(),
                })
        except Exception:
            pass

    heartbeat_task = asyncio.create_task(_ws_heartbeat(websocket))

    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for job {job_id[:8]}")
    finally:
        heartbeat_task.cancel()
        job_manager.unregister_ws(job_id)


async def _ws_heartbeat(ws: WebSocket):
    try:
        while True:
            await asyncio.sleep(5)
            try:
                await ws.send_json({"type": "heartbeat", "ts": time.time()})
            except Exception:
                break
    except asyncio.CancelledError:
        pass
