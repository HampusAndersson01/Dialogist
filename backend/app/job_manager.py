"""Dialogist — Global job manager for single-job-at-a-time transcription control.

Architecture:
    - JobState holds all metadata for a running/completed/cancelled job.
    - JobManager is a singleton that guards concurrent access with asyncio.Lock.
    - Only ONE job can be "running" at any time.
    - Job state is persisted to /data/jobs/active_job.json so that a frontend
      reload (or even a container restart) can recover gracefully.
    - On startup, if a persisted job has status "running", it is marked "error"
      (the backend clearly restarted mid-job).

Flow:
    1. POST /api/upload  → creates upload, returns job_id
    2. POST /api/transcribe/{job_id}  → calls job_manager.start_job()
       • acquires lock, checks no other job is running, persists state
    3. Pipeline loop checks job.cancelled at every stage boundary
    4. POST /api/job/{job_id}/cancel  → sets job.cancelled = True
       • Pipeline raises JobCancelledException on next check
    5. GET /api/job/active  → returns current job state (for reload)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Persistent storage path ──────────────────────────────────────────────
JOBS_DIR = Path(os.getenv("JOBS_DIR", "/data/jobs"))
ACTIVE_JOB_FILE = JOBS_DIR / "active_job.json"


# ── Custom exception ─────────────────────────────────────────────────────
class JobCancelledException(Exception):
    """Raised when the running job is cancelled by the user.

    Must be caught at the top-level pipeline runner so it can:
      • set status → cancelled
      • release models / GPU memory
      • stop WebSocket updates
    """


# ── Job state dataclass ──────────────────────────────────────────────────
@dataclass
class JobState:
    """Serialisable state for a single transcription job."""

    id: str
    status: str = "idle"           # idle | running | cancelled | completed | error
    progress: float = 0.0          # 0.0 – 1.0
    message: str = ""
    stage: str = ""                # current pipeline stage name
    filename: str = ""
    file_path: str = ""
    started_at: Optional[str] = None   # ISO-8601
    finished_at: Optional[str] = None  # ISO-8601
    cancelled: bool = False
    error: Optional[str] = None
    result: Optional[dict] = None      # TranscriptionResult.to_dict() when done

    # ── serialisation helpers ─────────────────────────────────────────
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)

    @classmethod
    def from_dict(cls, data: dict) -> "JobState":
        # Ignore unknown keys gracefully
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, raw: str) -> "JobState":
        return cls.from_dict(json.loads(raw))


# ── Singleton Job Manager ────────────────────────────────────────────────
class JobManager:
    """Guards single-job execution and persists state to disk.

    Usage (in FastAPI lifespan / startup):
        job_manager = JobManager()
        job_manager.recover_on_startup()

    Usage (in start endpoint):
        async with job_manager.lock:
            if job_manager.is_busy():
                raise HTTPException(409, "Job already running")
            job_manager.start_job(job_state)
    """

    def __init__(self) -> None:
        self.current_job: Optional[JobState] = None
        self.lock = asyncio.Lock()
        # Ensure persistence directory exists
        JOBS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Startup recovery ──────────────────────────────────────────────
    def recover_on_startup(self) -> None:
        """Load persisted job state.  If it was 'running', mark it 'error'
        because the backend clearly restarted mid-job."""
        if not ACTIVE_JOB_FILE.exists():
            logger.info("No persisted job state found — starting fresh")
            return

        try:
            raw = ACTIVE_JOB_FILE.read_text(encoding="utf-8")
            job = JobState.from_json(raw)
            if job.status == "running":
                logger.warning(
                    f"Recovered job {job.id} was still 'running' — "
                    "marking as 'error' (backend restarted mid-job)"
                )
                job.status = "error"
                job.error = "Backend restarted while job was running"
                job.finished_at = datetime.now(timezone.utc).isoformat()
            self.current_job = job
            self._persist()
            logger.info(f"Recovered job {job.id} (status={job.status})")
        except Exception:
            logger.exception("Failed to recover persisted job state — ignoring")

    # ── State queries ─────────────────────────────────────────────────
    def is_busy(self) -> bool:
        """Return True when a job is actively running."""
        return self.current_job is not None and self.current_job.status == "running"

    def can_start(self) -> bool:
        """Return True when it is safe to start a new job."""
        if self.current_job is None:
            return True
        return self.current_job.status in ("completed", "cancelled", "error", "idle")

    # ── State transitions ─────────────────────────────────────────────
    def start_job(self, job: JobState) -> None:
        """Mark a job as running.  Caller MUST hold self.lock."""
        job.status = "running"
        job.started_at = datetime.now(timezone.utc).isoformat()
        job.cancelled = False
        self.current_job = job
        self._persist()
        logger.info(f"Job {job.id} started")

    def update_progress(
        self, progress: float, message: str, stage: str = ""
    ) -> None:
        """Update progress on the current running job."""
        if self.current_job is None:
            return
        self.current_job.progress = progress
        self.current_job.message = message
        if stage:
            self.current_job.stage = stage
        self._persist()

    def complete_job(self, result: Optional[dict] = None) -> None:
        """Mark the current job as completed."""
        if self.current_job is None:
            return
        self.current_job.status = "completed"
        self.current_job.progress = 1.0
        self.current_job.message = "Transcription complete"
        self.current_job.stage = "complete"
        self.current_job.finished_at = datetime.now(timezone.utc).isoformat()
        self.current_job.result = result
        self._persist()
        logger.info(f"Job {self.current_job.id} completed")

    def cancel_job(self) -> bool:
        """Request cancellation.  Returns True if a running job was found."""
        if self.current_job is None or self.current_job.status != "running":
            return False
        self.current_job.cancelled = True
        self._persist()
        logger.info(f"Job {self.current_job.id} cancel requested")
        return True

    def fail_job(self, error: str) -> None:
        """Mark the current job as failed."""
        if self.current_job is None:
            return
        self.current_job.status = "error"
        self.current_job.error = error
        self.current_job.stage = "error"
        self.current_job.finished_at = datetime.now(timezone.utc).isoformat()
        self._persist()
        logger.info(f"Job {self.current_job.id} failed: {error}")

    def mark_cancelled(self) -> None:
        """Finalise cancellation after cleanup is done."""
        if self.current_job is None:
            return
        self.current_job.status = "cancelled"
        self.current_job.stage = "cancelled"
        self.current_job.message = "Job cancelled by user"
        self.current_job.finished_at = datetime.now(timezone.utc).isoformat()
        self._persist()
        logger.info(f"Job {self.current_job.id} marked cancelled")

    # ── Cancellation check (called inside pipeline loops) ─────────────
    def check_cancelled(self) -> None:
        """Raise JobCancelledException if the current job was cancelled.

        Call this at every stage boundary and inside long loops so that
        cancellation is responsive without requiring threads to be killed.
        """
        if self.current_job and self.current_job.cancelled:
            logger.info(f"Job {self.current_job.id} cancelled by user")
            raise JobCancelledException()

    # ── Persistence ───────────────────────────────────────────────────
    def _persist(self) -> None:
        """Write current job state to disk (async-safe: atomic write)."""
        if self.current_job is None:
            # Remove file when no job
            try:
                ACTIVE_JOB_FILE.unlink(missing_ok=True)
            except Exception:
                pass
            return
        try:
            tmp = ACTIVE_JOB_FILE.with_suffix(".tmp")
            tmp.write_text(self.current_job.to_json(), encoding="utf-8")
            tmp.replace(ACTIVE_JOB_FILE)
        except Exception:
            logger.exception("Failed to persist job state")


# ── Module-level singleton ────────────────────────────────────────────────
job_manager = JobManager()
