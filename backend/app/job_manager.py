"""Dialogist — File-based job queue with single background worker.

Architecture:
    - All job state persisted as JSON in /data/jobs/{job_id}/job.json
    - In-memory asyncio.Queue feeds a single background worker
    - On startup: scan /data/jobs/ for recovery
    - Only one job runs at a time (GPU-safe)
    - Cancel: sets flag for running job, marks cancelled for queued
    - Retry: creates new job with same settings (new UUID)

Allowed statuses:
    queued → running → completed
                    → error
                    → cancelling → cancelled
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from .config import settings as _settings

logger = logging.getLogger("dialogist.jobs")

JOBS_DIR = Path(_settings.jobs_dir)
VALID_STATUSES = {"queued", "running", "cancelling", "cancelled", "completed", "error"}


# ── Exception ────────────────────────────────────────────────────────────

class JobCancelledException(Exception):
    """Raised when the running job is cancelled by the user.

    Caught at the top-level pipeline runner to release models, clear GPU
    memory, and finalize the cancellation.
    """


# ── Helpers ──────────────────────────────────────────────────────────────

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_job(job: dict) -> None:
    """Atomically write job.json (write tmp → rename)."""
    job_dir = JOBS_DIR / job["id"]
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "job.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def _load_job(job_id: str) -> Optional[dict]:
    """Read job.json from disk.  Returns None if missing or corrupt."""
    path = JOBS_DIR / job_id / "job.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning(f"[Job {job_id[:8]}] Failed to read job.json")
        return None


# Pipeline factory type: async (job_dict, output_dir) → result_dict | None
PipelineFactory = Callable[[dict, str], Coroutine[Any, Any, Optional[dict]]]


# ── Job Manager ──────────────────────────────────────────────────────────

class JobManager:
    """File-based job queue with a single background worker.

    All state is persisted as JSON in /data/jobs/{job_id}/job.json.
    An in-memory ``asyncio.Queue`` feeds one worker coroutine.
    Only one job runs at a time — GPU-safe by design.
    """

    def __init__(self) -> None:
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.active_job_id: Optional[str] = None
        self.cancel_flag: bool = False
        self._worker_task: Optional[asyncio.Task] = None
        self._pipeline_factory: Optional[PipelineFactory] = None
        self._ws_connections: Dict[str, Any] = {}  # job_id → WebSocket
        JOBS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Startup Recovery ─────────────────────────────────────────────

    def recover_on_startup(self) -> None:
        """Scan /data/jobs/ and recover state after a container restart.

        • running  → mark error ("Interrupted due to restart")
        • cancelling → mark cancelled
        • queued   → re-add to queue
        • completed / cancelled / error → leave as-is
        """
        if not JOBS_DIR.exists():
            return

        queued_jobs: list[dict] = []

        for entry in sorted(JOBS_DIR.iterdir()):
            if not entry.is_dir():
                continue
            job = _load_job(entry.name)
            if job is None:
                continue

            status = job.get("status")
            jid = job["id"][:8]

            if status == "running":
                logger.warning(
                    f"[Job {jid}] Was running — marking error (interrupted by restart)"
                )
                job["status"] = "error"
                job["error"] = "Interrupted due to restart"
                job["completed_at"] = _now_iso()
                _save_job(job)

            elif status == "cancelling":
                logger.info(f"[Job {jid}] Was cancelling — marking cancelled")
                job["status"] = "cancelled"
                job["message"] = "Cancelled (interrupted by restart)"
                job["completed_at"] = _now_iso()
                _save_job(job)

            elif status == "queued":
                queued_jobs.append(job)
            # completed, cancelled, error → no change

        # Re-queue in creation order
        queued_jobs.sort(key=lambda j: j.get("created_at", ""))
        for job in queued_jobs:
            self.queue.put_nowait(job["id"])
            logger.info(f"[Job {job['id'][:8]}] Re-queued after restart")

        total = sum(1 for e in JOBS_DIR.iterdir() if e.is_dir())
        logger.info(
            f"Recovery complete: {total} jobs on disk, {len(queued_jobs)} re-queued"
        )

    # ── Worker ───────────────────────────────────────────────────────

    def start_worker(self) -> None:
        """Start the single background worker coroutine."""
        loop = asyncio.get_event_loop()
        self._worker_task = loop.create_task(self._worker_loop())
        logger.info("Background job worker started")

    async def _worker_loop(self) -> None:
        """Process jobs one at a time, forever."""
        while True:
            job_id = await self.queue.get()
            try:
                job = _load_job(job_id)
                if job is None:
                    logger.warning(f"[Job {job_id[:8]}] Missing on disk — skipping")
                    continue

                # Skip if cancelled/errored while waiting in queue
                if job["status"] in ("cancelled", "error"):
                    logger.info(
                        f"[Job {job_id[:8]}] Already {job['status']} — skipping"
                    )
                    continue

                self.active_job_id = job_id
                self.cancel_flag = False
                await self._process_job(job)

            except Exception:
                logger.exception(f"[Job {job_id[:8]}] Unexpected worker error")
            finally:
                self.active_job_id = None
                self.cancel_flag = False
                self.queue.task_done()

    async def _process_job(self, job: dict) -> None:
        """Run the transcription pipeline for one job."""
        if self._pipeline_factory is None:
            logger.error("Pipeline factory not configured — cannot process job")
            job["status"] = "error"
            job["error"] = "Pipeline not configured"
            job["completed_at"] = _now_iso()
            _save_job(job)
            return

        job_id = job["id"]
        job_dir = str(JOBS_DIR / job_id)

        # ── Mark running ──
        job["status"] = "running"
        job["started_at"] = _now_iso()
        job["progress"] = 0.0
        job["message"] = "Starting pipeline..."
        _save_job(job)
        await self._broadcast_job(job_id)

        try:
            result = await self._pipeline_factory(job, job_dir)

            # ── Mark completed ──
            job = _load_job(job_id) or job
            job["status"] = "completed"
            job["progress"] = 1.0
            job["message"] = "Transcription complete"
            job["completed_at"] = _now_iso()
            if result:
                job["duration_seconds"] = result.get("duration")
            _save_job(job)

            await self.send_ws_progress(job_id, {
                "type": "progress",
                "stage": "complete",
                "progress": 1.0,
                "message": "Transcription complete",
                "ts": time.time(),
            })
            await self._broadcast_job(job_id)
            logger.info(f"[Job {job_id[:8]}] Completed")

        except JobCancelledException:
            job = _load_job(job_id) or job
            job["status"] = "cancelled"
            job["message"] = "Cancelled by user"
            job["completed_at"] = _now_iso()
            _save_job(job)

            await self.send_ws_progress(job_id, {
                "type": "progress",
                "stage": "cancelled",
                "progress": 0.0,
                "message": "Job cancelled by user",
                "ts": time.time(),
            })
            await self._broadcast_job(job_id)
            logger.info(f"[Job {job_id[:8]}] Cancelled")

        except Exception as e:
            job = _load_job(job_id) or job
            job["status"] = "error"
            job["error"] = str(e)
            job["message"] = f"Error: {e}"
            job["completed_at"] = _now_iso()
            _save_job(job)

            error_data: dict = {
                "type": "progress",
                "stage": "error",
                "progress": 0.0,
                "message": str(e),
                "ts": time.time(),
            }
            if hasattr(e, "to_dict"):
                error_data["type"] = "error"
                error_data["error"] = e.to_dict()
            await self.send_ws_progress(job_id, error_data)
            await self._broadcast_job(job_id)
            logger.error(f"[Job {job_id[:8]}] Failed: {e}")

    # ── Job CRUD ─────────────────────────────────────────────────────

    def create_job(
        self,
        job_id: str,
        filename: str,
        file_path: str,
        language: Optional[str] = None,
        num_speakers: Optional[int] = None,
    ) -> dict:
        """Create a job record, persist to disk, and enqueue."""
        job = {
            "id": job_id,
            "filename": filename,
            "file_path": file_path,
            "status": "queued",
            "language": language,
            "num_speakers": num_speakers,
            "progress": 0.0,
            "message": "Waiting in queue",
            "created_at": _now_iso(),
            "started_at": None,
            "completed_at": None,
            "duration_seconds": None,
            "error": None,
        }
        _save_job(job)
        self.queue.put_nowait(job_id)
        logger.info(f"[Job {job_id[:8]}] Created — {filename}")
        return job

    def get_job(self, job_id: str) -> Optional[dict]:
        """Load a single job from disk."""
        return _load_job(job_id)

    def list_jobs(self) -> List[dict]:
        """Return all jobs sorted newest-first.  Strips internal file_path."""
        jobs: list[dict] = []
        if not JOBS_DIR.exists():
            return jobs
        for entry in JOBS_DIR.iterdir():
            if not entry.is_dir():
                continue
            job = _load_job(entry.name)
            if job:
                safe = {k: v for k, v in job.items() if k != "file_path"}
                jobs.append(safe)
        jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)
        return jobs

    def delete_job(self, job_id: str) -> bool:
        """Delete a job folder.  Refuses to delete the active job."""
        if self.active_job_id == job_id:
            return False
        job_dir = JOBS_DIR / job_id
        if job_dir.exists():
            shutil.rmtree(job_dir)
            logger.info(f"[Job {job_id[:8]}] Deleted")
            return True
        return False

    def cancel_job(self, job_id: str) -> Optional[str]:
        """Cancel a queued or running job.  Returns new status or None."""
        job = _load_job(job_id)
        if job is None:
            return None

        if job["status"] == "queued":
            job["status"] = "cancelled"
            job["message"] = "Cancelled by user"
            job["completed_at"] = _now_iso()
            _save_job(job)
            logger.info(f"[Job {job_id[:8]}] Cancelled (was queued)")
            return "cancelled"

        if job["status"] == "running" and self.active_job_id == job_id:
            self.cancel_flag = True
            job["status"] = "cancelling"
            job["message"] = "Cancelling..."
            _save_job(job)
            logger.info(f"[Job {job_id[:8]}] Cancel requested")
            return "cancelling"

        # Already in a terminal state
        return job["status"]

    def retry_job(self, job_id: str, num_speakers_override: Optional[int] = None) -> Optional[dict]:
        """Create a new job with the same settings.  Original is unchanged.

        Args:
            job_id: ID of the job to retry.
            num_speakers_override: If set, overrides the original num_speakers.
        """
        old = _load_job(job_id)
        if old is None:
            return None
        if old["status"] not in ("error", "cancelled", "completed"):
            return None

        old_file = Path(old.get("file_path", ""))
        if not old_file.exists():
            return None

        new_id = str(uuid.uuid4())
        new_dir = JOBS_DIR / new_id
        new_dir.mkdir(parents=True, exist_ok=True)

        # Copy the original audio file
        new_file = new_dir / old_file.name
        shutil.copy2(str(old_file), str(new_file))

        effective_speakers = num_speakers_override if num_speakers_override is not None else old.get("num_speakers")

        return self.create_job(
            job_id=new_id,
            filename=old["filename"],
            file_path=str(new_file),
            language=old.get("language"),
            num_speakers=effective_speakers,
        )

    # ── Progress ─────────────────────────────────────────────────────

    def update_job(self, job_id: str, **kwargs: Any) -> None:
        """Atomically update fields on a job's JSON file."""
        job = _load_job(job_id)
        if job is None:
            return
        job.update(kwargs)
        _save_job(job)

    def check_cancelled(self) -> None:
        """Raise ``JobCancelledException`` if the cancel flag is set.

        Call at every pipeline stage boundary and inside long loops.
        """
        if self.cancel_flag:
            raise JobCancelledException()

    # ── WebSocket ────────────────────────────────────────────────────

    def register_ws(self, job_id: str, ws: Any) -> None:
        self._ws_connections[job_id] = ws

    def unregister_ws(self, job_id: str) -> None:
        self._ws_connections.pop(job_id, None)

    async def send_ws_progress(self, job_id: str, data: dict) -> None:
        """Send a message to the job's WebSocket (if connected)."""
        ws = self._ws_connections.get(job_id)
        if ws is None:
            return
        try:
            await ws.send_json(data)
        except Exception:
            pass

    async def _broadcast_job(self, job_id: str) -> None:
        """Send full job state to connected WebSocket."""
        ws = self._ws_connections.get(job_id)
        if ws is None:
            return
        job = _load_job(job_id)
        if job is None:
            return
        try:
            safe = {k: v for k, v in job.items() if k != "file_path"}
            await ws.send_json({"type": "job_update", "job": safe})
        except Exception:
            pass


# ── Module-level singleton ────────────────────────────────────────────────
job_manager = JobManager()
