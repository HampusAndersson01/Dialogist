"""Dialogist — Main transcription pipeline orchestrator.

Cancellation support:
    The pipeline checks ``job_manager.check_cancelled()`` at every stage
    boundary.  Long-running loops (diarization progress, transcription
    batches) also check between iterations.  When the flag is set the
    helper raises ``JobCancelledException`` which propagates to
    ``_run_pipeline`` in main.py where models and GPU memory are released.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

import torch

from .audio_utils import get_audio_duration, normalize_audio
from .config import Settings
from .diarization import SpeakerDiarizer
from .exporter import Exporter
from .job_manager import JobCancelledException, job_manager
from .languages import get_language_name
from .models import (
    DiarizedSegment,
    PipelineStage,
    ProgressUpdate,
    TranscribedSegment,
    TranscriptionResult,
    normalize_speakers,
)
from .segmentation import SegmentProcessor
from .transcription import Transcriber
from .vad import SileroVAD

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProgressUpdate], object]


class TranscriptionPipeline:
    """
    Complete transcription pipeline.
    
    Pipeline stages:
    1. Normalize audio (FFmpeg → 16kHz mono WAV)
    2. Run Silero VAD to detect speech regions
    3. Run pyannote diarization on full audio
    4. Process segments (pad, merge, split)
    5. Transcribe each segment with faster-whisper
    6. Assemble and export results
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    async def run(
        self,
        input_path: str,
        job_id: str,
        output_dir: str,
        progress_callback: Optional[ProgressCallback] = None,
        num_speakers: Optional[int] = None,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        """
        Run the complete transcription pipeline.

        Cancellation: every stage boundary calls ``job_manager.check_cancelled()``.
        If the user pressed Cancel the helper raises ``JobCancelledException``
        which is caught in ``main._run_pipeline`` to do proper cleanup.

        Args:
            input_path: Path to uploaded audio file
            job_id: Unique job identifier
            output_dir: Directory for output files
            progress_callback: Async callback for progress updates

        Returns:
            TranscriptionResult with all transcribed segments
        """
        os.makedirs(output_dir, exist_ok=True)
        work_dir = Path(output_dir)

        async def update(stage: PipelineStage, progress: float, message: str, detail: str = None, meta: dict = None):
            if progress_callback:
                await progress_callback(
                    ProgressUpdate(stage=stage, progress=progress, message=message, detail=detail, meta=meta)
                )

        try:
            # ──── Stage 1: Normalize Audio ────
            job_manager.check_cancelled()  # cancellation gate
            await update(PipelineStage.NORMALIZING, 0.0, "Normalizing audio...")
            normalized_path = str(work_dir / "normalized.wav")
            await normalize_audio(input_path, normalized_path)
            audio_duration = await get_audio_duration(normalized_path)
            await update(
                PipelineStage.NORMALIZING, 1.0,
                f"Audio normalized ({audio_duration / 60:.1f} min)",
            )

            # ──── Stage 2: Silero VAD ────
            job_manager.check_cancelled()  # cancellation gate
            await update(PipelineStage.VAD, 0.0, "Running voice activity detection...")
            vad = SileroVAD()
            vad_segments = await asyncio.get_event_loop().run_in_executor(
                None, vad.detect_speech, normalized_path
            )
            speech_duration = sum(s.duration for s in vad_segments)
            await update(
                PipelineStage.VAD, 1.0,
                f"VAD complete: {len(vad_segments)} speech segments "
                f"({speech_duration / 60:.1f} min speech)",
            )
            vad.release()
            self._cleanup_gpu()

            # ──── Stage 3: Speaker Diarization ────
            job_manager.check_cancelled()  # cancellation gate
            diarizer = SpeakerDiarizer(
                hf_token=self.settings.hf_token,
                gpu_enabled=self.settings.gpu_enabled,
            )
            diarized_segments = await self._diarize_with_progress(
                diarizer, normalized_path, audio_duration, update,
                num_speakers=num_speakers,
            )
            speakers = sorted(set(s.speaker for s in diarized_segments))
            overlap_count = sum(1 for s in diarized_segments if s.overlap)
            is_interview = (
                num_speakers is not None
                and num_speakers <= 3
                and diarizer.interview_mode_enabled
            )
            await update(
                PipelineStage.DIARIZING, 1.0,
                f"Diarization complete: {len(speakers)} speakers, "
                f"{len(diarized_segments)} segments, {overlap_count} overlaps",
                meta={
                    "segments": len(diarized_segments),
                    "speakers": len(speakers),
                    "overlaps": overlap_count,
                    "interview_mode": is_interview,
                },
            )
            diarizer.release()
            self._cleanup_gpu()

            # ──── Stage 4: Segment Processing ────
            job_manager.check_cancelled()  # cancellation gate
            await update(PipelineStage.SEGMENTING, 0.0, "Processing segments...")
            processor = SegmentProcessor(
                padding=self.settings.segment_padding,
                merge_gap=self.settings.merge_gap_threshold,
                max_segment_length=self.settings.max_segment_length,
            )
            processed_segments = processor.process(
                diarized_segments, vad_segments, audio_duration
            )
            await update(
                PipelineStage.SEGMENTING, 1.0,
                f"Segments processed: {len(processed_segments)} segments ready",
            )

            # ──── Stage 5: Transcription ────
            job_manager.check_cancelled()  # cancellation gate

            # Log language configuration
            if language:
                lang_name = get_language_name(language)
                logger.info(f"[Transcription] Model: {self.settings.model_size}")
                logger.info(f"[Transcription] Language: {lang_name} (manual)")
            else:
                logger.info(f"[Transcription] Model: {self.settings.model_size}")
                logger.info("[Transcription] Language: Auto-detect")

            await update(PipelineStage.TRANSCRIBING, 0.0, "Starting transcription...")
            transcriber = Transcriber(self.settings)

            # Run transcription in executor (it's CPU/GPU bound)
            # Process sequentially to manage GPU memory
            transcribed_segments = await self._transcribe_with_progress(
                transcriber, normalized_path, processed_segments, update,
                language=language,
            )

            # Capture detected language from the transcriber
            detected_lang = transcriber.detected_language
            if detected_lang and not language:
                det_name = get_language_name(detected_lang)
                await update(
                    PipelineStage.TRANSCRIBING, 1.0,
                    f"Transcription complete — detected language: {det_name}",
                    meta={"detected_language": det_name, "detected_language_code": detected_lang},
                )

            transcriber.release()
            self._cleanup_gpu()

            # ──── Stage 6: Assembly & Export ────
            job_manager.check_cancelled()  # cancellation gate
            await update(PipelineStage.ASSEMBLING, 0.0, "Assembling transcript...")

            # Build result
            effective_language = language or detected_lang or self.settings.language
            result = TranscriptionResult(
                segments=transcribed_segments,
                duration=audio_duration,
                speakers=speakers,
                language=effective_language,
                detected_language=detected_lang if not language else None,
            )

            # Normalize speaker labels to remove gaps (e.g. Speaker 1, Speaker 3 → Speaker 1, Speaker 2)
            normalize_speakers(result)

            # Export all formats
            exporter = Exporter(output_dir)
            export_paths = exporter.export_all(result)

            await update(
                PipelineStage.ASSEMBLING, 1.0,
                f"Complete: {len(transcribed_segments)} segments, "
                f"{len(result.speakers)} speakers, "
                f"{audio_duration / 60:.1f} min",
            )

            # Cleanup normalized audio to save space
            try:
                os.remove(normalized_path)
            except OSError:
                pass

            return result

        except JobCancelledException:
            # Re-raise so the caller (main._run_pipeline) handles cleanup
            raise
        except Exception as e:
            logger.exception(f"Pipeline failed for job {job_id}")
            await update(PipelineStage.ERROR, 0.0, f"Pipeline error: {str(e)}")
            raise

    async def _diarize_with_progress(
        self,
        diarizer: SpeakerDiarizer,
        audio_path: str,
        audio_duration: float,
        update: Callable,
        num_speakers: Optional[int] = None,
    ) -> list[DiarizedSegment]:
        """
        Run diarization with structured stage-based progress events.

        Instead of logging every 2 seconds, sends events at:
          - Start (with device / VRAM info)
          - ~25 % estimated checkpoints
          - Finish (with segment/speaker summary)
        """
        timeout = self.settings.diarization_timeout
        is_gpu = diarizer.device == "cuda"
        # Rough estimate: GPU ~0.3–0.5× realtime, CPU ~1–2× realtime
        estimated_seconds = audio_duration * (0.4 if is_gpu else 1.5)
        device_label = f"GPU (cuda)" if is_gpu else "CPU"

        # ── Start event ─────────────────────────────────────────────
        vram_info = ""
        if is_gpu and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                vram_info = f", {total / 1024**3:.0f}GB VRAM"
            except Exception:
                pass

        speakers_hint = f", speakers={num_speakers}" if num_speakers else ""
        await update(
            PipelineStage.DIARIZING, 0.0,
            f"Starting diarization on {device_label}{vram_info}",
            detail=(
                f"Audio: {audio_duration / 60:.1f} min, "
                f"est. {estimated_seconds / 60:.1f} min{speakers_hint}"
            ),
        )

        loop = asyncio.get_event_loop()
        diarize_task = asyncio.ensure_future(
            loop.run_in_executor(
                None,
                lambda: diarizer.diarize(audio_path, num_speakers=num_speakers),
            )
        )
        start_time = time.time()
        last_checkpoint = 0  # tracks which 25 % checkpoint was last sent

        while not diarize_task.done():
            done, _ = await asyncio.wait({diarize_task}, timeout=5.0)
            if done:
                break

            # ── Cancellation check ──
            job_manager.check_cancelled()

            elapsed = time.time() - start_time

            # ── Timeout check ──
            if elapsed > timeout:
                raise TimeoutError(
                    f"Diarization timed out after {elapsed:.0f}s "
                    f"(limit: {timeout}s). Audio: {audio_duration / 60:.1f} min. "
                    f"Increase DIARIZATION_TIMEOUT_SECONDS or use a shorter file."
                )

            # ── Checkpoint at 25 % intervals only ──
            estimated_progress = min(elapsed / max(estimated_seconds, 1.0), 0.95)
            checkpoint = int(estimated_progress * 4)  # 0→0 %, 1→25 %, 2→50 %, 3→75 %
            if checkpoint > last_checkpoint:
                last_checkpoint = checkpoint
                elapsed_str = self._format_duration(elapsed)
                await update(
                    PipelineStage.DIARIZING,
                    estimated_progress,
                    f"Diarizing... {checkpoint * 25}% (elapsed: {elapsed_str})",
                )

        # ── Finish: collect result ─────────────────────────────────────
        try:
            result = await diarize_task
            elapsed = time.time() - start_time
            logger.info(f"[Diarization] Pipeline finished in {elapsed:.1f}s")
            return result
        except RuntimeError as e:
            if "CUDA out of memory" in str(e) and is_gpu:
                logger.warning("[Diarization] CUDA OOM, retrying on CPU...")
                await update(
                    PipelineStage.DIARIZING, 0.0,
                    "CUDA out of memory — retrying on CPU...",
                )
                diarizer.release()
                self._cleanup_gpu()
                diarizer.device = "cpu"
                diarizer._loaded = False
                return await self._diarize_with_progress(
                    diarizer, audio_path, audio_duration, update,
                    num_speakers=num_speakers,
                )
            raise

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format seconds as MM:SS or HH:MM:SS."""
        secs = int(seconds)
        if secs >= 3600:
            h, remainder = divmod(secs, 3600)
            m, s = divmod(remainder, 60)
            return f"{h:d}:{m:02d}:{s:02d}"
        m, s = divmod(secs, 60)
        return f"{m:02d}:{s:02d}"

    async def _transcribe_with_progress(
        self,
        transcriber: Transcriber,
        audio_path: str,
        segments: list[DiarizedSegment],
        update: Callable,
        language: Optional[str] = None,
    ) -> list[TranscribedSegment]:
        """
        Transcribe segments with progress updates streamed to the frontend.
        
        Runs transcription in a thread executor but periodically reports progress.
        """
        total = len(segments)
        results: list[TranscribedSegment] = []
        batch_size = self.settings.max_concurrent_segments  # Default 1 for safety

        for i in range(0, total, batch_size):
            # ── Cancellation check between transcription batches ──
            job_manager.check_cancelled()

            batch = segments[i : i + batch_size]

            # Transcribe batch in executor
            batch_results = await asyncio.get_event_loop().run_in_executor(
                None,
                transcriber.transcribe_segments,
                audio_path,
                batch,
                None,
                language,
            )
            results.extend(batch_results)

            # Send progress
            progress = min((i + batch_size) / total, 1.0)
            completed = i + len(batch)
            await update(
                PipelineStage.TRANSCRIBING,
                progress,
                f"Transcribing: {completed}/{total} segments",
                detail=batch_results[-1].text[:100] if batch_results else None,
            )

            # GPU memory management between batches
            if self.settings.gpu_enabled and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results

    def _cleanup_gpu(self):
        """Force GPU memory cleanup."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
