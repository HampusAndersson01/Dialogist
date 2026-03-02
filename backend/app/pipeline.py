"""Dialogist — Main transcription pipeline orchestrator.

Cancellation support:
    The pipeline checks ``job_manager.check_cancelled()`` at every stage
    boundary.  Long-running loops (diarization progress, transcription
    batches) also check between iterations.  When the flag is set the
    helper raises ``JobCancelledException`` which propagates to
    ``_run_pipeline`` in main.py where models and GPU memory are released.

Word-level speaker attribution:
    The pipeline transcribes the full audio with word_timestamps=True,
    runs diarization separately, then assigns each word a speaker by
    finding the diarization segment with the most temporal overlap.
    Words are then grouped into speaker turns.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import os
import time
from pathlib import Path
from typing import Callable, List, Optional

import torch

from .audio_utils import get_audio_duration, normalize_audio
from .config import Settings
from .diarization import (
    SpeakerDiarizer,
    assign_speakers_to_words,
    build_speaker_turns,
    compute_speaker_stats,
    deduplicate_segments,
)
from .exporter import Exporter
from .job_manager import JobCancelledException, job_manager
from .languages import get_language_name
from .models import (
    DiarizedSegment,
    PipelineStage,
    ProgressUpdate,
    TranscribedSegment,
    TranscriptionResult,
    WordTimestamp,
    normalize_speakers,
)
from .segmentation import SegmentProcessor
from .transcription import Transcriber
from .vad import SileroVAD

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[ProgressUpdate], object]


class TranscriptionPipeline:
    """
    Complete transcription pipeline with word-level speaker attribution.

    Pipeline stages:
    1. Normalize audio (FFmpeg → 16 kHz mono WAV)
    2. Run Silero VAD to detect speech regions
    3. Run pyannote diarization on full audio
    4. Transcribe full audio with word timestamps
    5. Assign speaker labels to each word via diarization overlap
    6. Build speaker turns and assemble result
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
        """Run the complete transcription pipeline.

        Args:
            input_path: Path to uploaded audio file
            job_id: Unique job identifier
            output_dir: Directory for output files
            progress_callback: Async callback for progress updates
            num_speakers: Exact speaker count (optional)
            language: ISO 639-1 language code (optional, auto-detect if None)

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
            job_manager.check_cancelled()
            await update(PipelineStage.NORMALIZING, 0.0, "Normalizing audio...")
            normalized_path = str(work_dir / "normalized.wav")
            await normalize_audio(input_path, normalized_path)
            audio_duration = await get_audio_duration(normalized_path)
            await update(
                PipelineStage.NORMALIZING, 1.0,
                f"Audio normalized ({audio_duration / 60:.1f} min)",
            )

            # ──── Stage 2: Silero VAD ────
            job_manager.check_cancelled()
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
            job_manager.check_cancelled()
            diarizer = SpeakerDiarizer(
                hf_token=self.settings.hf_token,
                gpu_enabled=self.settings.gpu_enabled,
                diar_settings=self.settings.diarization,
            )
            diarized_segments = await self._diarize_with_progress(
                diarizer, normalized_path, audio_duration, update,
                num_speakers=num_speakers,
            )
            speakers = sorted(set(s.speaker for s in diarized_segments))
            overlap_count = sum(1 for s in diarized_segments if s.overlap)
            collapse_rerun = getattr(diarizer, "_last_collapse_rerun", False)
            is_auto_speakers = num_speakers is None

            diar_meta: dict = {
                "segments": len(diarized_segments),
                "speakers": len(speakers),
                "overlaps": overlap_count,
            }
            diar_message = (
                f"Diarization complete: {len(speakers)} speakers, "
                f"{len(diarized_segments)} segments, {overlap_count} overlaps"
            )
            if collapse_rerun:
                diar_message += " (recovered from speaker collapse)"
                diar_meta["collapse_recovered"] = True
            if is_auto_speakers and len(speakers) == 1 and not collapse_rerun:
                diar_meta["single_speaker_auto"] = True
            await update(
                PipelineStage.DIARIZING, 1.0,
                diar_message,
                meta=diar_meta,
            )
            diarizer.release()
            self._cleanup_gpu()

            # ── Diagnostic: speaker stats after diarization ──
            if self.settings.diarization.debug:
                diar_stats = compute_speaker_stats(diarized_segments)
                logger.info(
                    f"[Pipeline][DEBUG] Post-diarization speaker stats:\n"
                    f"  speakers: {diar_stats['speakers']}\n"
                    f"  durations: {diar_stats['durations']}\n"
                    f"  ratios: {diar_stats['ratios']}\n"
                    f"  segment_counts: {diar_stats['segment_counts']}"
                )
                if diar_stats.get('imbalanced'):
                    logger.warning(
                        f"[Pipeline] \u26a0 Speaker imbalance detected: "
                        f"{diar_stats.get('minor_speaker')} has "
                        f"{diar_stats.get('minor_ratio', 0):.1%} of total speech. "
                        f"Short-segment protections are active."
                    )

            # ──── Stage 4: Full-Audio Transcription with Word Timestamps ────
            job_manager.check_cancelled()

            if language:
                lang_name = get_language_name(language)
                logger.info(f"[Transcription] Model: {self.settings.model_size}")
                logger.info(f"[Transcription] Language: {lang_name} (manual)")
            else:
                logger.info(f"[Transcription] Model: {self.settings.model_size}")
                logger.info("[Transcription] Language: Auto-detect")

            await update(PipelineStage.TRANSCRIBING, 0.0, "Transcribing full audio with word timestamps...")
            transcriber = Transcriber(self.settings)

            # Transcribe full audio to get word-level timestamps
            words: List[WordTimestamp] = await asyncio.get_event_loop().run_in_executor(
                None,
                transcriber.transcribe_full_audio_words,
                normalized_path,
                language,
            )

            detected_lang = transcriber.detected_language
            if detected_lang and not language:
                det_name = get_language_name(detected_lang)
                await update(
                    PipelineStage.TRANSCRIBING, 0.5,
                    f"Transcription complete — {len(words)} words, detected language: {det_name}",
                    meta={"detected_language": det_name, "detected_language_code": detected_lang},
                )
            else:
                await update(
                    PipelineStage.TRANSCRIBING, 0.5,
                    f"Transcription complete — {len(words)} words",
                )

            transcriber.release()
            self._cleanup_gpu()

            # ──── Stage 5: Word-Level Speaker Attribution ────
            job_manager.check_cancelled()
            await update(PipelineStage.SEGMENTING, 0.0, "Assigning speakers to words...")

            # ── Debug: Timeline sanity check ──
            if self.settings.diarization.debug:
                diar_min = min(s.start for s in diarized_segments) if diarized_segments else 0
                diar_max = max(s.end for s in diarized_segments) if diarized_segments else 0
                word_min = min(w.start for w in words) if words else 0
                word_max = max(w.end for w in words) if words else 0
                logger.info(
                    f"[Pipeline][DEBUG] Timeline check:\n"
                    f"  audio_duration   = {audio_duration:.2f}s\n"
                    f"  diarization span = {diar_min:.2f} – {diar_max:.2f}s ({diar_max - diar_min:.2f}s)\n"
                    f"  word span        = {word_min:.2f} – {word_max:.2f}s ({word_max - word_min:.2f}s)\n"
                    f"  diarization segs = {len(diarized_segments)}\n"
                    f"  words            = {len(words)}"
                )
                # Warn if timelines are significantly misaligned
                if diarized_segments and words:
                    drift = abs(diar_max - word_max)
                    if drift > 2.0:
                        logger.warning(
                            f"[Pipeline][DEBUG] ⚠ Timeline drift detected: "
                            f"diarization ends at {diar_max:.2f}s but words end at {word_max:.2f}s "
                            f"(drift={drift:.2f}s). Speaker assignment may be degraded."
                        )

            # Assign speaker labels to each word via diarization overlap
            attributed_words = assign_speakers_to_words(words, diarized_segments)

            # ── Diagnostic: word attribution stats ──
            if self.settings.diarization.debug:
                word_spk: dict[str, int] = {}
                word_conf: dict[str, list] = {}
                for w in attributed_words:
                    word_spk[w.speaker] = word_spk.get(w.speaker, 0) + 1
                    word_conf.setdefault(w.speaker, []).append(w.speaker_confidence)
                conf_summary = {
                    spk: f"mean={sum(cs)/len(cs):.2f}, min={min(cs):.2f}"
                    for spk, cs in word_conf.items() if cs
                }
                logger.info(
                    f"[Pipeline][DEBUG] Word attribution: {word_spk}\n"
                    f"  Speaker confidence: {conf_summary}"
                )

            # Build speaker turns from attributed words
            speaker_turns = build_speaker_turns(
                attributed_words,
                max_turn_gap=1.5,
                max_turn_length=self.settings.max_segment_length,
            )

            # Process segments through VAD refinement, padding, merging
            processor = SegmentProcessor(
                padding=self.settings.segment_padding,
                merge_gap=self.settings.merge_gap_threshold,
                max_segment_length=self.settings.max_segment_length,
            )
            processed_segments = processor.process(
                speaker_turns, vad_segments, audio_duration
            )

            # ── Diagnostic: post-processing speaker counts ──
            if self.settings.diarization.debug:
                turn_spk: dict[str, int] = {}
                for t in speaker_turns:
                    turn_spk[t.speaker] = turn_spk.get(t.speaker, 0) + 1
                proc_spk: dict[str, int] = {}
                for seg in processed_segments:
                    proc_spk[seg.speaker] = proc_spk.get(seg.speaker, 0) + 1
                logger.info(
                    f"[Pipeline][DEBUG] Speaker turns: {turn_spk} "
                    f"({len(speaker_turns)} total)\n"
                    f"  After processing: {proc_spk} "
                    f"({len(processed_segments)} total)"
                )
                # Check for lost speakers
                diar_speakers = set(s.speaker for s in diarized_segments)
                proc_speakers = set(s.speaker for s in processed_segments)
                lost = diar_speakers - proc_speakers
                if lost:
                    logger.warning(
                        f"[Pipeline][DEBUG] \u26a0 Speakers lost during processing: {lost}"
                    )

            # Build TranscribedSegments from attributed words + processed turns
            transcribed_segments = self._build_transcribed_segments(
                attributed_words, processed_segments
            )

            speakers = sorted(set(s.speaker for s in transcribed_segments)) if transcribed_segments else speakers

            # ── Debug: Final speaker distribution ──
            if self.settings.diarization.debug and transcribed_segments:
                spk_dist: dict[str, int] = {}
                for s in transcribed_segments:
                    spk_dist[s.speaker] = spk_dist.get(s.speaker, 0) + 1
                logger.info(
                    f"[Pipeline][DEBUG] Final speaker distribution: {spk_dist} "
                    f"({len(transcribed_segments)} segments, {len(speakers)} speakers)"
                )

            await update(
                PipelineStage.SEGMENTING, 1.0,
                f"Speaker attribution complete: {len(transcribed_segments)} segments, "
                f"{len(speakers)} speakers",
            )

            # ──── Stage 6: Assembly & Export ────
            job_manager.check_cancelled()
            await update(PipelineStage.ASSEMBLING, 0.0, "Assembling transcript...")

            effective_language = language or detected_lang or self.settings.language
            result = TranscriptionResult(
                segments=transcribed_segments,
                duration=audio_duration,
                speakers=speakers,
                language=effective_language,
                detected_language=detected_lang if not language else None,
            )

            normalize_speakers(result)

            exporter = Exporter(output_dir)
            export_paths = exporter.export_all(result)

            await update(
                PipelineStage.ASSEMBLING, 1.0,
                f"Complete: {len(transcribed_segments)} segments, "
                f"{len(result.speakers)} speakers, "
                f"{audio_duration / 60:.1f} min",
            )

            try:
                os.remove(normalized_path)
            except OSError:
                pass

            return result

        except JobCancelledException:
            raise
        except Exception as e:
            logger.exception(f"Pipeline failed for job {job_id}")
            await update(PipelineStage.ERROR, 0.0, f"Pipeline error: {str(e)}")
            raise

    # ── Word → TranscribedSegment assembly ────────────────────────────────

    @staticmethod
    def _build_transcribed_segments(
        words: List[WordTimestamp],
        segments: List[DiarizedSegment],
    ) -> List[TranscribedSegment]:
        """Build TranscribedSegments by assigning each word to its best matching segment.

        Uses overlap-based matching with speaker-preference tie-breaking to
        ensure each word appears in exactly one segment — preventing
        duplicate text when padded segments overlap and preserving short
        speaker turns.
        """
        import numpy as np

        if not words or not segments:
            return []

        # Assign each word to exactly one segment
        word_to_seg: dict[int, int] = {}

        for wi, w in enumerate(words):
            best_seg_idx = -1
            best_overlap = 0.0
            best_speaker_match = False
            w_mid = (w.start + w.end) / 2

            for si, seg in enumerate(segments):
                # Compute temporal overlap
                ov_start = max(w.start, seg.start)
                ov_end = min(w.end, seg.end)
                overlap = max(0.0, ov_end - ov_start)

                # Also check midpoint containment for near-zero-duration words
                midpoint_in = seg.start <= w_mid <= seg.end

                if overlap <= 0 and not midpoint_in:
                    continue

                effective_overlap = overlap if overlap > 0 else 1e-6
                speaker_match = w.speaker == seg.speaker

                # Prefer: (1) speaker match with any overlap, (2) highest overlap
                if speaker_match and not best_speaker_match:
                    best_seg_idx = si
                    best_overlap = effective_overlap
                    best_speaker_match = True
                elif speaker_match == best_speaker_match and effective_overlap > best_overlap:
                    best_seg_idx = si
                    best_overlap = effective_overlap

            if best_seg_idx < 0:
                # Fallback: nearest segment by temporal distance
                nearest_idx = 0
                nearest_dist = float("inf")
                for si, seg in enumerate(segments):
                    if seg.end <= w.start:
                        dist = w.start - seg.end
                    elif seg.start >= w.end:
                        dist = seg.start - w.end
                    else:
                        dist = 0.0
                    if dist < nearest_dist:
                        nearest_dist = dist
                        nearest_idx = si
                best_seg_idx = nearest_idx

            word_to_seg[wi] = best_seg_idx

        # Group words by their assigned segment (preserving word order)
        seg_word_groups: dict[int, list[WordTimestamp]] = {}
        for wi in sorted(word_to_seg.keys()):
            si = word_to_seg[wi]
            seg_word_groups.setdefault(si, []).append(words[wi])

        # Build TranscribedSegments
        results: List[TranscribedSegment] = []
        for si, seg in enumerate(segments):
            seg_words = seg_word_groups.get(si, [])
            if not seg_words:
                continue

            text = " ".join(w.word for w in seg_words)
            avg_confidence = float(np.mean([w.probability for w in seg_words]))

            results.append(
                TranscribedSegment(
                    start=seg.start,
                    end=seg.end,
                    speaker=seg.speaker,
                    text=text,
                    confidence=avg_confidence,
                    overlap=seg.overlap,
                )
            )

        return results

    # ── Diarization with progress ─────────────────────────────────────────

    async def _diarize_with_progress(
        self,
        diarizer: SpeakerDiarizer,
        audio_path: str,
        audio_duration: float,
        update: Callable,
        num_speakers: Optional[int] = None,
    ) -> list[DiarizedSegment]:
        """Run diarization with structured stage-based progress events."""
        timeout = self.settings.diarization_timeout
        is_gpu = diarizer.device == "cuda"
        estimated_seconds = audio_duration * (0.4 if is_gpu else 1.5)
        device_label = "GPU (cuda)" if is_gpu else "CPU"

        vram_info = ""
        if is_gpu and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info()
                vram_info = f", {total / 1024**3:.0f}GB VRAM"
            except Exception:
                pass

        speakers_hint = f", speakers={num_speakers}" if num_speakers else ""
        from .diarization import DIARIZATION_MODEL
        model_name = DIARIZATION_MODEL.split("/")[-1]
        await update(
            PipelineStage.DIARIZING, 0.0,
            f"Starting diarization ({model_name}) on {device_label}{vram_info}",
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
        last_checkpoint = 0

        while not diarize_task.done():
            done, _ = await asyncio.wait({diarize_task}, timeout=5.0)
            if done:
                break

            job_manager.check_cancelled()

            elapsed = time.time() - start_time

            if elapsed > timeout:
                raise TimeoutError(
                    f"Diarization timed out after {elapsed:.0f}s "
                    f"(limit: {timeout}s). Audio: {audio_duration / 60:.1f} min. "
                    f"Increase DIARIZATION_TIMEOUT_SECONDS or use a shorter file."
                )

            estimated_progress = min(elapsed / max(estimated_seconds, 1.0), 0.95)
            checkpoint = int(estimated_progress * 4)
            if checkpoint > last_checkpoint:
                last_checkpoint = checkpoint
                elapsed_str = self._format_duration(elapsed)
                await update(
                    PipelineStage.DIARIZING,
                    estimated_progress,
                    f"Diarizing... {checkpoint * 25}% (elapsed: {elapsed_str})",
                )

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
                # Move the singleton to CPU instead of destroying it
                from .diarization import SpeakerDiarizer
                if SpeakerDiarizer._shared_pipeline is not None:
                    try:
                        SpeakerDiarizer._shared_pipeline.to(torch.device("cpu"))
                        SpeakerDiarizer._shared_device = "cpu"
                    except Exception:
                        pass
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

    def _cleanup_gpu(self):
        """Force GPU memory cleanup."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
