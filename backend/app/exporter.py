"""Dialogist — Export module: generate TXT, SRT, Markdown, and JSON formats."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import List

from .models import TranscribedSegment, TranscriptionResult

logger = logging.getLogger(__name__)


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds to SRT timestamp: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_short(seconds: float) -> str:
    """Format seconds to HH:MM:SS"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class Exporter:
    """Export transcription results in multiple formats."""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export_all(self, result: TranscriptionResult) -> dict:
        """
        Export transcription in all formats.
        
        Returns:
            Dict of format -> file_path
        """
        paths = {}
        paths["txt"] = self.export_txt(result)
        paths["srt"] = self.export_srt(result)
        paths["md"] = self.export_markdown(result)
        paths["json"] = self.export_json(result)

        logger.info(f"Exported {len(paths)} formats to {self.output_dir}")
        return paths

    @staticmethod
    def _display_speaker(seg) -> str:
        """Return the normalized display label, falling back to raw speaker."""
        return getattr(seg, "speaker_display", None) or seg.speaker

    def export_txt(self, result: TranscriptionResult) -> str:
        """
        Export as plain text with speaker labels.
        
        Format:
        [Speaker 1 - 00:00:05]
        Text content here...
        """
        output_path = self.output_dir / "transcript.txt"
        lines = []

        current_speaker = None
        for seg in result.segments:
            display = self._display_speaker(seg)
            if display != current_speaker:
                if lines:
                    lines.append("")
                timestamp = format_timestamp_short(seg.start)
                overlap_marker = " [OVERLAP]" if seg.overlap else ""
                lines.append(f"[{display} - {timestamp}]{overlap_marker}")
                current_speaker = display

            lines.append(seg.text)

        content = "\n".join(lines)
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"TXT export: {output_path}")
        return str(output_path)

    def export_srt(self, result: TranscriptionResult) -> str:
        """
        Export as SRT subtitle format.
        
        Format:
        1
        00:00:05,000 --> 00:00:10,500
        [Speaker 1] Text content here...
        """
        output_path = self.output_dir / "transcript.srt"
        lines = []

        for idx, seg in enumerate(result.segments, 1):
            lines.append(str(idx))
            start_ts = format_timestamp_srt(seg.start)
            end_ts = format_timestamp_srt(seg.end)
            lines.append(f"{start_ts} --> {end_ts}")

            display = self._display_speaker(seg)
            overlap_marker = " [OVERLAP]" if seg.overlap else ""
            lines.append(f"[{display}]{overlap_marker} {seg.text}")
            lines.append("")

        content = "\n".join(lines)
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"SRT export: {output_path}")
        return str(output_path)

    def export_markdown(self, result: TranscriptionResult) -> str:
        """
        Export as clean Markdown conversation.
        
        Format:
        # Transcript
        
        **Speaker 1** _(00:00:05)_
        > Text content here...
        """
        output_path = self.output_dir / "transcript.md"
        lines = [
            "# Transcript",
            "",
            f"**Duration:** {format_timestamp_short(result.duration)}  ",
            f"**Speakers:** {', '.join(result.speakers)}  ",
            f"**Language:** {result.language}  ",
            "",
            "---",
            "",
        ]

        current_speaker = None
        for seg in result.segments:
            display = self._display_speaker(seg)
            if display != current_speaker:
                if current_speaker is not None:
                    lines.append("")
                timestamp = format_timestamp_short(seg.start)
                overlap_marker = " 🔀 _overlap_" if seg.overlap else ""
                confidence_marker = ""
                if seg.confidence < 0.5:
                    confidence_marker = " ⚠️ _low confidence_"
                lines.append(f"**{display}** _({timestamp})_{overlap_marker}{confidence_marker}")
                current_speaker = display

            lines.append(f"> {seg.text}")

        content = "\n".join(lines)
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"Markdown export: {output_path}")
        return str(output_path)

    def export_json(self, result: TranscriptionResult) -> str:
        """
        Export as structured JSON.
        
        Format:
        {
            "segments": [
                {
                    "speaker": "Speaker 1",
                    "start": 5.0,
                    "end": 10.5,
                    "text": "Text content",
                    "confidence": 0.95,
                    "overlap": false
                }
            ],
            "duration": 7200.0,
            "speakers": ["Speaker 1", "Speaker 2"],
            "language": "sv"
        }
        """
        output_path = self.output_dir / "transcript.json"

        data = result.to_dict()
        content = json.dumps(data, ensure_ascii=False, indent=2)
        output_path.write_text(content, encoding="utf-8")
        logger.info(f"JSON export: {output_path}")
        return str(output_path)
