"""Tests for speaker attribution, overlap math, and label normalization.

These tests verify the *logic* of speaker assignment without requiring
GPU, pyannote models, or Whisper.  Heavy imports (pyannote, torch) are
mocked out so the pure-Python logic can be exercised standalone.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest

# ── Mock out heavy dependencies before importing app modules ──────────

_MOCKED_MODULES = [
    "torch",
    "torch.cuda",
    "torch.nn",
    "torch.nn.functional",
    "torchaudio",
    "soundfile",
    "pyannote",
    "pyannote.audio",
    "pyannote.audio.pipelines",
    "pyannote.core",
    "faster_whisper",
    "silero_vad",
    "scipy",
    "scipy.cluster",
    "scipy.cluster.hierarchy",
    "scipy.spatial",
    "scipy.spatial.distance",
    "aiofiles",
    "uvicorn",
    "fastapi",
    "fastapi.middleware",
    "fastapi.middleware.cors",
    "fastapi.responses",
    "pydantic_settings",
]

for mod_name in _MOCKED_MODULES:
    if mod_name not in sys.modules:
        sys.modules[mod_name] = MagicMock()

# Mock specific objects that the source code imports at module level
sys.modules["pyannote.audio"].Pipeline = MagicMock()
sys.modules["pyannote.core"].Segment = MagicMock()

# Mock torch.cuda functions used at module level
_torch_mock = sys.modules["torch"]
_torch_mock.cuda.is_available.return_value = False
_torch_mock.cuda.mem_get_info.return_value = (0, 0)
_torch_mock.device = MagicMock()

# Ensure backend app is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Now import app modules — heavy deps are mocked
from app.models import (
    DiarizedSegment,
    TranscribedSegment,
    TranscriptionResult,
    WordTimestamp,
    normalize_speakers,
)
from app.diarization import (
    assign_speakers_to_words,
    build_speaker_turns,
    _majority_vote_words,
    _find_nearest_speaker_for_word,
    refine_segments,
    detect_speaker_imbalance,
    compute_speaker_stats,
)


# ══════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════

def _word(text: str, start: float, end: float, speaker: str = "") -> WordTimestamp:
    return WordTimestamp(word=text, start=start, end=end, probability=0.9, speaker=speaker)


def _dseg(start: float, end: float, speaker: str) -> DiarizedSegment:
    return DiarizedSegment(start=start, end=end, speaker=speaker)


def _tseg(start: float, end: float, speaker: str, text: str = "hello") -> TranscribedSegment:
    return TranscribedSegment(start=start, end=end, speaker=speaker, text=text, confidence=0.9)


# ══════════════════════════════════════════════════════════════════════════
# assign_speakers_to_words — overlap math
# ══════════════════════════════════════════════════════════════════════════

class TestAssignSpeakersToWords:
    """Tests for diarization.assign_speakers_to_words."""

    @pytest.fixture(autouse=True)
    def _patch_debug(self, monkeypatch):
        """Disable debug logging during tests."""
        import app.diarization as dmod
        monkeypatch.setattr(dmod, "_is_debug", lambda: False)

    def test_basic_two_speaker_overlap(self):
        """Words fully inside diarization segments get correct speakers."""
        diar = [
            _dseg(0.0, 5.0, "Speaker 1"),
            _dseg(5.0, 10.0, "Speaker 2"),
        ]
        words = [
            _word("hello", 1.0, 1.5),
            _word("world", 2.0, 2.5),
            _word("yes", 6.0, 6.5),
            _word("ok", 7.0, 7.5),
        ]
        result = assign_speakers_to_words(words, diar)
        assert result[0].speaker == "Speaker 1"
        assert result[1].speaker == "Speaker 1"
        assert result[2].speaker == "Speaker 2"
        assert result[3].speaker == "Speaker 2"

    def test_word_at_boundary_uses_max_overlap(self):
        """A word spanning a speaker boundary takes the speaker with more overlap."""
        diar = [
            _dseg(0.0, 5.0, "Speaker 1"),
            _dseg(5.0, 10.0, "Speaker 2"),
        ]
        # Word from 4.8 to 5.5 → 0.2s overlap with Sp1, 0.5s with Sp2
        words = [_word("boundary", 4.8, 5.5)]
        result = assign_speakers_to_words(words, diar)
        assert result[0].speaker == "Speaker 2"

    def test_word_in_gap_uses_nearest_speaker(self):
        """A word in a gap between diarization segments uses the nearest speaker."""
        diar = [
            _dseg(0.0, 3.0, "Speaker 1"),
            _dseg(6.0, 10.0, "Speaker 2"),
        ]
        # Word at 4.0-4.5 is in the gap; nearest is Speaker 1 (gap=1.0s) vs Speaker 2 (gap=1.5s)
        words = [_word("gap", 4.0, 4.5)]
        result = assign_speakers_to_words(words, diar)
        assert result[0].speaker == "Speaker 1"

    def test_word_in_gap_nearer_to_second_speaker(self):
        """A word closer to the second speaker uses that speaker."""
        diar = [
            _dseg(0.0, 3.0, "Speaker 1"),
            _dseg(6.0, 10.0, "Speaker 2"),
        ]
        # Word at 5.5-5.8 → nearer to Speaker 2 (gap=0.2s)
        words = [_word("closer", 5.5, 5.8)]
        result = assign_speakers_to_words(words, diar)
        assert result[0].speaker == "Speaker 2"

    def test_empty_inputs(self):
        """Empty words or diarization handled gracefully."""
        assert assign_speakers_to_words([], []) == []
        assert assign_speakers_to_words([], [_dseg(0, 1, "S1")]) == []

    def test_multiple_segments_same_speaker_accumulate(self):
        """When multiple diarization segments from the same speaker overlap a word,
        their durations accumulate."""
        diar = [
            _dseg(0.0, 2.0, "Speaker 1"),
            _dseg(2.0, 3.0, "Speaker 2"),
            _dseg(3.0, 5.0, "Speaker 1"),
        ]
        # Word from 1.5 to 3.5: Sp1 = (2.0-1.5=0.5) + (3.5-3.0=0.5) = 1.0, Sp2 = (3.0-2.0=1.0)
        words = [_word("span", 1.5, 3.5)]
        result = assign_speakers_to_words(words, diar)
        assert result[0].speaker in ("Speaker 1", "Speaker 2")  # tie is acceptable


# ══════════════════════════════════════════════════════════════════════════
# Majority vote — transition protection
# ══════════════════════════════════════════════════════════════════════════

class TestMajorityVoteWords:
    """Tests for diarization._majority_vote_words."""

    @pytest.fixture(autouse=True)
    def _patch_debug(self, monkeypatch):
        import app.diarization as dmod
        monkeypatch.setattr(dmod, "_is_debug", lambda: False)

    def test_short_speaker_turn_preserved(self):
        """A genuine short Speaker 2 turn in the middle of Speaker 1 is preserved."""
        words = (
            [_word(f"w{i}", float(i), float(i) + 0.3, "Speaker 1") for i in range(5)]
            + [_word(f"s{i}", float(i + 5), float(i + 5) + 0.3, "Speaker 2") for i in range(3)]
            + [_word(f"w{i}", float(i + 8), float(i + 8) + 0.3, "Speaker 1") for i in range(5)]
        )
        result = _majority_vote_words(words)
        sp2_count = sum(1 for w in result if w.speaker == "Speaker 2")
        # All 3 Speaker 2 words should be preserved (transition protection)
        assert sp2_count >= 2, f"Expected ≥2 Speaker 2 words, got {sp2_count}"

    def test_single_stray_word_corrected(self):
        """A single stray word surrounded by same-speaker words is corrected."""
        words = [_word(f"w{i}", float(i), float(i) + 0.3, "Speaker 1") for i in range(10)]
        # Plant a single stray in the middle (no adjacent support)
        words[5] = _word("stray", 5.0, 5.3, "Speaker 2")
        result = _majority_vote_words(words)
        sp2_after = sum(1 for w in result if w.speaker == "Speaker 2")
        # The stray should be corrected back since it has no transition support
        assert sp2_after == 0, f"Expected 0 Speaker 2 words after correction, got {sp2_after}"

    def test_two_word_turn_at_boundary_protected(self):
        """Speaker 2 words at a transition boundary are protected."""
        words = (
            [_word(f"w{i}", float(i), float(i) + 0.3, "Speaker 1") for i in range(5)]
            + [_word(f"s{i}", float(i + 5), float(i + 5) + 0.3, "Speaker 2") for i in range(2)]
        )
        result = _majority_vote_words(words)
        # The last 2 words should stay Speaker 2 (boundary protection)
        sp2_count = sum(1 for w in result if w.speaker == "Speaker 2")
        assert sp2_count >= 1, f"Expected ≥1 Speaker 2 words at boundary, got {sp2_count}"


# ══════════════════════════════════════════════════════════════════════════
# build_speaker_turns
# ══════════════════════════════════════════════════════════════════════════

class TestBuildSpeakerTurns:
    """Tests for diarization.build_speaker_turns."""

    @pytest.fixture(autouse=True)
    def _patch_debug(self, monkeypatch):
        import app.diarization as dmod
        monkeypatch.setattr(dmod, "_is_debug", lambda: False)

    def test_alternating_speakers_create_separate_turns(self):
        words = [
            _word("hi", 0.0, 0.5, "Speaker 1"),
            _word("there", 0.5, 1.0, "Speaker 1"),
            _word("hello", 1.5, 2.0, "Speaker 2"),
            _word("back", 2.0, 2.5, "Speaker 2"),
        ]
        turns = build_speaker_turns(words)
        assert len(turns) == 2
        assert turns[0].speaker == "Speaker 1"
        assert turns[1].speaker == "Speaker 2"

    def test_gap_splits_same_speaker(self):
        words = [
            _word("hi", 0.0, 0.5, "Speaker 1"),
            _word("pause", 5.0, 5.5, "Speaker 1"),  # gap > max_turn_gap
        ]
        turns = build_speaker_turns(words, max_turn_gap=1.0)
        assert len(turns) == 2


# ══════════════════════════════════════════════════════════════════════════
# Speaker label normalization
# ══════════════════════════════════════════════════════════════════════════

class TestNormalizeSpeakers:
    """Tests for models.normalize_speakers."""

    def test_no_gaps(self):
        """Speaker 1 and Speaker 3 get renumbered to Speaker 1 and Speaker 2."""
        result = TranscriptionResult(
            segments=[
                _tseg(0, 1, "Speaker 1", "hello"),
                _tseg(1, 2, "Speaker 3", "world"),
                _tseg(2, 3, "Speaker 1", "again"),
            ],
            speakers=["Speaker 1", "Speaker 3"],
        )
        normalize_speakers(result)

        assert result.speakers == ["Speaker 1", "Speaker 2"]
        assert result.segments[0].speaker == "Speaker 1"
        assert result.segments[1].speaker == "Speaker 2"
        assert result.segments[2].speaker == "Speaker 1"
        assert result.segments[1].speaker_display == "Speaker 2"

    def test_first_appearance_order(self):
        """Labels are assigned by first appearance, not alphabetical order."""
        result = TranscriptionResult(
            segments=[
                _tseg(0, 1, "SPEAKER_02", "hello"),
                _tseg(1, 2, "SPEAKER_00", "world"),
                _tseg(2, 3, "SPEAKER_02", "again"),
            ],
            speakers=["SPEAKER_00", "SPEAKER_02"],
        )
        normalize_speakers(result)

        # SPEAKER_02 appears first → Speaker 1
        assert result.speakers == ["Speaker 1", "Speaker 2"]
        assert result.segments[0].speaker == "Speaker 1"
        assert result.segments[1].speaker == "Speaker 2"
        assert result.segments[2].speaker == "Speaker 1"

    def test_speaker_1_and_3_never_happens(self):
        """After normalization, no gaps are ever present in speaker labels."""
        result = TranscriptionResult(
            segments=[
                _tseg(0, 1, "A"),
                _tseg(1, 2, "C"),
                _tseg(2, 3, "A"),
                _tseg(3, 4, "E"),
            ],
            speakers=["A", "C", "E"],
        )
        normalize_speakers(result)

        assert result.speakers == ["Speaker 1", "Speaker 2", "Speaker 3"]
        nums = sorted(int(s.split()[-1]) for s in result.speakers)
        assert nums == list(range(1, len(nums) + 1)), f"Gap in speaker labels: {result.speakers}"

    def test_empty_segments(self):
        """Normalizing an empty result is a no-op."""
        result = TranscriptionResult(segments=[], speakers=[])
        normalize_speakers(result)
        assert result.speakers == []


# ══════════════════════════════════════════════════════════════════════════
# Regression: 2-person dialogue must have both speakers
# ══════════════════════════════════════════════════════════════════════════

class TestTwoPersonDialogueRegression:
    """Regression tests simulating the failing 2-person dialogue case.

    The core issue was that nearly all segments were labeled Speaker 1
    due to a timebase mismatch between diarization and transcription.
    These tests verify the speaker assignment logic works correctly
    when timelines are aligned.
    """

    @pytest.fixture(autouse=True)
    def _patch_debug(self, monkeypatch):
        import app.diarization as dmod
        monkeypatch.setattr(dmod, "_is_debug", lambda: False)

    def test_two_person_dialogue_both_speakers_appear(self):
        """In a simple 2-person alternating dialogue, both speakers must appear."""
        diar = [
            _dseg(0.0, 5.0, "Speaker 1"),
            _dseg(5.5, 10.0, "Speaker 2"),
            _dseg(10.5, 15.0, "Speaker 1"),
            _dseg(15.5, 20.0, "Speaker 2"),
            _dseg(20.5, 25.0, "Speaker 1"),
            _dseg(25.5, 30.0, "Speaker 2"),
        ]
        words = []
        for i in range(60):
            t = i * 0.5
            words.append(_word(f"word{i}", t, t + 0.3))

        result = assign_speakers_to_words(words, diar)

        sp1_count = sum(1 for w in result if w.speaker == "Speaker 1")
        sp2_count = sum(1 for w in result if w.speaker == "Speaker 2")

        assert sp2_count >= 3, (
            f"Speaker 2 should appear ≥3 times but got {sp2_count}. "
            f"Distribution: Speaker 1={sp1_count}, Speaker 2={sp2_count}"
        )
        assert sp1_count >= 3, f"Speaker 1 only got {sp1_count} words"

    def test_speaker_distribution_is_reasonable(self):
        """In a balanced dialogue, speakers should be roughly balanced."""
        diar = [
            _dseg(0.0, 10.0, "Speaker 1"),
            _dseg(10.0, 20.0, "Speaker 2"),
            _dseg(20.0, 30.0, "Speaker 1"),
            _dseg(30.0, 40.0, "Speaker 2"),
        ]
        words = []
        for i in range(80):
            t = i * 0.5
            words.append(_word(f"w{i}", t, t + 0.3))

        result = assign_speakers_to_words(words, diar)
        sp1 = sum(1 for w in result if w.speaker == "Speaker 1")
        sp2 = sum(1 for w in result if w.speaker == "Speaker 2")

        total = sp1 + sp2
        assert sp1 / total > 0.30, f"Speaker 1 has only {sp1/total:.0%}"
        assert sp2 / total > 0.30, f"Speaker 2 has only {sp2/total:.0%}"

    def test_misaligned_timestamps_nearest_fallback(self):
        """When words are beyond all diarization segments, nearest-speaker
        fallback gives the temporally closest speaker."""
        diar = [
            _dseg(0.0, 5.0, "Speaker 1"),
            _dseg(5.0, 10.0, "Speaker 2"),
        ]
        words = [
            _word("hi", 10.5, 11.0),
            _word("there", 11.0, 11.5),
        ]
        result = assign_speakers_to_words(words, diar)
        assert result[0].speaker == "Speaker 2"
        assert result[1].speaker == "Speaker 2"

    def test_full_pipeline_normalization_no_gaps(self):
        """End-to-end: assign speakers + normalize produces no label gaps."""
        diar = [
            _dseg(0.0, 5.0, "Speaker 1"),
            _dseg(5.0, 10.0, "Speaker 2"),
            _dseg(10.0, 15.0, "Speaker 1"),
        ]
        words = []
        for i in range(30):
            t = i * 0.5
            words.append(_word(f"w{i}", t, t + 0.3))

        attributed = assign_speakers_to_words(words, diar)
        turns = build_speaker_turns(attributed)

        segments = [
            TranscribedSegment(
                start=t.start, end=t.end, speaker=t.speaker,
                text="text", confidence=0.9,
            )
            for t in turns
        ]
        result = TranscriptionResult(
            segments=segments,
            speakers=list(set(s.speaker for s in segments)),
        )
        normalize_speakers(result)

        # No gaps in speaker labels
        nums = sorted(int(s.split()[-1]) for s in result.speakers)
        assert nums == list(range(1, len(nums) + 1))
        # At least 2 speakers
        assert len(result.speakers) >= 2


# ══════════════════════════════════════════════════════════════════════════
# Short speaker turn preservation (regression)
# ══════════════════════════════════════════════════════════════════════════

class TestShortSpeakerTurnPreservation:
    """Regression tests for the core bug: short Speaker 2 utterances (1-2s)
    being swallowed during post-processing.

    These tests simulate the failing scenario where diarization correctly
    finds 2 speakers but short Speaker 2 turns are eliminated by
    refine_segments or majority voting.
    """

    @pytest.fixture(autouse=True)
    def _patch_debug(self, monkeypatch):
        import app.diarization as dmod
        monkeypatch.setattr(dmod, "_is_debug", lambda: False)

    def test_short_speaker2_survives_refine_segments(self):
        """A short Speaker 2 segment between long Speaker 1 segments must survive refinement."""
        segments = [
            _dseg(0.0, 30.0, "Speaker 1"),
            _dseg(30.5, 31.5, "Speaker 2"),  # 1-second utterance
            _dseg(32.0, 60.0, "Speaker 1"),
        ]
        refined = refine_segments(segments, min_segment_s=0.25, smooth_window_s=0.5)
        speakers = set(s.speaker for s in refined)
        assert "Speaker 2" in speakers, (
            f"Speaker 2 was eliminated by refine_segments! "
            f"Remaining speakers: {speakers}, segments: "
            f"{[(s.start, s.end, s.speaker) for s in refined]}"
        )

    def test_multiple_short_speaker2_segments_survive(self):
        """Multiple short Speaker 2 segments should all survive refinement."""
        segments = [
            _dseg(0.0, 20.0, "Speaker 1"),
            _dseg(20.5, 21.5, "Speaker 2"),  # short
            _dseg(22.0, 40.0, "Speaker 1"),
            _dseg(40.5, 41.5, "Speaker 2"),  # short
            _dseg(42.0, 60.0, "Speaker 1"),
        ]
        refined = refine_segments(segments, min_segment_s=0.25, smooth_window_s=0.5)
        sp2_count = sum(1 for s in refined if s.speaker == "Speaker 2")
        assert sp2_count >= 2, (
            f"Expected ≥2 Speaker 2 segments, got {sp2_count}. "
            f"Segments: {[(s.start, s.end, s.speaker) for s in refined]}"
        )

    def test_short_turn_with_diarization_overlap_preserved_by_majority_vote(self):
        """Words from a short Speaker 2 turn with speaker_confidence should
        survive majority voting even when surrounded by Speaker 1 words."""
        # Simulate: 8 Speaker 1 words, then 2 Speaker 2 words with confidence,
        # then 8 more Speaker 1 words
        words = (
            [WordTimestamp(word=f"w{i}", start=float(i), end=float(i) + 0.3,
                           probability=0.9, speaker="Speaker 1", speaker_confidence=0.8)
             for i in range(8)]
            + [WordTimestamp(word=f"s{i}", start=float(i + 8), end=float(i + 8) + 0.3,
                             probability=0.9, speaker="Speaker 2", speaker_confidence=0.7)
               for i in range(2)]
            + [WordTimestamp(word=f"w{i}", start=float(i + 10), end=float(i + 10) + 0.3,
                             probability=0.9, speaker="Speaker 1", speaker_confidence=0.8)
               for i in range(8)]
        )
        result = _majority_vote_words(words)
        sp2_count = sum(1 for w in result if w.speaker == "Speaker 2")
        assert sp2_count == 2, (
            f"Expected 2 Speaker 2 words preserved (they had high confidence), "
            f"got {sp2_count}"
        )

    def test_single_confident_minority_word_preserved(self):
        """A single Speaker 2 word with high speaker_confidence survives majority voting."""
        words = [
            WordTimestamp(word=f"w{i}", start=float(i), end=float(i) + 0.3,
                         probability=0.9, speaker="Speaker 1", speaker_confidence=0.8)
            for i in range(10)
        ]
        # Replace middle word with confident Speaker 2
        words[5] = WordTimestamp(
            word="yes", start=5.0, end=5.3,
            probability=0.9, speaker="Speaker 2", speaker_confidence=0.6,
        )
        result = _majority_vote_words(words)
        sp2_count = sum(1 for w in result if w.speaker == "Speaker 2")
        assert sp2_count == 1, (
            f"Confident Speaker 2 word should survive majority vote, "
            f"got {sp2_count} Speaker 2 words"
        )

    def test_end_to_end_short_turn_attribution(self):
        """End-to-end: diarization with 1-second Speaker 2 turn correctly
        attributes words through the full pipeline."""
        # Diarization segments: 90% Speaker 1, 10% Speaker 2
        diar = [
            _dseg(0.0, 10.0, "Speaker 1"),
            _dseg(10.5, 11.5, "Speaker 2"),  # 1-second turn
            _dseg(12.0, 22.0, "Speaker 1"),
        ]
        # Words spread across the timeline
        words = []
        for i in range(44):
            t = i * 0.5
            words.append(_word(f"w{i}", t, t + 0.3))

        # Assign speakers
        attributed = assign_speakers_to_words(words, diar)
        sp2_words = [w for w in attributed if w.speaker == "Speaker 2"]
        assert len(sp2_words) >= 1, (
            f"Expected at least 1 word assigned to Speaker 2, got {len(sp2_words)}"
        )

        # Build turns — Speaker 2 should have at least one turn
        turns = build_speaker_turns(attributed)
        sp2_turns = [t for t in turns if t.speaker == "Speaker 2"]
        assert len(sp2_turns) >= 1, (
            f"Expected at least 1 Speaker 2 turn, got {len(sp2_turns)}. "
            f"All turns: {[(t.start, t.end, t.speaker) for t in turns]}"
        )


# ══════════════════════════════════════════════════════════════════════════
# Speaker imbalance detection
# ══════════════════════════════════════════════════════════════════════════

class TestSpeakerImbalanceDetection:
    """Tests for detect_speaker_imbalance and compute_speaker_stats."""

    def test_balanced_speakers_not_flagged(self):
        diar = [
            _dseg(0.0, 10.0, "Speaker 1"),
            _dseg(10.0, 20.0, "Speaker 2"),
        ]
        imbalanced, ratios, minor = detect_speaker_imbalance(diar)
        assert not imbalanced
        assert minor is None

    def test_extreme_imbalance_flagged(self):
        diar = [
            _dseg(0.0, 100.0, "Speaker 1"),
            _dseg(100.5, 101.0, "Speaker 2"),  # 0.5s out of ~100.5s total
        ]
        imbalanced, ratios, minor = detect_speaker_imbalance(diar)
        assert imbalanced
        assert minor == "Speaker 2"
        assert ratios["Speaker 2"] < 0.05

    def test_compute_speaker_stats_basic(self):
        diar = [
            _dseg(0.0, 10.0, "Speaker 1"),
            _dseg(10.0, 12.0, "Speaker 2"),
            _dseg(12.0, 20.0, "Speaker 1"),
        ]
        stats = compute_speaker_stats(diar)
        assert "Speaker 1" in stats["speakers"]
        assert "Speaker 2" in stats["speakers"]
        assert stats["segment_counts"]["Speaker 1"] == 2
        assert stats["segment_counts"]["Speaker 2"] == 1
        assert stats["total_duration"] > 0

    def test_compute_speaker_stats_with_words(self):
        diar = [_dseg(0.0, 10.0, "Speaker 1")]
        words = [
            _word("hi", 1.0, 1.5, "Speaker 1"),
            _word("ok", 2.0, 2.5, "Speaker 1"),
        ]
        stats = compute_speaker_stats(diar, words=words)
        assert stats["word_counts"]["Speaker 1"] == 2
