"""End-to-end integration tests for the full pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from stem2midi.main import run_drum_pipeline
from stem2midi.utils.constants import DRUM_CLASS_MAP

TEST_DATA = Path(__file__).resolve().parent.parent / "test_data"


@pytest.mark.skipif(
    not (TEST_DATA / "simple_beat_120bpm.wav").exists(),
    reason="Test audio not generated. Run scripts/generate_test_audio.py first.",
)
class TestFullPipeline:
    def test_simple_beat_end_to_end(self, tmp_path):
        """Full pipeline on simple_beat_120bpm: WAV in -> MIDI out -> validate."""
        input_wav = TEST_DATA / "simple_beat_120bpm.wav"
        output_mid = tmp_path / "output.mid"

        stats = run_drum_pipeline(
            input_path=input_wav,
            output_path=output_mid,
            threshold=0.15,
            min_gap_ms=20,
        )

        # Pipeline should complete and produce hits
        assert stats["hits_total"] > 0
        assert output_mid.exists()

        # Read back MIDI
        midi = pretty_midi.PrettyMIDI(str(output_mid))
        assert len(midi.instruments) == 1
        drum_inst = midi.instruments[0]
        assert drum_inst.is_drum is True

        # All notes should use valid GM drum pitches
        valid_pitches = set(DRUM_CLASS_MAP.values())
        for note in drum_inst.notes:
            assert note.pitch in valid_pitches, f"Invalid pitch: {note.pitch}"
            assert 1 <= note.velocity <= 127
            assert note.start >= 0
            assert note.end > note.start

    def test_onset_timing_against_ground_truth(self, tmp_path):
        """Detected onset times should be close to ground truth times."""
        from stem2midi.core.audio_loader import load_audio
        from stem2midi.core.onset_detector import detect_onsets

        input_wav = TEST_DATA / "simple_beat_120bpm.wav"
        truth = json.loads((TEST_DATA / "simple_beat_120bpm_truth.json").read_text())

        audio, sr = load_audio(input_wav)
        result = detect_onsets(audio, sr, threshold=0.15, min_gap_ms=20)

        gt_times = sorted(set(h["time"] for h in truth["hits"]))
        tolerance = 0.015  # 15ms

        # Recall: most GT onsets should have a match
        matched = sum(
            1 for gt in gt_times
            if len(result.times) > 0 and np.min(np.abs(result.times - gt)) < tolerance
        )
        recall = matched / len(gt_times)
        assert recall > 0.90, f"Recall: {recall:.1%}"

    def test_quantized_output(self, tmp_path):
        """Quantized output should have notes on the grid."""
        input_wav = TEST_DATA / "simple_beat_120bpm.wav"
        output_mid = tmp_path / "quantized.mid"

        stats = run_drum_pipeline(
            input_path=input_wav,
            output_path=output_mid,
            threshold=0.15,
            min_gap_ms=20,
            bpm=120.0,
            quantize=True,
            quantize_resolution="1/16",
        )

        midi = pretty_midi.PrettyMIDI(str(output_mid))
        notes = midi.instruments[0].notes

        # With 120 BPM, 1/16 grid = 0.125s
        grid_spacing = 0.125
        for note in notes:
            # Check that start time is on or very close to the grid
            remainder = note.start % grid_spacing
            on_grid = min(remainder, grid_spacing - remainder) < 0.01
            assert on_grid, f"Note at {note.start:.4f}s not on 1/16 grid"

    def test_complex_beat_pipeline(self, tmp_path):
        """Pipeline should handle complex beat with all drum classes."""
        input_wav = TEST_DATA / "complex_beat_140bpm.wav"
        if not input_wav.exists():
            pytest.skip("complex_beat_140bpm.wav not found")

        output_mid = tmp_path / "complex.mid"
        stats = run_drum_pipeline(
            input_path=input_wav,
            output_path=output_mid,
            threshold=0.15,
            min_gap_ms=20,
        )

        assert stats["hits_total"] > 10
        assert output_mid.exists()

        # Should detect multiple drum classes
        assert len(stats["hits_per_class"]) >= 2

    def test_ghost_notes_velocity(self, tmp_path):
        """Ghost notes should produce lower velocities than accented hits."""
        input_wav = TEST_DATA / "ghost_notes_90bpm.wav"
        if not input_wav.exists():
            pytest.skip("ghost_notes_90bpm.wav not found")

        output_mid = tmp_path / "ghost.mid"
        stats = run_drum_pipeline(
            input_path=input_wav,
            output_path=output_mid,
            threshold=0.1,
            min_gap_ms=20,
        )

        assert stats["hits_total"] > 0

        # Read MIDI and check velocity spread
        midi = pretty_midi.PrettyMIDI(str(output_mid))
        velocities = [n.velocity for n in midi.instruments[0].notes]
        assert max(velocities) > min(velocities), "Expected velocity variation"

    def test_cli_entry_point(self, tmp_path):
        """CLI main() should return 0 on success."""
        from stem2midi.main import main

        input_wav = str(TEST_DATA / "simple_beat_120bpm.wav")
        output_mid = str(tmp_path / "cli_test.mid")

        ret = main(["drums", input_wav, output_mid, "--threshold", "0.15"])
        assert ret == 0
        assert Path(output_mid).exists()

    def test_cli_file_not_found(self):
        """CLI should return 1 on missing input file."""
        from stem2midi.main import main

        ret = main(["drums", "/nonexistent.wav", "/tmp/out.mid"])
        assert ret == 1

    def test_stem2midi_command(self):
        """The `stem2midi` console script should be installed."""
        import shutil
        assert shutil.which("stem2midi") is not None
