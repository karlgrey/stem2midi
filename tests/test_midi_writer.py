"""Tests for midi_writer module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi
import pytest

from stem2midi.core.drum_classifier import DrumHit
from stem2midi.core.midi_writer import write_drum_midi
from stem2midi.utils.constants import DRUM_CLASS_MAP


def _make_hits(
    times: list[float],
    classes: list[str],
) -> list[DrumHit]:
    return [
        DrumHit(time=t, drum_class=c, confidence=0.9, strength=1.0)
        for t, c in zip(times, classes)
    ]


class TestWriteDrumMidi:
    def test_write_basic_midi(self, tmp_path):
        """MIDI file should be written and readable."""
        hits = _make_hits([0.0, 0.5, 1.0], ["kick", "snare", "kick"])
        vels = np.array([100, 80, 110])
        out = tmp_path / "test.mid"

        write_drum_midi(hits, vels, out)

        assert out.exists()
        midi = pretty_midi.PrettyMIDI(str(out))
        assert len(midi.instruments) == 1
        assert len(midi.instruments[0].notes) == 3

    def test_correct_note_mapping(self, tmp_path):
        """Each drum class should map to the correct GM MIDI note."""
        classes = ["kick", "snare", "closed_hh", "crash", "ride"]
        times = [i * 0.5 for i in range(len(classes))]
        hits = _make_hits(times, classes)
        vels = np.full(len(hits), 100)
        out = tmp_path / "mapping.mid"

        write_drum_midi(hits, vels, out)

        midi = pretty_midi.PrettyMIDI(str(out))
        notes = sorted(midi.instruments[0].notes, key=lambda n: n.start)

        for note, expected_class in zip(notes, classes):
            expected_pitch = DRUM_CLASS_MAP[expected_class]
            assert note.pitch == expected_pitch, (
                f"{expected_class}: expected pitch {expected_pitch}, got {note.pitch}"
            )

    def test_drum_channel(self, tmp_path):
        """Instrument should be marked as drum."""
        hits = _make_hits([0.0], ["kick"])
        vels = np.array([100])
        out = tmp_path / "drum.mid"

        write_drum_midi(hits, vels, out)

        midi = pretty_midi.PrettyMIDI(str(out))
        assert midi.instruments[0].is_drum is True

    def test_velocities_preserved(self, tmp_path):
        """Written velocities should match input."""
        hits = _make_hits([0.0, 0.5, 1.0], ["kick", "snare", "closed_hh"])
        vels = np.array([30, 80, 127])
        out = tmp_path / "vel.mid"

        write_drum_midi(hits, vels, out)

        midi = pretty_midi.PrettyMIDI(str(out))
        notes = sorted(midi.instruments[0].notes, key=lambda n: n.start)
        for note, expected_vel in zip(notes, vels):
            assert note.velocity == expected_vel

    def test_velocity_clamped(self, tmp_path):
        """Velocities outside 1–127 should be clamped."""
        hits = _make_hits([0.0, 0.5], ["kick", "snare"])
        vels = np.array([0, 200])
        out = tmp_path / "clamp.mid"

        write_drum_midi(hits, vels, out)

        midi = pretty_midi.PrettyMIDI(str(out))
        notes = sorted(midi.instruments[0].notes, key=lambda n: n.start)
        assert notes[0].velocity == 1
        assert notes[1].velocity == 127

    def test_no_overlapping_notes_same_pitch(self, tmp_path):
        """Notes on the same pitch should not overlap."""
        # Two kicks 100ms apart — note duration is 50ms, so no overlap
        hits = _make_hits([0.0, 0.1], ["kick", "kick"])
        vels = np.array([100, 100])
        out = tmp_path / "overlap.mid"

        write_drum_midi(hits, vels, out)

        midi = pretty_midi.PrettyMIDI(str(out))
        kick_notes = [n for n in midi.instruments[0].notes if n.pitch == 36]
        kick_notes.sort(key=lambda n: n.start)

        for i in range(len(kick_notes) - 1):
            assert kick_notes[i].end <= kick_notes[i + 1].start + 1e-6, (
                f"Overlapping kicks: note {i} ends at {kick_notes[i].end}, "
                f"note {i+1} starts at {kick_notes[i+1].start}"
            )

    def test_empty_hits(self, tmp_path):
        """Empty hit list should produce a valid MIDI file with no notes."""
        out = tmp_path / "empty.mid"
        write_drum_midi([], np.array([]), out)

        assert out.exists()
        midi = pretty_midi.PrettyMIDI(str(out))
        total_notes = sum(len(inst.notes) for inst in midi.instruments)
        assert total_notes == 0

    def test_bpm_set(self, tmp_path):
        """BPM should be reflected in the MIDI tempo."""
        hits = _make_hits([0.0], ["kick"])
        vels = np.array([100])
        out = tmp_path / "tempo.mid"

        write_drum_midi(hits, vels, out, bpm=140)

        midi = pretty_midi.PrettyMIDI(str(out))
        tempos = midi.get_tempo_changes()[1]
        assert len(tempos) > 0
        assert tempos[0] == pytest.approx(140, abs=0.5)

    def test_all_drum_classes(self, tmp_path):
        """All 9 drum classes should be writable."""
        classes = list(DRUM_CLASS_MAP.keys())
        times = [i * 0.5 for i in range(len(classes))]
        hits = _make_hits(times, classes)
        vels = np.full(len(hits), 90)
        out = tmp_path / "all_classes.mid"

        write_drum_midi(hits, vels, out)

        midi = pretty_midi.PrettyMIDI(str(out))
        written_pitches = {n.pitch for n in midi.instruments[0].notes}
        expected_pitches = set(DRUM_CLASS_MAP.values())
        assert written_pitches == expected_pitches


class TestQuantization:
    def test_quantize_snaps_to_grid(self, tmp_path):
        """Slightly off-grid notes should snap to grid when quantized."""
        bpm = 120.0
        beat_dur = 60.0 / bpm  # 0.5s
        sixteenth = beat_dur / 4  # 0.125s

        # Hit slightly off a sixteenth note grid
        hits = _make_hits([0.005, 0.130, 0.245], ["kick", "snare", "closed_hh"])
        vels = np.array([100, 80, 90])
        out = tmp_path / "quant.mid"

        write_drum_midi(hits, vels, out, bpm=bpm, quantize=True, quantize_resolution="1/16")

        midi = pretty_midi.PrettyMIDI(str(out))
        notes = sorted(midi.instruments[0].notes, key=lambda n: n.start)

        # Should snap to 0.0, 0.125, 0.25
        assert notes[0].start == pytest.approx(0.0, abs=0.01)
        assert notes[1].start == pytest.approx(0.125, abs=0.01)
        assert notes[2].start == pytest.approx(0.25, abs=0.01)

    def test_no_quantize_preserves_timing(self, tmp_path):
        """Without quantization, original times should be preserved."""
        times = [0.005, 0.130, 0.245]
        hits = _make_hits(times, ["kick", "snare", "closed_hh"])
        vels = np.array([100, 80, 90])
        out = tmp_path / "no_quant.mid"

        write_drum_midi(hits, vels, out, bpm=120, quantize=False)

        midi = pretty_midi.PrettyMIDI(str(out))
        notes = sorted(midi.instruments[0].notes, key=lambda n: n.start)

        for note, expected_time in zip(notes, times):
            assert note.start == pytest.approx(expected_time, abs=0.005)

    def test_quantize_different_resolutions(self, tmp_path):
        """Quarter note quantize should snap differently than sixteenth."""
        bpm = 120.0
        # Hit at 0.2s — 1/4 grid=0.5s, 1/16 grid=0.125s
        hits = _make_hits([0.2], ["kick"])
        vels = np.array([100])

        out_16 = tmp_path / "q16.mid"
        write_drum_midi(hits, vels, out_16, bpm=bpm, quantize=True, quantize_resolution="1/16")
        midi_16 = pretty_midi.PrettyMIDI(str(out_16))

        out_4 = tmp_path / "q4.mid"
        write_drum_midi(hits, vels, out_4, bpm=bpm, quantize=True, quantize_resolution="1/4")
        midi_4 = pretty_midi.PrettyMIDI(str(out_4))

        note_16 = midi_16.instruments[0].notes[0]
        note_4 = midi_4.instruments[0].notes[0]

        # 1/16 should snap to 0.25 (nearest 0.125 grid), 1/4 should snap to 0.0 (nearest 0.5 grid)
        assert note_16.start == pytest.approx(0.25, abs=0.01)
        assert note_4.start == pytest.approx(0.0, abs=0.01)
