"""Write classified drum hits to a MIDI file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pretty_midi

from stem2midi.core.drum_classifier import DrumHit
from stem2midi.utils.constants import DRUM_CLASS_MAP

# Default note duration for drum hits (seconds)
DRUM_NOTE_DURATION = 0.05

# Quantization resolution -> fraction of a beat
QUANTIZE_RESOLUTIONS = {
    "1/4": 1.0,
    "1/8": 0.5,
    "1/16": 0.25,
    "1/32": 0.125,
}


def write_drum_midi(
    hits: list[DrumHit],
    velocities: np.ndarray,
    output_path: str | Path,
    bpm: float | None = None,
    quantize: bool = False,
    quantize_resolution: str = "1/16",
) -> None:
    """Write drum hits to a MIDI file.

    Args:
        hits: Classified drum hits.
        velocities: MIDI velocity for each hit (1–127).
        output_path: Path for the output MIDI file.
        bpm: Tempo in BPM. Defaults to 120 if not provided.
        quantize: If True, snap onsets to the nearest grid point.
        quantize_resolution: Grid resolution ("1/4", "1/8", "1/16", "1/32").
    """
    tempo = bpm if bpm is not None else 120.0
    midi = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    drum_inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")

    # Build onset times, optionally quantized
    onset_times = np.array([h.time for h in hits])
    if quantize and len(onset_times) > 0:
        onset_times = _quantize_times(onset_times, tempo, quantize_resolution)

    for i, hit in enumerate(hits):
        pitch = DRUM_CLASS_MAP.get(hit.drum_class)
        if pitch is None:
            continue

        vel = int(np.clip(velocities[i], 1, 127))
        start = float(onset_times[i])
        end = start + DRUM_NOTE_DURATION

        note = pretty_midi.Note(
            velocity=vel,
            pitch=pitch,
            start=start,
            end=end,
        )
        drum_inst.notes.append(note)

    midi.instruments.append(drum_inst)
    midi.write(str(output_path))


def _quantize_times(
    times: np.ndarray,
    bpm: float,
    resolution: str,
) -> np.ndarray:
    """Snap onset times to the nearest grid point.

    Only snaps if the onset is within 50% of the grid spacing; otherwise
    keeps the original time to avoid false quantization.
    """
    if resolution not in QUANTIZE_RESOLUTIONS:
        raise ValueError(
            f"Unknown quantize resolution '{resolution}'. "
            f"Supported: {', '.join(QUANTIZE_RESOLUTIONS)}"
        )

    beat_duration = 60.0 / bpm
    grid_spacing = beat_duration * QUANTIZE_RESOLUTIONS[resolution]
    max_snap = grid_spacing * 0.5

    # Build grid covering the full time range
    max_time = np.max(times) + grid_spacing
    grid = np.arange(0, max_time + grid_spacing, grid_spacing)

    quantized = np.copy(times)
    for i, t in enumerate(times):
        nearest_idx = np.argmin(np.abs(grid - t))
        distance = abs(grid[nearest_idx] - t)
        if distance < max_snap:
            quantized[i] = grid[nearest_idx]

    return quantized
