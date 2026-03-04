#!/usr/bin/env python3
"""Generate synthetic drum stems with known ground truth for testing.

Each drum sound is synthesized from scratch using scipy/numpy:
  - Kick:      sine sweep 150->50 Hz, 100ms, exponential decay
  - Snare:     noise burst + 200 Hz sine, 80ms
  - Closed HH: highpass-filtered noise, 30ms
  - Open HH:   highpass-filtered noise, 150ms, slower decay
  - Crash:     broadband noise, 500ms, slow decay
  - Ride:      highpass noise + mid sine, 300ms
  - Tom High:  sine sweep 300->200 Hz, 150ms
  - Tom Mid:   sine sweep 200->130 Hz, 150ms
  - Tom Low:   sine sweep 130->80 Hz, 150ms

Output:
  test_data/
    simple_beat_120bpm.wav + _truth.json
    complex_beat_140bpm.wav + _truth.json
    ghost_notes_90bpm.wav + _truth.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 44100


# ---------------------------------------------------------------------------
# Synthetic drum sound generators
# ---------------------------------------------------------------------------

def _envelope(n_samples: int, attack_ms: float = 1, decay_curve: float = 5.0) -> np.ndarray:
    """Exponential decay envelope with short attack."""
    env = np.exp(-decay_curve * np.linspace(0, 1, n_samples))
    attack_samples = max(1, int(SR * attack_ms / 1000))
    if attack_samples < n_samples:
        env[:attack_samples] = np.linspace(0, 1, attack_samples) * env[attack_samples - 1]
    return env.astype(np.float32)


def synth_kick(duration_ms: float = 100, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n, endpoint=False)
    # Pitch sweep from 150 Hz down to 50 Hz
    freq = 150 * np.exp(-np.linspace(0, 3, n))  # sweeps to ~50 Hz
    phase = 2 * np.pi * np.cumsum(freq) / SR
    signal = np.sin(phase) * _envelope(n, decay_curve=4.0)
    return (signal * amplitude).astype(np.float32)


def synth_snare(duration_ms: float = 80, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n, endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 200 * t)
    noise = 0.5 * np.random.default_rng(42).standard_normal(n)
    signal = (tone + noise) * _envelope(n, decay_curve=5.0)
    return (signal * amplitude).astype(np.float32)


def synth_closed_hh(duration_ms: float = 30, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    noise = np.random.default_rng(43).standard_normal(n).astype(np.float32)
    # Highpass filter at 5000 Hz
    sos = butter(4, 5000, btype="high", fs=SR, output="sos")
    signal = sosfilt(sos, noise) * _envelope(n, decay_curve=8.0)
    return (signal * amplitude).astype(np.float32)


def synth_open_hh(duration_ms: float = 150, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    noise = np.random.default_rng(44).standard_normal(n).astype(np.float32)
    sos = butter(4, 4000, btype="high", fs=SR, output="sos")
    signal = sosfilt(sos, noise) * _envelope(n, decay_curve=3.0)
    return (signal * amplitude).astype(np.float32)


def synth_crash(duration_ms: float = 500, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    noise = np.random.default_rng(45).standard_normal(n).astype(np.float32)
    sos = butter(4, 3000, btype="high", fs=SR, output="sos")
    signal = sosfilt(sos, noise) * _envelope(n, decay_curve=2.0)
    return (signal * amplitude).astype(np.float32)


def synth_ride(duration_ms: float = 300, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, n, endpoint=False)
    noise = np.random.default_rng(46).standard_normal(n).astype(np.float32)
    sos = butter(4, 4000, btype="high", fs=SR, output="sos")
    tone = 0.3 * np.sin(2 * np.pi * 3000 * t)
    signal = (sosfilt(sos, noise) * 0.7 + tone) * _envelope(n, decay_curve=2.5)
    return (signal * amplitude).astype(np.float32)


def _synth_tom(freq_start: float, freq_end: float, duration_ms: float = 150, amplitude: float = 1.0) -> np.ndarray:
    n = int(SR * duration_ms / 1000)
    freq = freq_start * np.exp(-np.linspace(0, np.log(freq_start / freq_end), n))
    phase = 2 * np.pi * np.cumsum(freq) / SR
    signal = np.sin(phase) * _envelope(n, decay_curve=3.5)
    return (signal * amplitude).astype(np.float32)


def synth_tom_high(duration_ms: float = 150, amplitude: float = 1.0) -> np.ndarray:
    return _synth_tom(300, 200, duration_ms, amplitude)


def synth_tom_mid(duration_ms: float = 150, amplitude: float = 1.0) -> np.ndarray:
    return _synth_tom(200, 130, duration_ms, amplitude)


def synth_tom_low(duration_ms: float = 150, amplitude: float = 1.0) -> np.ndarray:
    return _synth_tom(130, 80, duration_ms, amplitude)


SYNTH_MAP = {
    "kick": synth_kick,
    "snare": synth_snare,
    "closed_hh": synth_closed_hh,
    "open_hh": synth_open_hh,
    "crash": synth_crash,
    "ride": synth_ride,
    "tom_high": synth_tom_high,
    "tom_mid": synth_tom_mid,
    "tom_low": synth_tom_low,
}


# ---------------------------------------------------------------------------
# Mix hits into an audio buffer
# ---------------------------------------------------------------------------

def mix_hits(hits: list[dict], duration_sec: float) -> np.ndarray:
    """Mix a list of hits into a single audio buffer.

    Each hit dict: {"time": float, "class": str, "amplitude": float}
    """
    n_samples = int(SR * duration_sec)
    audio = np.zeros(n_samples, dtype=np.float32)

    for hit in hits:
        synth_fn = SYNTH_MAP[hit["class"]]
        sound = synth_fn(amplitude=hit["amplitude"])
        start = int(hit["time"] * SR)
        end = min(start + len(sound), n_samples)
        if start < n_samples:
            audio[start:end] += sound[: end - start]

    # Normalize to prevent clipping
    peak = np.max(np.abs(audio))
    if peak > 1.0:
        audio /= peak

    return audio


def save_stem(audio: np.ndarray, hits: list[dict], name: str, output_dir: Path) -> None:
    """Save WAV file and ground truth JSON."""
    wav_path = output_dir / f"{name}.wav"
    json_path = output_dir / f"{name}_truth.json"

    sf.write(str(wav_path), audio, SR)

    truth = {
        "sample_rate": SR,
        "hits": [
            {
                "time": h["time"],
                "class": h["class"],
                "amplitude": h["amplitude"],
            }
            for h in hits
        ],
    }
    json_path.write_text(json.dumps(truth, indent=2))
    print(f"  {wav_path.name} ({len(hits)} hits, {len(audio)/SR:.1f}s)")


# ---------------------------------------------------------------------------
# Beat patterns
# ---------------------------------------------------------------------------

def generate_simple_beat_120bpm() -> tuple[list[dict], float]:
    """4/4 beat at 120 BPM, 8 bars.

    Kick:   beats 1, 3
    Snare:  beats 2, 4
    HiHat:  eighth notes (closed)
    """
    bpm = 120
    beat_dur = 60.0 / bpm           # 0.5s per beat
    eighth = beat_dur / 2            # 0.25s
    bars = 8
    total_beats = bars * 4
    duration = total_beats * beat_dur + 1.0  # 1s tail

    hits = []
    for bar in range(bars):
        bar_start = bar * 4 * beat_dur
        for beat in range(4):
            t = bar_start + beat * beat_dur

            # Kick on 1, 3
            if beat in (0, 2):
                hits.append({"time": t, "class": "kick", "amplitude": 0.9})

            # Snare on 2, 4
            if beat in (1, 3):
                hits.append({"time": t, "class": "snare", "amplitude": 0.85})

            # Closed HH on every eighth note
            hits.append({"time": t, "class": "closed_hh", "amplitude": 0.6})
            hits.append({"time": t + eighth, "class": "closed_hh", "amplitude": 0.4})

    return hits, duration


def generate_complex_beat_140bpm() -> tuple[list[dict], float]:
    """More varied pattern at 140 BPM, 4 bars.

    Kick:     1, 2-and, 3
    Snare:    2, 4
    HiHat:    sixteenth notes (alternating closed/open on beat 4)
    Tom fill: bar 4 beats 3-4
    Crash:    bar 1 beat 1
    Ride:     bars 2-3 quarter notes
    """
    bpm = 140
    beat_dur = 60.0 / bpm
    sixteenth = beat_dur / 4
    bars = 4
    duration = bars * 4 * beat_dur + 1.0

    hits = []

    # Crash on bar 1 beat 1
    hits.append({"time": 0.0, "class": "crash", "amplitude": 0.95})

    for bar in range(bars):
        bar_start = bar * 4 * beat_dur

        for beat in range(4):
            t = bar_start + beat * beat_dur

            # Tom fill in bar 4, beats 3-4
            if bar == 3 and beat == 2:
                hits.append({"time": t, "class": "tom_high", "amplitude": 0.8})
                hits.append({"time": t + sixteenth * 2, "class": "tom_mid", "amplitude": 0.75})
                continue
            if bar == 3 and beat == 3:
                hits.append({"time": t, "class": "tom_mid", "amplitude": 0.7})
                hits.append({"time": t + sixteenth * 2, "class": "tom_low", "amplitude": 0.8})
                continue

            # Kick pattern
            if beat == 0:
                hits.append({"time": t, "class": "kick", "amplitude": 0.9})
            if beat == 1:
                hits.append({"time": t + sixteenth * 2, "class": "kick", "amplitude": 0.7})  # 2-and
            if beat == 2:
                hits.append({"time": t, "class": "kick", "amplitude": 0.85})

            # Snare on 2, 4
            if beat in (1, 3):
                hits.append({"time": t, "class": "snare", "amplitude": 0.85})

            # HiHat sixteenth notes (bars 1, 4) or ride quarters (bars 2, 3)
            if bar in (1, 2):
                hits.append({"time": t, "class": "ride", "amplitude": 0.6})
            else:
                for s in range(4):
                    hh_time = t + s * sixteenth
                    # Open HH on beat 4 upbeats
                    if beat == 3 and s in (1, 3):
                        hits.append({"time": hh_time, "class": "open_hh", "amplitude": 0.5})
                    else:
                        amp = 0.55 if s in (0, 2) else 0.35
                        hits.append({"time": hh_time, "class": "closed_hh", "amplitude": amp})

    return hits, duration


def generate_ghost_notes_90bpm() -> tuple[list[dict], float]:
    """Pattern with ghost notes at 90 BPM, 4 bars.

    Kick:   beats 1, 3 (loud) + beat 2-and (ghost)
    Snare:  beats 2, 4 (loud) + ghost notes between
    HiHat:  eighth notes
    """
    bpm = 90
    beat_dur = 60.0 / bpm
    eighth = beat_dur / 2
    sixteenth = beat_dur / 4
    bars = 4
    duration = bars * 4 * beat_dur + 1.0

    hits = []
    for bar in range(bars):
        bar_start = bar * 4 * beat_dur

        for beat in range(4):
            t = bar_start + beat * beat_dur

            # Kick on 1, 3 (loud)
            if beat in (0, 2):
                hits.append({"time": t, "class": "kick", "amplitude": 0.9})

            # Ghost kick on 2-and
            if beat == 1:
                hits.append({"time": t + eighth, "class": "kick", "amplitude": 0.25})

            # Snare on 2, 4 (loud)
            if beat in (1, 3):
                hits.append({"time": t, "class": "snare", "amplitude": 0.85})

            # Ghost snare before beat 2 and before beat 4
            if beat in (0, 2):
                hits.append({"time": t + sixteenth * 3, "class": "snare", "amplitude": 0.2})

            # Closed HH eighth notes
            hits.append({"time": t, "class": "closed_hh", "amplitude": 0.5})
            hits.append({"time": t + eighth, "class": "closed_hh", "amplitude": 0.3})

    return hits, duration


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    output_dir = Path(__file__).resolve().parent.parent / "test_data"
    output_dir.mkdir(exist_ok=True)
    print(f"Generating test audio in {output_dir}/\n")

    patterns = [
        ("simple_beat_120bpm", generate_simple_beat_120bpm),
        ("complex_beat_140bpm", generate_complex_beat_140bpm),
        ("ghost_notes_90bpm", generate_ghost_notes_90bpm),
    ]

    for name, gen_fn in patterns:
        hits, duration = gen_fn()
        audio = mix_hits(hits, duration)
        save_stem(audio, hits, name, output_dir)

    print(f"\nDone. {len(patterns)} stems generated.")


if __name__ == "__main__":
    main()
