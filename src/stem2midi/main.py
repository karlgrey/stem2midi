"""CLI entry point and main pipeline for stem2midi."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from stem2midi.core.audio_loader import load_audio
from stem2midi.core.drum_classifier import classify_hits
from stem2midi.core.midi_writer import write_drum_midi
from stem2midi.core.onset_detector import detect_onsets
from stem2midi.core.velocity_extractor import extract_velocity, normalize_velocity_per_class
from stem2midi.utils.constants import ONSET_CONFIG, VELOCITY_CONFIG

logger = logging.getLogger("stem2midi")


def run_drum_pipeline(
    input_path: str | Path,
    output_path: str | Path,
    *,
    method: str = ONSET_CONFIG["method"],
    threshold: float = ONSET_CONFIG["threshold"],
    min_gap_ms: float = ONSET_CONFIG["min_gap_ms"],
    bpm: float | None = None,
    quantize: bool = False,
    quantize_resolution: str = "1/16",
    velocity_curve: str = VELOCITY_CONFIG["curve"],
    verbose: bool = False,
) -> dict:
    """Run the full drum-to-MIDI pipeline.

    Returns:
        Stats dict with hit counts, velocities, timing info.
    """
    t_start = time.monotonic()

    # 1. Load audio
    if verbose:
        print(f"Loading {input_path}...")
    audio, sr = load_audio(input_path)
    if verbose:
        print(f"  {len(audio)/sr:.1f}s, {sr} Hz")

    # 2. Detect onsets
    if verbose:
        print(f"Detecting onsets (method={method}, threshold={threshold})...")
    onsets = detect_onsets(audio, sr, method=method, threshold=threshold, min_gap_ms=min_gap_ms)
    if verbose:
        print(f"  {len(onsets.times)} onsets detected")

    if len(onsets.times) == 0:
        print("No onsets detected. Try lowering --threshold.")
        write_drum_midi([], np.array([]), output_path, bpm=bpm)
        return {"hits_total": 0, "duration": time.monotonic() - t_start}

    # 3. Classify drum hits
    if verbose:
        print("Classifying drum hits...")
    hits = classify_hits(audio, sr, onsets.times, onsets.strengths)

    # 4. Extract velocity
    if verbose:
        print(f"Extracting velocity (curve={velocity_curve})...")
    velocities = extract_velocity(audio, sr, onsets.times, curve=velocity_curve)

    # 5. Per-class velocity normalization
    drum_classes = [h.drum_class for h in hits]
    velocities = normalize_velocity_per_class(
        velocities, drum_classes, curve=velocity_curve
    )

    # 6. Auto-detect BPM if quantize requested but no BPM given
    detected_bpm = None
    if quantize and bpm is None:
        import librosa
        tempo, _ = librosa.beat.beat_track(y=audio, sr=sr)
        detected_bpm = float(np.atleast_1d(tempo)[0])
        bpm = detected_bpm
        if verbose:
            print(f"  Auto-detected BPM: {detected_bpm:.1f}")

    # 7. Write MIDI
    if verbose:
        print(f"Writing MIDI to {output_path}...")
    write_drum_midi(
        hits, velocities, output_path,
        bpm=bpm, quantize=quantize, quantize_resolution=quantize_resolution,
    )

    elapsed = time.monotonic() - t_start

    # Collect stats
    class_counts = Counter(drum_classes)
    class_vels: dict[str, float] = {}
    for cls in class_counts:
        mask = [c == cls for c in drum_classes]
        class_vels[cls] = float(np.mean(velocities[mask]))

    stats = {
        "hits_total": len(hits),
        "hits_per_class": dict(class_counts),
        "avg_velocity_per_class": class_vels,
        "detected_bpm": detected_bpm,
        "duration": elapsed,
    }

    return stats


def _print_stats(stats: dict) -> None:
    """Print pipeline summary."""
    print(f"\n{'='*45}")
    print(f"  Hits total: {stats['hits_total']}")

    if stats.get("hits_per_class"):
        print(f"  Per class:")
        for cls, count in sorted(stats["hits_per_class"].items()):
            avg_vel = stats["avg_velocity_per_class"].get(cls, 0)
            print(f"    {cls:12s}  {count:4d} hits  (avg vel: {avg_vel:.0f})")

    if stats.get("detected_bpm"):
        print(f"  Detected BPM: {stats['detected_bpm']:.1f}")

    print(f"  Processing time: {stats['duration']:.2f}s")
    print(f"{'='*45}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stem2midi",
        description="Convert audio stems to MIDI files.",
    )
    parser.add_argument(
        "instrument",
        choices=["drums"],
        help="Instrument type (currently: drums)",
    )
    parser.add_argument(
        "input_file",
        help="Path to the audio stem (WAV, FLAC, MP3, OGG)",
    )
    parser.add_argument(
        "output_file",
        help="Path for the output MIDI file",
    )
    parser.add_argument(
        "--method",
        default=ONSET_CONFIG["method"],
        choices=["spectral_flux"],
        help="Onset detection method (default: spectral_flux)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=ONSET_CONFIG["threshold"],
        help="Onset strength threshold, 0.0–1.0 (default: %(default)s)",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=ONSET_CONFIG["min_gap_ms"],
        help="Minimum gap between onsets in ms (default: %(default)s)",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="BPM for quantization (auto-detect if not set)",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Quantize onsets to beat grid",
    )
    parser.add_argument(
        "--quantize-resolution",
        default="1/16",
        choices=["1/4", "1/8", "1/16", "1/32"],
        help="Quantization grid resolution (default: %(default)s)",
    )
    parser.add_argument(
        "--velocity-curve",
        default=VELOCITY_CONFIG["curve"],
        choices=["linear", "logarithmic", "exponential"],
        help="Velocity mapping curve (default: %(default)s)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verbose:
        logging.basicConfig(level=logging.INFO)

    try:
        stats = run_drum_pipeline(
            input_path=args.input_file,
            output_path=args.output_file,
            method=args.method,
            threshold=args.threshold,
            min_gap_ms=args.min_gap,
            bpm=args.bpm,
            quantize=args.quantize,
            quantize_resolution=args.quantize_resolution,
            velocity_curve=args.velocity_curve,
            verbose=args.verbose,
        )
        _print_stats(stats)
        return 0

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
