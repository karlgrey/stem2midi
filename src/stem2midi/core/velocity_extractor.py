"""Extract MIDI velocity from onset amplitude."""

from __future__ import annotations

import numpy as np

from stem2midi.utils.constants import VELOCITY_CONFIG


def extract_velocity(
    audio: np.ndarray,
    sr: int,
    onset_times: np.ndarray,
    curve: str = VELOCITY_CONFIG["curve"],
    min_vel: int = VELOCITY_CONFIG["min_velocity"],
    max_vel: int = VELOCITY_CONFIG["max_velocity"],
) -> np.ndarray:
    """Map onset amplitudes to MIDI velocity values (1–127).

    Measures RMS energy in a 50ms window starting at each onset, then maps
    the normalized amplitude to the MIDI velocity range using the chosen curve.

    Args:
        audio: Full audio signal (mono, float32).
        sr: Sample rate.
        onset_times: Onset times in seconds.
        curve: Mapping curve — "linear", "logarithmic", or "exponential".
        min_vel: Minimum velocity value.
        max_vel: Maximum velocity value.

    Returns:
        Array of int velocities, shape (n_onsets,), in range [min_vel, max_vel].
    """
    if len(onset_times) == 0:
        return np.array([], dtype=np.int32)

    window_samples = int(sr * 0.05)  # 50ms window
    rms_values = np.zeros(len(onset_times), dtype=np.float32)

    for i, t in enumerate(onset_times):
        start = int(t * sr)
        end = min(start + window_samples, len(audio))
        if start >= len(audio) or end <= start:
            rms_values[i] = 0.0
            continue
        segment = audio[start:end]
        rms_values[i] = np.sqrt(np.mean(segment ** 2))

    return _map_to_velocity(rms_values, curve, min_vel, max_vel)


def normalize_velocity_per_class(
    velocities: np.ndarray,
    drum_classes: list[str],
    min_vel: int = VELOCITY_CONFIG["min_velocity"],
    max_vel: int = VELOCITY_CONFIG["max_velocity"],
    curve: str = VELOCITY_CONFIG["curve"],
) -> np.ndarray:
    """Re-normalize velocities within each drum class.

    HiHats are naturally quieter than kicks — this ensures each class uses
    the full velocity range independently, preserving relative dynamics
    within each class.

    Args:
        velocities: Raw velocity values from extract_velocity.
        drum_classes: Drum class label for each onset.
        min_vel: Minimum velocity.
        max_vel: Maximum velocity.
        curve: Mapping curve for re-normalization.

    Returns:
        Array of re-normalized int velocities.
    """
    if len(velocities) == 0:
        return velocities.copy()

    result = velocities.copy().astype(np.float32)
    unique_classes = set(drum_classes)

    for cls in unique_classes:
        mask = np.array([c == cls for c in drum_classes])
        class_vels = result[mask]

        if len(class_vels) <= 1:
            continue

        vel_min = class_vels.min()
        vel_max = class_vels.max()

        if vel_max == vel_min:
            # All same velocity — map to midpoint
            result[mask] = (min_vel + max_vel) / 2
            continue

        # Normalize to [0, 1] then re-map
        normalized = (class_vels - vel_min) / (vel_max - vel_min)
        result[mask] = _apply_curve(normalized, curve) * (max_vel - min_vel) + min_vel

    return np.clip(np.round(result), min_vel, max_vel).astype(np.int32)


def _map_to_velocity(
    rms_values: np.ndarray,
    curve: str,
    min_vel: int,
    max_vel: int,
) -> np.ndarray:
    """Map RMS values to MIDI velocity range."""
    rms_max = np.max(rms_values)
    if rms_max == 0:
        return np.full(len(rms_values), min_vel, dtype=np.int32)

    # Normalize to [0, 1]
    normalized = rms_values / rms_max

    # Apply curve
    mapped = _apply_curve(normalized, curve)

    # Scale to velocity range
    velocities = min_vel + mapped * (max_vel - min_vel)

    return np.clip(np.round(velocities), min_vel, max_vel).astype(np.int32)


def _apply_curve(normalized: np.ndarray, curve: str) -> np.ndarray:
    """Apply a mapping curve to normalized [0, 1] values."""
    if curve == "linear":
        return normalized
    elif curve == "logarithmic":
        # log(1 + x*9) / log(10) — boosts quiet values
        return np.log1p(normalized * 9) / np.log(10)
    elif curve == "exponential":
        # x^2 — emphasizes loud values
        return normalized ** 2
    else:
        raise ValueError(f"Unknown velocity curve: '{curve}'. Use 'linear', 'logarithmic', or 'exponential'.")
