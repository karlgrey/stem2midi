"""Onset detection for drum stems."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from stem2midi.utils.constants import AUDIO_CONFIG, ONSET_CONFIG


@dataclass
class OnsetResult:
    """Result of onset detection.

    Attributes:
        times: Onset times in seconds.
        strengths: Onset strengths (from onset envelope), useful for velocity mapping.
    """

    times: np.ndarray
    strengths: np.ndarray


def detect_onsets(
    audio: np.ndarray,
    sr: int,
    method: str = ONSET_CONFIG["method"],
    threshold: float = ONSET_CONFIG["threshold"],
    min_gap_ms: float = ONSET_CONFIG["min_gap_ms"],
    backtrack: bool = ONSET_CONFIG["backtrack"],
) -> OnsetResult:
    """Detect onset times in an audio signal.

    Args:
        audio: Mono audio signal (float32, normalized).
        sr: Sample rate.
        method: Detection method — currently "spectral_flux".
        threshold: Onset strength threshold for peak picking (0.0–1.0).
        min_gap_ms: Minimum gap between onsets in milliseconds.
        backtrack: If True, backtrack onsets to the nearest preceding energy minimum.

    Returns:
        OnsetResult with detected onset times and their strengths.
    """
    hop_length = AUDIO_CONFIG["hop_length"]

    # Compute onset strength envelope
    onset_env = librosa.onset.onset_strength(
        y=audio,
        sr=sr,
        hop_length=hop_length,
    )

    env_max = np.max(onset_env)
    if env_max == 0:
        return OnsetResult(times=np.array([]), strengths=np.array([]))

    # Normalize envelope to [0, 1] — use normalized envelope for peak picking
    # so that the threshold parameter (0–1) behaves consistently.
    onset_env_norm = onset_env / env_max

    # Peak picking on normalized envelope (without backtrack to avoid
    # librosa crash on empty events)
    wait_frames = max(1, int(min_gap_ms / 1000 * sr / hop_length))
    onset_frames = librosa.onset.onset_detect(
        y=audio,
        sr=sr,
        hop_length=hop_length,
        onset_envelope=onset_env_norm,
        backtrack=False,
        delta=threshold,
        wait=wait_frames,
    )

    if len(onset_frames) == 0:
        return OnsetResult(times=np.array([]), strengths=np.array([]))

    # Extract strengths before backtracking (backtrack moves frames to energy
    # minima, which would give near-zero strengths)
    onset_strengths = onset_env[onset_frames]

    # Apply backtracking separately (to nearest preceding energy minimum)
    if backtrack:
        onset_frames = librosa.onset.onset_backtrack(onset_frames, onset_env)

    # Convert frames to times
    onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=hop_length)

    # Apply min_gap filtering: if two onsets are closer than min_gap, keep the stronger one
    onset_times, onset_strengths = _filter_min_gap(onset_times, onset_strengths, min_gap_ms)

    return OnsetResult(times=onset_times, strengths=onset_strengths)


def _filter_min_gap(
    times: np.ndarray,
    strengths: np.ndarray,
    min_gap_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove onsets that are too close together, keeping the stronger one."""
    if len(times) <= 1:
        return times, strengths

    min_gap_sec = min_gap_ms / 1000.0
    keep = np.ones(len(times), dtype=bool)

    i = 0
    while i < len(times) - 1:
        if not keep[i]:
            i += 1
            continue

        j = i + 1
        while j < len(times) and (times[j] - times[i]) < min_gap_sec:
            # Keep the stronger onset
            if strengths[j] > strengths[i]:
                keep[i] = False
                i = j
            else:
                keep[j] = False
            j += 1
        i += 1

    return times[keep], strengths[keep]
