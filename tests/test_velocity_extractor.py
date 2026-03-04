"""Tests for velocity_extractor module."""

from __future__ import annotations

import numpy as np
import pytest

from stem2midi.core.velocity_extractor import (
    extract_velocity,
    normalize_velocity_per_class,
)

SR = 44100


def _make_tone(time: float, amplitude: float, duration: float = 1.0) -> np.ndarray:
    """Create a buffer with a tone burst at a given time and amplitude."""
    n = int(SR * duration)
    audio = np.zeros(n, dtype=np.float32)
    burst_len = int(SR * 0.05)
    start = int(time * SR)
    end = min(start + burst_len, n)
    t = np.arange(end - start) / SR
    audio[start:end] = amplitude * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    return audio


class TestExtractVelocity:
    def test_loud_hit_high_velocity(self):
        """Loud signal should produce velocity > 100."""
        audio = _make_tone(0.1, amplitude=0.9, duration=0.5)
        vel = extract_velocity(audio, SR, np.array([0.1]), curve="linear")
        assert vel[0] > 100

    def test_quiet_hit_low_velocity(self):
        """Quiet signal relative to loud should produce lower velocity."""
        audio = np.zeros(SR, dtype=np.float32)
        # Loud at 0.1, quiet at 0.5
        loud_burst = int(SR * 0.05)
        t = np.arange(loud_burst) / SR
        burst = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        start_loud = int(0.1 * SR)
        audio[start_loud : start_loud + loud_burst] = 0.9 * burst
        start_quiet = int(0.5 * SR)
        audio[start_quiet : start_quiet + loud_burst] = 0.1 * burst

        vel = extract_velocity(audio, SR, np.array([0.1, 0.5]), curve="linear")
        assert vel[0] > vel[1]
        assert vel[1] < 60

    def test_velocity_range(self):
        """All velocities should be in [1, 127]."""
        audio = np.zeros(SR, dtype=np.float32)
        burst_len = int(SR * 0.05)
        t = np.arange(burst_len) / SR
        burst = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        for i, amp in enumerate([0.01, 0.1, 0.3, 0.6, 1.0]):
            start = int((0.1 + i * 0.15) * SR)
            audio[start : start + burst_len] = amp * burst

        onsets = np.array([0.1 + i * 0.15 for i in range(5)])
        for curve in ["linear", "logarithmic", "exponential"]:
            vel = extract_velocity(audio, SR, onsets, curve=curve)
            assert np.all(vel >= 1), f"Velocity below 1 with {curve}"
            assert np.all(vel <= 127), f"Velocity above 127 with {curve}"

    def test_relative_ordering(self):
        """Louder hits should always produce higher or equal velocity."""
        audio = np.zeros(SR, dtype=np.float32)
        burst_len = int(SR * 0.05)
        t = np.arange(burst_len) / SR
        burst = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        amplitudes = [0.1, 0.3, 0.6, 0.9]
        for i, amp in enumerate(amplitudes):
            start = int((0.1 + i * 0.15) * SR)
            audio[start : start + burst_len] = amp * burst

        onsets = np.array([0.1 + i * 0.15 for i in range(4)])
        for curve in ["linear", "logarithmic", "exponential"]:
            vel = extract_velocity(audio, SR, onsets, curve=curve)
            for j in range(len(vel) - 1):
                assert vel[j] <= vel[j + 1], (
                    f"Ordering violated with {curve}: vel[{j}]={vel[j]} > vel[{j+1}]={vel[j+1]}"
                )

    def test_logarithmic_boosts_quiet(self):
        """Logarithmic curve should give higher velocity to quiet hits than linear."""
        audio = np.zeros(SR, dtype=np.float32)
        burst_len = int(SR * 0.05)
        t_b = np.arange(burst_len) / SR
        burst = np.sin(2 * np.pi * 440 * t_b).astype(np.float32)
        # Loud + quiet
        audio[int(0.1 * SR) : int(0.1 * SR) + burst_len] = 0.9 * burst
        audio[int(0.5 * SR) : int(0.5 * SR) + burst_len] = 0.2 * burst

        onsets = np.array([0.1, 0.5])
        vel_lin = extract_velocity(audio, SR, onsets, curve="linear")
        vel_log = extract_velocity(audio, SR, onsets, curve="logarithmic")

        # Quiet hit (index 1) should have higher velocity with log curve
        assert vel_log[1] >= vel_lin[1]

    def test_empty_onsets(self):
        audio = np.zeros(SR, dtype=np.float32)
        vel = extract_velocity(audio, SR, np.array([]))
        assert len(vel) == 0

    def test_silent_audio(self):
        """Silent audio should produce minimum velocity."""
        audio = np.zeros(SR, dtype=np.float32)
        vel = extract_velocity(audio, SR, np.array([0.1, 0.3]))
        assert np.all(vel == 1)

    def test_invalid_curve(self):
        audio = _make_tone(0.1, 0.5)
        with pytest.raises(ValueError, match="Unknown velocity curve"):
            extract_velocity(audio, SR, np.array([0.1]), curve="invalid")


class TestNormalizeVelocityPerClass:
    def test_per_class_uses_full_range(self):
        """Each class should independently span the velocity range."""
        velocities = np.array([30, 90, 40, 100], dtype=np.int32)
        classes = ["kick", "kick", "closed_hh", "closed_hh"]

        result = normalize_velocity_per_class(velocities, classes, curve="linear")

        # Each class should have min_vel and max_vel
        kick_vels = result[[0, 1]]
        hh_vels = result[[2, 3]]
        assert min(kick_vels) == 1
        assert max(kick_vels) == 127
        assert min(hh_vels) == 1
        assert max(hh_vels) == 127

    def test_preserves_relative_order(self):
        """Within each class, louder should still be louder."""
        velocities = np.array([30, 60, 90, 20, 50, 80], dtype=np.int32)
        classes = ["kick", "kick", "kick", "snare", "snare", "snare"]

        result = normalize_velocity_per_class(velocities, classes, curve="linear")

        assert result[0] < result[1] < result[2]
        assert result[3] < result[4] < result[5]

    def test_single_hit_per_class(self):
        """Single hit in a class should not crash."""
        velocities = np.array([80], dtype=np.int32)
        classes = ["kick"]
        result = normalize_velocity_per_class(velocities, classes)
        assert len(result) == 1
        assert 1 <= result[0] <= 127

    def test_empty(self):
        velocities = np.array([], dtype=np.int32)
        result = normalize_velocity_per_class(velocities, [])
        assert len(result) == 0
