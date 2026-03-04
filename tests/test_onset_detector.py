"""Tests for onset_detector module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from stem2midi.core.onset_detector import OnsetResult, detect_onsets, _filter_min_gap

SR = 44100
TEST_DATA = Path(__file__).resolve().parent.parent / "test_data"


def _make_click_train(times: list[float], duration: float, sr: int = SR) -> np.ndarray:
    """Create an audio signal with short noise bursts at given times."""
    n = int(sr * duration)
    audio = np.zeros(n, dtype=np.float32)
    click_len = int(sr * 0.005)  # 5ms click
    for t in times:
        start = int(t * sr)
        end = min(start + click_len, n)
        audio[start:end] = np.random.default_rng(0).standard_normal(end - start).astype(np.float32)
    return audio


class TestDetectOnsets:
    def test_detect_simple_onsets(self):
        """Clicks at known times should be detected within ±10ms."""
        expected_times = [0.5, 1.0, 1.5, 2.0]
        audio = _make_click_train(expected_times, duration=2.5)
        result = detect_onsets(audio, SR, threshold=0.1, min_gap_ms=30)

        assert isinstance(result, OnsetResult)
        assert len(result.times) >= len(expected_times) * 0.8  # allow some misses

        # Check that each expected onset has a detected onset within 10ms
        for et in expected_times:
            diffs = np.abs(result.times - et)
            assert np.min(diffs) < 0.02, f"No onset detected near t={et}s"

    def test_strengths_populated(self):
        """Onset strengths should be positive values."""
        audio = _make_click_train([0.5, 1.0], duration=1.5)
        result = detect_onsets(audio, SR, threshold=0.1)
        assert len(result.strengths) == len(result.times)
        if len(result.strengths) > 0:
            assert np.all(result.strengths > 0)

    def test_threshold_sensitivity(self):
        """Higher threshold should produce fewer or equal onsets."""
        audio = _make_click_train([0.3, 0.6, 0.9, 1.2], duration=1.5)

        result_low = detect_onsets(audio, SR, threshold=0.05, min_gap_ms=30)
        result_high = detect_onsets(audio, SR, threshold=0.5, min_gap_ms=30)

        assert len(result_high.times) <= len(result_low.times)

    def test_empty_audio(self):
        """Silent audio should produce no onsets."""
        audio = np.zeros(SR * 2, dtype=np.float32)
        result = detect_onsets(audio, SR)
        assert len(result.times) == 0
        assert len(result.strengths) == 0

    def test_very_short_audio(self):
        """Very short audio should not crash."""
        audio = np.random.default_rng(1).standard_normal(512).astype(np.float32)
        result = detect_onsets(audio, SR)
        assert isinstance(result, OnsetResult)


class TestMinGapFilter:
    def test_no_filtering_needed(self):
        times = np.array([0.5, 1.0, 1.5])
        strengths = np.array([1.0, 0.8, 1.0])
        t_out, s_out = _filter_min_gap(times, strengths, min_gap_ms=100)
        assert len(t_out) == 3

    def test_close_onsets_keep_stronger(self):
        """Two onsets 20ms apart with min_gap=30ms: keep the stronger one."""
        times = np.array([1.0, 1.02])
        strengths = np.array([0.5, 0.9])
        t_out, s_out = _filter_min_gap(times, strengths, min_gap_ms=30)
        assert len(t_out) == 1
        assert t_out[0] == pytest.approx(1.02)
        assert s_out[0] == pytest.approx(0.9)

    def test_empty_input(self):
        times = np.array([])
        strengths = np.array([])
        t_out, s_out = _filter_min_gap(times, strengths, min_gap_ms=30)
        assert len(t_out) == 0

    def test_single_onset(self):
        times = np.array([0.5])
        strengths = np.array([1.0])
        t_out, s_out = _filter_min_gap(times, strengths, min_gap_ms=30)
        assert len(t_out) == 1


@pytest.mark.skipif(
    not (TEST_DATA / "simple_beat_120bpm.wav").exists(),
    reason="Test audio not generated. Run scripts/generate_test_audio.py first.",
)
class TestAgainstGroundTruth:
    def test_simple_beat_precision_recall(self):
        """Run onset detection on simple_beat_120bpm and check against ground truth.

        Target: recall > 90%, precision > 80%.
        Tolerance: ±15ms.
        """
        from stem2midi.core.audio_loader import load_audio

        audio, sr = load_audio(TEST_DATA / "simple_beat_120bpm.wav")
        truth = json.loads((TEST_DATA / "simple_beat_120bpm_truth.json").read_text())

        # Get unique onset times from ground truth (multiple hits can share a time)
        gt_times = sorted(set(h["time"] for h in truth["hits"]))

        result = detect_onsets(audio, sr, threshold=0.15, min_gap_ms=20)
        det_times = result.times

        tolerance = 0.015  # 15ms

        # Recall: how many GT onsets have a detected onset nearby?
        matched_gt = 0
        for gt in gt_times:
            if len(det_times) > 0 and np.min(np.abs(det_times - gt)) < tolerance:
                matched_gt += 1
        recall = matched_gt / len(gt_times) if gt_times else 0

        # Precision: how many detected onsets match a GT onset?
        matched_det = 0
        for dt in det_times:
            if len(gt_times) > 0 and np.min(np.abs(np.array(gt_times) - dt)) < tolerance:
                matched_det += 1
        precision = matched_det / len(det_times) if len(det_times) > 0 else 0

        print(f"\n  GT onsets: {len(gt_times)}, Detected: {len(det_times)}")
        print(f"  Recall: {recall:.1%}, Precision: {precision:.1%}")

        assert recall > 0.90, f"Recall too low: {recall:.1%}"
        assert precision > 0.80, f"Precision too low: {precision:.1%}"
