"""Tests for drum_classifier module."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from stem2midi.core.drum_classifier import (
    DrumHit,
    classify_hits,
    extract_features,
)

SR = 44100
TEST_DATA = Path(__file__).resolve().parent.parent / "test_data"


# ---------------------------------------------------------------------------
# Helpers: synthesize isolated drum-like signals for testing
# ---------------------------------------------------------------------------


def _synth_kick(sr: int = SR) -> np.ndarray:
    """Low-frequency sine sweep, similar to a kick drum."""
    n = int(sr * 0.1)
    freq = 150 * np.exp(-np.linspace(0, 3, n))
    phase = 2 * np.pi * np.cumsum(freq) / sr
    env = np.exp(-5 * np.linspace(0, 1, n))
    return (np.sin(phase) * env).astype(np.float32)


def _synth_snare(sr: int = SR) -> np.ndarray:
    """Broadband noise + mid sine, similar to a snare."""
    n = int(sr * 0.08)
    t = np.linspace(0, 0.08, n, endpoint=False)
    tone = 0.5 * np.sin(2 * np.pi * 200 * t)
    noise = 0.5 * np.random.default_rng(10).standard_normal(n)
    env = np.exp(-5 * np.linspace(0, 1, n))
    return ((tone + noise) * env).astype(np.float32)


def _synth_hihat(sr: int = SR) -> np.ndarray:
    """High-pass filtered noise, similar to a closed hihat."""
    n = int(sr * 0.03)
    noise = np.random.default_rng(11).standard_normal(n).astype(np.float32)
    sos = butter(4, 5000, btype="high", fs=sr, output="sos")
    filtered = sosfilt(sos, noise)
    env = np.exp(-8 * np.linspace(0, 1, n))
    return (filtered * env).astype(np.float32)


def _place_sound(sound: np.ndarray, time: float, duration: float, sr: int = SR) -> np.ndarray:
    """Place a sound at a given time in a buffer."""
    n = int(sr * duration)
    audio = np.zeros(n, dtype=np.float32)
    start = int(time * sr)
    end = min(start + len(sound), n)
    audio[start:end] = sound[: end - start]
    return audio


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestExtractFeatures:
    def test_feature_vector_shape(self):
        """Feature vector should have 20 elements."""
        segment = _synth_kick()
        features = extract_features(segment, SR)
        assert features.shape == (20,)
        assert features.dtype == np.float32

    def test_features_finite(self):
        """All features should be finite numbers."""
        for synth_fn in [_synth_kick, _synth_snare, _synth_hihat]:
            features = extract_features(synth_fn(), SR)
            assert np.all(np.isfinite(features)), f"Non-finite features in {synth_fn.__name__}"

    def test_short_segment(self):
        """Very short segment should still produce features (with padding)."""
        segment = np.random.default_rng(0).standard_normal(100).astype(np.float32)
        features = extract_features(segment, SR)
        assert features.shape == (20,)

    def test_kick_low_centroid(self):
        """Kick drum should have low spectral centroid."""
        features = extract_features(_synth_kick(), SR)
        centroid = features[0]
        assert centroid < 1000, f"Kick centroid too high: {centroid:.0f} Hz"

    def test_hihat_high_centroid(self):
        """Hi-hat should have high spectral centroid."""
        features = extract_features(_synth_hihat(), SR)
        centroid = features[0]
        assert centroid > 3000, f"HiHat centroid too low: {centroid:.0f} Hz"


class TestClassifyHits:
    def test_classify_kick(self):
        """Low-frequency signal should be classified as kick."""
        sound = _synth_kick()
        audio = _place_sound(sound, 0.5, 1.0)
        hits = classify_hits(audio, SR, np.array([0.5]))

        assert len(hits) == 1
        assert isinstance(hits[0], DrumHit)
        assert hits[0].drum_class == "kick"
        assert hits[0].confidence > 0.5

    def test_classify_snare(self):
        """Broadband signal should be classified as snare."""
        sound = _synth_snare()
        audio = _place_sound(sound, 0.5, 1.0)
        hits = classify_hits(audio, SR, np.array([0.5]))

        assert len(hits) == 1
        assert hits[0].drum_class == "snare"

    def test_classify_hihat(self):
        """High-frequency signal should be classified as closed_hh."""
        sound = _synth_hihat()
        audio = _place_sound(sound, 0.5, 1.0)
        hits = classify_hits(audio, SR, np.array([0.5]))

        assert len(hits) == 1
        assert hits[0].drum_class == "closed_hh"

    def test_multiple_hits(self):
        """Should classify multiple onsets."""
        duration = 3.0
        audio = np.zeros(int(SR * duration), dtype=np.float32)

        # Place kick at 0.5, snare at 1.0, hihat at 1.5
        for sound, t in [(_synth_kick(), 0.5), (_synth_snare(), 1.0), (_synth_hihat(), 1.5)]:
            start = int(t * SR)
            end = min(start + len(sound), len(audio))
            audio[start:end] = sound[: end - start]

        onset_times = np.array([0.5, 1.0, 1.5])
        hits = classify_hits(audio, SR, onset_times)

        assert len(hits) == 3
        assert hits[0].drum_class == "kick"
        assert hits[1].drum_class == "snare"
        assert hits[2].drum_class == "closed_hh"

    def test_empty_onsets(self):
        """No onsets should produce no hits."""
        audio = np.zeros(SR, dtype=np.float32)
        hits = classify_hits(audio, SR, np.array([]))
        assert hits == []

    def test_strengths_passed_through(self):
        """Onset strengths should be preserved in DrumHit."""
        sound = _synth_kick()
        audio = _place_sound(sound, 0.5, 1.0)
        strengths = np.array([0.75])
        hits = classify_hits(audio, SR, np.array([0.5]), onset_strengths=strengths)

        assert hits[0].strength == pytest.approx(0.75)


@pytest.mark.skipif(
    not (TEST_DATA / "simple_beat_120bpm.wav").exists(),
    reason="Test audio not generated.",
)
class TestAgainstGroundTruth:
    def test_simple_beat_classification(self):
        """Classify hits from simple_beat_120bpm and check accuracy.

        Uses unique onset times only (multiple drums can play at the same time;
        the classifier assigns one class per onset, so we check if it matches
        ANY ground truth class at that time, preferring the dominant instrument).

        Target: accuracy > 85%.
        """
        from collections import Counter, defaultdict

        from stem2midi.core.audio_loader import load_audio

        audio, sr = load_audio(TEST_DATA / "simple_beat_120bpm.wav")
        truth = json.loads((TEST_DATA / "simple_beat_120bpm_truth.json").read_text())

        # Group GT classes by time — multiple instruments can share a time
        gt_by_time: dict[float, list[str]] = defaultdict(list)
        for h in truth["hits"]:
            gt_by_time[h["time"]].append(h["class"])

        unique_times = sorted(gt_by_time.keys())
        onset_times = np.array(unique_times)

        hits = classify_hits(audio, sr, onset_times)
        assert len(hits) == len(unique_times)

        # A prediction is correct if it matches ANY GT class at that time
        correct = 0
        confusion = Counter()
        for hit, t in zip(hits, unique_times):
            gt_classes = gt_by_time[t]
            if hit.drum_class in gt_classes:
                correct += 1
            else:
                confusion[(tuple(gt_classes), hit.drum_class)] += 1

        accuracy = correct / len(unique_times)

        print(f"\n  Unique onsets: {len(unique_times)}, Correct: {correct}")
        print(f"  Accuracy: {accuracy:.1%}")
        if confusion:
            print(f"  Misclassifications: {dict(confusion)}")

        assert accuracy > 0.85, f"Accuracy too low: {accuracy:.1%}"
