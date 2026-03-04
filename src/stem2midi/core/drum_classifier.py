"""Drum hit classification from audio segments."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from stem2midi.utils.constants import AUDIO_CONFIG, DRUM_CLASSES


@dataclass
class DrumHit:
    """A single classified drum hit.

    Attributes:
        time: Onset time in seconds.
        drum_class: Predicted class (e.g. "kick", "snare", "closed_hh").
        confidence: Classification confidence (0.0–1.0).
        strength: Raw onset strength from detection.
    """

    time: float
    drum_class: str
    confidence: float
    strength: float


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

# Segment duration for feature extraction (seconds)
SEGMENT_DURATION = 0.15  # 150ms — long enough for crashes/rides


def extract_features(segment: np.ndarray, sr: int) -> np.ndarray:
    """Extract audio features from an onset segment.

    Features (20 total):
        - Spectral centroid (mean)
        - Spectral bandwidth (mean)
        - Spectral rolloff (mean)
        - Spectral flatness (mean)
        - RMS energy (mean)
        - Zero crossing rate (mean)
        - 13 MFCCs (mean)
        - Duration-weighted energy ratio (early vs late energy)

    Args:
        segment: Audio segment (mono, float32).
        sr: Sample rate.

    Returns:
        Feature vector of shape (20,).
    """
    n_fft = min(AUDIO_CONFIG["n_fft"], len(segment))
    hop = min(AUDIO_CONFIG["hop_length"], n_fft // 2)

    if len(segment) < n_fft:
        segment = np.pad(segment, (0, n_fft - len(segment)))

    centroid = librosa.feature.spectral_centroid(
        y=segment, sr=sr, n_fft=n_fft, hop_length=hop
    )
    bandwidth = librosa.feature.spectral_bandwidth(
        y=segment, sr=sr, n_fft=n_fft, hop_length=hop
    )
    rolloff = librosa.feature.spectral_rolloff(
        y=segment, sr=sr, n_fft=n_fft, hop_length=hop
    )
    flatness = librosa.feature.spectral_flatness(
        y=segment, n_fft=n_fft, hop_length=hop
    )
    rms = librosa.feature.rms(y=segment, hop_length=hop)
    zcr = librosa.feature.zero_crossing_rate(y=segment, hop_length=hop)
    mfccs = librosa.feature.mfcc(
        y=segment, sr=sr, n_mfcc=13, n_fft=n_fft, hop_length=hop
    )

    # Energy ratio: first 30ms vs rest (distinguishes short transients from sustained)
    split_sample = int(sr * 0.03)
    if split_sample > 0 and split_sample < len(segment):
        early_rms = np.sqrt(np.mean(segment[:split_sample] ** 2))
        late_rms = np.sqrt(np.mean(segment[split_sample:] ** 2))
        energy_ratio = early_rms / (late_rms + 1e-10)
    else:
        energy_ratio = 1.0

    features = np.array(
        [
            np.mean(centroid),
            np.mean(bandwidth),
            np.mean(rolloff),
            np.mean(flatness),
            np.mean(rms),
            np.mean(zcr),
        ]
        + [np.mean(mfccs[i]) for i in range(13)]
        + [energy_ratio],
        dtype=np.float32,
    )

    return features


# ---------------------------------------------------------------------------
# Heuristic classifier
# ---------------------------------------------------------------------------


def _classify_heuristic(features: np.ndarray) -> tuple[str, float]:
    """Rule-based drum classification using spectral features.

    Decision tree tuned on synthetic drum feature distributions:
        - ZCR: strongest kick discriminator (kick ~0.001 vs snare ~0.19)
        - Energy ratio: very high = extremely short transient (closed hh)
        - Spectral centroid + flatness: separate snare/cymbals/toms
        - Bandwidth: narrow = tonal, wide = noisy

    Returns:
        (drum_class, confidence)
    """
    centroid = features[0]
    bandwidth = features[1]
    flatness = features[3]
    zcr = features[5]
    energy_ratio = features[19]  # last feature

    # Extremely short transient (all energy in first 30ms) -> closed hihat
    if energy_ratio > 50:
        return ("closed_hh", 0.80)

    # Very low ZCR -> tonal/low-frequency -> kick or toms
    if zcr < 0.03:
        if centroid < 3000:
            return ("kick", 0.85)
        if centroid < 4000:
            return ("tom_low", 0.60)
        if centroid < 5500:
            return ("tom_mid", 0.55)
        return ("tom_high", 0.55)

    # High centroid region (> 5000 Hz)
    if centroid > 5000:
        # High ZCR + high flatness -> snare (noisy broadband)
        if zcr > 0.15 and flatness > 0.4:
            return ("snare", 0.75)
        if energy_ratio > 5:
            return ("closed_hh", 0.70)
        if energy_ratio > 2:
            return ("open_hh", 0.65)
        if bandwidth > 3000:
            return ("crash", 0.60)
        return ("ride", 0.60)

    # Mid-range (1500–5000 Hz)
    if flatness > 0.3 and zcr > 0.1:
        return ("snare", 0.70)

    if energy_ratio > 5:
        return ("closed_hh", 0.60)

    if centroid < 2500:
        return ("tom_low", 0.50)
    if centroid < 3500:
        return ("tom_mid", 0.50)

    return ("open_hh", 0.50)


# ---------------------------------------------------------------------------
# Main classification interface
# ---------------------------------------------------------------------------


def classify_hits(
    audio: np.ndarray,
    sr: int,
    onset_times: np.ndarray,
    onset_strengths: np.ndarray | None = None,
    model=None,
) -> list[DrumHit]:
    """Classify each detected onset as a drum class.

    Args:
        audio: Full audio signal (mono, float32).
        sr: Sample rate.
        onset_times: Array of onset times in seconds.
        onset_strengths: Optional array of onset strengths (from detection).
        model: Optional trained classifier (sklearn-compatible with predict/predict_proba).
            If None, uses heuristic classification.

    Returns:
        List of DrumHit objects, one per onset.
    """
    if onset_strengths is None:
        onset_strengths = np.ones(len(onset_times))

    segment_samples = int(sr * SEGMENT_DURATION)
    hits: list[DrumHit] = []

    # Extract features for all onsets
    all_features = []
    for onset_time in onset_times:
        start = int(onset_time * sr)
        end = min(start + segment_samples, len(audio))
        segment = audio[start:end]

        if len(segment) < int(sr * 0.005):
            # Segment too short, skip
            continue

        features = extract_features(segment, sr)
        all_features.append(features)

    if not all_features:
        return hits

    feature_matrix = np.array(all_features)

    if model is not None and hasattr(model, "predict"):
        # ML-based classification
        predictions = model.predict(feature_matrix)
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(feature_matrix)
            confidences = np.max(probas, axis=1)
        else:
            confidences = np.full(len(predictions), 0.7)

        for i, (pred, conf) in enumerate(zip(predictions, confidences)):
            hits.append(
                DrumHit(
                    time=float(onset_times[i]),
                    drum_class=pred,
                    confidence=float(conf),
                    strength=float(onset_strengths[i]),
                )
            )
    else:
        # Heuristic classification
        for i, features in enumerate(all_features):
            drum_class, confidence = _classify_heuristic(features)
            hits.append(
                DrumHit(
                    time=float(onset_times[i]),
                    drum_class=drum_class,
                    confidence=confidence,
                    strength=float(onset_strengths[i]),
                )
            )

    return hits
