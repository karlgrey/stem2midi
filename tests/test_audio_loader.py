"""Tests for audio_loader module."""

import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stem2midi.core.audio_loader import load_audio, trim_silence


@pytest.fixture
def mono_wav(tmp_path):
    """Create a mono WAV file at 44100 Hz."""
    sr = 44100
    duration = 0.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    audio = 0.8 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "mono.wav"
    sf.write(str(path), audio, sr)
    return path, sr, len(audio)


@pytest.fixture
def stereo_wav(tmp_path):
    """Create a stereo WAV file at 44100 Hz."""
    sr = 44100
    duration = 0.5
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
    left = 0.8 * np.sin(2 * np.pi * 440 * t)
    right = 0.6 * np.sin(2 * np.pi * 880 * t)
    stereo = np.column_stack([left, right])
    path = tmp_path / "stereo.wav"
    sf.write(str(path), stereo, sr)
    return path, sr, n_samples


@pytest.fixture
def wav_different_sr(tmp_path):
    """Create a mono WAV file at 22050 Hz."""
    sr = 22050
    duration = 0.5
    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False, dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "low_sr.wav"
    sf.write(str(path), audio, sr)
    return path, sr


class TestLoadAudio:
    def test_load_mono(self, mono_wav):
        path, sr, n_samples = mono_wav
        audio, out_sr = load_audio(path)
        assert out_sr == 44100
        assert audio.ndim == 1
        assert audio.dtype == np.float32
        assert len(audio) == n_samples

    def test_load_stereo_to_mono(self, stereo_wav):
        path, sr, n_samples = stereo_wav
        audio, out_sr = load_audio(path)
        assert audio.ndim == 1
        assert len(audio) == n_samples

    def test_peak_normalized(self, mono_wav):
        path, _, _ = mono_wav
        audio, _ = load_audio(path)
        assert np.max(np.abs(audio)) == pytest.approx(1.0, abs=1e-6)

    def test_resample(self, wav_different_sr):
        path, original_sr = wav_different_sr
        target_sr = 44100
        audio, out_sr = load_audio(path, sr=target_sr)
        assert out_sr == target_sr
        # Resampled length should be roughly double (22050 -> 44100)
        expected_samples = int(0.5 * target_sr)
        assert abs(len(audio) - expected_samples) <= 1

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_audio("/nonexistent/file.wav")

    def test_unsupported_format(self, tmp_path):
        path = tmp_path / "test.txt"
        path.write_text("not audio")
        with pytest.raises(ValueError, match="Unsupported format"):
            load_audio(path)

    def test_custom_sample_rate(self, mono_wav):
        path, _, _ = mono_wav
        audio, out_sr = load_audio(path, sr=22050)
        assert out_sr == 22050
        expected_samples = int(0.5 * 22050)
        assert abs(len(audio) - expected_samples) <= 1

    def test_silent_audio(self, tmp_path):
        sr = 44100
        audio = np.zeros(sr, dtype=np.float32)
        path = tmp_path / "silence.wav"
        sf.write(str(path), audio, sr)
        loaded, _ = load_audio(path)
        # Silent audio should remain all zeros (no division by zero)
        assert np.max(np.abs(loaded)) == 0.0

    def test_flac_format(self, tmp_path):
        sr = 44100
        t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
        audio = 0.5 * np.sin(2 * np.pi * 440 * t)
        path = tmp_path / "test.flac"
        sf.write(str(path), audio, sr)
        loaded, out_sr = load_audio(path)
        assert out_sr == sr
        assert loaded.ndim == 1


class TestTrimSilence:
    def test_trim_leading_trailing_silence(self):
        sr = 44100
        silence = np.zeros(sr, dtype=np.float32)
        t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
        tone = 0.8 * np.sin(2 * np.pi * 440 * t)
        audio = np.concatenate([silence, tone, silence])

        trimmed = trim_silence(audio, sr, threshold_db=-60)
        # Trimmed should be shorter than original
        assert len(trimmed) < len(audio)
        # Trimmed should be roughly the length of the tone (±50ms frame tolerance)
        assert len(trimmed) == pytest.approx(len(tone), abs=sr * 0.05)

    def test_no_silence_to_trim(self):
        sr = 44100
        t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
        audio = 0.8 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

        trimmed = trim_silence(audio, sr)
        assert len(trimmed) == pytest.approx(len(audio), abs=sr * 0.01)
