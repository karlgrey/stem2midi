"""Load and preprocess audio files for analysis."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from stem2midi.utils.constants import AUDIO_CONFIG

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


def load_audio(
    file_path: str | Path,
    sr: int = AUDIO_CONFIG["sample_rate"],
) -> tuple[np.ndarray, int]:
    """Load an audio file, convert to mono, resample, and peak-normalize.

    Args:
        file_path: Path to the audio file (WAV, FLAC, MP3, OGG).
        sr: Target sample rate.

    Returns:
        Tuple of (audio signal as float32 ndarray normalized to [-1, 1], sample rate).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{path.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    # Try soundfile first (fast, supports WAV/FLAC/OGG), fall back to librosa (MP3)
    try:
        audio, file_sr = sf.read(str(path), dtype="float32")
    except Exception:
        audio, file_sr = librosa.load(str(path), sr=None, mono=False)
        audio = audio.T  # librosa returns (channels, samples), sf returns (samples, channels)

    # Convert to mono if stereo/multi-channel
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    # Resample if needed
    if file_sr != sr:
        logger.info("Resampling from %d Hz to %d Hz", file_sr, sr)
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)

    # Peak-normalize to [-1.0, 1.0]
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    return audio, sr


def trim_silence(
    audio: np.ndarray,
    sr: int,
    threshold_db: float = -60,
) -> np.ndarray:
    """Trim silence from beginning and end of audio.

    Args:
        audio: Audio signal (mono, float32).
        sr: Sample rate.
        threshold_db: Silence threshold in dB below peak.

    Returns:
        Trimmed audio signal.
    """
    trimmed, _ = librosa.effects.trim(audio, top_db=abs(threshold_db))
    return trimmed
