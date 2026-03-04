"""General MIDI Drum Map and configuration constants."""

# Drum classes -> GM MIDI note numbers (Channel 10)
DRUM_CLASS_MAP = {
    "kick": 36,        # C1  — Bass Drum 1
    "snare": 38,       # D1  — Acoustic Snare
    "closed_hh": 42,   # F#1 — Closed Hi-Hat
    "open_hh": 46,     # A#1 — Open Hi-Hat
    "tom_high": 48,    # C2  — Hi Mid Tom
    "tom_mid": 47,     # B1  — Low Mid Tom
    "tom_low": 45,     # A1  — Low Tom
    "crash": 49,       # C#2 — Crash Cymbal 1
    "ride": 51,        # D#2 — Ride Cymbal 1
}

NUM_DRUM_CLASSES = len(DRUM_CLASS_MAP)
DRUM_CLASSES = list(DRUM_CLASS_MAP.keys())

# Feature extraction config
AUDIO_CONFIG = {
    "sample_rate": 44100,
    "hop_length": 512,
    "n_fft": 2048,
    "n_mels": 128,
}

# Onset detection config
ONSET_CONFIG = {
    "method": "spectral_flux",
    "threshold": 0.3,
    "min_gap_ms": 30,
    "backtrack": True,
}

# Velocity mapping config
VELOCITY_CONFIG = {
    "min_velocity": 1,
    "max_velocity": 127,
    "curve": "logarithmic",
}
