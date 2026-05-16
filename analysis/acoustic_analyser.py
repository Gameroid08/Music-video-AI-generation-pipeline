from __future__ import annotations

import os
from typing import List, Optional, Tuple

import numpy as np

from core.schemas import AcousticContext


# Krumhansl–Schmuckler pitch-class profiles (1990)
# Correlating the mean chroma vector against these templates at all 12 rotations
# identifies both the tonic key and whether the music is major or minor.
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                       2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                       2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_KEY_NAMES = ["C", "C#", "D", "D#", "E", "F",
              "F#", "G", "G#", "A", "A#", "B"]


def _detect_mode(y: np.ndarray, sr: int) -> Tuple[str, str]:
    """
    Estimate musical key and mode from a chromagram.

    Computes the Pearson correlation between the mean chroma vector and the
    Krumhansl-Schmuckler major and minor templates at all 12 pitch-class
    rotations.  The rotation with the highest correlation determines the tonic;
    whichever template (major or minor) wins determines the mode.

    Returns
    -------
    (key_name, mode)  where mode is "major" or "minor".
    """
    import librosa

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    mean_chroma = np.mean(chroma, axis=1)

    best_major, best_minor = -np.inf, -np.inf
    best_major_key, best_minor_key = 0, 0

    for i in range(12):
        rotated = np.roll(mean_chroma, -i)
        r_maj = float(np.corrcoef(rotated, _KS_MAJOR)[0, 1])
        r_min = float(np.corrcoef(rotated, _KS_MINOR)[0, 1])
        if r_maj > best_major:
            best_major, best_major_key = r_maj, i
        if r_min > best_minor:
            best_minor, best_minor_key = r_min, i

    if best_major >= best_minor:
        return _KEY_NAMES[best_major_key], "major"
    return _KEY_NAMES[best_minor_key], "minor"


def _classify_energy(rms_mean: float, rms_std: float) -> Tuple[str, str]:
    """
    Map RMS mean → energy_level, RMS std/mean ratio → energy_dynamic.

    Thresholds are calibrated for librosa's default normalisation range
    (peak amplitude ≈ 0.25–0.6 for a well-mastered track).

    Returns
    -------
    (energy_level, energy_dynamic)
      energy_level  : "low" | "medium" | "high"
      energy_dynamic: "consistent" | "building" | "volatile"
    """
    if rms_mean < 0.05:
        energy_level = "low"
    elif rms_mean < 0.18:
        energy_level = "medium"
    else:
        energy_level = "high"

    # std / mean ratio: low → steady drone, high → verse/chorus contrast
    ratio = rms_std / rms_mean if rms_mean > 0 else 0.0
    if ratio < 0.25:
        energy_dynamic = "consistent"
    elif ratio < 0.55:
        energy_dynamic = "building"
    else:
        energy_dynamic = "volatile"

    return energy_level, energy_dynamic


def _classify_brightness(centroid_mean_hz: float) -> str:
    """
    Map mean spectral centroid (Hz) → timbral brightness label.

    Reference ranges for typical acoustic / pop music at 22 050 Hz:
      < 1 500 Hz  →  warm  (bass-heavy, mellow, dark)
      1 500–3 500 →  balanced
      > 3 500 Hz  →  bright (treble-heavy, sparkly, cutting)
    """
    if centroid_mean_hz < 1500:
        return "warm"
    if centroid_mean_hz < 3500:
        return "balanced"
    return "bright"


def _classify_onset_density(onset_count: int, duration_s: float) -> str:
    """
    Map onset rate (onsets per second) → rhythmic busyness label.

    < 2 /s   → sparse   (spacious, slow, open)
    2–6 /s   → moderate
    > 6 /s   → dense    (busy, percussive, complex)
    """
    if duration_s <= 0:
        return "moderate"
    rate = onset_count / duration_s
    if rate < 2.0:
        return "sparse"
    if rate < 6.0:
        return "moderate"
    return "dense"


def _tempo_label(bpm: float) -> str:
    if bpm < 60:
        return "very_slow"
    if bpm < 90:
        return "slow"
    if bpm < 120:
        return "moderate"
    if bpm < 150:
        return "fast"
    return "very_fast"


# Visual descriptor lookup tables
# All keyed by (mode, brightness, energy_level) so each combination of musical
# character produces a coherent and distinct visual treatment.

_PALETTE_MAP: dict[tuple, list] = {
    ("minor", "warm",     "low"):    ["deep blue", "charcoal", "muted silver"],
    ("minor", "warm",     "medium"): ["dark indigo", "dark amber", "slate grey"],
    ("minor", "warm",     "high"):   ["dark crimson", "charcoal black", "deep gold"],
    ("minor", "balanced", "low"):    ["steel blue", "dark grey", "muted teal"],
    ("minor", "balanced", "medium"): ["deep purple", "ocean blue", "charcoal"],
    ("minor", "balanced", "high"):   ["electric blue", "dark grey", "cold silver"],
    ("minor", "bright",   "low"):    ["pale silver", "dark navy", "cold white"],
    ("minor", "bright",   "medium"): ["icy blue", "steel grey", "dark violet"],
    ("minor", "bright",   "high"):   ["neon blue", "black", "cold white"],
    ("major", "warm",     "low"):    ["warm amber", "cream", "soft gold"],
    ("major", "warm",     "medium"): ["golden yellow", "terracotta", "warm brown"],
    ("major", "warm",     "high"):   ["bright orange", "sunlit gold", "warm red"],
    ("major", "balanced", "low"):    ["sky blue", "soft green", "warm white"],
    ("major", "balanced", "medium"): ["fresh green", "light blue", "warm grey"],
    ("major", "balanced", "high"):   ["vivid green", "bright blue", "clean white"],
    ("major", "bright",   "low"):    ["pale lavender", "soft white", "light cyan"],
    ("major", "bright",   "medium"): ["vivid cyan", "bright yellow", "clean white"],
    ("major", "bright",   "high"):   ["vivid coral", "electric yellow", "pure white"],
}

_LIGHTING_MAP: dict[tuple, str] = {
    ("minor", "low"):    "low-key lighting, deep shadows, moody atmosphere",
    ("minor", "medium"): "dramatic side lighting, atmospheric contrast",
    ("minor", "high"):   "harsh dramatic backlighting, intense contrast",
    ("major", "low"):    "soft diffused natural light, gentle ambient glow",
    ("major", "medium"): "warm natural light, balanced cinematic exposure",
    ("major", "high"):   "bright vibrant sunlight, vivid open lighting",
}

_SCENE_MAP: dict[tuple, str] = {
    ("minor", "warm",     "low"):    "dimly lit interior, atmospheric fog and shadow",
    ("minor", "warm",     "medium"): "dark candlelit space, brooding and intimate",
    ("minor", "warm",     "high"):   "dark alley at night, urgent and tense",
    ("minor", "balanced", "low"):    "misty landscape at dusk, still and haunting",
    ("minor", "balanced", "medium"): "dramatic overcast cityscape, moody urban",
    ("minor", "balanced", "high"):   "storm-lit urban environment, intense motion",
    ("minor", "bright",   "low"):    "cold moonlit landscape, sparse and desolate",
    ("minor", "bright",   "medium"): "icy open plain, stark and isolating",
    ("minor", "bright",   "high"):   "stormy night, electric tension in the air",
    ("major", "warm",     "low"):    "golden hour meadow, peaceful and still",
    ("major", "warm",     "medium"): "warm outdoor setting, open countryside road",
    ("major", "warm",     "high"):   "sunlit landscape, vibrant joyful energy",
    ("major", "balanced", "low"):    "airy open space, calm natural environment",
    ("major", "balanced", "medium"): "fresh outdoor scene, natural light and movement",
    ("major", "balanced", "high"):   "bright energetic landscape, vivid and alive",
    ("major", "bright",   "low"):    "clear morning sky, light and weightless",
    ("major", "bright",   "medium"): "vivid open landscape, colourful and airy",
    ("major", "bright",   "high"):   "vibrant outdoor scene, euphoric open energy",
}

_MOTION_MAP: dict[str, str] = {
    "very_slow": "slow meditative drift, languid atmospheric movement",
    "slow":      "slow cinematic glide, gentle unhurried camera",
    "moderate":  "smooth cinematic motion, steady flowing movement",
    "fast":      "dynamic handheld movement, energetic momentum",
    "very_fast": "rapid kinetic motion, intense urgent energy",
}


def build_acoustic_context(audio_path: str) -> Optional[AcousticContext]:
    """
    Analyse an audio file and return visual descriptors derived from its
    acoustic signal.

    All processing is CPU-only — librosa + numpy, no GPU, no ML inference,
    no external API calls.  Typical runtime: 2–5 s for a 3-minute song.

    Features extracted
    ------------------
    - Tempo (BPM) via librosa beat tracker
    - Mode (major / minor) via Krumhansl-Schmuckler chromagram correlation
    - Energy level + dynamic via RMS mean and coefficient of variation
    - Timbral brightness via mean spectral centroid (Hz)
    - Rhythmic busyness via onset rate (onsets per second)

    These five dimensions are then mapped to palette, lighting, scene and
    motion descriptors that feed directly into the prompt condenser.

    Returns None silently if librosa is unavailable or the file cannot be
    loaded, so the rest of the pipeline continues unaffected.
    """
    if not audio_path or not os.path.isfile(audio_path):
        return None

    try:
        import librosa
    except ImportError:
        return None

    try:
        # Load mono at native sample rate (faster than resampling to 22 050)
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr))

        # Tempo
        tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
        tempo_bpm = float(np.atleast_1d(tempo_arr)[0])

        # Mode
        key_name, mode = _detect_mode(y, sr)

        # RMS energy
        rms = librosa.feature.rms(y=y)[0]
        rms_mean = float(np.mean(rms))
        rms_std  = float(np.std(rms))
        energy_level, energy_dynamic = _classify_energy(rms_mean, rms_std)

        # Spectral centroid (brightness)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        centroid_mean = float(np.mean(centroid))
        brightness = _classify_brightness(centroid_mean)

        # Onset density
        onsets = librosa.onset.onset_detect(y=y, sr=sr)
        onset_density = _classify_onset_density(len(onsets), duration)

        # Derive visual descriptors
        lookup_key = (mode, brightness, energy_level)
        palette_hint  = list(_PALETTE_MAP.get(
            lookup_key, ["cinematic grey", "atmospheric blue", "warm neutral"]
        ))
        lighting_hint = _LIGHTING_MAP.get(
            (mode, energy_level), "cinematic lighting"
        )
        scene_hint = _SCENE_MAP.get(
            lookup_key, "cinematic landscape, atmospheric environment"
        )
        motion_hint = _MOTION_MAP.get(
            _tempo_label(tempo_bpm), "smooth cinematic motion"
        )

        return AcousticContext(
            tempo_bpm=round(tempo_bpm, 1),
            mode=mode,
            energy_level=energy_level,
            brightness=brightness,
            onset_density=onset_density,
            energy_dynamic=energy_dynamic,
            palette_hint=palette_hint,
            lighting_hint=lighting_hint,
            scene_hint=scene_hint,
            motion_hint=motion_hint,
        )

    except Exception:
        # Analysis failure must never crash the main pipeline
        return None
