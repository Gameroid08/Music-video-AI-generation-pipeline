from __future__ import annotations

"""
Song-level holistic analysis.

Reads ALL lyric analyses together to derive a SongContext — the "global visual
DNA" of the music video.  Every per-segment prompt then inherits this context so
images share a consistent aesthetic that reflects what the whole song actually
feels like (e.g. "warm beach folk" for Jack Johnson vs. "neon urban" for a
synth-pop track) rather than being driven purely by per-word colour associations.

The SongContext is attached to GlobalVideoState and used by prompt_condenser
to override the palette and lighting that would otherwise come from per-segment
sentiment scoring.
"""

import re
from collections import Counter
from typing import List, Optional

from core.schemas import LyricAnalysis, SongContext, SongMetadata


# Genre → visual aesthetic mapping
#
# Each entry maps a genre keyword to a dict with:
#   setting   — where scenes are typically set
#   palette   — 2-3 dominant colour descriptors for SDXL
#   lighting  — dominant lighting style
#   aesthetic — short style phrase; goes into every prompt (keep ≤ 8 words)

_GENRE_AESTHETICS: dict[str, dict] = {
    "acoustic": {
        "setting":       "peaceful outdoor nature, gentle open landscape",
        "palette":       ["warm amber", "soft natural green", "golden sunlight"],
        "lighting":      "soft warm natural daylight",
        "aesthetic":     "warm pastoral, intimate textures, peaceful and organic",
        "art_direction": "35mm film photography, natural grain, warm colour grading",
    },
    "folk": {
        "setting":       "peaceful outdoor nature, gentle open landscape",
        "palette":       ["warm amber", "soft natural green", "golden sunlight"],
        "lighting":      "soft warm natural daylight",
        "aesthetic":     "warm pastoral, intimate textures, peaceful and organic",
        "art_direction": "35mm film photography, natural grain, warm colour grading",
    },
    "country": {
        "setting":       "wide open plains, dusty road, farmland, blue sky",
        "palette":       ["golden hour amber", "earth brown", "sky blue"],
        "lighting":      "warm afternoon sunlight",
        "aesthetic":     "rustic wide landscape, warm honest, open air",
        "art_direction": "wide-angle film photography, warm lens flare, earthy tones",
    },
    "indie": {
        "setting":       "quiet urban streets, parks, cosy interiors",
        "palette":       ["muted teal", "faded amber", "cool grey"],
        "lighting":      "diffused overcast or dusk glow",
        "aesthetic":     "lo-fi cinematic, authentic, gently faded tones",
        "art_direction": "lo-fi photography, muted desaturated colour grade, analogue film",
    },
    "rock": {
        "setting":       "dramatic landscape or gritty urban environment",
        "palette":       ["high contrast desaturated", "electric red", "shadow black"],
        "lighting":      "harsh dramatic side-lighting, strong shadows",
        "aesthetic":     "raw cinematic, intense, high contrast",
        "art_direction": "high contrast photography, dramatic chiaroscuro, gritty texture",
    },
    "alternative": {
        "setting":       "urban exterior or abstracted landscape",
        "palette":       ["muted cool tones", "occasional vivid accent"],
        "lighting":      "moody dusk or cool overcast",
        "aesthetic":     "indie cinematic, slightly surreal, emotionally charged",
        "art_direction": "cinematic photography, desaturated colour grade, moody depth",
    },
    "pop": {
        "setting":       "clean contemporary spaces or vivid abstract backgrounds",
        "palette":       ["bold vibrant primaries", "clean white", "pastel accent"],
        "lighting":      "bright even light or colourful studio fill",
        "aesthetic":     "polished contemporary cinematic, energetic, clean",
        "art_direction": "editorial photography, sharp focus, vivid colour grading",
    },
    "rnb": {
        "setting":       "warm urban interior, low-lit contemporary space",
        "palette":       ["warm gold", "deep brown", "soft purple twilight"],
        "lighting":      "warm low-key ambient glow",
        "aesthetic":     "smooth cinematic, sensual, modern warm tones",
        "art_direction": "cinematic portrait photography, warm teal-and-orange grade",
    },
    "soul": {
        "setting":       "intimate interior or urban evening exterior",
        "palette":       ["warm gold", "rich amber", "deep brown"],
        "lighting":      "warm candlelit low-key ambience",
        "aesthetic":     "soulful cinematic, warm intimate, emotionally rich",
        "art_direction": "warm analogue photography, candlelit grain, rich colour depth",
    },
    "hiphop": {
        "setting":       "urban streets, rooftops, interior scenes",
        "palette":       ["high contrast urban grey", "vibrant neon accent"],
        "lighting":      "street lighting, bold cast shadows",
        "aesthetic":     "gritty urban cinematic, raw, confident",
        "art_direction": "urban photography, high contrast, bold colour pops",
    },
    "electronic": {
        "setting":       "neon-lit city or abstract digital space",
        "palette":       ["electric blue", "neon purple", "deep black"],
        "lighting":      "neon glow, synthetic light sources",
        "aesthetic":     "cyberpunk neon, futuristic, immersive light show",
        "art_direction": "digital art, ultra-sharp, neon glow effects, HDR",
    },
    "edm": {
        "setting":       "abstract light environment or futuristic open space",
        "palette":       ["vivid neon", "electric white", "deep black"],
        "lighting":      "pulsing neon or richly coloured gel lighting",
        "aesthetic":     "high energy abstract, vibrant, euphoric",
        "art_direction": "digital art, high saturation, light trails, abstract shapes",
    },
    "synth": {
        "setting":       "retro-futuristic interior or neon cityscape at night",
        "palette":       ["electric pink", "cyan neon", "deep navy"],
        "lighting":      "retrowave neon gradient glow",
        "aesthetic":     "synthwave retrowave, 80s inspired neon aesthetic",
        "art_direction": "retrowave digital art, 80s aesthetic, neon grid, chrome details",
    },
    "metal": {
        "setting":       "dark industrial wasteland or stormy dramatic landscape",
        "palette":       ["pitch black", "deep crimson", "stark white"],
        "lighting":      "harsh high-contrast, deep dramatic shadows",
        "aesthetic":     "dark surreal, visceral, high drama and tension",
        "art_direction": "dark cinematic photography, extreme contrast, monochrome grain",
    },
    "punk": {
        "setting":       "raw urban streets, grimy concrete interiors",
        "palette":       ["flat black", "harsh red", "stark white"],
        "lighting":      "flat harsh or single aggressive light source",
        "aesthetic":     "raw anti-polish, anarchic, distorted edges",
        "art_direction": "lo-fi photography, harsh flash, raw grain, anti-aesthetic",
    },
    "dream": {
        "setting":       "ethereal abstracted landscape, soft blurred nature",
        "palette":       ["soft pastel", "mist white", "pale lavender"],
        "lighting":      "diffused dreamlike soft glow, no hard edges",
        "aesthetic":     "dreamy soft-focus, ethereal, weightless and floating",
        "art_direction": "soft-focus photography, lens blur, dreamy pastel tones",
    },
    "ambient": {
        "setting":       "vast open landscape, minimalist abstracted nature",
        "palette":       ["pale sky blue", "misty white", "soft grey"],
        "lighting":      "gentle slow ambient gradient",
        "aesthetic":     "meditative atmospheric, minimal and serene",
        "art_direction": "minimalist photography, long exposure, soft tonal range",
    },
    "shoegaze": {
        "setting":       "blurred interior or outdoor with depth-of-field haze",
        "palette":       ["washed-out pastel", "film grain haze", "pale cream"],
        "lighting":      "overexposed soft haze, bleached highlights",
        "aesthetic":     "heavy reverb aesthetic, washed out, emotionally dense",
        "art_direction": "heavily over-exposed film, blown highlights, dense grain",
    },
}


# Mood-based fallbacks when genre is absent

def _mood_aesthetic(valence: float, arousal: float) -> dict:
    """Map aggregate song mood → visual aesthetic when genre is unavailable."""
    if valence >= 0.3 and arousal < 0.6:
        # Moderate-to-high valence + low-to-medium arousal = warm, chill, peaceful.
        # Threshold raised from 0.4 → 0.6 so that mid-tempo songs with happy
        # lyrics (e.g. Jack Johnson) don't fall into the "vivid editorial" bucket.
        return {
            "setting":       "peaceful natural outdoor scene, gentle surroundings",
            "palette":       ["warm amber", "soft natural green", "gentle blue sky"],
            "lighting":      "soft golden hour sunlight",
            "aesthetic":     "warm peaceful, gentle intimate, natural daylight",
            "art_direction": "warm cinematic photography, natural colour grade",
        }
    if valence >= 0.3 and arousal >= 0.6:
        return {
            "setting":       "bright open space, energetic vibrant environment",
            "palette":       ["vivid warm yellow", "sky blue", "energetic orange"],
            "lighting":      "bright energetic daylight or stage lighting",
            "aesthetic":     "uplifting cinematic, vibrant and dynamic",
            "art_direction": "vivid editorial photography, high clarity, energetic",
        }
    if valence <= -0.3 and arousal >= 0.5:
        return {
            "setting":       "dramatic urban or stormy landscape",
            "palette":       ["deep contrast", "desaturated steel blue", "harsh white"],
            "lighting":      "harsh dramatic lighting, deep shadows",
            "aesthetic":     "dark intense cinematic, raw and emotional",
            "art_direction": "high contrast cinematic photography, dramatic chiaroscuro",
        }
    if valence <= -0.3 and arousal < 0.5:
        return {
            "setting":       "quiet empty interior or overcast exterior",
            "palette":       ["muted grey", "desaturated blue", "pale wash"],
            "lighting":      "diffused overcast, low-key and soft",
            "aesthetic":     "melancholic atmospheric, quiet, introspective",
            "art_direction": "desaturated film photography, soft grain, muted tones",
        }
    return {
        "setting":       "cinematic exterior or interior scene",
        "palette":       ["balanced neutral tones", "subtle contrast"],
        "lighting":      "balanced cinematic lighting",
        "aesthetic":     "cinematic balanced, clean and composed",
        "art_direction": "cinematic photography, clean colour grade, sharp detail",
    }


def _compute_sentiment_arc(all_analyses: List[LyricAnalysis]) -> str:
    """
    Derive the emotional trajectory of the song from per-segment valence scores.

    Uses a simple linear-regression slope plus a midpoint check to classify
    the arc into one of five categories:

        "ascending"   — song grows progressively happier/more hopeful
        "descending"  — song grows progressively sadder/darker
        "arc_up"      — starts negative, rises to positive in the second half
        "arc_down"    — starts positive, falls to negative in the second half
        "stable"      — no strong directional trend (flat or highly variable)

    This is stored in ``SongContext.sentiment_arc`` and can be used by prompt
    builders to contextualise each segment's mood within the larger narrative.
    """
    if len(all_analyses) < 3:
        return "stable"

    valences = [a.emotion.valence for a in all_analyses]
    n = len(valences)

    # Linear trend (least-squares slope, normalised)
    xs = list(range(n))
    x_mean = sum(xs) / n
    v_mean = sum(valences) / n
    numerator   = sum((x - x_mean) * (v - v_mean) for x, v in zip(xs, valences))
    denominator = sum((x - x_mean) ** 2 for x in xs) or 1.0
    slope = numerator / denominator  # valence-units per segment

    slope_threshold = 0.015  # ~0.015 valence change per segment = noticeable trend

    if slope > slope_threshold:
        return "ascending"
    if slope < -slope_threshold:
        return "descending"

    # No strong global trend — check for arc shape
    first_half  = valences[:n // 2]
    second_half = valences[n // 2:]
    first_avg   = sum(first_half)  / max(len(first_half),  1)
    second_avg  = sum(second_half) / max(len(second_half), 1)
    midpoint    = valences[n // 2]

    arc_threshold = 0.12  # difference between halves that constitutes an arc

    if first_avg < -0.05 and second_avg > first_avg + arc_threshold:
        return "arc_up"   # starts dark, brightens
    if first_avg > 0.05 and second_avg < first_avg - arc_threshold:
        return "arc_down"  # starts bright, darkens

    return "stable"


def _match_genre(genre_str: str) -> Optional[dict]:
    """Find the best-matching aesthetic entry for a free-text genre string."""
    if not genre_str:
        return None
    genre_lower = re.sub(r"[^a-z0-9]", "", genre_str.lower())

    # Direct key match
    for key, aesthetic in _GENRE_AESTHETICS.items():
        if key in genre_lower:
            return aesthetic

    # Partial / alias matches
    if "hip" in genre_lower or "hop" in genre_lower or "rap" in genre_lower:
        return _GENRE_AESTHETICS["hiphop"]
    if "rb" in genre_lower or "r&b" in genre_lower.replace("amp", ""):
        return _GENRE_AESTHETICS["rnb"]
    if "trap" in genre_lower or "drill" in genre_lower:
        return _GENRE_AESTHETICS["hiphop"]
    if "dream" in genre_lower:
        return _GENRE_AESTHETICS["dream"]

    return None


# Public API

def analyse_full_song(
    all_analyses: List[LyricAnalysis],
    metadata: Optional[SongMetadata] = None,
) -> SongContext:
    """
    Derive a SongContext from all per-segment analyses and optional metadata.

    Call this AFTER individual segment analysis so emotion scores can be
    aggregated.  The result encodes the "visual personality" of the whole song
    and is attached to GlobalVideoState to influence every prompt.

    Args:
        all_analyses: list of LyricAnalysis objects (one per segment)
        metadata:     optional SongMetadata carrying genre, title, artist

    Returns:
        SongContext with palette, lighting, aesthetic phrase, etc.
    """
    # Aggregate emotion across all segments
    if all_analyses:
        avg_valence   = sum(a.emotion.valence  for a in all_analyses) / len(all_analyses)
        avg_arousal   = sum(a.emotion.arousal  for a in all_analyses) / len(all_analyses)
        emotion_counts = Counter(a.emotion.primary_emotion for a in all_analyses)
        dominant_mood  = emotion_counts.most_common(1)[0][0]
    else:
        avg_valence   = 0.0
        avg_arousal   = 0.5
        dominant_mood = "neutral"

    # Try genre mapping first
    aesthetic_data: Optional[dict] = None
    if metadata and metadata.genre:
        aesthetic_data = _match_genre(metadata.genre)

    # Blend mood when genre aesthetic conflicts with song emotion
    # Genre aesthetics are fixed (e.g. pop is always "energetic, clean") and
    # ignore the actual emotional content of the song.  When the aggregate
    # valence is significantly negative, override the mood-sensitive fields
    # (palette, lighting, aesthetic) with mood-derived values while keeping the
    # genre's setting and art_direction for visual consistency.
    if aesthetic_data is not None and avg_valence <= -0.3:
        mood_data = _mood_aesthetic(avg_valence, avg_arousal)
        aesthetic_data = {
            "setting":       aesthetic_data["setting"],
            "palette":       mood_data["palette"],
            "lighting":      mood_data["lighting"],
            "aesthetic":     mood_data["aesthetic"],
            "art_direction": aesthetic_data.get("art_direction", mood_data["art_direction"]),
        }

    # Fall back to mood mapping if genre unavailable / unrecognised
    if aesthetic_data is None:
        aesthetic_data = _mood_aesthetic(avg_valence, avg_arousal)

    sentiment_arc = _compute_sentiment_arc(all_analyses)

    return SongContext(
        setting       = aesthetic_data["setting"],
        palette       = list(aesthetic_data["palette"]),
        lighting      = aesthetic_data["lighting"],
        aesthetic     = aesthetic_data["aesthetic"],
        art_direction = aesthetic_data.get("art_direction", ""),
        dominant_mood = dominant_mood,
        sentiment_arc = sentiment_arc,
    )
