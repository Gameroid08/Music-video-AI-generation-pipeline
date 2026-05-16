from __future__ import annotations

"""
Verse-level narrative arc analysis.

Groups lyric segments by section and detects whether each section follows a
recognisable narrative arc (dream/waking, memory, journey, romance, longing).
Produces a VerseContext per segment with a scene_modifier phrase for the prompt
and an svd_motion_hint (motion_bucket_id) that varies along the arc.

Example — verse containing "dreams...find their way into my day to day scene" /
"under the impression I was somewhere in between":
  seg N-1: arc=dream, position=0.67, modifier="dream dissolving into reality"
  seg N:   arc=dream, position=1.0,  modifier="dream elements bleeding into waking scene"
"""

import re
from collections import Counter
from typing import Dict, List

from core.schemas import LyricAnalysis, LyricSegment, VerseContext


# Arc pattern definitions
#
# Each entry: keywords to look for across ALL lines of the section,
# min_matches to activate the arc, and modifier strings for three positions.
# svd_opening / svd_resolving are interpolated by narrative_position.

_ARC_PATTERNS: dict[str, dict] = {
    "dream": {
        "keywords": {
            "dream", "dreams", "dreaming", "dreamt", "sleep", "sleeping", "slept",
            "night", "vision", "impression", "somewhere", "haze", "between",
            "blur", "blurred", "soft", "floating", "drifting",
        },
        "min_matches": 2,
        "opening_modifier":   "ethereal dreamlike sequence, soft haze, surreal and weightless",
        "developing_modifier": "dreamlike reality blending, soft focus, between dream and waking",
        "resolving_modifier":  "dream dissolving into waking reality, morning light entering, transitional moment",
        "svd_opening":   50,
        "svd_resolving": 80,
    },
    "waking": {
        "keywords": {
            "morning", "wake", "woke", "woken", "dawn", "sunrise", "rise", "awake",
            "eyes", "open", "light", "day", "sun", "bright", "alert",
        },
        "min_matches": 2,
        "opening_modifier":   "waking slowly, golden morning light filtering through",
        "developing_modifier": "morning emerging, soft growing daylight",
        "resolving_modifier":  "fully awake, clear warm morning, grounded in daylight",
        "svd_opening":   60,
        "svd_resolving": 85,
    },
    "memory": {
        "keywords": {
            "memory", "memories", "remember", "remembered", "photograph", "photographs",
            "photo", "postcard", "shoebox", "old", "sepia", "past", "yesterday",
            "nostalgic", "nostalgia", "faded", "worn",
        },
        "min_matches": 2,
        "opening_modifier":   "warm nostalgic memory surfacing, soft sepia light",
        "developing_modifier": "vivid warm memory, nostalgic amber glow",
        "resolving_modifier":  "memory settling, present moment gently returning",
        "svd_opening":   45,
        "svd_resolving": 65,
    },
    "journey": {
        "keywords": {
            "road", "walk", "walking", "travel", "drive", "driving", "path", "street",
            "way", "moving", "ride", "riding", "highway", "destination", "horizon",
        },
        "min_matches": 2,
        "opening_modifier":   "journey beginning, open road stretching to the horizon",
        "developing_modifier": "travelling forward, landscape unfolding",
        "resolving_modifier":  "arriving, settling in, end of the road",
        "svd_opening":   75,
        "svd_resolving": 70,
    },
    "romance": {
        "keywords": {
            "love", "heart", "kiss", "touch", "embrace", "hold", "holding", "close",
            "together", "hand", "tender", "sweet", "warm", "near",
        },
        "min_matches": 3,
        "opening_modifier":   "tender intimate atmosphere, soft romantic light",
        "developing_modifier": "warm intimate connection, close and personal",
        "resolving_modifier":  "peaceful togetherness, gentle warmth and stillness",
        "svd_opening":   55,
        "svd_resolving": 60,
    },
    "longing": {
        "keywords": {
            "miss", "alone", "away", "gone", "far", "distance", "apart", "waiting",
            "without", "wish", "lost", "empty", "hollow", "ache",
        },
        "min_matches": 2,
        "opening_modifier":   "vast empty space, distant longing, wide open scene",
        "developing_modifier": "quiet yearning, searching across an empty landscape",
        "resolving_modifier":  "gentle resolution, acceptance, quiet release",
        "svd_opening":   50,
        "svd_resolving": 70,
    },
}


def _tokenise_section(segments: List[LyricSegment]) -> List[str]:
    """Return all lowercase words from a list of segments (no punctuation)."""
    tokens: List[str] = []
    for seg in segments:
        cleaned = re.sub(r"[^\w\s]", "", seg.text.lower())
        tokens.extend(cleaned.split())
    return tokens


def _detect_arc(tokens: List[str]) -> str:
    """Return the best-matching arc name, or 'none'."""
    token_set = set(tokens)
    scores: dict[str, int] = {}
    for arc_name, pattern in _ARC_PATTERNS.items():
        matches = len(pattern["keywords"] & token_set)
        if matches >= pattern["min_matches"]:
            scores[arc_name] = matches
    if not scores:
        return "none"
    return max(scores, key=lambda k: scores[k])


def _scene_modifier(arc_name: str, position: float) -> str:
    if arc_name == "none" or arc_name not in _ARC_PATTERNS:
        return ""
    pattern = _ARC_PATTERNS[arc_name]
    if position <= 0.33:
        return pattern["opening_modifier"]
    if position <= 0.67:
        return pattern["developing_modifier"]
    return pattern["resolving_modifier"]


def _svd_motion(arc_name: str, position: float) -> int:
    if arc_name == "none" or arc_name not in _ARC_PATTERNS:
        return 80
    p = _ARC_PATTERNS[arc_name]
    low, high = p["svd_opening"], p["svd_resolving"]
    return round(low + (high - low) * position)


def build_verse_contexts(
    segments: List[LyricSegment],
    analyses: List[LyricAnalysis],
) -> Dict[str, VerseContext]:
    """
    Group segments by section_label and detect a narrative arc for each section.
    Returns a dict mapping segment_id → VerseContext.
    """
    # Group segment indices by section_label
    section_groups: dict[str, List[int]] = {}
    for idx, seg in enumerate(segments):
        label = seg.section_label or "unknown"
        section_groups.setdefault(label, []).append(idx)

    verse_contexts: Dict[str, VerseContext] = {}

    for label, indices in section_groups.items():
        section_segs = [segments[i] for i in indices]
        tokens = _tokenise_section(section_segs)
        arc = _detect_arc(tokens)

        n = len(indices)
        for rank, idx in enumerate(indices):
            position = rank / max(n - 1, 1)   # 0.0 → 1.0
            seg = segments[idx]
            verse_contexts[seg.segment_id] = VerseContext(
                section_label      = label,
                arc_type           = arc,
                narrative_position = round(position, 3),
                scene_modifier     = _scene_modifier(arc, position),
                svd_motion_hint    = _svd_motion(arc, position),
            )

    return verse_contexts
