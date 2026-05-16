from __future__ import annotations

import re
from typing import List, Optional

from core.schemas import LyricSegment, SectionType


# Normalisation

_STOP = {
    "i", "me", "my", "you", "the", "a", "an", "and", "or", "in", "on",
    "to", "of", "is", "it", "be", "was", "are", "do", "so", "oh", "ah",
    "but", "for", "not", "with", "this", "that", "have", "had", "all",
}


def _normalize(text: str) -> frozenset:
    """Word-set fingerprint for Jaccard comparison."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return frozenset(w for w in cleaned.split() if len(w) > 2 and w not in _STOP)


def _jaccard(a: frozenset, b: frozenset) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


# Label-based inference (from lyric file section headers)

_LABEL_MAP: list[tuple[str, SectionType]] = [
    ("pre-chorus", SectionType.PRE_CHORUS),
    ("pre chorus", SectionType.PRE_CHORUS),
    ("prechorus",  SectionType.PRE_CHORUS),
    ("chorus",     SectionType.CHORUS),
    ("refrain",    SectionType.CHORUS),
    ("hook",       SectionType.HOOK),
    ("bridge",     SectionType.BRIDGE),
    ("outro",      SectionType.OUTRO),
    ("intro",      SectionType.INTRO),
    ("instrumental", SectionType.INSTRUMENTAL),
    ("break",      SectionType.INSTRUMENTAL),
    ("verse",      SectionType.VERSE),
]


def _infer_from_label(label: str) -> Optional[SectionType]:
    lower = label.lower()
    for key, stype in _LABEL_MAP:
        if key in lower:
            return stype
    return None


# Public API

def detect_sections(
    segments: List[LyricSegment],
    chorus_threshold: float = 0.55,
) -> List[LyricSegment]:
    """
    Label each segment's section_type in-place based on lyric text repetition.

    Pass 1 — label inference: segments with a section_label (e.g. from a
    lyrics file header like "[Chorus]") get their type set from the label.

    Pass 2 — repetition detection for remaining UNKNOWN segments:
      - Segments with Jaccard similarity >= chorus_threshold to 2+ others → CHORUS.
      - Segments whose fingerprint consistently appears just before a chorus → PRE_CHORUS.
      - Unique segments (similar to no other) in the last 30% of the song → BRIDGE.
      - Everything else → VERSE.

    Returns the same list (segments mutated in place).
    """
    n = len(segments)
    if n == 0:
        return segments

    # Pass 1: label-based inference
    for seg in segments:
        if seg.section_label and seg.section_type == SectionType.UNKNOWN:
            inferred = _infer_from_label(seg.section_label)
            if inferred:
                seg.section_type = inferred

    # Pass 2: repetition-based detection (only for still-UNKNOWN segments)
    # Build fingerprints for ALL segments (needed for similarity comparison even
    # if a segment's own type is already known).
    fingerprints = [_normalize(s.text) for s in segments]

    # Count how many other segments each segment is similar to
    similar_count = [0] * n
    for i in range(n):
        if not fingerprints[i]:   # empty fingerprint — skip
            continue
        for j in range(n):
            if i != j and fingerprints[j] and _jaccard(fingerprints[i], fingerprints[j]) >= chorus_threshold:
                similar_count[i] += 1

    is_chorus = [count >= 2 for count in similar_count]

    # Pre-chorus candidates: fingerprints that appear 2+ times just before a chorus
    pre_cand: dict[frozenset, int] = {}
    for i, c in enumerate(is_chorus):
        if c and i > 0 and not is_chorus[i - 1]:
            fp = fingerprints[i - 1]
            pre_cand[fp] = pre_cand.get(fp, 0) + 1
    pre_chorus_fps = {fp for fp, cnt in pre_cand.items() if cnt >= 2}

    bridge_start = int(n * 0.65)

    for i, seg in enumerate(segments):
        if seg.section_type != SectionType.UNKNOWN:
            continue   # already labelled (pass 1 or prior)

        if is_chorus[i]:
            seg.section_type = SectionType.CHORUS
        elif fingerprints[i] in pre_chorus_fps:
            seg.section_type = SectionType.PRE_CHORUS
        elif i >= bridge_start and similar_count[i] == 0:
            seg.section_type = SectionType.BRIDGE
        else:
            seg.section_type = SectionType.VERSE

    return segments
