"""
Word Sense Disambiguation for common lyric terms that carry both a concrete
(visually generatable) meaning and a term-of-endearment meaning.

The disambiguator is entirely regex/heuristic — no ML model, no API call,
CPU-only, < 1 ms per segment.

Terms currently handled
-----------------------
  baby / babe   →  "endearment"  (romantic address)
                   "literal"     (infant / young child)
  honey         →  "endearment"
                   "literal"     (the substance / bees)
  angel         →  "endearment"
                   "literal"     (supernatural figure with wings)
  sugar         →  "endearment"
                   "literal"     (the substance / sweetener)

Return value
------------
``disambiguate_terms(text)`` returns a dict mapping each ambiguous term found
in the text to one of ``"endearment"``, ``"literal"``, or ``"unknown"``.
Only terms actually present in the text appear in the result.

Visual consequences (enforced by callers)
------------------------------------------
  endearment  →  term excluded from imagery list;
                 treated as implicit second-person address (activates 'you' slot)
  literal     →  term included in imagery list (or its concrete synonym used)
  unknown     →  treated as endearment (safe default for musical context)
"""
from __future__ import annotations

import re
from typing import Dict, Literal

Sense = Literal["endearment", "literal", "unknown"]

# Terms this module can disambiguate
#   term → visual synonym to inject into imagery when sense == "literal"
AMBIGUOUS_TERMS: Dict[str, str] = {
    "baby":    "infant",        # literal → add "infant" to imagery
    "babe":    "infant",
    "honey":   "golden honey",  # literal → add "golden honey" to imagery
    "angel":   "angel",         # literal → "angel" is already in VISUAL_WORDS
    "sugar":   "sugar",         # literal → rare, but "sugar cane" etc.
}

# Shared endearment patterns
# These apply to all terms and are checked first (higher weight).
_SHARED_ENDEARMENT = [
    # Vocative at LINE START with comma:  "Baby, don't go"  /  "Honey, I'm home"
    # Comma is required so "honey bee" / "baby blue" don't false-fire.
    r"^(baby|babe|honey|hon|sugar|angel|darling)\s*,",
    # After oh / hey / yeah / please:  "oh baby",  "hey honey",  "please baby"
    r"\b(oh|hey|yeah|please|no|come\s+on|come\s+here|shh+)\s+"
    r"(baby|babe|honey|hon|sugar|angel|darling)\b",
    # Immediately follows "you":  "I need you, baby"  /  "love you babe"
    r"\byou[,\s]*(baby|babe|honey|hon|sugar|angel|darling)\b",
    # Romantic-action + "you" + term:  "hold you, baby"  /  "miss you, honey"
    r"\b(love|miss|need|want|kiss|hold|touch|call|lose|left|found)\s+you"
    r"[,\s]*(baby|babe|honey|hon|sugar|angel|darling)\b",
    # Term + imperative:  "baby don't",  "honey come",  "angel stay"
    r"\b(baby|babe|honey|sugar|angel)\s+"
    r"(don'?t|please|come|stay|go|let|be|wait|stop|say|know|think|tell|run)\b",
    # Vocative at LINE END — comma required so "our baby" / "a baby" don't fire.
    # Matches:  "I love you, baby"  /  "don't leave, angel"
    # Rejects:  "our baby"  /  "a baby"  (no comma)
    r",\s*(baby|babe|honey|hon|sugar|angel|darling)\s*[.!?~\-]*$",
]

# Per-term literal patterns
_LITERAL_PATTERNS: Dict[str, list[str]] = {
    "baby": [
        # Article in front signals concrete noun: "a baby", "the baby"
        r"\ba\s+baby\b",
        r"\bthe\s+baby\b",
        # Infant doing infant things
        r"\b(baby|babe)\s+(is|was|cries|cried|sleeps|slept|crawls|born|grows)\b",
        # Infant-care verbs
        r"\b(rock|cradle|carry|feed|nurse|diaper|swaddle)\s+(the\s+|a\s+)?(baby|babe)\b",
        # Pregnancy / birth context anywhere in the segment
        r"\b(pregnant|expecting|newborn|birth|born|nursery|crib|cradle|diaper|stroller)\b",
        # "have a baby" / "having a baby"
        r"\b(have|having|raise|raising)\s+a\s+(baby|babe)\b",
    ],
    "babe": [
        r"\ba\s+babe\b",
        r"\bthe\s+babe\b",
        r"\b(pregnant|expecting|newborn|birth|born|nursery|crib|cradle)\b",
        r"\b(have|having|raise|raising)\s+a\s+babe\b",
    ],
    "honey": [
        r"\bhoney\s+(bee|bees|comb|jar|pot|drip|flows|drips|sweet)\b",
        r"\bjar\s+of\s+honey\b",
        r"\bsweet\s+(as|like)\s+honey\b",
        r"\bpour(ing|ed)?\s+(the\s+)?honey\b",
    ],
    "angel": [
        # Wings, halo, heaven → supernatural visual
        r"\b(angel|angels)\s+(sing|singing|sang|with\s+wings|halo|halos|above|descend)\b",
        r"\bfallen\s+angel\b",
        r"\bangel\s+of\s+(death|mercy|light|darkness|god|heaven)\b",
        r"\bwings\b.{0,40}\bangel\b",
        r"\bangel\b.{0,40}\bwings\b",
    ],
    "sugar": [
        r"\bsugar\s+(cane|rush|high|cube|coat|coated|plum|mill)\b",
        r"\ba\s+spoon\s+of\s+sugar\b",
        r"\bsugar\s+in\s+(my|the|your)\b",
    ],
}

# "my baby" is almost always endearment, not infant — add it as a strong signal
_MY_BABY_RE = re.compile(r"\bmy\s+(baby|babe)\b", re.IGNORECASE)

# Pre-compile shared endearment patterns
_SHARED_ENDEARMENT_RE = [re.compile(p, re.IGNORECASE) for p in _SHARED_ENDEARMENT]

# Pre-compile per-term literal patterns
_LITERAL_RE: Dict[str, list] = {
    term: [re.compile(p, re.IGNORECASE) for p in patterns]
    for term, patterns in _LITERAL_PATTERNS.items()
}


def _score_text(text: str, term: str) -> tuple[int, int]:
    """
    Return (endearment_score, literal_score) for *term* in *text*.
    Higher score wins.
    """
    endearment = 0
    literal    = 0

    # Shared endearment signals
    for rx in _SHARED_ENDEARMENT_RE:
        if rx.search(text):
            endearment += 2

    # "my baby/babe" → strong endearment signal
    if _MY_BABY_RE.search(text):
        endearment += 3

    # Per-term literal signals
    for rx in _LITERAL_RE.get(term, []):
        if rx.search(text):
            literal += 2

    return endearment, literal


def _is_present(text: str, term: str) -> bool:
    """True if *term* (or its common +s plural) appears as a whole word in *text*."""
    return bool(re.search(rf"\b{re.escape(term)}s?\b", text, re.IGNORECASE))


def disambiguate_terms(segment_text: str) -> Dict[str, Sense]:
    """
    Analyse *segment_text* and return the inferred sense for every ambiguous
    term found in it.

    Parameters
    ----------
    segment_text : raw or lightly cleaned lyric segment text

    Returns
    -------
    dict  e.g. ``{"baby": "endearment"}``
          Only terms actually present in the text appear in the result.

    Examples
    --------
    >>> disambiguate_terms("oh baby, don't go")
    {'baby': 'endearment'}

    >>> disambiguate_terms("we're having a baby")
    {'baby': 'literal'}

    >>> disambiguate_terms("she's my angel")
    {'angel': 'endearment'}

    >>> disambiguate_terms("angel of death with wings of shadow")
    {'angel': 'literal'}
    """
    text_lower = segment_text.lower()
    result: Dict[str, Sense] = {}

    for term in AMBIGUOUS_TERMS:
        if not _is_present(text_lower, term):
            continue

        endearment_score, literal_score = _score_text(text_lower, term)

        if literal_score > endearment_score:
            result[term] = "literal"
        elif endearment_score > 0:
            result[term] = "endearment"
        else:
            # No strong signal either way — default to endearment in song context.
            # In virtually all popular music, bare "baby" with no context is
            # a term of address, not a reference to an infant.
            result[term] = "endearment"

    return result


def visual_word_for_literal(term: str) -> str:
    """
    Return the imagery word to inject when *term* is found to have its
    literal (concrete) sense.  Falls back to the term itself.
    """
    return AMBIGUOUS_TERMS.get(term, term)
