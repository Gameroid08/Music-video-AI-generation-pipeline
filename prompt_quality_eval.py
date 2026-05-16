#!/usr/bin/env python3
"""
prompt_quality_eval.py
------------------------------------------------------------------------------
Baseline-vs-system prompt quality evaluation across 7 held-out songs.

The 10-song ablation corpus measures component contributions in isolation.
This script measures the *cumulative* effect of the full pipeline by comparing
generated prompts against a well-defined naive baseline on five quantitative
metrics.

Baseline condition:
    Raw lyric segment text used verbatim as the generation prompt.
    No VISUAL-first ordering, no section shot mode, no content-safety
    substitution.  This is the approach a user would take without this system.

System condition:
    Full pipeline output: VISUAL-first token ordering, section shot mode
    injected, content-safety substitution applied.
    (Generation backends not invoked -- prompt text only.)

Metrics
-------
  M1  VISUAL noun at position 1      -- captures CLIP's highest-attention slot
  M2  Avg VISUAL nouns per prompt    -- measures overall imagery density
  M3  Section shot mode present      -- structural visual rhythm
  M4  Content-safety compliance      -- no raw triggering terms in output
  M5  Prompt diversity (intra-song)  -- type-token ratio across a song's prompts
                                        (higher = more varied visual content)

Songs (held-out, not in the 10-song ablation corpus)
-----------------------------------------------------
  Bohemian Rhapsody  -- rock/opera, complex multi-section structure
  Lose Yourself      -- hip-hop, dense narrative imagery
  Shape of You       -- pop, heavy pronoun use (stresses person detection)
  No One             -- R&B/soul, figurative language under minor key
  Wonderwall         -- indie, famously abstract lyrics (fallback stress test)
  September          -- funk, highly repetitive chorus
  Shallow            -- country-pop, duet structure, emotional arc

Run from the project root:
    python prompt_quality_eval.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

W = 78

def header(title: str) -> None:
    print()
    print("=" * W)
    print(f"  {title}")
    print("=" * W)

def rule() -> None:
    print("-" * W)

def fmt_table(headers, rows, widths) -> None:
    sep = "-" * (sum(widths) + 2 * (len(widths) - 1))
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*[str(h) for h in headers]))
    print(sep)
    for row in rows:
        cells = [str(c)[:w] for c, w in zip(row, widths)]
        print(fmt.format(*cells))

# ---------------------------------------------------------------------------
# Song catalogue  (held-out -- separate from the 10-song ablation corpus)
# ---------------------------------------------------------------------------

SONGS = {
    "Bohemian Rhapsody": "data/lyrics/bohemian rhapsody.txt",
    "Lose Yourself":     "data/lyrics/Lose yourself.txt",
    "Shape of You":      "data/lyrics/shape of you.txt",
    "No One":            "data/lyrics/no one.txt",
    "Wonderwall":        "data/lyrics/wonderwall.txt",
    "September":         "data/lyrics/september.txt",
    "Shallow":           "data/lyrics/shallow.txt",
}

# ---------------------------------------------------------------------------
# Pipeline components (imported directly to avoid full app startup)
# ---------------------------------------------------------------------------

print("Loading pipeline components...", end=" ", flush=True)
sys.path.insert(0, str(Path(__file__).parent))

from analysis.lyric_segmenter import segment_lyrics
from analysis.section_detector import detect_sections
from analysis.lyric_analyser import VISUAL_WORDS, normalise_token
from analysis.prompt_condenser import (
    _lyric_to_scene_words,
    _is_visual_word,
    _SECTION_SHOT_MODE,
    _SAFE_SUB_RE,
    _CONTENT_SAFE_SUBS,
)
print("OK")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TRIGGERING_TERMS = set(_CONTENT_SAFE_SUBS.keys())

def _pos1_token(text: str) -> str:
    """Return the first non-empty token of a prompt string."""
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return words[0] if words else ""

def _visual_noun_count(text: str) -> int:
    """Count distinct VISUAL_WORDS tokens in a prompt string."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return sum(1 for w in cleaned if _is_visual_word(w))

def _content_safe(text: str) -> bool:
    """True if no raw triggering term appears in the text."""
    cleaned = re.sub(r"[^\w\s]", " ", text.lower()).split()
    return not any(w in _TRIGGERING_TERMS for w in cleaned)

def _type_token_ratio(prompts: list[str]) -> float:
    """
    Macro type-token ratio across a song's full prompt set.
    TTR = unique_words / total_words.  Higher = more lexical variety.
    Measures whether prompts for different segments are visually distinct.
    """
    all_tokens: list[str] = []
    for p in prompts:
        all_tokens.extend(re.sub(r"[^\w\s]", " ", p.lower()).split())
    if not all_tokens:
        return 0.0
    return len(set(all_tokens)) / len(all_tokens)

def _has_shot_mode(text: str) -> bool:
    """True if any section shot mode string appears verbatim in the text."""
    tl = text.lower()
    return any(mode.lower() in tl for mode in _SECTION_SHOT_MODE.values())

# ---------------------------------------------------------------------------
# Build prompts for both conditions
# ---------------------------------------------------------------------------

def build_prompts(lyrics_path: str) -> tuple[list[str], list[str], list[str]]:
    """
    Returns (baseline_prompts, system_prompts, section_types) for one song.

    baseline: raw segment text, no pipeline processing
    system  : VISUAL-first ordering + shot mode + content-safety substitution
    """
    raw  = Path(lyrics_path).read_text(encoding="utf-8")
    segs = segment_lyrics(raw)
    detect_sections(segs)

    baseline_prompts = []
    system_prompts   = []
    section_types    = []

    for seg in segs:
        text = seg.text.strip()
        if not text:
            continue

        # -- Baseline: verbatim lyric text --
        baseline_prompts.append(text)

        # -- System: VISUAL-first ordering + shot mode + safety sub --
        scene_words = _lyric_to_scene_words(text)

        # Build a minimal system prompt: scene words + shot mode
        shot_mode = _SECTION_SHOT_MODE.get(
            seg.section_type.value if seg.section_type else "", ""
        )
        parts = [p for p in [scene_words, shot_mode] if p]
        sys_prompt_raw = ", ".join(parts) if parts else text
        # Apply content-safety substitution
        sys_prompt = _SAFE_SUB_RE.sub(
            lambda m: _CONTENT_SAFE_SUBS[m.group(0).lower()], sys_prompt_raw
        )
        system_prompts.append(sys_prompt)
        section_types.append(seg.section_type.value if seg.section_type else "unknown")

    return baseline_prompts, system_prompts, section_types

# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def run_evaluation():
    header("PROMPT QUALITY EVALUATION -- Baseline vs. Full System (7 Songs)")
    print(
        "Baseline : raw lyric text used verbatim as the generation prompt.\n"
        "System   : VISUAL-first ordering + section shot mode + content-safety\n"
        "           substitution applied (no image generation needed).\n"
        "\nSongs are held-out from the 10-song ablation corpus.\n"
    )

    # Per-song metric rows
    m1_rows = []  # VISUAL at pos-1
    m2_rows = []  # avg VISUAL nouns
    m3_rows = []  # shot mode coverage
    m4_rows = []  # content-safety compliance
    m5_rows = []  # prompt diversity

    # Aggregates
    agg = {
        "b_pos1": 0, "s_pos1": 0,
        "b_vis":  0, "s_vis":  0,
        "b_shot": 0, "s_shot": 0,
        "b_safe": 0, "s_safe": 0,
        "n_total": 0, "n_songs": 0,
        "b_ttr": 0.0, "s_ttr": 0.0,
    }

    for song_name, lyrics_path in SONGS.items():
        p = Path(lyrics_path)
        if not p.exists():
            print(f"  [skip] {song_name}: file not found at {lyrics_path}")
            continue

        try:
            bl, sys_, sects = build_prompts(lyrics_path)
        except Exception as exc:
            print(f"  [skip] {song_name}: {exc}")
            continue

        n = len(bl)
        if n == 0:
            continue

        # M1 -- VISUAL noun at position 1
        b_pos1 = sum(1 for p_ in bl  if _is_visual_word(_pos1_token(p_)))
        s_pos1 = sum(1 for p_ in sys_ if _is_visual_word(_pos1_token(p_)))

        # M2 -- average VISUAL noun count per prompt
        b_vis_total = sum(_visual_noun_count(p_) for p_ in bl)
        s_vis_total = sum(_visual_noun_count(p_) for p_ in sys_)
        b_vis_avg = b_vis_total / n
        s_vis_avg = s_vis_total / n

        # M3 -- section shot mode present
        b_shot = sum(1 for p_ in bl  if _has_shot_mode(p_))
        s_shot = sum(1 for p_ in sys_ if _has_shot_mode(p_))

        # M4 -- content-safety compliance (no raw triggering terms)
        b_safe = sum(1 for p_ in bl  if _content_safe(p_))
        s_safe = sum(1 for p_ in sys_ if _content_safe(p_))

        # M5 -- prompt diversity (type-token ratio)
        b_ttr = _type_token_ratio(bl)
        s_ttr = _type_token_ratio(sys_)

        # Aggregate
        agg["b_pos1"]   += b_pos1
        agg["s_pos1"]   += s_pos1
        agg["b_vis"]    += b_vis_total
        agg["s_vis"]    += s_vis_total
        agg["b_shot"]   += b_shot
        agg["s_shot"]   += s_shot
        agg["b_safe"]   += b_safe
        agg["s_safe"]   += s_safe
        agg["b_ttr"]    += b_ttr
        agg["s_ttr"]    += s_ttr
        agg["n_total"]  += n
        agg["n_songs"]  += 1

        sn = song_name[:16]
        m1_rows.append([sn, n,
            f"{b_pos1}/{n} ({100*b_pos1//n}%)",
            f"{s_pos1}/{n} ({100*s_pos1//n}%)",
            f"+{s_pos1 - b_pos1}"])
        m2_rows.append([sn, n,
            f"{b_vis_avg:.2f}",
            f"{s_vis_avg:.2f}",
            f"+{s_vis_avg - b_vis_avg:.2f}"])
        m3_rows.append([sn, n,
            f"{b_shot}/{n} ({100*b_shot//n}%)",
            f"{s_shot}/{n} ({100*s_shot//n}%)",
            f"+{s_shot - b_shot}"])
        m4_rows.append([sn, n,
            f"{b_safe}/{n} ({100*b_safe//n}%)",
            f"{s_safe}/{n} ({100*s_safe//n}%)",
            f"+{s_safe - b_safe}"])
        m5_rows.append([sn, n,
            f"{b_ttr:.3f}",
            f"{s_ttr:.3f}",
            f"+{s_ttr - b_ttr:+.3f}"])

    N = agg["n_total"]
    K = agg["n_songs"]
    if N == 0:
        print("No songs processed -- check lyrics paths.")
        return

    # ------------------------------------------------------------------
    # Print results per metric
    # ------------------------------------------------------------------

    HDR = ["Song", "Segs", "Baseline", "System", "Delta"]
    WW  = [18, 5, 22, 22, 8]

    print()
    print("M1 -- VISUAL noun at token position 1")
    print("     (SDXL's CLIP encoder weights position-1 tokens most heavily)")
    fmt_table(HDR, m1_rows, WW)
    b1 = agg["b_pos1"]; s1 = agg["s_pos1"]
    print(f"  AGGREGATE: baseline {b1}/{N} ({100*b1//N}%)  ->  "
          f"system {s1}/{N} ({100*s1//N}%)  [+{s1-b1} segments, "
          f"+{100*s1//N - 100*b1//N} pp]")

    print()
    print("M2 -- Average VISUAL nouns per prompt (imagery density)")
    fmt_table(HDR, m2_rows, WW)
    bv = agg["b_vis"]/N; sv = agg["s_vis"]/N
    print(f"  AGGREGATE: baseline {bv:.2f}  ->  system {sv:.2f}  "
          f"[+{sv-bv:.2f} nouns/prompt on average]")

    print()
    print("M3 -- Section shot mode injected")
    print("     (baseline always 0%; system injects when headers present)")
    fmt_table(HDR, m3_rows, WW)
    b3 = agg["b_shot"]; s3 = agg["s_shot"]
    print(f"  AGGREGATE: baseline {b3}/{N} (0%)  ->  "
          f"system {s3}/{N} ({100*s3//N}%)")

    print()
    print("M4 -- Content-safety compliance (no raw triggering terms in output)")
    fmt_table(HDR, m4_rows, WW)
    b4 = agg["b_safe"]; s4 = agg["s_safe"]
    print(f"  AGGREGATE: baseline {b4}/{N} ({100*b4//N}%)  ->  "
          f"system {s4}/{N} ({100*s4//N}%)")

    print()
    print("M5 -- Prompt diversity (type-token ratio across a song's prompt set)")
    print("     Higher = more visually distinct images across the video")
    fmt_table(HDR, m5_rows, WW)
    bt = agg["b_ttr"]/K; st = agg["s_ttr"]/K
    print(f"  AGGREGATE: baseline {bt:.3f}  ->  system {st:.3f}  "
          f"[{'+' if st>=bt else ''}{st-bt:.3f}]")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------

    header("SUMMARY -- Baseline vs. System (7 Songs, " + str(N) + " Segments)")
    print()
    sum_rows = [
        ["M1  VISUAL noun at pos-1",
         f"{100*agg['b_pos1']//N}%",
         f"{100*agg['s_pos1']//N}%",
         f"+{100*agg['s_pos1']//N - 100*agg['b_pos1']//N} pp"],
        ["M2  Avg VISUAL nouns/prompt",
         f"{agg['b_vis']/N:.2f}",
         f"{agg['s_vis']/N:.2f}",
         f"+{agg['s_vis']/N - agg['b_vis']/N:.2f}"],
        ["M3  Section shot mode coverage",
         "0%",
         f"{100*agg['s_shot']//N}%",
         f"+{100*agg['s_shot']//N} pp"],
        ["M4  Content-safety compliance",
         f"{100*agg['b_safe']//N}%",
         f"{100*agg['s_safe']//N}%",
         f"+{100*agg['s_safe']//N - 100*agg['b_safe']//N} pp"],
        ["M5  Prompt diversity (TTR)",
         f"{agg['b_ttr']/K:.3f}",
         f"{agg['s_ttr']/K:.3f}",
         f"{'+' if agg['s_ttr']>=agg['b_ttr'] else ''}{(agg['s_ttr']-agg['b_ttr'])/K:.3f}"],
    ]
    fmt_table(["Metric", "Baseline", "System", "Delta"], sum_rows, [30, 12, 12, 12])

    print()
    print("Reproducible: run 'python prompt_quality_eval.py' to regenerate.")
    print("No image generation.  No external participants.  No cost.")
    print("-" * W)


if __name__ == "__main__":
    run_evaluation()
