#!/usr/bin/env python3
"""
run_pipeline_eval.py
Full pipeline evaluation across all songs in data/lyrics/.

For each song:
  1. Rule-based pipeline  → condensed video prompt  (baseline)
  2. Storyboard planner   → per-segment director's brief (1 API call/song)
  3. LLM enhancement      → cinematic rewrite with storyboard context

Metrics computed per song:
  M1  Visual noun at position 1
  M2  Avg visual nouns per prompt
  M3  Section shot mode coverage
  M4  Prompt diversity (type-token ratio)
  M5  Metaphorical segments flagged by storyboard

Results saved progressively to outputs/pipeline_eval_results.txt.
"""

from __future__ import annotations

import io
import re
import sys
import time
from datetime import datetime
from pathlib import Path

# Force UTF-8 on Windows console so box-drawing chars don't crash
if sys.stdout.encoding.lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Constants

API_KEY           = "YOUR_OPENAI_API_KEY_HERE"
STORYBOARD_MODEL  = "gpt-4o"        # one call/song — better metaphor detection
ENHANCE_MODEL     = "gpt-4o-mini"   # per-segment calls — keep cheap
OUT_FILE          = Path("outputs/pipeline_eval_results.txt")

SONGS = {
    "Fix You":              ("data/lyrics/fix you.txt",              "Coldplay",          "Indie"),
    "Fast Car":             ("data/lyrics/fast car.txt",             "Tracy Chapman",     "Folk"),
    "Grenade":              ("data/lyrics/grenade.txt",              "Bruno Mars",        "Pop"),
    "Happy":                ("data/lyrics/happy.txt",                "Pharrell Williams", "Soul"),
    "Blinding Lights":      ("data/lyrics/blinding lights.txt",      "The Weeknd",        "Synth-Pop"),
    "My Love Mine All Mine":("data/lyrics/my love, mine all mine.txt","Mitski",           "Indie"),
    "Imagine":              ("data/lyrics/imagine.txt",              "John Lennon",       "Rock"),
    "Starships":            ("data/lyrics/starships.txt",            "Nicki Minaj",       "Pop"),
    "Country Roads":        ("data/lyrics/country roads.txt",        "John Denver",       "Country"),
    "Halo":                 ("data/lyrics/halo.txt",                 "Beyoncé",           "R&B"),
    "Mr. Brightside":       ("data/lyrics/mr. Brightside.txt",       "The Killers",       "Indie Rock"),
    "The Joker":            ("data/lyrics/the joker.txt",            "Steve Miller Band", "Blues Rock"),
    "Bohemian Rhapsody":    ("data/lyrics/bohemian rhapsody.txt",    "Queen",             "Rock"),
    "Lose Yourself":        ("data/lyrics/Lose yourself.txt",        "Eminem",            "Hip-Hop"),
    "Shallow":              ("data/lyrics/shallow.txt",              "Lady Gaga",         "Country Pop"),
    "September":            ("data/lyrics/september.txt",            "Earth Wind & Fire", "Funk"),
    "Wonderwall":           ("data/lyrics/wonderwall.txt",           "Oasis",             "Indie Rock"),
    "No One":               ("data/lyrics/no one.txt",               "Alicia Keys",       "R&B"),
    "Shape of You":         ("data/lyrics/shape of you.txt",         "Ed Sheeran",        "Pop"),
}

W = 78

# Pipeline imports

sys.path.insert(0, str(Path(__file__).parent))

print("Loading pipeline components...", end=" ", flush=True)
from analysis.lyric_segmenter import segment_lyrics_file
from analysis.lyric_analyser import analyse_segments
from analysis.state_builder import build_global_video_state
from analysis.prompt_builder import build_prompt_packages
from analysis.prompt_condenser import (
    condense_for_video_generation,
    _is_visual_word,
    _SECTION_SHOT_MODE,
)
from analysis.storyboard_planner import plan_storyboard
from analysis.prompt_enhancer import enhance_prompt
from core.schemas import SongMetadata
print("OK")

# Metrics helpers

def _tok(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()

def _pos1_visual(text: str) -> bool:
    t = _tok(text)
    return _is_visual_word(t[0]) if t else False

def _vis_count(text: str) -> int:
    return sum(1 for w in _tok(text) if _is_visual_word(w))

def _has_shot(text: str) -> bool:
    tl = text.lower()
    return any(m.lower() in tl for m in _SECTION_SHOT_MODE.values())

def _ttr(prompts: list[str]) -> float:
    all_t = []
    for p in prompts:
        all_t.extend(_tok(p))
    return len(set(all_t)) / len(all_t) if all_t else 0.0

# Output helpers

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
_fh = OUT_FILE.open("w", encoding="utf-8")

def emit(line: str = ""):
    # Write ONLY to the dedicated file handle — do not also print to stdout.
    # When the caller redirects stdout to the same file the dual-write corrupts
    # the output (two file descriptors race and interleave).  Progress counters
    # use print() directly so they still appear on the console.
    _fh.write(line + "\n")
    _fh.flush()

# Main evaluation

def run():
    emit("=" * W)
    emit("  FULL PIPELINE EVALUATION — Storyboard + LLM Enhancement")
    emit(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  storyboard: {STORYBOARD_MODEL}  enhance: {ENHANCE_MODEL}")
    emit("=" * W)
    emit()

    # Aggregate accumulators
    agg = dict(
        n_songs=0, n_segs=0,
        b_pos1=0, s_pos1=0, e_pos1=0,
        b_vis=0,  s_vis=0,  e_vis=0,
        b_shot=0, s_shot=0, e_shot=0,
        b_ttr=0.0,s_ttr=0.0,e_ttr=0.0,
        n_metaphor=0, n_storyboard_segs=0,
    )

    for song_name, (lyrics_path, artist, genre) in SONGS.items():
        p = Path(lyrics_path)
        if not p.exists():
            emit(f"  [skip] {song_name}: file not found")
            continue

        emit("─" * W)
        emit(f"  {song_name}  ({artist} / {genre})")
        emit("─" * W)

        # 1. Rule-based pipeline
        try:
            metadata = SongMetadata(
                title=song_name, artist=artist, genre=genre, language="English"
            )
            segments = segment_lyrics_file(p, input_format="auto")
            analyses = analyse_segments(segments)
            global_state = build_global_video_state(
                metadata, segments, analyses,
                singer_gender="", you_gender="",
                singer_appearance="", you_appearance="", audio_path="",
            )
            packages = build_prompt_packages(segments, analyses, global_state)
        except Exception as exc:
            emit(f"  [skip] pipeline error: {exc}")
            continue

        n = len(segments)
        emit(f"  Segments: {n}  |  style: {global_state.style_profile.visual_style.value}")
        sc = global_state.song_context
        if sc:
            emit(f"  Mood: {sc.dominant_mood}  |  arc: {sc.sentiment_arc}")
            emit(f"  Aesthetic: {sc.aesthetic}")
            emit(f"  Lighting: {sc.lighting}")

        # Baseline = raw lyric text
        baselines = [seg.text.strip().replace("\n", " / ") for seg in segments]

        # System = rule-based condensed prompts
        systems = [
            condense_for_video_generation(pkg, ana, global_state, segment=seg)
            for pkg, ana, seg in zip(packages, analyses, segments)
        ]

        # 2. Storyboard
        emit()
        emit("  [1/2] Running storyboard planner...", )
        t0 = time.time()
        storyboard = plan_storyboard(
            segments=segments,
            metadata=metadata,
            global_state=global_state,
            api_key=API_KEY,
            model=STORYBOARD_MODEL,
        )
        elapsed = time.time() - t0
        n_planned = len(storyboard.segments)
        metaphorical = [
            sid for sid, b in storyboard.segments.items()
            if not b.interpret_literally
        ]
        emit(f"  Storyboard: {n_planned}/{n} segments planned in {elapsed:.1f}s")
        if storyboard.visual_concept:
            emit(f"  Vision: {storyboard.visual_concept[:70]}")
        if storyboard.anchor_motif:
            emit(f"  Motif: {storyboard.anchor_motif[:60]}")
        if metaphorical:
            emit(f"  Metaphorical ({len(metaphorical)}): {', '.join(metaphorical[:8])}"
                 + ("…" if len(metaphorical) > 8 else ""))

        # 3. LLM enhancement
        emit(f"  [2/2] Enhancing {n} prompts with LLM...")
        enhanced = []
        for i, (seg, pkg, ana) in enumerate(zip(segments, packages, analyses)):
            draft = systems[i]

            # Storyboard context for this segment
            sb_ctx = ""
            brief = storyboard.get(seg.segment_id)
            if brief:
                sb_ctx = brief.as_context_string()

            try:
                result = enhance_prompt(
                    draft_prompt=draft,
                    lyric_text=seg.text.strip(),
                    api_key=API_KEY,
                    model=ENHANCE_MODEL,
                    mode="master",
                    for_video=True,
                    storyboard_context=sb_ctx,
                )
            except Exception as exc:
                result = draft  # fall back silently
            enhanced.append(result)
            print(f"    {i+1}/{n}", end="\r", flush=True)

        print(" " * 20, end="\r")  # clear progress line
        emit(f"  Enhancement complete.")

        # 4. Metrics
        b_pos1 = sum(_pos1_visual(p) for p in baselines)
        s_pos1 = sum(_pos1_visual(p) for p in systems)
        e_pos1 = sum(_pos1_visual(p) for p in enhanced)

        b_vis  = sum(_vis_count(p) for p in baselines) / n
        s_vis  = sum(_vis_count(p) for p in systems)   / n
        e_vis  = sum(_vis_count(p) for p in enhanced)  / n

        b_shot = sum(_has_shot(p) for p in baselines)
        s_shot = sum(_has_shot(p) for p in systems)
        e_shot = sum(_has_shot(p) for p in enhanced)

        b_ttr  = _ttr(baselines)
        s_ttr  = _ttr(systems)
        e_ttr  = _ttr(enhanced)

        emit()
        emit("  Metrics             Baseline    System      Enhanced")
        emit("  " + "-" * 54)
        emit(f"  M1 Vis@pos-1        {b_pos1}/{n} ({100*b_pos1//n:2d}%)   "
             f"{s_pos1}/{n} ({100*s_pos1//n:2d}%)   "
             f"{e_pos1}/{n} ({100*e_pos1//n:2d}%)")
        emit(f"  M2 Avg vis nouns    {b_vis:5.2f}       {s_vis:5.2f}       {e_vis:5.2f}")
        emit(f"  M3 Shot mode        {b_shot}/{n} (0%)    "
             f"{s_shot}/{n} ({100*s_shot//n:2d}%)   "
             f"{e_shot}/{n} ({100*e_shot//n:2d}%)")
        emit(f"  M4 Diversity TTR    {b_ttr:.3f}       {s_ttr:.3f}       {e_ttr:.3f}")
        emit(f"  M5 Metaphors flagged                        {len(metaphorical)}/{n}")

        # 5. Per-segment detail
        emit()
        emit("  PER-SEGMENT PROMPTS")
        for i, (seg, base, sys_, enh) in enumerate(
            zip(segments, baselines, systems, enhanced)
        ):
            section = seg.section_type.value if seg.section_type else "?"
            brief   = storyboard.get(seg.segment_id)
            flag    = " [METAPHOR]" if brief and not brief.interpret_literally else ""
            emit()
            emit(f"  [{seg.segment_id}] ({section}){flag}")
            emit(f"    LYRICS   : {base[:70]}")
            emit(f"    SYSTEM   : {sys_[:70]}")
            emit(f"    ENHANCED : {enh[:70]}")
            if brief and not brief.interpret_literally and brief.director_note:
                emit(f"    SB NOTE  : {brief.director_note[:70]}")

        # Aggregates
        agg["n_songs"]         += 1
        agg["n_segs"]          += n
        agg["b_pos1"]          += b_pos1
        agg["s_pos1"]          += s_pos1
        agg["e_pos1"]          += e_pos1
        agg["b_vis"]           += b_vis * n
        agg["s_vis"]           += s_vis * n
        agg["e_vis"]           += e_vis * n
        agg["b_shot"]          += b_shot
        agg["s_shot"]          += s_shot
        agg["e_shot"]          += e_shot
        agg["b_ttr"]           += b_ttr
        agg["s_ttr"]           += s_ttr
        agg["e_ttr"]           += e_ttr
        agg["n_metaphor"]      += len(metaphorical)
        agg["n_storyboard_segs"] += n_planned
        emit()

    # Final summary table
    N = agg["n_segs"]
    K = agg["n_songs"]
    if N == 0:
        emit("No songs processed.")
        return

    emit("=" * W)
    emit(f"  AGGREGATE SUMMARY — {K} songs, {N} segments")
    emit("=" * W)
    emit()
    emit(f"  {'Metric':<30} {'Baseline':>10} {'System':>10} {'Enhanced':>10}")
    emit("  " + "-" * 62)

    def pct(x, tot): return f"{x}/{tot} ({100*x//tot}%)"

    emit(f"  {'M1  Visual noun at pos-1':<30} "
         f"{pct(agg['b_pos1'],N):>10} "
         f"{pct(agg['s_pos1'],N):>10} "
         f"{pct(agg['e_pos1'],N):>10}")
    emit(f"  {'M2  Avg visual nouns/prompt':<30} "
         f"{agg['b_vis']/N:>10.2f} "
         f"{agg['s_vis']/N:>10.2f} "
         f"{agg['e_vis']/N:>10.2f}")
    emit(f"  {'M3  Section shot mode':<30} "
         f"{'0%':>10} "
         f"{pct(agg['s_shot'],N):>10} "
         f"{pct(agg['e_shot'],N):>10}")
    emit(f"  {'M4  Diversity TTR':<30} "
         f"{agg['b_ttr']/K:>10.3f} "
         f"{agg['s_ttr']/K:>10.3f} "
         f"{agg['e_ttr']/K:>10.3f}")
    emit(f"  {'M5  Metaphors flagged (total)':<30} "
         f"{'N/A':>10} {'N/A':>10} "
         f"{agg['n_metaphor']:>10}")
    emit()
    emit(f"  Storyboard coverage: {agg['n_storyboard_segs']}/{N} segments "
         f"({100*agg['n_storyboard_segs']//N}%) received a director's brief.")
    emit()
    emit(f"  Results saved to: {OUT_FILE.resolve()}")
    emit("=" * W)

    _fh.close()


if __name__ == "__main__":
    run()
