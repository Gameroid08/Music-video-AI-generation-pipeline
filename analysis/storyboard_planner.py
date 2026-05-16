"""
analysis/storyboard_planner.py
Song-level visual storyboard planning via LLM.

The rule-based pipeline processes each lyric segment largely in isolation.
This module adds a pre-pass that reads ALL the lyrics at once and asks an
LLM to produce a director's storyboard — a coherent visual plan for the
whole video before any per-segment prompts are generated.

The storyboard solves two concrete problems identified during evaluation:

  1.  Literal / metaphorical confusion
      e.g. "Is it fast enough so we can fly away?" → LLM interprets as
      physical flight.  The storyboard flags such lines as metaphorical and
      supplies a concrete camera substitute ("two people in a speeding car,
      wind through windows").

  2.  Clip-to-clip incoherence
      Without a song-level plan, unrelated nouns dominate adjacent clips,
      causing Kling's object-morphing artefacts.  Anchor setting /
      characters / motif in the storyboard keep every segment visually tied
      to the same world.

Chunking:  Songs with more than CHUNK_SIZE segments are split into batches.
           Each batch is a separate API call; song-level context established
           in the first batch is passed to subsequent ones for consistency.
           This avoids JSON output-token limits that caused Fast Car (69 segs)
           to fail with a single-call approach.

Default model:  gpt-4o — called once (or a small number of times) per song
                so the cost step-up vs gpt-4o-mini is negligible, and the
                quality improvement (metaphor detection, consistency) is large.

Fail-safe:  Any error (network, JSON parse, bad key) returns an empty
            SongStoryboard and the pipeline continues unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from core.schemas import GlobalVideoState, LyricSegment, SongMetadata


# Storyboard data model

@dataclass
class StoryboardBrief:
    """Per-segment visual direction from the song-level storyboard."""
    segment_id:       str
    setting:          str   = ""   # where the scene takes place
    characters:       str   = ""   # who is visible on screen
    visual_action:    str   = ""   # what the camera shows happening
    emotional_tone:   str   = ""   # mood / atmosphere
    interpret_literally: bool = True
    director_note:    str   = ""   # concrete image substitute when metaphorical

    def as_context_string(self) -> str:
        """
        Short one-paragraph summary suitable for injection into an LLM
        enhancement prompt as additional director's context.
        """
        parts = []
        if self.setting:
            parts.append(f"Setting: {self.setting}.")
        if self.characters:
            parts.append(f"Characters: {self.characters}.")
        if self.visual_action:
            parts.append(f"Action: {self.visual_action}.")
        if self.emotional_tone:
            parts.append(f"Tone: {self.emotional_tone}.")
        if not self.interpret_literally and self.director_note:
            parts.append(
                f"Director note (this lyric is METAPHORICAL — show instead): "
                f"{self.director_note}."
            )
        return "  ".join(parts)


@dataclass
class SongStoryboard:
    """Song-level visual concept plus per-segment briefs."""
    visual_concept:    str = ""   # one-sentence director's vision
    anchor_setting:    str = ""   # primary recurring location
    anchor_characters: str = ""   # consistent character description
    anchor_motif:      str = ""   # recurring visual symbol
    segments: Dict[str, StoryboardBrief] = field(default_factory=dict)

    def get(self, segment_id: str) -> Optional[StoryboardBrief]:
        return self.segments.get(segment_id)


# System prompt

_SYSTEM_PROMPT = """\
You are a music video director creating a visual storyboard for an AI video generator.
Given song lyrics split into numbered segments, create a coherent visual plan for the
whole video that a camera crew could follow scene-by-scene.

CRITICAL RULES:
1. Return ONLY valid JSON — no markdown fences, no prose, no explanation.
2. Use the exact segment_ids provided — never invent new ones.
3. Decide for each segment whether the lyric is LITERAL (show exactly what it says)
   or METAPHORICAL (the lyric uses figurative language — a camera cannot show it
   directly).  When metaphorical, provide a concrete visual substitute in
   director_note that grounds the imagery in something physically visible.
4. Maintain consistent characters, setting, and visual motifs across segments.
   The video should feel like one continuous piece of cinema, not a slideshow.
5. Keep each field short (under 20 words).  These are notes to a cinematographer,
   not full prose paragraphs.

Output JSON schema (all fields required):
{
  "song_visual_concept": "<one-sentence director's vision for the whole video>",
  "anchor_setting": "<primary location(s) that recur throughout>",
  "anchor_characters": "<who appears and their consistent visual description>",
  "anchor_motif": "<the recurring visual symbol or object that ties the video together>",
  "segments": [
    {
      "segment_id": "seg_001",
      "setting": "<where this scene takes place>",
      "characters": "<who is visible>",
      "visual_action": "<what the camera shows happening>",
      "emotional_tone": "<mood/atmosphere in 3-5 words>",
      "interpret_literally": true,
      "director_note": "<if metaphorical: what concrete image replaces it; else empty>"
    }
  ]
}
"""


# Chunking constant

CHUNK_SIZE = 40  # max segments per storyboard API call


# Public API

def plan_storyboard(
    segments:     List[LyricSegment],
    metadata:     SongMetadata,
    global_state: GlobalVideoState,
    api_key:      str,
    model:        str = "gpt-4o",
    base_url:     Optional[str] = None,
    chunk_size:   int = CHUNK_SIZE,
) -> SongStoryboard:
    """
    Generate a song-level visual storyboard via one or more LLM calls.

    Songs with more than ``chunk_size`` segments are split into batches.
    Song-level context (visual concept, setting, characters, motif) is
    established in the first batch and passed to subsequent ones so the
    video feels continuous across batch boundaries.

    Returns a populated ``SongStoryboard`` on success, or an empty one
    (``SongStoryboard()``) on any failure — the pipeline continues unchanged.

    Parameters
    ----------
    segments     : All lyric segments for the song (ordered).
    metadata     : Song title / artist / genre.
    global_state : Pre-built global video state (motifs, mood arc, etc.).
    api_key      : OpenAI / compatible API key.
    model        : Chat model ID (default ``gpt-4o``).
    base_url     : Optional custom endpoint (Groq, Together, Ollama, etc.).
    chunk_size   : Maximum segments per API call (default 40).
    """
    if not api_key or not segments:
        return SongStoryboard()

    try:
        from openai import OpenAI
    except ImportError:
        print(
            "[storyboard_planner] ⚠ openai package not installed — "
            "run: pip install openai",
            flush=True,
        )
        return SongStoryboard()

    client_kwargs: dict = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    # Single-call path (short songs)
    if len(segments) <= chunk_size:
        return _call_api(client, model, segments, metadata, global_state)

    # Chunked path (long songs)
    chunks = [
        segments[i : i + chunk_size]
        for i in range(0, len(segments), chunk_size)
    ]
    n_chunks = len(chunks)
    print(
        f"[storyboard_planner] {len(segments)} segments → {n_chunks} chunks of ≤{chunk_size}",
        flush=True,
    )

    # First chunk: establishes song-level metadata
    first_board = _call_api(client, model, chunks[0], metadata, global_state)
    all_briefs: Dict[str, StoryboardBrief] = dict(first_board.segments)

    # Subsequent chunks: pass established context to keep visual consistency
    for idx, chunk in enumerate(chunks[1:], start=2):
        print(f"[storyboard_planner]   chunk {idx}/{n_chunks}…", flush=True)
        partial = _call_api(
            client, model, chunk, metadata, global_state,
            established=first_board,
        )
        all_briefs.update(partial.segments)

    return SongStoryboard(
        visual_concept    = first_board.visual_concept,
        anchor_setting    = first_board.anchor_setting,
        anchor_characters = first_board.anchor_characters,
        anchor_motif      = first_board.anchor_motif,
        segments          = all_briefs,
    )


# Internal helpers

def _call_api(
    client,
    model:        str,
    segments:     List[LyricSegment],
    metadata:     SongMetadata,
    global_state: GlobalVideoState,
    established:  Optional[SongStoryboard] = None,
) -> SongStoryboard:
    """
    Single storyboard API call for ``segments``.

    When ``established`` is supplied (chunked path, chunk ≥ 2), the existing
    song-level context is injected into the prompt so the model maintains
    visual consistency with clips already planned.
    """
    user_msg = _build_user_message(segments, metadata, global_state, established)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=4096,
            temperature=0.4,
            response_format={"type": "json_object"},
        )
        raw = (response.choices[0].message.content or "").strip()
        return _parse_response(raw, segments)
    except Exception as exc:
        print(
            f"[storyboard_planner] ⚠ API error ({type(exc).__name__}): {exc}",
            flush=True,
        )
        return SongStoryboard()


def _build_user_message(
    segments:     List[LyricSegment],
    metadata:     SongMetadata,
    global_state: GlobalVideoState,
    established:  Optional[SongStoryboard] = None,
) -> str:
    """Format the lyrics + song context as the LLM user message.

    When ``established`` is provided (continuation chunk), the already-decided
    song-level context is included so the model stays visually consistent.
    """
    lines: List[str] = []

    # Song header
    title  = metadata.title  or "Unknown"
    artist = metadata.artist or "Unknown"
    genre  = metadata.genre  or "Unknown"
    lines.append(f"Song: {title} — {artist}")
    lines.append(f"Genre: {genre}")

    # Global context from the rule-based analyser
    song_ctx = global_state.song_context
    if song_ctx:
        lines.append(f"Dominant mood: {song_ctx.dominant_mood}")
        lines.append(f"Sentiment arc: {song_ctx.sentiment_arc}")
        if song_ctx.setting:
            lines.append(f"Inferred setting: {song_ctx.setting}")

    motifs = global_state.recurring_motifs[:5]
    if motifs:
        lines.append(f"Recurring motifs: {', '.join(motifs)}")

    # Carry-over context for continuation chunks
    if established:
        lines.append("")
        lines.append("ESTABLISHED VISUAL CONTEXT (already decided — maintain consistency):")
        if established.visual_concept:
            lines.append(f"  Visual concept : {established.visual_concept}")
        if established.anchor_setting:
            lines.append(f"  Anchor setting : {established.anchor_setting}")
        if established.anchor_characters:
            lines.append(f"  Characters     : {established.anchor_characters}")
        if established.anchor_motif:
            lines.append(f"  Motif          : {established.anchor_motif}")
        lines.append(
            "Your song_visual_concept / anchor_* fields MUST match the above."
        )

    lines.append("")
    lines.append("Lyric segments (in order):")
    lines.append("─" * 60)

    for seg in segments:
        section = ""
        if seg.section_type:
            sec_val = (
                seg.section_type.value
                if hasattr(seg.section_type, "value")
                else str(seg.section_type)
            )
            if sec_val and sec_val.lower() not in ("unknown", ""):
                section = f" ({sec_val})"
        text = seg.text.strip().replace("\n", " / ")
        lines.append(f"[{seg.segment_id}]{section}  {text}")

    lines.append("─" * 60)
    lines.append("")
    lines.append(
        "Create a storyboard that makes this video feel continuous and emotionally coherent. "
        "Flag any figurative language so the AI generator receives a concrete visual substitute "
        "instead of a literal-impossible image."
    )

    return "\n".join(lines)


def _parse_response(raw: str, segments: List[LyricSegment]) -> SongStoryboard:
    """
    Parse the LLM JSON response into a ``SongStoryboard``.

    Falls back gracefully:
    - If top-level JSON parse fails → return empty SongStoryboard
    - If individual segment entries are malformed → skip them (others still work)
    - Missing optional fields are silently defaulted to ""
    """
    # Strip any accidental markdown fences the model might add despite instructions
    cleaned = re.sub(r"^```[a-z]*\n?", "", raw.strip(), flags=re.MULTILINE)
    cleaned = re.sub(r"\n?```$", "", cleaned.strip())

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        print(f"[storyboard_planner] ⚠ JSON parse error: {exc}", flush=True)
        return SongStoryboard()

    if not isinstance(data, dict):
        print("[storyboard_planner] ⚠ Unexpected response shape (not a dict).", flush=True)
        return SongStoryboard()

    # Build segment map for fast lookup
    known_ids = {seg.segment_id for seg in segments}

    seg_briefs: Dict[str, StoryboardBrief] = {}
    for entry in data.get("segments", []):
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("segment_id", "")).strip()
        if not sid or sid not in known_ids:
            continue
        seg_briefs[sid] = StoryboardBrief(
            segment_id       = sid,
            setting          = str(entry.get("setting",        "")).strip(),
            characters       = str(entry.get("characters",     "")).strip(),
            visual_action    = str(entry.get("visual_action",  "")).strip(),
            emotional_tone   = str(entry.get("emotional_tone", "")).strip(),
            interpret_literally = bool(entry.get("interpret_literally", True)),
            director_note    = str(entry.get("director_note",  "")).strip(),
        )

    storyboard = SongStoryboard(
        visual_concept    = str(data.get("song_visual_concept", "")).strip(),
        anchor_setting    = str(data.get("anchor_setting",      "")).strip(),
        anchor_characters = str(data.get("anchor_characters",   "")).strip(),
        anchor_motif      = str(data.get("anchor_motif",        "")).strip(),
        segments          = seg_briefs,
    )

    return storyboard
