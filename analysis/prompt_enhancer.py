"""
analysis/prompt_enhancer.py
Optional LLM-powered prompt enhancement via any OpenAI-compatible API.

After the rule-based condenser produces a structured prompt, this module
can optionally send it to a chat model (default: gpt-4o-mini) for a
cinematic rewrite that preserves the scene intent but adds specificity,
texture, and camera language that diffusion models respond to well.

Costs (approximate at 2025 rates):
    gpt-4o-mini : ~$0.00015 / 1K input tokens, ~$0.0006 / 1K output tokens
    A typical prompt round-trip ≈ 200 tokens → ~$0.00009 per segment
    30 segments ≈ $0.003 total — negligible.

Two modes
---------
    normal  — General cinematic rewrite under 120 words.  Fast, low cost.
    master  — Structured 5-dimension rewrite (Hunyuan-style):
              theme · subjects · actions · atmosphere · camera/style.
              Produces richer, more composed prompts at the same cost.

Compatibility
-------------
Requires ``openai >= 1.0`` (``pip install openai``).  Any OpenAI-compatible
endpoint can be used by setting ``base_url`` — e.g. Groq, Together, Ollama
with an OpenAI-shim, or a self-hosted LLM via LM Studio.
"""

from __future__ import annotations

from typing import Callable, List, Optional

# System prompts

_SYSTEM_NORMAL = (
    "You are a prompt engineer specialising in AI image and video generation.\n"
    "Rewrite the given generation prompt to be more vivid, specific, and "
    "cinematically precise — the kind that makes a diffusion model produce "
    "a compelling, well-composed frame.\n"
    "Rules:\n"
    "- Keep it under 120 words.\n"
    "- Preserve the scene setting, mood, and subject from the original.\n"
    "- Add precise lighting, colour, and camera language.\n"
    "- ALWAYS begin with a strong visual subject or noun phrase "
    "(e.g. 'A woman stands…', 'Rain-slicked streets…'). "
    "NEVER start with 'In a', 'As the', 'A scene where', or any preposition.\n"
    "- ALWAYS end with a camera shot description "
    "(e.g. 'medium close-up', 'wide establishing shot', 'tight handheld shot').\n"
    "- Output ONLY the rewritten prompt — no explanation, no labels."
)

_SYSTEM_MASTER = (
    "You are an expert cinematographer and AI prompt engineer.\n"
    "Rewrite the given prompt as a single flowing paragraph using five "
    "cinematic dimensions woven naturally into prose:\n"
    "  1. Theme / setting — the visual world and overall atmosphere\n"
    "  2. Subjects / objects — who or what fills the frame\n"
    "  3. Actions / motion — what is happening; any camera movement\n"
    "  4. Atmosphere — lighting quality, colour palette, mood, texture\n"
    "  5. Camera / style — shot type, focal length, artistic reference\n\n"
    "Rules:\n"
    "- Under 150 words.\n"
    "- Flowing prose only — no numbered lists, no labels, no headings.\n"
    "- Stay true to the lyric's emotional content and original scene.\n"
    "- ALWAYS begin with a strong visual subject or noun phrase "
    "(e.g. 'A young woman stands…', 'Amber street lights…', 'Crashing waves…'). "
    "NEVER open with 'In a', 'As the', 'A scene where', or any preposition or conjunction.\n"
    "- ALWAYS close with a camera shot description as the final clause "
    "(e.g. '…medium close-up', '…sweeping wide shot', '…tight handheld shot').\n"
    "- Output ONLY the rewritten prompt — no explanation."
)

# Public API


def enhance_prompt(
    draft_prompt: str,
    lyric_text: str = "",
    api_key: str = "",
    model: str = "gpt-4o-mini",
    mode: str = "master",
    base_url: Optional[str] = None,
    for_video: bool = False,
    storyboard_context: str = "",
) -> str:
    """
    Rewrite a condensed generation prompt using an OpenAI-compatible LLM.

    Returns the enhanced string on success, or ``draft_prompt`` unchanged
    if enhancement is not possible (missing key, import error, API error).

    Parameters
    ----------
    draft_prompt        : The condensed prompt produced by prompt_condenser.py.
    lyric_text          : The raw lyric segment text (provides emotional context).
    api_key             : OpenAI / compatible API key.
    model               : Chat model ID (default ``gpt-4o-mini``).
    mode                : ``"normal"`` or ``"master"`` (5-dimension rewrite).
    base_url            : Optional custom endpoint URL (Groq, Together, Ollama, etc.).
    for_video           : If True, frame the request as a video prompt rather than
                          a still-image prompt (keeps motion verbs, adds dynamics).
    storyboard_context  : Optional director's brief from the song-level storyboard
                          planner.  When present, the LLM is instructed to honour
                          the storyboard's setting / character / literal-vs-metaphor
                          decisions over any other interpretation.
    """
    if not api_key or not draft_prompt.strip():
        return draft_prompt

    try:
        from openai import OpenAI
    except ImportError:
        print("[prompt_enhancer] ⚠ openai package not installed — run: pip install openai", flush=True)
        return draft_prompt

    system = _SYSTEM_MASTER if mode == "master" else _SYSTEM_NORMAL
    medium = "video" if for_video else "image"

    lyric_ctx = f'Lyric line: "{lyric_text}"\n' if lyric_text.strip() else ""
    storyboard_ctx = (
        f"Director's storyboard brief for this segment:\n{storyboard_context}\n"
        f"IMPORTANT: honour the storyboard's setting, characters, and literal-vs-metaphor "
        f"interpretation above all other cues.\n\n"
        if storyboard_context.strip() else ""
    )
    user_msg = (
        f"{storyboard_ctx}"
        f"{lyric_ctx}"
        f"Current {medium} prompt:\n"
        f"{draft_prompt}\n\n"
        f"Rewrite:"
    )

    try:
        client_kwargs: dict = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        client = OpenAI(**client_kwargs)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=220,
            temperature=0.7,
        )
        enhanced = (response.choices[0].message.content or "").strip()
        return enhanced if enhanced else draft_prompt
    except Exception as exc:
        # Log the actual error so the user can diagnose key/model/network issues
        print(f"[prompt_enhancer] ⚠ API error ({type(exc).__name__}): {exc}", flush=True)
        return draft_prompt


def enhance_prompts_batch(
    items: List[dict],
    api_key: str,
    model: str = "gpt-4o-mini",
    mode: str = "master",
    base_url: Optional[str] = None,
    for_video: bool = False,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> List[str]:
    """
    Enhance a list of prompts sequentially, returning a parallel list of
    enhanced strings.  Falls back to the original prompt on any per-item failure.

    Parameters
    ----------
    items       : List of dicts, each containing:
                      ``draft_prompt``       (str) — the condensed prompt to rewrite
                      ``lyric_text``         (str) — the raw lyric line (optional)
                      ``storyboard_context`` (str) — director's brief (optional)
    api_key     : OpenAI / compatible API key.
    model       : Chat model ID.
    mode        : ``"normal"`` or ``"master"``.
    base_url    : Optional custom endpoint URL.
    for_video   : Frame request as video prompt if True.
    on_progress : Optional callback ``(completed: int, total: int)`` called
                  after each item completes.
    """
    total = len(items)
    results: List[str] = []

    for i, item in enumerate(items):
        enhanced = enhance_prompt(
            draft_prompt=item.get("draft_prompt", ""),
            lyric_text=item.get("lyric_text", ""),
            api_key=api_key,
            model=model,
            mode=mode,
            base_url=base_url,
            for_video=for_video,
            storyboard_context=item.get("storyboard_context", ""),
        )
        results.append(enhanced)
        if on_progress is not None:
            on_progress(i + 1, total)

    return results
