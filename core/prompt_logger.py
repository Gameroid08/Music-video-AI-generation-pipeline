"""
core/prompt_logger.py
Writes a human-readable prompt log file to the output directory for each
pipeline run.  One entry is appended per generated image so you can review
exactly what was sent to the model, in order.

Log location:  <output_dir>/prompts.log

Format per entry:
    ════════════════════════════════════════════
    [HH:MM:SS]  seg_001  ·  black-forest-labs/flux-schnell
    LYRIC:    "It's always better when we're together"
    ────────────────────────────────────────────
    POSITIVE:
      mango tree, warm pastoral folk aesthetic, golden afternoon haze,
      couple together in scene, soft natural light, warm amber palette,
      wistful joy, 35mm film photography, natural grain
    ────────────────────────────────────────────
    NEGATIVE:
      blurry, low quality, ...
    ════════════════════════════════════════════
"""
from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Optional


# One lock per log file path so concurrent threads don't interleave entries.
_file_locks: dict[str, threading.Lock] = {}
_locks_mutex = threading.Lock()


def _get_lock(path: str) -> threading.Lock:
    with _locks_mutex:
        if path not in _file_locks:
            _file_locks[path] = threading.Lock()
        return _file_locks[path]



def log_prompt(
    *,
    output_dir: str | Path,
    segment_id: str,
    lyric_text: str,
    positive_prompt: str,
    negative_prompt: str,
    model: str,
    nsfw_attempt: int = 0,
    reused: bool = False,
) -> Path:
    """
    Append one prompt entry to ``<output_dir>/prompts.log``.

    Parameters
    ----------
    output_dir       : same directory where the PNG is saved
    segment_id       : e.g. "seg_001"
    lyric_text       : the raw lyric line for this segment
    positive_prompt  : the final positive prompt string sent to the model
    negative_prompt  : the negative prompt string (empty string for FLUX)
    model            : model identifier, e.g. "black-forest-labs/flux-schnell"
    nsfw_attempt     : 0 = first attempt, 1 = sanitised, 2 = fallback
    reused           : True when this segment reused a previously generated image

    Returns
    -------
    Path of the log file.
    """
    log_path = Path(output_dir).parent / "prompts.log"
    lock = _get_lock(str(log_path))

    DIVIDER_THICK = "═" * 72
    DIVIDER_THIN  = "─" * 72

    now = datetime.now().strftime("%H:%M:%S")

    attempt_tag = ""
    if reused:
        attempt_tag = "  [REUSED — repeated lyric]"
    elif nsfw_attempt == 1:
        attempt_tag = "  [NSFW retry — sanitised]"
    elif nsfw_attempt == 2:
        attempt_tag = "  [NSFW retry — safe fallback]"

    # Wrap the positive prompt at ~68 chars for readability
    positive_wrapped = _wrap(positive_prompt, width=68, indent="  ")
    negative_wrapped = _wrap(negative_prompt, width=68, indent="  ") if negative_prompt else "  (none)"

    entry = (
        f"\n{DIVIDER_THICK}\n"
        f"[{now}]  {segment_id}  ·  {model}{attempt_tag}\n"
        f'LYRIC:    "{lyric_text}"\n'
        f"{DIVIDER_THIN}\n"
        f"POSITIVE:\n{positive_wrapped}\n"
        f"{DIVIDER_THIN}\n"
        f"NEGATIVE:\n{negative_wrapped}\n"
        f"{DIVIDER_THICK}\n"
    )

    with lock:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(entry)

    return log_path


def write_run_header(
    *,
    output_dir: str | Path,
    title: str,
    artist: str,
    genre: str,
    model: str,
    num_segments: int,
) -> Path:
    """
    Write a run-start header to the log so each pipeline run is clearly
    demarcated when multiple runs are appended to the same file.
    """
    log_path = Path(output_dir).parent / "prompts.log"
    lock = _get_lock(str(log_path))

    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    BANNER = "█" * 72

    header = (
        f"\n\n{BANNER}\n"
        f"  PIPELINE RUN  —  {now}\n"
        f"  Title:    {title or '(untitled)'}\n"
        f"  Artist:   {artist or '(unknown)'}\n"
        f"  Genre:    {genre or '(not specified)'}\n"
        f"  Model:    {model}\n"
        f"  Segments: {num_segments}\n"
        f"{BANNER}\n"
    )

    with lock:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(header)

    return log_path


# Helpers

def _wrap(text: str, width: int = 68, indent: str = "  ") -> str:
    """Word-wrap ``text`` to ``width`` columns, adding ``indent`` to each line."""
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        # +1 for the space before the word
        if current and current_len + 1 + len(word) > width:
            lines.append(indent + " ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += (1 if current_len else 0) + len(word)

    if current:
        lines.append(indent + " ".join(current))

    return "\n".join(lines)
