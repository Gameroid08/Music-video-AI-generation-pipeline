from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from core.schemas import LyricSegment, SectionType, TimeRange


SECTION_HEADER_RE = re.compile(r"^\[(.+?)\]\s*$")
TIMESTAMPED_LINE_RE = re.compile(
    r"^(?P<start>\d{2}:\d{2}(?:\.\d{1,3})?)\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}(?:\.\d{1,3})?)\s*\|\s*"
    r"(?P<section>[^|]+?)\s*\|\s*"
    r"(?P<text>.+)$"
)


def parse_timecode(value: str) -> float:
    value = value.strip()
    if ":" not in value:
        raise ValueError(f"Invalid timecode format: {value}")

    minutes_str, seconds_str = value.split(":", 1)
    minutes = int(minutes_str)
    seconds = float(seconds_str)
    total = minutes * 60 + seconds

    if total < 0:
        raise ValueError(f"Timecode must be non-negative: {value}")

    return total


def infer_section_type(section_label: Optional[str]) -> SectionType:
    if not section_label:
        return SectionType.UNKNOWN

    label = section_label.strip().lower()

    if "pre" in label and "chorus" in label:
        return SectionType.PRE_CHORUS
    if "chorus" in label:
        return SectionType.CHORUS
    if "verse" in label:
        return SectionType.VERSE
    if "bridge" in label:
        return SectionType.BRIDGE
    if "intro" in label:
        return SectionType.INTRO
    if "outro" in label:
        return SectionType.OUTRO
    if "instrumental" in label:
        return SectionType.INSTRUMENTAL
    if "hook" in label:
        return SectionType.HOOK

    return SectionType.UNKNOWN


def normalise_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def canonicalise_for_repeat_detection(text: str) -> str:
    text = normalise_text(text).lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text


def make_segment_id(index: int) -> str:
    return f"seg_{index:03d}"


def get_repeat_index(text: str, seen_lines: dict[str, int]) -> int:
    key = canonicalise_for_repeat_detection(text)
    repeat_index = seen_lines.get(key, 0)
    seen_lines[key] = repeat_index + 1
    return repeat_index


# Patterns to detect and skip Genius/AZLyrics recommendation junk
_JUNK_TRIGGERS = re.compile(
    r"^(you might also like|embed$|\d+embed$)",
    re.IGNORECASE,
)


def strip_junk_lines(lines: list[str]) -> list[str]:
    """
    Remove 'You might also like' Genius blocks and trailing embed tags.
    Skips lines after a junk trigger until the next [Section] header.
    """
    clean: list[str] = []
    skip = False
    for raw in lines:
        line = raw.strip()
        if _JUNK_TRIGGERS.match(line):
            skip = True
            continue
        if skip:
            if SECTION_HEADER_RE.match(line):
                skip = False  # resume at the next section header
            else:
                continue
        clean.append(raw)
    return clean


def detect_format(text: str) -> str:
    """Return 'timestamped' or 'sectioned' by inspecting the first content lines."""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if TIMESTAMPED_LINE_RE.match(line):
            return "timestamped"
        if SECTION_HEADER_RE.match(line):
            return "sectioned"
    return "sectioned"


def segment_lyrics_from_sectioned_text(text: str) -> List[LyricSegment]:
    lines = strip_junk_lines(text.splitlines())

    current_section_label: Optional[str] = None
    segments: List[LyricSegment] = []
    segment_index = 1
    line_index = 0

    dummy_start = 0.0
    dummy_duration = 4.0
    seen_lines: dict[str, int] = {}

    for raw_line in lines:
        line = raw_line.strip()

        if not line:
            continue

        section_match = SECTION_HEADER_RE.match(line)
        if section_match:
            current_section_label = section_match.group(1).strip()
            line_index = 0
            continue

        cleaned = normalise_text(line)
        if not cleaned:
            continue

        start = dummy_start
        end = dummy_start + dummy_duration
        repeat_index = get_repeat_index(cleaned, seen_lines)

        segment = LyricSegment(
            segment_id=make_segment_id(segment_index),
            text=cleaned,
            time=TimeRange(start=start, end=end),
            section_type=infer_section_type(current_section_label),
            section_label=current_section_label,
            line_index=line_index,
            repeat_index=repeat_index,
        )

        segments.append(segment)
        segment_index += 1
        line_index += 1
        dummy_start = end

    return segments


def segment_lyrics_from_timestamped_text(text: str) -> List[LyricSegment]:
    segments: List[LyricSegment] = []
    segment_index = 1
    section_line_counters: dict[str, int] = {}
    seen_lines: dict[str, int] = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Section headers like [Verse 1] are valid in LRC and mixed files —
        # skip them silently instead of crashing.
        if SECTION_HEADER_RE.match(line):
            continue

        match = TIMESTAMPED_LINE_RE.match(line)
        if not match:
            raise ValueError(
                f"Invalid timestamped lyric line format:\n{line}\n"
                "Expected: MM:SS.xx --> MM:SS.xx | section_label | lyric text"
            )

        start = parse_timecode(match.group("start"))
        end = parse_timecode(match.group("end"))
        section_label = match.group("section").strip()
        lyric_text = normalise_text(match.group("text"))

        if end <= start:
            raise ValueError(f"End time must be greater than start time: {line}")

        line_index = section_line_counters.get(section_label, 0)
        section_line_counters[section_label] = line_index + 1
        repeat_index = get_repeat_index(lyric_text, seen_lines)

        segment = LyricSegment(
            segment_id=make_segment_id(segment_index),
            text=lyric_text,
            time=TimeRange(start=start, end=end),
            section_type=infer_section_type(section_label),
            section_label=section_label,
            line_index=line_index,
            repeat_index=repeat_index,
        )

        segments.append(segment)
        segment_index += 1

    return segments


def load_lyrics_file(filepath: str | Path) -> str:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Lyrics file not found: {path}")
    return path.read_text(encoding="utf-8")


def segment_lyrics(
    text: str,
    input_format: str = "auto",
) -> List[LyricSegment]:
    input_format = input_format.strip().lower()

    if input_format == "auto":
        input_format = detect_format(text)
    elif input_format == "timestamped":
        # Guard: if the file looks sectioned (no timestamp lines found),
        # fall back to sectioned mode rather than crashing.  This handles the
        # common case where the format dropdown was left on "timestamped" from
        # a previous run but the current lyrics file is a plain sectioned file.
        actual = detect_format(text)
        if actual == "sectioned":
            import warnings
            warnings.warn(
                "Format was set to 'timestamped' but the lyrics file looks "
                "sectioned — switching to sectioned mode automatically.",
                stacklevel=2,
            )
            input_format = "sectioned"

    if input_format == "sectioned":
        return segment_lyrics_from_sectioned_text(text)
    if input_format == "timestamped":
        return segment_lyrics_from_timestamped_text(text)

    raise ValueError(
        f"Unsupported input_format: {input_format}. "
        f"Use 'auto', 'sectioned' or 'timestamped'."
    )


def segment_lyrics_file(
    filepath: str | Path,
    input_format: str = "auto",
) -> List[LyricSegment]:
    text = load_lyrics_file(filepath)
    return segment_lyrics(text, input_format=input_format)


def segments_to_pretty_lines(segments: List[LyricSegment]) -> List[str]:
    output = []
    for seg in segments:
        output.append(
            f"{seg.segment_id} | {seg.section_type.value} | "
            f"{seg.time.start:.2f}-{seg.time.end:.2f} | "
            f"repeat={seg.repeat_index} | {seg.text}"
        )
    return output