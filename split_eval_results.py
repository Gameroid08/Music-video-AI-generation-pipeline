#!/usr/bin/env python3
"""
split_eval_results.py
Parses outputs/pipeline_eval_results.txt robustly — even when song header
lines were lost to a stdout/file race condition — and writes:

  outputs/eval_YYYY-MM-DD/
    full_log.txt          — copy of the raw log
    summary.txt           — aggregate metrics block (de-duplicated)
    summary.csv           — machine-readable metrics per song
    songs/
      fix_you.txt         — per-song block
      fast_car.txt
      …

Strategy
--------
The file contains one M1 metric line per song (plus one echo duplicate).
We find the first occurrence of each unique M1 line in file-order; that
gives us 19 anchors in the correct SONG_ORDER. Each song block then runs
from its M1 anchor backward to grab the storyboard header, and forward
to the next song's anchor.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

if sys.stdout.encoding.lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Config

SRC  = Path("outputs/pipeline_eval_results.txt")
DATE = datetime.now().strftime("%Y-%m-%d")
OUT  = Path(f"outputs/eval_{DATE}")

SONG_ORDER = [
    "Fix You", "Fast Car", "Grenade", "Happy", "Blinding Lights",
    "My Love Mine All Mine", "Imagine", "Starships", "Country Roads",
    "Halo", "Mr. Brightside", "The Joker", "Bohemian Rhapsody",
    "Lose Yourself", "Shallow", "September", "Wonderwall", "No One",
    "Shape of You",
]

# Metric regexes

_M1 = re.compile(r"M1 Vis@pos-1\s+([\d/]+)\s+\(\s*(\d+)%\)\s+([\d/]+)\s+\(\s*(\d+)%\)\s+([\d/]+)\s+\(\s*(\d+)%\)")
_M2 = re.compile(r"M2 Avg vis nouns\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
_M3 = re.compile(r"M3 Shot mode\s+[\d/]+\s+\(\s*\d+%\)\s+([\d/]+)\s+\(\s*(\d+)%\)\s+([\d/]+)\s+\(\s*(\d+)%\)")
_M4 = re.compile(r"M4 Diversity TTR\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
_M5 = re.compile(r"M5 Metaphors flagged\s+([\d/]+)")
_SB = re.compile(r"Storyboard:\s+(\d+)/(\d+)\s+segments planned")
_AGG = re.compile(r"AGGREGATE SUMMARY")


def slug(name: str) -> str:
    return re.sub(r"[^\w]+", "_", name.lower()).strip("_")


def extract_metrics(text: str) -> dict:
    """Pull M1-M5 and storyboard coverage from a block of text."""
    row: dict = {}
    m = _M1.search(text)
    if m:
        row.update(M1_baseline_pct=m.group(2), M1_system_pct=m.group(4), M1_enhanced_pct=m.group(6))
    m = _M2.search(text)
    if m:
        row.update(M2_baseline=m.group(1), M2_system=m.group(2), M2_enhanced=m.group(3))
    m = _M3.search(text)
    if m:
        row.update(M3_system_pct=m.group(2), M3_enhanced_pct=m.group(4))
    m = _M4.search(text)
    if m:
        row.update(M4_baseline=m.group(1), M4_system=m.group(2), M4_enhanced=m.group(3))
    m = _M5.search(text)
    if m:
        row["M5_metaphors"] = m.group(1)
    m = _SB.search(text)
    if m:
        row["storyboard_coverage"] = f"{m.group(1)}/{m.group(2)}"
    return row


def dedup_lines(lines: list[str]) -> list[str]:
    """Remove exact-duplicate lines and progress counter noise."""
    progress_re = re.compile(r"^\s+\d+/\d+\s*$")
    seen: set[str] = set()
    out: list[str] = []
    for l in lines:
        s = l.rstrip()
        if progress_re.match(s):
            continue
        if s in seen and s:
            continue
        seen.add(s)
        out.append(s)
    return out


# Main

def run():
    if not SRC.exists():
        print(f"Source file not found: {SRC}")
        return

    raw_lines = SRC.read_text(encoding="utf-8", errors="replace").splitlines()
    n = len(raw_lines)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "songs").mkdir(exist_ok=True)

    # 1. Copy full log
    shutil.copy(SRC, OUT / "full_log.txt")
    print(f"Copied full log -> {OUT / 'full_log.txt'}  ({n} lines)")

    # 2. Find first-occurrence of each unique M1 line
    #   The file has two copies of each (stdout + fh race); we take the first.
    seen_m1: set[str] = set()
    m1_anchors: list[int] = []   # line indices of first unique M1 per song

    for i, line in enumerate(raw_lines):
        if _M1.search(line):
            key = line.strip()
            if key not in seen_m1:
                seen_m1.add(key)
                m1_anchors.append(i)

    # 3. Find aggregate block
    agg_start: int | None = None
    for i, line in enumerate(raw_lines):
        if _AGG.search(line):
            agg_start = i
            break

    print(f"Found {len(m1_anchors)} unique M1 blocks  (expected 19)")
    if len(m1_anchors) != len(SONG_ORDER):
        print(f"  WARNING: count mismatch — mapping as many as possible")

    # 4. For each song, slice a block around its M1 anchor
    #   Block start = M1 anchor minus up to 120 lines (to capture storyboard
    #   header, vision, motif, enhancement log).
    #   Block end   = next song's M1 anchor (or aggregate start).

    csv_rows: list[dict] = []

    for idx, m1_line in enumerate(m1_anchors):
        song_name = SONG_ORDER[idx] if idx < len(SONG_ORDER) else f"Song_{idx+1}"

        # Determine block boundaries
        next_anchor = (
            m1_anchors[idx + 1] if idx + 1 < len(m1_anchors)
            else (agg_start if agg_start else n)
        )
        block_start = max(0, m1_line - 120)   # enough lookback for storyboard + header
        block_end   = next_anchor

        block_lines = raw_lines[block_start:block_end]
        clean = dedup_lines(block_lines)

        # Write per-song file
        out_path = OUT / "songs" / f"{slug(song_name)}.txt"
        # Prepend the song name as a header if it isn't already present
        header_present = any(song_name in l for l in clean[:5])
        if not header_present:
            clean = [f"  {song_name}", "  (header lost in log — content below)", ""] + clean
        out_path.write_text("\n".join(clean), encoding="utf-8")

        # M1–M5 appear within ~15 lines of each other — tight window avoids
        # cross-contamination from the previous song's metrics block.
        metrics_text = "\n".join(raw_lines[max(0, m1_line - 3) : min(n, m1_line + 55)])
        row = {"song": song_name, **extract_metrics(metrics_text)}

        # Storyboard coverage appears BEFORE the metrics (storyboard runs first).
        # Search backward, but not past the previous song's M1 anchor.
        sb_lo = (m1_anchors[idx - 1] + 5) if idx > 0 else 0
        sb_text = "\n".join(raw_lines[sb_lo : m1_line])
        sb_m = _SB.search(sb_text)
        if sb_m:
            row["storyboard_coverage"] = f"{sb_m.group(1)}/{sb_m.group(2)}"
        else:
            # Storyboard log line was lost to the race condition.
            # Infer segment count from the M1 line (e.g. "4/52" → 52 segs).
            m1_m = _M1.search(metrics_text)
            if m1_m:
                n_segs = m1_m.group(1).split("/")[-1]  # "4/52" → "52"
                row["storyboard_coverage"] = f"{n_segs}/{n_segs} (inferred)"
        csv_rows.append(row)

        sb  = row.get("storyboard_coverage", "?")
        m1e = row.get("M1_enhanced_pct", "?")
        m2e = row.get("M2_enhanced", "?")
        m5  = row.get("M5_metaphors", "?")
        print(f"  {song_name:30s}  SB={sb:7s}  M1={m1e}%  M2={m2e}  M5={m5}")

    # 5. Write aggregate summary
    if agg_start is not None:
        agg_lines = dedup_lines(raw_lines[agg_start:])
        (OUT / "summary.txt").write_text("\n".join(agg_lines), encoding="utf-8")
        print(f"\n  Aggregate summary -> {OUT / 'summary.txt'}")
    else:
        print("\n  [warn] Aggregate block not found.")

    # 6. Write CSV
    fieldnames = [
        "song",
        "M1_baseline_pct", "M1_system_pct", "M1_enhanced_pct",
        "M2_baseline",     "M2_system",     "M2_enhanced",
        "M3_system_pct",   "M3_enhanced_pct",
        "M4_baseline",     "M4_system",     "M4_enhanced",
        "M5_metaphors",    "storyboard_coverage",
    ]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)
    print(f"  CSV metrics     -> {OUT / 'summary.csv'}")
    print(f"\nDone. {OUT.resolve()}")


if __name__ == "__main__":
    run()
