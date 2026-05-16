from __future__ import annotations

"""
Ken Burns effect for still images.

Applies a slow zoom / pan / drift to a static image using MoviePy's
VideoClip, producing a smooth cinematic motion over the clip duration.

The motion type can be chosen manually or picked automatically based on
the lyric segment's emotional character:
  - High energy / intense  → zoom_in, drift (approaching, urgent)
  - Hope / positive        → drift_right, tilt_up (moving forward)
  - Sadness / melancholic  → zoom_out, pan_left (retreating, distant)
  - Neutral                → slow pan or tilt (steady, observational)
"""

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


# The source image is upscaled by this factor to give the crop window
# room to move without hitting the image border.  1.25 = 25% headroom.
_OVER_SCALE = 1.25

# Per-mood motion pools (deterministic — same index → same motion every run)
_POOL: dict[str, list[str]] = {
    "high":    ["zoom_in",    "drift_right", "drift_left",  "pan_right"],
    "hope":    ["drift_right","zoom_in",     "tilt_up",     "pan_right"],
    "sadness": ["zoom_out",   "pan_left",    "tilt_down",   "drift_left"],
    "neutral": ["pan_right",  "pan_left",    "zoom_in",     "zoom_out",  "tilt_up"],
}

ALL_MOTIONS: list[str] = [
    "zoom_in", "zoom_out",
    "pan_right", "pan_left",
    "tilt_up", "tilt_down",
    "drift_right", "drift_left",
]



# Motion selection

def pick_motion(emotion: str, energy: str, segment_index: int) -> str:
    """
    Return a motion name that reinforces the segment's emotional character.

    Args:
        emotion:       primary emotion string ("hope", "sadness", "neutral", …)
        energy:        energy level string ("high", "medium", "low")
        segment_index: position of the segment in the song (0-based)
                       — used to cycle through the pool for variety

    Returns:
        One of the strings in ALL_MOTIONS.
    """
    if energy == "high":
        pool = _POOL["high"]
    elif emotion == "hope":
        pool = _POOL["hope"]
    elif emotion == "sadness":
        pool = _POOL["sadness"]
    else:
        pool = _POOL["neutral"]
    return pool[segment_index % len(pool)]



# Clip generation

def _ease(t: float) -> float:
    """
    Smooth ease-in-out curve based on the cosine function.
    Maps 0 → 0 and 1 → 1 with slow start and slow end.
    """
    return (1.0 - math.cos(math.pi * t)) / 2.0


def make_ken_burns_clip(
    image_path: str | Path,
    duration: float,
    fps: int = 24,
    motion: str = "zoom_in",
    output_size: Tuple[int, int] = (1024, 576),
) -> "VideoClip":  # type: ignore[name-defined]  # MoviePy lazy import
    """
    Apply a Ken Burns (slow zoom / pan) effect to a still image.

    The image is upscaled by _OVER_SCALE to give the visible crop window
    room to travel.  The window is then interpolated from a start rectangle
    to an end rectangle using an ease-in-out curve, creating smooth,
    natural-looking motion.

    Args:
        image_path:  path to the source PNG / JPEG
        duration:    clip length in seconds
        fps:         output frames per second
        motion:      one of ALL_MOTIONS
        output_size: (width, height) of the output clip in pixels

    Returns:
        A MoviePy VideoClip (not yet written to disk).

    Supported motions
    -----------------
    zoom_in / zoom_out          — camera approaches / retreats from centre
    pan_right / pan_left        — camera sweeps horizontally
    tilt_up / tilt_down         — camera tilts vertically
    drift_right / drift_left    — zoom-in combined with a diagonal pan
    """
    from moviepy import VideoClip  # lazy import — keep module import-free

    out_w, out_h = output_size

    # Load and upscale source image
    img = (
        Image.open(str(image_path))
        .convert("RGB")
        .resize(
            (round(out_w * _OVER_SCALE), round(out_h * _OVER_SCALE)),
            Image.LANCZOS,
        )
    )
    buf = np.asarray(img)   # (sc_h, sc_w, 3)
    sc_w, sc_h = img.size   # PIL .size is (width, height)

    # Available travel distances
    cx = (sc_w - out_w) // 2   # centre-x offset
    cy = (sc_h - out_h) // 2   # centre-y offset
    px = sc_w - out_w           # max horizontal travel
    py = sc_h - out_h           # max vertical travel

    # Crop-rect tables: (x, y, crop_w, crop_h) for start and end positions.
    # Start wide and end tight = zoom in; reverse = zoom out; etc.
    _RECTS: dict[str, tuple] = {
        "zoom_in":     ((0,   0,   sc_w, sc_h), (cx,  cy,  out_w, out_h)),
        "zoom_out":    ((cx,  cy,  out_w, out_h), (0,  0,   sc_w, sc_h)),
        "pan_right":   ((0,   cy,  out_w, out_h), (px, cy,  out_w, out_h)),
        "pan_left":    ((px,  cy,  out_w, out_h), (0,  cy,  out_w, out_h)),
        "tilt_up":     ((cx,  py,  out_w, out_h), (cx, 0,   out_w, out_h)),
        "tilt_down":   ((cx,  0,   out_w, out_h), (cx, py,  out_w, out_h)),
        "drift_right": ((0,   0,   sc_w, sc_h),   (px, cy,  out_w, out_h)),
        "drift_left":  ((px,  0,   sc_w, sc_h),   (0,  cy,  out_w, out_h)),
    }
    start_rect, end_rect = _RECTS.get(motion, _RECTS["zoom_in"])

    # Per-frame render function
    def make_frame(t: float) -> np.ndarray:
        p = _ease(min(t / max(duration, 1e-6), 1.0))

        x  = round(start_rect[0] + (end_rect[0] - start_rect[0]) * p)
        y  = round(start_rect[1] + (end_rect[1] - start_rect[1]) * p)
        cw = round(start_rect[2] + (end_rect[2] - start_rect[2]) * p)
        ch = round(start_rect[3] + (end_rect[3] - start_rect[3]) * p)

        # Clamp to image bounds
        cw = max(1, min(cw, sc_w))
        ch = max(1, min(ch, sc_h))
        x  = max(0, min(x,  sc_w - cw))
        y  = max(0, min(y,  sc_h - ch))

        crop = buf[y : y + ch, x : x + cw]

        # Resize only when crop dimensions differ from output (zoom operations)
        if cw != out_w or ch != out_h:
            return np.asarray(
                Image.fromarray(crop).resize((out_w, out_h), Image.BILINEAR)
            )
        return crop.copy()

    return VideoClip(make_frame, duration=duration).with_fps(fps)
