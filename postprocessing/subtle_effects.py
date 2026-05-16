"""
postprocessing/subtle_effects.py
Subtle motion effects applied as post-processing to individual video/image clips
during final assembly.  Designed to add gentle life to clips without overshadowing
the content — think parallax, slow drift, or a barely-perceptible rotation.

All effects work frame-by-frame via MoviePy's ``clip.transform()`` and PIL
resize, so they are compatible with both ``ImageClip`` (static frames) and
``VideoFileClip`` (pre-rendered Kling/SVD clips).

Available effects
-----------------
    zoom_in        Slowly zoom toward the centre (100 % → 112 %)
    zoom_out       Slowly zoom away from the centre (112 % → 100 %)
    pan_lr         Pan left-to-right (crops + pans across ~12 % of width)
    pan_rl         Pan right-to-left
    pan_tb         Pan top-to-bottom
    pan_bt         Pan bottom-to-top
    rotate_zoom    Slow clockwise rotation (0 ° → 3 °) combined with a zoom
                   to hide the blank corners introduced by rotation
"""

from __future__ import annotations

import random
from typing import List, Optional

# numpy / PIL are imported lazily inside transform helpers so that importing
# this module (e.g. to read EFFECT_LABELS) does not require those packages to
# be available at startup.

# Public registry

AVAILABLE_EFFECTS: List[str] = [
    "zoom_in",
    "zoom_out",
    "pan_lr",
    "pan_rl",
    "pan_tb",
    "pan_bt",
    "rotate_zoom",
]

EFFECT_LABELS: dict[str, str] = {
    "zoom_in":     "Zoom In",
    "zoom_out":    "Zoom Out",
    "pan_lr":      "Pan Left → Right",
    "pan_rl":      "Pan Right → Left",
    "pan_tb":      "Pan Top → Bottom",
    "pan_bt":      "Pan Bottom → Top",
    "rotate_zoom": "Rotate + Zoom",
}

# How much the frame is over-zoomed for pan effects (to avoid black borders).
_PAN_ZOOM_FACTOR: float = 1.14

# Maximum zoom intensity for zoom_in / zoom_out effects.
_ZOOM_INTENSITY: float = 0.12

# Maximum rotation angle (degrees) for rotate_zoom.
_MAX_ROTATION: float = 3.0


# Internal helpers

def _zoom_frame(frame, scale: float, out_w: int, out_h: int):
    """
    Crop to the central ``1/scale`` rectangle and resize back to (out_w, out_h).
    A scale > 1 means zooming *in* (the crop shrinks).
    """
    import numpy as np
    from PIL import Image

    h, w = frame.shape[:2]
    crop_w = max(1, int(w / scale))
    crop_h = max(1, int(h / scale))
    x1 = (w - crop_w) // 2
    y1 = (h - crop_h) // 2
    cropped = frame[y1: y1 + crop_h, x1: x1 + crop_w]
    resized = Image.fromarray(cropped).resize((out_w, out_h), Image.LANCZOS)
    return np.array(resized)


def _pan_frame(
    frame,
    offset_frac: float,
    axis: str,
    out_w: int,
    out_h: int,
):
    """
    Pan by shifting a cropped window.

    ``axis``        — ``"x"`` (horizontal) or ``"y"`` (vertical).
    ``offset_frac`` — 0.0 = start edge, 1.0 = far edge of the pan range.
    The frame is first over-zoomed by ``_PAN_ZOOM_FACTOR`` to supply pixels
    at both ends of the pan without showing black borders.
    """
    import numpy as np
    from PIL import Image

    h, w = frame.shape[:2]
    crop_w = max(1, int(w / _PAN_ZOOM_FACTOR))
    crop_h = max(1, int(h / _PAN_ZOOM_FACTOR))

    offset_range_x = w - crop_w
    offset_range_y = h - crop_h

    if axis == "x":
        x1 = int(offset_range_x * offset_frac)
        y1 = offset_range_y // 2
    else:
        x1 = offset_range_x // 2
        y1 = int(offset_range_y * offset_frac)

    x1 = max(0, min(x1, w - crop_w))
    y1 = max(0, min(y1, h - crop_h))

    cropped = frame[y1: y1 + crop_h, x1: x1 + crop_w]
    resized = Image.fromarray(cropped).resize((out_w, out_h), Image.LANCZOS)
    return np.array(resized)


def _rotate_zoom_frame(
    frame,
    angle_deg: float,
    zoom_scale: float,
    out_w: int,
    out_h: int,
):
    """Rotate then zoom to hide the blank corners produced by rotation."""
    import numpy as np
    from PIL import Image

    h, w = frame.shape[:2]
    pil = Image.fromarray(frame)
    rotated = pil.rotate(angle_deg, resample=Image.BICUBIC, expand=False)
    rotated_arr = np.array(rotated)

    # Zoom to crop out any black triangles introduced by rotation
    crop_w = max(1, int(w / zoom_scale))
    crop_h = max(1, int(h / zoom_scale))
    x1 = (w - crop_w) // 2
    y1 = (h - crop_h) // 2
    cropped = rotated_arr[y1: y1 + crop_h, x1: x1 + crop_w]
    resized = Image.fromarray(cropped).resize((out_w, out_h), Image.LANCZOS)
    return np.array(resized)


# Public API

def apply_subtle_effect(clip, effect: str) -> object:
    """
    Apply a subtle motion effect to a MoviePy clip (in-place transform).

    Returns a new MoviePy clip with the effect applied.  The input clip is not
    modified.  If ``effect`` is not in ``AVAILABLE_EFFECTS``, the original clip
    is returned unchanged.

    Parameters
    ----------
    clip   : a MoviePy ``VideoClip`` (``ImageClip`` or ``VideoFileClip``)
    effect : effect name — one of ``AVAILABLE_EFFECTS``
    """
    if effect not in AVAILABLE_EFFECTS:
        return clip

    w, h = clip.size
    dur = max(clip.duration, 0.001)

    if effect == "zoom_in":
        def _fn(get_frame, t):
            progress = t / dur
            scale = 1.0 + _ZOOM_INTENSITY * progress
            return _zoom_frame(get_frame(t), scale, w, h)
        return clip.transform(_fn)

    if effect == "zoom_out":
        def _fn(get_frame, t):
            progress = t / dur
            scale = (1.0 + _ZOOM_INTENSITY) - _ZOOM_INTENSITY * progress
            return _zoom_frame(get_frame(t), scale, w, h)
        return clip.transform(_fn)

    if effect == "pan_lr":
        def _fn(get_frame, t):
            return _pan_frame(get_frame(t), t / dur, "x", w, h)
        return clip.transform(_fn)

    if effect == "pan_rl":
        def _fn(get_frame, t):
            return _pan_frame(get_frame(t), 1.0 - t / dur, "x", w, h)
        return clip.transform(_fn)

    if effect == "pan_tb":
        def _fn(get_frame, t):
            return _pan_frame(get_frame(t), t / dur, "y", w, h)
        return clip.transform(_fn)

    if effect == "pan_bt":
        def _fn(get_frame, t):
            return _pan_frame(get_frame(t), 1.0 - t / dur, "y", w, h)
        return clip.transform(_fn)

    if effect == "rotate_zoom":
        zoom_scale = 1.0 + (_ZOOM_INTENSITY * 0.8)   # slightly less than max
        def _fn(get_frame, t):
            progress = t / dur
            angle = _MAX_ROTATION * progress
            return _rotate_zoom_frame(get_frame(t), angle, zoom_scale, w, h)
        return clip.transform(_fn)

    return clip  # unreachable but satisfies type-checkers


def select_effect_for_segment(
    enabled_effects: List[str],
    frequency: float,
    segment_index: int,
    seed_offset: int = 12345,
) -> Optional[str]:
    """
    Randomly pick an effect for a segment based on the user's frequency setting.

    The RNG is seeded from ``segment_index + seed_offset`` for deterministic
    (reproducible) effect assignments across re-runs with the same settings.

    Parameters
    ----------
    enabled_effects : effects the user has checked (subset of AVAILABLE_EFFECTS)
    frequency       : 0.0 = never, 1.0 = always apply an effect
    segment_index   : position of this segment in the sequence (0-based)
    seed_offset     : extra seed for uniqueness

    Returns the effect name or ``None`` if no effect should be applied.
    """
    if not enabled_effects or frequency <= 0.0:
        return None
    if frequency >= 1.0:
        rng = random.Random(seed_offset + segment_index)
        return rng.choice(enabled_effects)

    rng = random.Random(seed_offset + segment_index)
    if rng.random() > frequency:
        return None
    return rng.choice(enabled_effects)
