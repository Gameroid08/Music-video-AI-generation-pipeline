from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from PIL import Image, ImageEnhance


@dataclass
class StyleEditConfig:
    brightness: float = 1.0
    contrast: float = 1.0
    saturation: float = 1.0
    warmth: float = 0.0  # -1.0 cool to +1.0 warm

    def __post_init__(self) -> None:
        if self.brightness <= 0:
            raise ValueError("brightness must be > 0")
        if self.contrast <= 0:
            raise ValueError("contrast must be > 0")
        if self.saturation <= 0:
            raise ValueError("saturation must be > 0")
        if not (-1.0 <= self.warmth <= 1.0):
            raise ValueError("warmth must be between -1.0 and 1.0")


def apply_style_edits(image: Image.Image, config: StyleEditConfig) -> Image.Image:
    edited = image.convert("RGB")

    if config.brightness != 1.0:
        edited = ImageEnhance.Brightness(edited).enhance(config.brightness)

    if config.contrast != 1.0:
        edited = ImageEnhance.Contrast(edited).enhance(config.contrast)

    if config.saturation != 1.0:
        edited = ImageEnhance.Color(edited).enhance(config.saturation)

    if config.warmth != 0.0:
        edited = apply_warmth_shift(edited, config.warmth)

    return edited


def apply_warmth_shift(image: Image.Image, warmth: float) -> Image.Image:
    """
    Simple RGB warmth shift.
    Positive warmth makes image warmer, negative makes it cooler.
    """
    r_shift = int(30 * warmth)
    b_shift = int(-30 * warmth)

    pixels = image.load()
    width, height = image.size

    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            r = max(0, min(255, r + r_shift))
            b = max(0, min(255, b + b_shift))
            pixels[x, y] = (r, g, b)

    return image