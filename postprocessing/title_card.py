from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple


# Colour palettes keyed on aesthetic keywords

_PALETTES: list[tuple[list[str], tuple, tuple, tuple]] = [
    # keywords,              top_rgb,        bottom_rgb,     text_rgb
    (["warm", "golden", "sunset", "amber", "fire", "orange"],
     (45, 18,  5),  (90, 35, 10), (255, 210, 130)),
    (["neon", "cyberpunk", "synthwave", "electric", "purple", "violet", "magenta"],
     (10,  0, 35),  (28,  0, 65), (210, 100, 255)),
    (["ocean", "aqua", "marine", "teal", "cyan", "blue", "cool"],
     ( 5, 12, 45),  (10, 28, 80), (120, 200, 255)),
    (["forest", "nature", "green", "earth", "organic"],
     ( 5, 20, 10),  (12, 42, 18), (140, 235, 160)),
    (["pastel", "dreamy", "soft", "pink", "rose", "romantic"],
     (38, 28, 45),  (62, 44, 68), (255, 195, 220)),
    (["dark", "noir", "gritty", "cinematic", "moody", "gothic"],
     ( 8,  8,  8),  (25, 20, 20), (210, 200, 195)),
    (["retro", "vintage", "film", "grain", "sepia"],
     (30, 22, 10),  (60, 45, 22), (230, 210, 165)),
    (["cosmic", "space", "galaxy", "star", "nebula", "celestial"],
     ( 5,  2, 25),  (12,  5, 50), (180, 160, 255)),
]

_DEFAULT_PALETTE = ((12, 12, 22), (32, 30, 48), (215, 215, 235))


def _pick_palette(aesthetic: Optional[str]) -> tuple:
    if not aesthetic:
        return _DEFAULT_PALETTE
    a = aesthetic.lower()
    for keywords, top, bottom, text in _PALETTES:
        if any(kw in a for kw in keywords):
            return top, bottom, text
    return _DEFAULT_PALETTE


# Font helpers

def _load_font(size: int):
    """Try system fonts in priority order, fall back to PIL default."""
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/segoeuil.ttf",   # Segoe UI Light  (Windows)
        "C:/Windows/Fonts/segoeui.ttf",    # Segoe UI
        "C:/Windows/Fonts/calibril.ttf",   # Calibri Light
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
        "/System/Library/Fonts/Helvetica.ttc",              # macOS
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


# Public API

def make_title_card(
    output_path: str | Path,
    title: str,
    artist: str,
    width: int = 1024,
    height: int = 576,
    aesthetic: Optional[str] = None,
) -> Path:
    """
    Render a styled title card image (PNG) with song name and artist.

    The card uses a vertical gradient background whose colour is chosen from the
    aesthetic hint (e.g. "warm golden", "neon cyberpunk").  A thin accent line
    separates title from artist.

    Args:
        output_path:  where to save the PNG
        title:        song title text
        artist:       artist name text
        width/height: output image dimensions in pixels
        aesthetic:    free-text hint from the user's aesthetic override setting

    Returns:
        Path to the saved PNG.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        raise ImportError(
            "Pillow is required for title cards.  pip install Pillow"
        )

    output_path = Path(output_path)
    top_rgb, bot_rgb, text_rgb = _pick_palette(aesthetic)

    # Gradient background
    img  = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)

    for y in range(height):
        t = y / max(height - 1, 1)
        r = int(top_rgb[0] + (bot_rgb[0] - top_rgb[0]) * t)
        g = int(top_rgb[1] + (bot_rgb[1] - top_rgb[1]) * t)
        b = int(top_rgb[2] + (bot_rgb[2] - top_rgb[2]) * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # Typography
    title_size  = max(40, width // 16)
    artist_size = max(22, width // 30)
    gap         = int(height * 0.04)

    title_font  = _load_font(title_size)
    artist_font = _load_font(artist_size)

    def text_width(text, font) -> int:
        bb = draw.textbbox((0, 0), text, font=font)
        return bb[2] - bb[0]

    def text_height(text, font) -> int:
        bb = draw.textbbox((0, 0), text, font=font)
        return bb[3] - bb[1]

    t_h = text_height(title,  title_font)
    a_h = text_height(artist, artist_font)

    # Vertical centre of the whole block
    block_h  = t_h + gap * 2 + 1 + gap + a_h   # title + gap + line + gap + artist
    block_y  = (height - block_h) // 2

    # Title
    t_x = (width - text_width(title, title_font)) // 2
    draw.text((t_x, block_y), title, font=title_font, fill=text_rgb)

    # Thin horizontal rule
    line_y = block_y + t_h + gap
    margin = width // 5
    accent = tuple(max(0, c - 40) for c in text_rgb)
    draw.line([(margin, line_y), (width - margin, line_y)], fill=accent, width=1)

    # Artist (slightly dimmer)
    a_x = (width - text_width(artist, artist_font)) // 2
    a_y = line_y + gap
    dim = tuple(int(c * 0.72) for c in text_rgb)
    draw.text((a_x, a_y), artist, font=artist_font, fill=dim)

    img.save(str(output_path), "PNG")
    return output_path
