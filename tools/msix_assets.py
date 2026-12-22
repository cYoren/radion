"""Write the Microsoft Store package images from desktop/assets/icon.png.

Windows picks the image that matches the display scale and, for the taskbar
and Start list, the exact pixel size (``targetsize``). The ``altform-unplated``
copies are the glyph alone on transparency, for the taskbar and Start list:
light strokes for a dark taskbar (``altform-unplated``) and dark strokes for a
light one (``altform-lightunplated``). makepri indexes
these names into resources.pri at package time (tools/bundle.py).

Run: uv run --no-project --with pillow python tools/msix_assets.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "desktop" / "assets" / "icon.png"
ASSETS = REPO / "desktop" / "msix" / "Assets"

SQUARE = {"Square44x44Logo": 44, "Square150x150Logo": 150, "StoreLogo": 50}
SCALES = (100, 125, 150, 200, 400)
TARGET_SIZES = (16, 24, 32, 48, 256)


# The glyph sits inside the plate's inner edge; this box keeps the glyph and
# drops the plate and its rim.
GLYPH_BOX = (100, 100, 924, 924)
BLUE = (86, 168, 255)
LIGHT = (232, 237, 240)
BLUE_ON_LIGHT = (24, 104, 204)
DARK_ON_LIGHT = (28, 36, 44)


def glyph(icon: Image.Image, *, light_taskbar: bool) -> Image.Image:
    """The strokes without the plate, recoloured for the taskbar behind them."""
    box = icon.crop(GLYPH_BOX)
    out = Image.new("RGBA", box.size, (0, 0, 0, 0))
    src = box.load()
    dst = out.load()
    for y in range(box.size[1]):
        for x in range(box.size[0]):
            r, g, b, a = src[x, y]
            strength = max(0.0, min(1.0, (max(r, g, b) - 60) / 180.0)) * (a / 255.0)
            if strength <= 0.0:
                continue
            blue = b - r > 80
            if light_taskbar:
                colour = BLUE_ON_LIGHT if blue else DARK_ON_LIGHT
            else:
                colour = BLUE if blue else LIGHT
            dst[x, y] = (*colour, round(255 * strength))
    return out


def square(icon: Image.Image, size: int) -> Image.Image:
    return icon.resize((size, size), Image.LANCZOS)


def wide(icon: Image.Image, width: int, height: int) -> Image.Image:
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    side = round(height * 0.8)
    canvas.alpha_composite(square(icon, side), ((width - side) // 2, (height - side) // 2))
    return canvas


def main() -> None:
    icon = Image.open(SOURCE).convert("RGBA")
    for path in ASSETS.glob("*.png"):
        path.unlink()
    for name, base in SQUARE.items():
        for scale in SCALES:
            square(icon, round(base * scale / 100)).save(ASSETS / f"{name}.scale-{scale}.png")
    for scale in SCALES:
        wide(icon, round(310 * scale / 100), round(150 * scale / 100)).save(
            ASSETS / f"Wide310x150Logo.scale-{scale}.png"
        )
    on_dark = glyph(icon, light_taskbar=False)
    on_light = glyph(icon, light_taskbar=True)
    for size in TARGET_SIZES:
        square(icon, size).save(ASSETS / f"Square44x44Logo.targetsize-{size}.png")
        square(on_dark, size).save(ASSETS / f"Square44x44Logo.targetsize-{size}_altform-unplated.png")
        square(on_light, size).save(ASSETS / f"Square44x44Logo.altform-lightunplated_targetsize-{size}.png")


if __name__ == "__main__":
    main()
