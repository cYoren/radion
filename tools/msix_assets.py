"""Write the Microsoft Store package images from desktop/assets/icon.png.

Windows picks the image that matches the display scale and, for the taskbar
and Start list, the exact pixel size (``targetsize``). The ``altform-unplated``
copies are drawn without the coloured plate behind them. makepri indexes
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
    for size in TARGET_SIZES:
        image = square(icon, size)
        image.save(ASSETS / f"Square44x44Logo.targetsize-{size}.png")
        image.save(ASSETS / f"Square44x44Logo.targetsize-{size}_altform-unplated.png")
        image.save(ASSETS / f"Square44x44Logo.altform-lightunplated_targetsize-{size}.png")


if __name__ == "__main__":
    main()
