"""Render figure pages to PNG without their captions (device scale 3), next to each page.

    python -m src.common.figures.render <figure.html> [<figure.html> ...] [--width 1280] [--height 4000]

Writes <name>.png beside every <name>.html. A page with an <svg viewBox="0 0 W H"> is rendered at exactly W x H (the
page's .wrap padding removed, the .cap caption hidden). Any other page is rendered at --width, the caption hidden, and
the trailing blank area below the content is cropped. Uses playwright when importable, else the chrome-headless-shell
binary under ~/.cache/ms-playwright/chromium_headless_shell-*/*/ (pip install playwright && python -m playwright
install chromium-headless-shell).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SCALE = 3
HIDE_CAPTION = ".cap{display:none}"
FULL_WIDTH = ".wrap{max-width:none!important;padding:0!important;margin:0!important;width:%dpx}"


def find_chrome() -> Path:
    found = sorted(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell"))
    if not found:
        raise SystemExit("neither playwright nor chrome-headless-shell is installed")
    return found[-1]


def crop_blank(png: Path) -> None:
    """Cut the trailing rows that are plain background (the colour of the top-left pixel)."""
    image = Image.open(png).convert("RGB")
    pixels = np.asarray(image)
    used = np.nonzero((pixels != pixels[0, 0]).any(axis=(1, 2)))[0]
    image.crop((0, 0, image.width, min(image.height, int(used.max()) + 1 + 12 * SCALE))).save(png)


def render_playwright(source: Path, target: Path, size: tuple[int, int] | None, css: str, width: int, height: int) -> None:
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": size[0] if size else width, "height": size[1] if size else height},
                                device_scale_factor=SCALE)
        page.goto(source.as_uri())
        page.add_style_tag(content=css)
        page.wait_for_load_state("networkidle")
        if size:
            page.locator("svg").first.screenshot(path=str(target))
        else:
            page.screenshot(path=str(target))
        browser.close()


def render_chrome(source: Path, target: Path, size: tuple[int, int] | None, css: str, width: int, height: int) -> None:
    html = source.read_text(encoding="utf-8").replace("</head>", f"<style>{css}</style></head>", 1)
    with tempfile.NamedTemporaryFile("w", suffix=".html", prefix=".render_", dir=source.parent, delete=False, encoding="utf-8") as f:
        f.write(html)
    try:
        w, h = size or (width, height)
        subprocess.run([str(find_chrome()), "--no-sandbox", "--hide-scrollbars", f"--force-device-scale-factor={SCALE}",
                        f"--window-size={w},{h}", f"--screenshot={target}", Path(f.name).as_uri()],
                       check=True, capture_output=True)
    finally:
        Path(f.name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pages", nargs="+", type=Path)
    parser.add_argument("--width", type=int, default=1280, help="viewport width of pages without an svg viewBox")
    parser.add_argument("--height", type=int, default=4000, help="viewport height of such pages, before cropping")
    args = parser.parse_args()
    try:
        import playwright  # noqa: F401
        render = render_playwright
    except ImportError:
        render = render_chrome
    for page in args.pages:
        source = page.resolve()
        match = re.search(r"<svg[^>]*viewBox=['\"]0 0 (\d+) (\d+)['\"]", source.read_text(encoding="utf-8"))
        size = (int(match[1]), int(match[2])) if match else None
        target = source.with_suffix(".png")
        css = HIDE_CAPTION + (FULL_WIDTH % size[0] if size else "")
        render(source, target, size, css, args.width, args.height)
        if not size:
            crop_blank(target)
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
