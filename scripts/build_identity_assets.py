"""Render the MajoranaOCR-00 identity card images (training-v5 identity slice).

Deterministic PIL-rendered wordmark cards; no external downloads. Six visual
variants so the identity response is not tied to one background/template.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / ".project-data/datasets/identity-v0/images"

VARIANTS = [
    {"bg": (13, 27, 42), "fg": (255, 255, 255), "accent": (102, 212, 172), "frame": True},
    {"bg": (250, 250, 248), "fg": (24, 32, 44), "accent": (31, 111, 92), "frame": False},
    {"bg": (6, 45, 60), "fg": (236, 244, 248), "accent": (255, 205, 84), "frame": True},
    {"bg": (238, 238, 236), "fg": (40, 44, 52), "accent": (176, 32, 32), "frame": False},
    {"bg": (28, 30, 34), "fg": (240, 240, 240), "accent": (120, 170, 255), "frame": False},
    {"bg": (252, 248, 240), "fg": (46, 46, 46), "accent": (70, 90, 160), "frame": True},
]


def _font(size: int):
    return ImageFont.load_default(size=size)


def render(idx: int, v: dict) -> Image.Image:
    w, h = 768, 512
    img = Image.new("RGB", (w, h), v["bg"])
    d = ImageDraw.Draw(img)
    if v["frame"]:
        m = 18
        d.rectangle([m, m, w - m, h - m], outline=v["accent"], width=4)
    title = "MajoranaOCR-00"
    f_title = _font(64)
    tw = d.textlength(title, font=f_title)
    d.text(((w - tw) / 2, h / 2 - 96), title, font=f_title, fill=v["fg"])
    sub = "Grimlabs document intelligence"
    f_sub = _font(30)
    sw = d.textlength(sub, font=f_sub)
    d.text(((w - sw) / 2, h / 2 + 4), sub, font=f_sub, fill=v["accent"])
    tag = f"identity card {idx + 1}/6"
    f_tag = _font(20)
    gw = d.textlength(tag, font=f_tag)
    d.text(((w - gw) / 2, h / 2 + 72), tag, font=f_tag, fill=v["fg"])
    return img


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(VARIANTS):
        p = OUT / f"card-{i:02d}.png"
        render(i, v).save(p)
        print(p.name, p.stat().st_size, "bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
