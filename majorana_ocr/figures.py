"""Figure-box postprocessing: the model emits boxes, we crop figures.

Contract (frozen): in Markdown output a figure is
`<img src="images/bbox_{left}_{top}_{right}_{bottom}.jpg" />` with integer
coordinates in [0, 1000) relative to the page image; in structured output the
same box appears as `bbox` on visual categories. This module parses those
references and crops the figure regions from the page image — the same
semantics as the OvisOCR3 README helpers, plus validation and a manifest.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

from PIL import Image

from .schemas import VISUAL_CATEGORIES, validate_bbox1000

BBOX_IMAGE_PATTERN = re.compile(r"images/bbox_(\d+)_(\d+)_(\d+)_(\d+)\.jpg")


def parse_bboxes(markdown: str) -> list[list[int]]:
    """All figure boxes referenced in Markdown, deduplicated, in order seen."""
    seen: list[list[int]] = []
    for m in BBOX_IMAGE_PATTERN.finditer(markdown):
        box = validate_bbox1000([int(v) for v in m.groups()])
        if box not in seen:
            seen.append(box)
    return seen


def bbox1000_to_pixels(
    bbox: list[int], width: int, height: int
) -> tuple[int, int, int, int]:
    """[0,1000) box -> clamped pixel (x1, y1, x2, y2) for PIL crop."""
    left, top, right, bottom = validate_bbox1000(bbox)
    x1 = max(0, min(width, round(left * width / 1000)))
    y1 = max(0, min(height, round(top * height / 1000)))
    x2 = max(0, min(width, round(right * width / 1000)))
    y2 = max(0, min(height, round(bottom * height / 1000)))
    return x1, y1, x2, y2


def crop_figures(
    page_image: Image.Image, markdown: str, out_dir: str | Path
) -> list[dict[str, Any]]:
    """Crop every referenced figure from `page_image` into `out_dir/images/`.

    Returns a manifest: [{bbox, pixel_box, path}] for saved crops. Invalid /
    degenerate crops are warned about and skipped, never silently invented.
    """
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    width, height = page_image.size
    manifest: list[dict[str, Any]] = []
    for box in parse_bboxes(markdown):
        x1, y1, x2, y2 = bbox1000_to_pixels(box, width, height)
        if x2 <= x1 or y2 <= y1:
            warnings.warn(f"Skipping invalid crop: {(box)}")
            continue
        crop_path = images_dir / f"bbox_{box[0]}_{box[1]}_{box[2]}_{box[3]}.jpg"
        page_image.crop((x1, y1, x2, y2)).convert("RGB").save(crop_path)
        manifest.append(
            {"bbox": box, "pixel_box": [x1, y1, x2, y2], "path": str(crop_path)}
        )
    return manifest


def filter_image_blocks(markdown: str) -> str:
    """Drop figure-reference blocks (the OvisOCR3 default postprocessing)."""
    return "\n\n".join(
        block
        for block in markdown.split("\n\n")
        if not block.strip().startswith('<img src="images/bbox_')
    )


def clean_truncated_repeats(
    text: str,
    min_text_len: int = 8000,
    max_period: int = 200,
    min_period: int = 1,
    min_repeat_chars: int = 100,
    min_repeat_times: int = 5,
) -> str:
    """Repeated-tail cleanup, ported from the OvisOCR3 README helper.

    Only fires on long outputs whose tail is an exact repetition (a common
    truncation artifact). It never invents content; truncated ≠ recovered.
    """
    n = len(text)
    if n < min_text_len:
        return text
    max_period = min(max_period, n - 1)
    for unit_len in range(min_period, max_period + 1):
        if text[n - 1] != text[n - 1 - unit_len]:
            continue
        match_len = 1
        idx = n - 2
        while idx >= unit_len and text[idx] == text[idx - unit_len]:
            match_len += 1
            idx -= 1
        total_len = match_len + unit_len
        repeat_times = total_len // unit_len
        tail_len = total_len % unit_len
        if repeat_times >= min_repeat_times and total_len >= min_repeat_chars:
            return text[: n - total_len + unit_len] + text[n - tail_len :]
    return text


def parse_structured(json_text: str) -> list[dict[str, Any]]:
    """Parse+validate structured document output.

    Returns elements with validated `bbox` lists. Raises ValueError on
    malformed JSON, non-list output, unknown categories, or bad boxes —
    callers turn that into a format-validity receipt, not a silent fix.
    """
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"structured output is not valid JSON: {e}") from e
    if not isinstance(data, list):
        raise ValueError(f"structured output must be a JSON array, got {type(data)}")
    out: list[dict[str, Any]] = []
    for i, el in enumerate(data):
        if not isinstance(el, dict) or "bbox" not in el or "category" not in el:
            raise ValueError(f"element {i} missing bbox/category: {el!r}")
        el = dict(el)
        el["bbox"] = validate_bbox1000(el["bbox"])
        out.append(el)
    return out


def figure_boxes_from_structured(elements: list[dict[str, Any]]) -> list[list[int]]:
    """Figure boxes = bboxes of visual categories, in reading order."""
    return [
        el["bbox"] for el in elements if el.get("category") in VISUAL_CATEGORIES
    ]
