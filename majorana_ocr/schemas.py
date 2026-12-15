"""Provenance record schemas for MajoranaOCR-00 data.

Mirrors the models/reasoning discipline: canonical JSON (sorted keys), sha256
content hashes, and a certification tier on every label stating exactly what
was checked. A `judge_repaired` record is never described as verified.

Tiers (strongest first):
  render_verified - formulas/tables rendered back to images and compared
  agreement       - >=2 independent engines agree within tolerance
  judge_repaired  - a large VLM judge repaired a disagreement (weakest)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

TIERS = ("render_verified", "agreement", "judge_repaired", "identity_curated")

# Category list frozen from the OvisOCR3 structured/layout prompts.
CATEGORIES = [
    "abstract", "algorithm", "aside_text", "chart", "content",
    "display_formula", "doc_title", "figure_title", "footer",
    "footer_image", "footnote", "formula_number", "header",
    "header_image", "image", "inline_formula", "number",
    "paragraph_title", "reference_content", "seal", "table", "text",
    "vertical_text", "vision_footnote",
]
VISUAL_CATEGORIES = {"image", "chart", "header_image", "footer_image"}


def canonical_dumps(obj: Any) -> str:
    """Deterministic JSON: sorted keys, compact separators, UTF-8 kept."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def content_sha256(obj: Any) -> str:
    """sha256 over the canonical form. Strings/bytes are hashed raw."""
    if isinstance(obj, bytes):
        data = obj
    elif isinstance(obj, str):
        data = obj.encode("utf-8")
    else:
        data = canonical_dumps(obj).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def validate_bbox1000(bbox: Any) -> list[int]:
    """Validate an OvisOCR3-style [left, top, right, bottom] box in [0, 1000).

    Returns the box as a list of ints or raises ValueError. Degenerate
    (zero-area) boxes are rejected: they cannot be cropped or scored.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"bbox must be [left, top, right, bottom], got {bbox!r}")
    vals = []
    for v in bbox:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"bbox coordinates must be ints, got {bbox!r}")
        if not 0 <= v < 1000:
            raise ValueError(f"bbox coordinates must be in [0, 1000), got {bbox!r}")
        vals.append(v)
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(f"degenerate bbox (right<=left or bottom<=top): {bbox!r}")
    return vals


@dataclass
class SourceRecord:
    """One ledgered source document/page collection (license-first)."""

    source_id: str
    path: str
    sha256: str
    license: str
    revision: str = ""
    kind: str = "document"  # document | synthetic_render | benchmark_excluded

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PageRecord:
    """One page image in the corpus, with decontamination identifiers."""

    page_id: str
    source_id: str
    image_path: str
    image_sha256: str
    image_phash: str = ""
    lang: str = "en"  # en | zh (v1 scope, )
    slice_hint: str = ""  # dense|multi_column|merged_cell|heavy_math|zh_layout|plain

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TeacherLabel:
    """One engine's output for a page. Engine identity+revision is mandatory."""

    engine: str
    revision: str
    markdown: str = ""
    structured_json: str = ""
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LabelRecord:
    """The chosen training label for a page plus its receipt.

    `tier` is the strongest evidence that actually ran. `receipts` enumerates
    the checks (agreement deltas, render comparisons) — never upgraded after
    the fact.
    """

    page_id: str
    content: str  # markdown (with figure img-tags) or structured JSON text
    task: str  # document_markdown | document_structured | formula_recognition | ...
    tier: str
    teachers: list[TeacherLabel] = field(default_factory=list)
    receipts: list[dict[str, Any]] = field(default_factory=list)
    figures: list[list[int]] = field(default_factory=list)  # validated bbox1000

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {self.tier!r}")
        self.figures = [validate_bbox1000(b) for b in self.figures]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["label_sha256"] = content_sha256(self.content)
        return d


@dataclass
class SFTRecord:
    """One chat-template training example (completion-only masking recorded)."""

    page_id: str
    prompt_name: str  # key into prompts/*.txt
    image_path: str
    target: str
    tier: str
    weight: float = 1.0
    # Optional literal user prompt (overrides prompts/<prompt_name>.txt);
    # used by identity_curated records whose user text is not a task prompt.
    prompt_text: str | None = None

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {self.tier!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get("prompt_text") is None:
            d.pop("prompt_text", None)
        d["target_sha256"] = content_sha256(self.target)
        return d


def dumps_record(record: Any) -> str:
    """Canonical one-line JSON for JSONL export."""
    return canonical_dumps(record.to_dict())
