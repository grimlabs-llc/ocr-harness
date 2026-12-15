"""Scoring primitives for the MajoranaOCR-00 regression suite.

Scope honesty: text edit, reading-order edit, and box IoU/F1 here
are exact implementations usable for in-house slices and delta gating. TEDS
is the real tree-edit similarity when `apted` is installed (pinned at G0);
without it we raise rather than fake a number. Formula CDM is the official
OmniDocBench renderer-based scorer — pinned at G0, not reimplemented here;
`eval_suite` uses exact-match formula accuracy for internal slices and labels
it as such in every receipt.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any, Sequence


# --------------------------------------------------------------------------
# Text / sequence edit distance
# --------------------------------------------------------------------------

def edit_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Levenshtein distance over any sequence (str chars or block lists)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


def normalized_edit_distance(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Edit distance normalized by max length (0 = identical, 1 = disjoint)."""
    denom = max(len(a), len(b))
    if denom == 0:
        return 0.0
    return edit_distance(a, b) / denom


def text_edit(ref: str, hyp: str) -> float:
    """Normalized character edit distance on whitespace-collapsed text."""
    r = re.sub(r"\s+", " ", ref).strip()
    h = re.sub(r"\s+", " ", hyp).strip()
    return normalized_edit_distance(r, h)


def reading_order_edit(ref_blocks: list[str], hyp_blocks: list[str]) -> float:
    """Normalized edit distance over block sequences (exact block identity).

    Internal-slice proxy for the official reading-order edit; blocks must be
    pre-segmented identically on both sides (see eval_suite record schema).
    """
    return normalized_edit_distance(list(ref_blocks), list(hyp_blocks))


# --------------------------------------------------------------------------
# Bounding boxes
# --------------------------------------------------------------------------

def box_iou(a: list[int], b: list[int]) -> float:
    """IoU of two [l,t,r,b] boxes (any consistent coordinate scale)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_match_f1(
    ref_boxes: list[list[int]],
    hyp_boxes: list[list[int]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Greedy best-IoU matching -> precision/recall/F1 + mean matched IoU."""
    pairs: list[tuple[float, int, int]] = []
    for i, r in enumerate(ref_boxes):
        for j, h in enumerate(hyp_boxes):
            v = box_iou(r, h)
            if v >= iou_threshold:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_r: set[int] = set()
    used_h: set[int] = set()
    ious: list[float] = []
    for v, i, j in pairs:
        if i in used_r or j in used_h:
            continue
        used_r.add(i)
        used_h.add(j)
        ious.append(v)
    tp = len(ious)
    precision = tp / len(hyp_boxes) if hyp_boxes else (1.0 if not ref_boxes else 0.0)
    recall = tp / len(ref_boxes) if ref_boxes else (1.0 if not hyp_boxes else 0.0)
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": sum(ious) / len(ious) if ious else 0.0,
        "tp": float(tp),
    }


# --------------------------------------------------------------------------
# Tables: HTML parsing, cell grid, spans, TEDS
# --------------------------------------------------------------------------

class _TableHTMLParser(HTMLParser):
    """Minimal table extraction: rows of (text, colspan, rowspan) cells."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, int, int]]] = []
        self._row: list[tuple[str, int, int]] | None = None
        self._cell: list[str] | None = None
        self._span: tuple[int, int] = (1, 1)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            ad = dict(attrs)
            try:
                cs = int(ad.get("colspan") or 1)
            except ValueError:
                cs = 1
            try:
                rs = int(ad.get("rowspan") or 1)
            except ValueError:
                rs = 1
            self._span = (max(1, cs), max(1, rs))
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = re.sub(r"\s+", " ", "".join(self._cell)).strip()
            self._row.append((text, self._span[0], self._span[1]))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None


def parse_table_cells(html: str) -> list[list[tuple[str, int, int]]]:
    """Parse the first <table> in `html` to rows of (text, colspan, rowspan)."""
    parser = _TableHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.rows


def has_spans(html: str) -> bool:
    """True iff any cell uses colspan/rowspan > 1 (compact-syntax gate, )."""
    return any(
        cs > 1 or rs > 1
        for row in parse_table_cells(html)
        for _, cs, rs in row
    )


def cell_grid(html: str) -> list[list[str]]:
    """Dense cell-text grid (spans NOT expanded) for internal cell-F1 scoring."""
    return [[text for text, _, _ in row] for row in parse_table_cells(html)]


def cell_f1(ref_html: str, hyp_html: str) -> float:
    """Internal slice scorer: multiset F1 over (row, col, text) cells.

    Explicitly NOT TEDS. Used only where apted/TEDS is unavailable, and
    labeled `table_cell_f1_internal` in receipts.
    """
    def cells(h: str) -> list[tuple[int, int, str]]:
        return [
            (r, c, text)
            for r, row in enumerate(cell_grid(h))
            for c, text in enumerate(row)
        ]

    ref, hyp = cells(ref_html), cells(hyp_html)
    if not ref and not hyp:
        return 1.0
    from collections import Counter

    inter = sum((Counter(ref) & Counter(hyp)).values())
    if inter == 0:
        return 0.0
    p = inter / len(hyp) if hyp else 0.0
    r = inter / len(ref) if ref else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


class _Node:
    __slots__ = ("tag", "text", "children")

    def __init__(self, tag: str, text: str = "") -> None:
        self.tag = tag
        self.text = text
        self.children: list[_Node] = []


class _TreeBuilder(HTMLParser):
    """HTML -> tree for TEDS (tags + cell text, per OmniDocBench convention)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("root")
        self._stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        node = _Node(tag.lower())
        self._stack[-1].children.append(node)
        if tag.lower() not in ("br", "img"):
            self._stack.append(node)

    def handle_data(self, data: str) -> None:
        text = re.sub(r"\s+", " ", data).strip()
        if text:
            self._stack[-1].children.append(_Node("#text", text))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        for i in range(len(self._stack) - 1, 0, -1):
            if self._stack[i].tag == tag:
                del self._stack[i:]
                break


def teds(ref_html: str, hyp_html: str) -> float:
    """TEDS (tree-edit-distance similarity) via apted. Requires `apted` (G0 pin).

    TEDS = 1 - edit_distance(tree_ref, tree_hyp) / max(|ref|, |hyp|).
    Raises RuntimeError if apted is not installed — we never substitute a
    different metric under the TEDS name.
    """
    try:
        from apted import APTED
    except ImportError as e:
        raise RuntimeError(
            "apted is not installed; TEDS is pinned at gate G0 (see requirements.lock)"
        ) from e

    def to_tree(html: str) -> Any:
        b = _TreeBuilder()
        b.feed(html)
        b.close()
        return b.root

    def size(node: _Node) -> int:
        return 1 + sum(size(c) for c in node.children)

    def key(node: _Node) -> tuple[str, str]:
        return (node.tag, node.text)

    def children(node: _Node) -> list[_Node]:
        return node.children

    ref, hyp = to_tree(ref_html), to_tree(hyp_html)
    dist = APTED(ref, hyp, key=key, children=children).compute_edit_distance()
    denom = max(size(ref), size(hyp), 1)
    return max(0.0, 1.0 - dist / denom)
