"""HTML table extraction, grid validation and structural similarity.

The harness compares several HTML table candidates (full-page markdown,
full-page structured, native-resolution crop views, optional verifier).  The
official TEDS metric is not available in the runtime venv (apted lives only
in .venv-eval), so this module provides a deterministic, dependency-free
canonical representation with the same semantics we need for voting:

- parse cells with colspan/rowspan (``metrics.parse_table_cells``),
- expand them into a dense grid to detect holes/overlaps (ragged tables),
- compare candidates by F1 over (row, col, rowspan, colspan, text) cells.

Similarity here is a *consensus instrument*, not a TEDS substitute; receipts
never label it as TEDS.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from . import metrics

TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)


@dataclass(frozen=True)
class TableCell:
    row: int
    col: int
    rowspan: int
    colspan: int
    text: str


@dataclass
class TableInfo:
    html: str
    found: bool
    n_rows_declared: int = 0
    n_rows: int = 0
    n_cols: int = 0
    n_origins: int = 0
    holes: int = 0
    conflicts: int = 0
    rectangular: bool = False
    has_spans: bool = False
    issues: list[str] = field(default_factory=list)
    cells: tuple[TableCell, ...] = ()

    @property
    def usable(self) -> bool:
        """A real, parseable table with at least one cell."""
        return self.found and self.n_origins >= 1 and self.n_rows >= 1 and self.n_cols >= 1

    def shape_key(self) -> tuple:
        return tuple(sorted((c.row, c.col, c.rowspan, c.colspan) for c in self.cells))

    def canonical_signature(self) -> tuple:
        return tuple(
            sorted((c.row, c.col, c.rowspan, c.colspan, c.text) for c in self.cells)
        )


def extract_table_html(text: str) -> str | None:
    """Largest <table>...</table> block in raw model output, if any."""
    if not text:
        return None
    matches = TABLE_RE.findall(text)
    if not matches:
        return None
    return max(matches, key=len).strip()


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def analyze_table_raw(text: str) -> TableInfo:
    table_html = extract_table_html(text)
    if table_html is None:
        return TableInfo(html="", found=False, issues=["no_table_tag"])
    return analyze_table_html(table_html)


def analyze_table_html(table_html: str) -> TableInfo:
    rows = metrics.parse_table_cells(table_html)
    info = TableInfo(html=table_html, found=True, n_rows_declared=len(rows))
    if not rows:
        info.issues.append("no_rows")
        return info

    occupied: dict[tuple[int, int], tuple[int, int]] = {}
    cells: list[TableCell] = []
    conflicts = 0
    for r, row in enumerate(rows):
        c = 0
        for text, cs, rs in row:
            cs = max(1, int(cs))
            rs = max(1, int(rs))
            while (r, c) in occupied:
                c += 1
            # Detect overlapping spans (e.g. a colspan colliding with a rowspan).
            for dr in range(rs):
                for dc in range(cs):
                    pos = (r + dr, c + dc)
                    if pos in occupied:
                        conflicts += 1
                    else:
                        occupied[pos] = (r, c)
            cells.append(TableCell(r, c, rs, cs, _normalize_text(text)))
            c += cs
    if not cells:
        info.issues.append("no_cells")
        info.conflicts = conflicts
        return info

    n_rows = max(cell.row + cell.rowspan for cell in cells)
    n_cols = max(cell.col + cell.colspan for cell in cells)
    holes = sum(
        1
        for r in range(n_rows)
        for c in range(n_cols)
        if (r, c) not in occupied
    )
    info.n_rows = n_rows
    info.n_cols = n_cols
    info.n_origins = len(cells)
    info.holes = holes
    info.conflicts = conflicts
    info.has_spans = any(c.rowspan > 1 or c.colspan > 1 for c in cells)
    info.cells = tuple(cells)
    if holes:
        info.issues.append(f"grid_holes:{holes}")
    if conflicts:
        info.issues.append(f"span_conflicts:{conflicts}")
    info.rectangular = holes == 0 and conflicts == 0
    return info


def table_similarity(html_a: str, html_b: str) -> float:
    """Cell F1 over canonical (row,col,rowspan,colspan,text) signatures."""
    a = analyze_table_raw(html_a)
    b = analyze_table_raw(html_b)
    return table_info_similarity(a, b)


def table_info_similarity(a: TableInfo, b: TableInfo) -> float:
    if not a.usable or not b.usable:
        return 0.0
    if a.canonical_signature() == b.canonical_signature():
        return 1.0
    ca = Counter(a.canonical_signature())
    cb = Counter(b.canonical_signature())
    inter = sum((ca & cb).values())
    total = len(a.cells) + len(b.cells)
    if total == 0:
        return 1.0
    return 2.0 * inter / total


def shape_similarity(a: TableInfo, b: TableInfo) -> float:
    """Similarity of the span/grid skeleton ignoring cell text."""
    if not a.usable or not b.usable:
        return 0.0
    if a.shape_key() == b.shape_key():
        return 1.0
    ca = Counter(a.shape_key())
    cb = Counter(b.shape_key())
    inter = sum((ca & cb).values())
    total = len(a.cells) + len(b.cells)
    return 2.0 * inter / total if total else 1.0


def table_is_valid(html: str, min_cells: int = 3) -> bool:
    """Backward-compatible coarse validity check (found + enough cells)."""
    info = analyze_table_raw(html)
    return info.usable and info.n_origins >= min_cells
