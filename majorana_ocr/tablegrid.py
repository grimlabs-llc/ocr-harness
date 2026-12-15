"""Mechanical table grid extraction from crop images (Phase 1).

Two complementary signals:

1. **Ruling-line detection** — long contiguous dark horizontal/vertical
   segments are clustered into row/column boundaries.  Cell spans are
   recovered from missing boundary segments (a missing vertical segment over a
   row band = colspan; a missing horizontal segment under a column span =
   rowspan).  Works on ruled and hand-drawn tables.
2. **Whitespace projection** — for borderless tables (or unruled sub-columns
   inside a wide cell), ink projection valleys give candidate row/column
   splits.  When no column rulings exist inside a wide region, a stable
   vertical whitespace corridor is added as a virtual column boundary; a row
   band only treats it as a real cell boundary when there is ink on both
   sides in that band (so a centered single text block remains a spanning
   cell).

The output is a :class:`TableGridEvidence` with normalized cell coordinates
and bounding lines.  It is deterministic, dependency-light (PIL + numpy), and
used as structural evidence / a span-repair oracle — never as a substitute for
the candidate table content.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class GridCell:
    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1


@dataclass
class TableGridEvidence:
    n_rows: int
    n_cols: int
    cells: tuple[GridCell, ...]
    row_bounds: tuple[float, ...] = ()
    col_bounds: tuple[float, ...] = ()
    ruled: bool = False
    confidence: float = 0.0
    source: str = "unknown"
    meta: dict[str, Any] | None = None

    def shape(self) -> tuple[int, int]:
        return self.n_rows, self.n_cols


# --------------------------------------------------------------------------
# Binarization and run detection
# --------------------------------------------------------------------------

def _otsu_threshold(gray: np.ndarray) -> int:
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 128
    sum_total = np.dot(np.arange(256), hist)
    sum_b = 0.0
    w_b = 0.0
    best_var = -1.0
    best_t = 128
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_total - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_var = var
            best_t = t
    return int(best_t)


def _prepare_gray(image: Image.Image | str, max_dim: int = 1800) -> np.ndarray:
    if isinstance(image, (str, bytes)):
        img = Image.open(image)
    else:
        img = image
    img = img.convert("L")
    w, h = img.size
    scale = 1.0
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Dark-ink mask using Otsu threshold with conservative bounds."""
    thr = _otsu_threshold(gray)
    # Scanned white pages have a high Otsu threshold; very dark pages low.
    thr = max(70, min(220, thr))
    return gray < thr


def _row_segments(mask: np.ndarray, min_len: int, gap_bridge: int = 2) -> list[tuple[int, int, int]]:
    """Horizontal dark runs: list of (y, x_start, x_end)."""
    out: list[tuple[int, int, int]] = []
    h, w = mask.shape
    for y in range(h):
        row = mask[y]
        if not row.any():
            continue
        d = np.diff(np.concatenate(([0], row.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        if not len(starts):
            continue
        merged: list[list[int]] = []
        for s, e in zip(starts, ends):
            s, e = int(s), int(e)
            if merged and s - merged[-1][1] <= gap_bridge:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        for s, e in merged:
            if e - s >= min_len:
                out.append((y, s, e))
    return out


def _col_segments(mask: np.ndarray, min_len: int, gap_bridge: int = 2) -> list[tuple[int, int, int]]:
    """Vertical dark runs: list of (x, y_start, y_end)."""
    return _row_segments(mask.T, min_len, gap_bridge)


def _cluster_segments(
    segments: list[tuple[int, int, int]],
    *,
    coord_gap: int,
    span_overlap: int = 3,
) -> list[dict]:
    """Cluster segments whose position is close and spans overlap.

    Returns dicts with center (float), min_start, max_end, coverage (union
    length of intervals), support (segment count), longest.
    """
    groups: list[list[tuple[int, int, int]]] = []
    for seg in sorted(segments):
        placed = False
        for g in groups:
            last = g[-1]
            if seg[0] - last[0] <= coord_gap:
                # Require vertical overlap of intervals
                a1, a2 = min(x[1] for x in g), max(x[2] for x in g)
                if not (seg[2] < a1 - span_overlap or seg[1] > a2 + span_overlap):
                    g.append(seg)
                    placed = True
                    break
        if not placed:
            groups.append([seg])
    out = []
    for g in groups:
        intervals = sorted((x[1], x[2]) for x in g)
        merged: list[list[int]] = []
        for a, b in intervals:
            if merged and a <= merged[-1][1] + span_overlap:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        coverage = sum(b - a for a, b in merged)
        longest = max(b - a for a, b in merged)
        center = float(sum(x[0] for x in g)) / len(g)
        out.append({
            "pos": center,
            "start": min(x[1] for x in g),
            "end": max(x[2] for x in g),
            "intervals": merged,
            "coverage": coverage,
            "longest": longest,
            "support": len(g),
        })
    out.sort(key=lambda x: x["pos"])
    return out


def _dedupe_positions(lines: list[dict], tol: float) -> list[dict]:
    """Merge line clusters whose centers are within ``tol`` pixels."""
    if not lines:
        return []
    merged = [dict(lines[0])]
    for line in lines[1:]:
        prev = merged[-1]
        if abs(line["pos"] - prev["pos"]) <= tol:
            total_coverage = prev["coverage"] + line["coverage"]
            prev["pos"] = (
                prev["pos"] * max(1, prev["support"]) + line["pos"] * max(1, line["support"])
            ) / (max(1, prev["support"]) + max(1, line["support"]))
            prev["start"] = min(prev["start"], line["start"])
            prev["end"] = max(prev["end"], line["end"])
            prev["coverage"] = max(prev["coverage"], line["coverage"])
            prev["longest"] = max(prev["longest"], line["longest"])
            prev["support"] += line["support"]
        else:
            merged.append(dict(line))
    return merged


# --------------------------------------------------------------------------
# Ruling grid detection
# --------------------------------------------------------------------------

def _band_ink_fraction(mask: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    y0, y1 = max(0, int(y0)), min(mask.shape[0], int(y1))
    x0, x1 = max(0, int(x0)), min(mask.shape[1], int(x1))
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(mask[y0:y1, x0:x1].mean())


def detect_ruling_grid(image: Image.Image | str) -> TableGridEvidence | None:
    gray = _prepare_gray(image)
    ink = binarize(gray)
    h, w = ink.shape
    if h < 8 or w < 8:
        return None

    # Candidate line segments.
    hsegs = _row_segments(ink, min_len=max(8, int(w * 0.06)))
    vsegs = _col_segments(ink, min_len=max(8, int(h * 0.05)))
    if not hsegs or not vsegs:
        return None

    hclusters = _cluster_segments(hsegs, coord_gap=max(2, int(h * 0.006)))
    vclusters = _cluster_segments(vsegs, coord_gap=max(2, int(w * 0.006)))

    # Keep significant horizontal lines: reasonably long segment.
    hlines = [
        c for c in hclusters
        if c["longest"] >= max(10, int(w * 0.15))
        and c["coverage"] >= max(10, int(w * 0.12))
    ]
    # Keep significant vertical lines: a ruling line spans at least ~25% of
    # the crop height; short text strokes (typically <15%) are rejected.
    vlines = [
        c for c in vclusters
        if c["longest"] >= max(10, int(h * 0.25))
        and c["coverage"] >= max(10, int(h * 0.25))
    ]
    hlines = _dedupe_positions(hlines, tol=max(2.0, h * 0.008))
    vlines = _dedupe_positions(vlines, tol=max(2.0, w * 0.008))
    if len(hlines) < 2:
        return None

    # Restrict to the main table rectangle: use tall vertical lines (when
    # present) to bound y; horizontal lines to bound x.  Borderless or
    # horizontal-rule-only tables fall back to whitespace column detection.
    if len(vlines) >= 2:
        vlines_sorted = sorted(vlines, key=lambda c: c["coverage"] * c["longest"], reverse=True)
        strong_v = vlines_sorted[: max(2, min(len(vlines_sorted), 8))]
        y_min = min(c["start"] for c in strong_v)
        y_max = max(c["end"] for c in strong_v)
        hlines = [c for c in hlines if y_min - h * 0.02 <= c["pos"] <= y_max + h * 0.02]
        if len(hlines) < 2:
            return None
        x_min = min(c["start"] for c in hlines)
        x_max = max(c["end"] for c in hlines)
        vlines = [c for c in vlines if x_min - w * 0.02 <= c["pos"] <= x_max + w * 0.02]

    # Determine row/col boundaries (positions).
    row_bounds = sorted(c["pos"] for c in hlines)
    if len(vlines) >= 2:
        col_bounds = sorted(c["pos"] for c in vlines)
    else:
        # Horizontal-rule-only / borderless rows: infer columns from the
        # vertical whitespace projection over the table area.
        x_min = min(c["start"] for c in hlines)
        x_max = max(c["end"] for c in hlines)
        y_top = int(min(c["pos"] for c in hlines))
        y_bot = int(max(c["pos"] for c in hlines))
        sub = ink[max(0, y_top): min(h, y_bot), max(0, int(x_min)): min(w, int(x_max))]
        if sub.size == 0:
            return None
        col_prof = sub.mean(axis=0)
        col_gaps = _projection_gaps(col_prof, min_gap=max(6, int(sub.shape[1] * 0.025)))
        col_bounds = [float(x_min)]
        for a, b in col_gaps:
            if a > sub.shape[1] * 0.04 and b < sub.shape[1] * 0.96:
                col_bounds.append(float(x_min + (a + b) / 2.0))
        col_bounds.append(float(x_max))
        col_bounds = _merge_float_bounds(col_bounds, max(4.0, w * 0.02))
        if len(col_bounds) < 3:
            return None
    # Require minimum spacing between boundaries to avoid double lines.
    min_row_gap = max(4.0, h * 0.015)
    min_col_gap = max(4.0, w * 0.02)
    rows_f: list[float] = [row_bounds[0]]
    for p in row_bounds[1:]:
        if p - rows_f[-1] >= min_row_gap:
            rows_f.append(p)
    cols_f: list[float] = [col_bounds[0]]
    for p in col_bounds[1:]:
        if p - cols_f[-1] >= min_col_gap:
            cols_f.append(p)
    if len(rows_f) < 2 or len(cols_f) < 2:
        return None
    n_rows = len(rows_f) - 1
    n_cols = len(cols_f) - 1

    # Presence matrices.  h_present[r][c] is True if a horizontal rule exists
    # between row r-1 and r over column c (for r in 1..n_rows-1).  Similarly
    # v_present[r][c] for vertical boundary between col c-1 and c.
    h_present = [[True] * n_cols for _ in range(n_rows + 1)]
    v_present = [[True] * (n_cols + 1) for _ in range(n_rows)]

    line_half_h = max(2, int(h * 0.008))
    line_half_w = max(2, int(w * 0.006))
    for r in range(1, n_rows):
        y = int(round(rows_f[r]))
        for c in range(n_cols):
            x0 = int(cols_f[c] + (cols_f[c + 1] - cols_f[c]) * 0.12)
            x1 = int(cols_f[c + 1] - (cols_f[c + 1] - cols_f[c]) * 0.12)
            # Fraction of columns in interval that have any ink in the band.
            band = ink[max(0, y - line_half_h): min(h, y + line_half_h + 1), max(0, x0): min(w, x1)]
            frac = float(band.any(axis=0).mean()) if band.size else 0.0
            h_present[r][c] = frac >= 0.55
    for r in range(n_rows):
        y0 = int(rows_f[r] + (rows_f[r + 1] - rows_f[r]) * 0.15)
        y1 = int(rows_f[r + 1] - (rows_f[r + 1] - rows_f[r]) * 0.15)
        for c in range(1, n_cols):
            x = int(round(cols_f[c]))
            band = ink[max(0, y0): min(h, y1), max(0, x - line_half_w): min(w, x + line_half_w + 1)]
            frac = float(band.any(axis=1).mean()) if band.size else 0.0
            v_present[r][c] = frac >= 0.55

    # Optional whitespace-based virtual columns inside wide unruled bands.
    cols_f, v_present, h_present = _augment_whitespace_columns(
        ink, rows_f, cols_f, v_present, h_present, n_rows, n_cols
    )
    n_cols = len(cols_f) - 1

    cells = _cells_from_presence(n_rows, n_cols, h_present, v_present)
    if not cells:
        return None
    # Confidence: fraction of the grid occupied coherently, plus line support.
    occupied = sum(c.rowspan * c.colspan for c in cells)
    coverage_ratio = occupied / max(1, n_rows * n_cols)
    line_support = min(1.0, (len(rows_f) - 1) / 5.0) * min(1.0, (len(cols_f) - 1) / 4.0)
    confidence = max(0.0, min(1.0, 0.6 * coverage_ratio + 0.4 * line_support))
    return TableGridEvidence(
        n_rows=n_rows,
        n_cols=n_cols,
        cells=tuple(cells),
        row_bounds=tuple(y / h for y in rows_f),
        col_bounds=tuple(x / w for x in cols_f),
        ruled=True,
        confidence=confidence,
        source="rulings",
        meta={
            "n_horizontal_lines": len(rows_f),
            "n_vertical_lines": len(cols_f),
        },
    )


def _augment_whitespace_columns(
    ink: np.ndarray,
    rows_f: list[float],
    cols_f: list[float],
    v_present: list[list[bool]],
    h_present: list[list[bool]],
    n_rows: int,
    n_cols: int,
) -> tuple[list[float], list[list[bool]], list[list[bool]]]:
    """Split wide unruled columns at stable vertical whitespace corridors.

    Only adds a boundary when a corridor exists across the full table height
    and at least one row band has ink on both sides (so the corridor is a cell
    boundary for those rows, while single centered text blocks remain spans).
    """
    h, w = ink.shape
    min_gap = max(10.0, w * 0.025)
    new_cols = list(cols_f)
    new_v = [list(row) for row in v_present]
    new_h = [list(row) for row in h_present]
    offset = 0
    for ci in range(n_cols):
        x0 = cols_f[ci]
        x1 = cols_f[ci + 1]
        width = x1 - x0
        if width < w * 0.16:
            continue
        # Check if there are already internal vertical rulings in this band.
        has_internal = any(x0 + 2 < x < x1 - 2 for x in cols_f)
        if has_internal:
            continue
        # Use ink between rows and exclude horizontal ruling rows, otherwise
        # full-width rules raise the ink floor and hide whitespace corridors.
        y0 = int(rows_f[0] + (rows_f[-1] - rows_f[0]) * 0.02)
        y1 = int(rows_f[-1] - (rows_f[-1] - rows_f[0]) * 0.02)
        clean = ink.copy()
        pad = max(3, int(h * 0.012))
        for yb in rows_f:
            yy = int(round(yb))
            clean[max(0, yy - pad): min(h, yy + pad + 1), :] = False
        band = clean[max(0, y0): min(h, y1), int(x0): int(x1)]
        if band.size == 0:
            continue
        col_ink = band.mean(axis=0)
        smooth = np.convolve(col_ink, np.ones(5) / 5.0, mode="same")
        low = smooth < 0.004
        d = np.diff(np.concatenate(([0], low.view(np.int8), [0])))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        gaps = [
            (int(s), int(e)) for s, e in zip(starts, ends)
            if (e - s) >= min_gap and s > (x1 - x0) * 0.08 and e < (x1 - x0) * 0.92
        ]
        if not gaps:
            continue
        # Use the widest interior gap as the split coordinate.
        gs, ge = max(gaps, key=lambda g: g[1] - g[0])
        split_x = x0 + (gs + ge) / 2.0
        # For each row band check ink on both sides of the split.
        present_rows = []
        for r in range(n_rows):
            ry0 = int(rows_f[r] + (rows_f[r + 1] - rows_f[r]) * 0.15)
            ry1 = int(rows_f[r + 1] - (rows_f[r + 1] - rows_f[r]) * 0.15)
            left = _band_ink_fraction(ink, ry0, ry1, int(x0 + 2), int(split_x - 2))
            right = _band_ink_fraction(ink, ry0, ry1, int(split_x + 2), int(x1 - 2))
            present_rows.append(left > 0.002 and right > 0.002)
        if not any(present_rows):
            continue
        insert_at = ci + 1 + offset
        new_cols.insert(insert_at, split_x)
        # Insert a column into v_present for each row.
        new_v2 = []
        for r in range(n_rows):
            row = list(new_v[r])
            row.insert(insert_at, present_rows[r])
            new_v2.append(row)
        new_v = new_v2
        # Duplicate each horizontal boundary's presence into the new column.
        for r in range(n_rows + 1):
            if r < len(new_h):
                new_h[r].insert(ci + offset, new_h[r][ci + offset])
        offset += 1
        n_cols += 1
    return new_cols, new_v, new_h


def _merge_float_bounds(bounds: list[float], min_size: float) -> list[float]:
    out = [bounds[0]]
    for p in bounds[1:]:
        if p - out[-1] >= min_size:
            out.append(p)
        else:
            out[-1] = p
    return out


def _cells_from_presence(
    n_rows: int,
    n_cols: int,
    h_present: list[list[bool]],
    v_present: list[list[bool]],
) -> list[GridCell]:
    occupied = [[False] * n_cols for _ in range(n_rows)]
    cells: list[GridCell] = []
    for r in range(n_rows):
        for c in range(n_cols):
            if occupied[r][c]:
                continue
            # Colspan: extend while vertical boundary to the right is absent.
            cs = 1
            while c + cs < n_cols and not v_present[r][c + cs]:
                cs += 1
            # Rowspan: extend while horizontal boundary below is absent across
            # all columns spanned by this cell.
            rs = 1
            while r + rs < n_rows:
                if any(h_present[r + rs][cc] for cc in range(c, c + cs)):
                    break
                rs += 1
            cells.append(GridCell(r, c, rs, cs))
            for rr in range(r, min(n_rows, r + rs)):
                for cc in range(c, min(n_cols, c + cs)):
                    occupied[rr][cc] = True
    # Fill any unoccupied slots defensively.
    for r in range(n_rows):
        for c in range(n_cols):
            if not occupied[r][c]:
                cells.append(GridCell(r, c, 1, 1))
    cells.sort(key=lambda x: (x.row, x.col))
    return cells


# --------------------------------------------------------------------------
# Whitespace / borderless grid fallback
# --------------------------------------------------------------------------

def _projection_gaps(profile: np.ndarray, min_gap: int, max_ink: float = 0.01) -> list[tuple[int, int]]:
    smooth = np.convolve(profile, np.ones(3) / 3.0, mode="same")
    low = smooth < max_ink
    d = np.diff(np.concatenate(([0], low.view(np.int8), [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends) if (e - s) >= min_gap]


def detect_whitespace_grid(image: Image.Image | str) -> TableGridEvidence | None:
    gray = _prepare_gray(image)
    ink = binarize(gray)
    h, w = ink.shape
    if h < 8 or w < 8:
        return None
    # Exclude image borders/white padding by trimming empty margins.
    ys = np.where(ink.any(axis=1))[0]
    xs = np.where(ink.any(axis=0))[0]
    if not len(ys) or not len(xs):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    sub = ink[y0:y1, x0:x1]
    sh, sw = sub.shape
    if sh < 8 or sw < 8:
        return None
    # Horizontal whitespace gaps split rows; vertical gaps split columns.
    row_prof = sub.mean(axis=1)
    col_prof = sub.mean(axis=0)
    row_gaps = _projection_gaps(row_prof, min_gap=max(3, int(sh * 0.015)))
    col_gaps = _projection_gaps(col_prof, min_gap=max(4, int(sw * 0.025)))
    # Interior gaps only.
    row_gaps = [g for g in row_gaps if g[0] > sh * 0.04 and g[1] < sh * 0.96]
    col_gaps = [g for g in col_gaps if g[0] > sw * 0.04 and g[1] < sw * 0.96]
    if not row_gaps or not col_gaps:
        return None
    # Build band boundaries from gap midpoints.
    row_bounds = [y0]
    for a, b in row_gaps:
        row_bounds.append(y0 + (a + b) / 2.0)
    row_bounds.append(y1)
    col_bounds = [x0]
    for a, b in col_gaps:
        col_bounds.append(x0 + (a + b) / 2.0)
    col_bounds.append(x1)
    # Merge tiny bands.
    def _merge(bounds: list[float], min_size: float) -> list[float]:
        out = [bounds[0]]
        for p in bounds[1:]:
            if p - out[-1] >= min_size:
                out.append(p)
            else:
                out[-1] = p
        return out
    row_bounds = _merge(row_bounds, max(4.0, h * 0.01))
    col_bounds = _merge(col_bounds, max(4.0, w * 0.015))
    if len(row_bounds) < 3 or len(col_bounds) < 3:
        return None
    n_rows = len(row_bounds) - 1
    n_cols = len(col_bounds) - 1
    cells = tuple(GridCell(r, c, 1, 1) for r in range(n_rows) for c in range(n_cols))
    return TableGridEvidence(
        n_rows=n_rows,
        n_cols=n_cols,
        cells=cells,
        row_bounds=tuple(y / h for y in row_bounds),
        col_bounds=tuple(x / w for x in col_bounds),
        ruled=False,
        confidence=0.35,
        source="whitespace",
        meta={"row_gaps": len(row_gaps), "col_gaps": len(col_gaps)},
    )


def detect_table_grid(image: Image.Image | str) -> TableGridEvidence | None:
    """Best available grid evidence: rulings first, then whitespace."""
    ruled = detect_ruling_grid(image)
    if ruled is not None and ruled.confidence >= 0.3:
        return ruled
    white = detect_whitespace_grid(image)
    if white is not None:
        return white
    return ruled


def cells_from_html_shape(info: Any) -> tuple[GridCell, ...]:
    """Convert tablecheck.TableInfo cells to GridCell tuples."""
    return tuple(
        GridCell(int(c.row), int(c.col), int(c.rowspan), int(c.colspan))
        for c in getattr(info, "cells", ())
    )


def grid_as_grid_cells(info: Any) -> tuple[GridCell, ...]:
    return cells_from_html_shape(info)


# --------------------------------------------------------------------------
# Row-band / column tiling for tall or wide tables (candidate generation)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TileSpec:
    row: int
    col: int
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom) in pixels


def _split_bands(length: int, n_parts: int, overlap: float) -> list[tuple[int, int]]:
    if n_parts <= 1:
        return [(0, length)]
    segment = length / float(n_parts)
    overlap_px = overlap * segment
    bands: list[tuple[int, int]] = []
    for i in range(n_parts):
        start = max(0, int(round(i * segment - overlap_px)))
        end = min(length, int(round((i + 1) * segment + overlap_px)))
        if end > start:
            bands.append((start, end))
    return bands


def make_overlapping_tiles(
    image: Image.Image | str,
    *,
    rows: int = 1,
    cols: int = 1,
    overlap: float = 0.15,
) -> list[tuple[TileSpec, Image.Image]]:
    """Cut an image into overlapping row-band/column tiles.

    Used for candidate generation on tall or wide table crops: the verifier
    prompt can be run on each tile and the resulting cell fragments stitched
    on the detected grid.  ``overlap`` is a fraction of one tile span on each
    interior edge and must be in ``[0, 0.9)``.
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    if not (0.0 <= overlap < 0.9):
        raise ValueError("overlap must be in [0, 0.9)")
    img = Image.open(image) if isinstance(image, (str, bytes)) else image
    img = img.convert("RGB")
    y_bands = _split_bands(img.height, rows, overlap)
    x_bands = _split_bands(img.width, cols, overlap)
    tiles: list[tuple[TileSpec, Image.Image]] = []
    for r, (y0, y1) in enumerate(y_bands):
        for c, (x0, x1) in enumerate(x_bands):
            tile = img.crop((x0, y0, x1, y1))
            tiles.append((TileSpec(r, c, (x0, y0, x1, y1)), tile))
    return tiles
