"""OTSL table markup -> HTML conversion.

PaddleOCR-VL and TeleOCR emit tables in OTSL (Open Table Structure Language)
using cell occupancy tokens:

  <fcel> filled cell (text follows)      <ecel> empty cell
  <lcel> left-extension (colspan)         <ucel> up-extension (rowspan)
  <xcel> 2-D extension                    <nl>   end of row

This module converts OTSL text to an HTML ``<table>`` with explicit
``rowspan``/``colspan`` attributes.  It is pure Python (no pydantic/lxml) so
it is usable in both the runtime harness and tests.  Malformed ragged rows are
padded with empty cells so the resulting grid is rectangular and analyzable by
tablecheck.
"""

from __future__ import annotations

import html
import re

OTSL_TOKENS = ("<nl>", "<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>")
_TOKEN_RE = re.compile("(" + "|".join(re.escape(t) for t in OTSL_TOKENS) + ")")


def extract_otsl_rows(text: str) -> list[list[tuple[str, str]]]:
    """Parse raw model output into rows of ``(cell_token, cell_text)`` pairs.

    Text between a ``<fcel>`` token and the next OTSL token is that cell's
    content (multi-line cell text is collapsed to spaces).  Text before the
    first token or between non-filled tokens is ignored.
    """
    s = str(text or "")
    matches = list(_TOKEN_RE.finditer(s))
    if not matches:
        return []
    rows: list[list[tuple[str, str]]] = []
    row: list[tuple[str, str]] = []
    # Some models (TeleOCR) occasionally omit the leading <fcel> token and
    # emit the first cell text directly before the first markup token.
    leading = s[: matches[0].start()]
    cell_tokens = {"<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>"}
    if leading.strip() and matches[0].group(1) in cell_tokens:
        row.append(("<fcel>", re.sub(r"\s+", " ", leading.strip())))
    for idx, m in enumerate(matches):
        tok = m.group(1)
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(s)
        chunk = s[m.end():next_start]
        if tok == "<nl>":
            if row:
                rows.append(row)
            row = []
            continue
        cell_text = ""
        if tok == "<fcel>":
            cell_text = re.sub(r"\s+", " ", chunk).strip()
        row.append((tok, cell_text))
    if row:
        rows.append(row)
    return rows


def otsl_to_cells(text: str) -> list[tuple[int, int, int, int, str]]:
    """Convert OTSL to cells ``(row, col, rowspan, colspan, text)``."""
    rows = extract_otsl_rows(text)
    if not rows:
        return []
    n_cols = max(len(r) for r in rows)
    padded = [list(r) + [("<ecel>", "")] * (n_cols - len(r)) for r in rows]
    tokens = [[tok for tok, _ in r] for r in padded]
    n_rows = len(padded)
    cells: list[tuple[int, int, int, int, str]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            tok = tokens[r][c]
            if tok not in ("<fcel>", "<ecel>"):
                continue
            cs = 1
            while c + cs < n_cols and tokens[r][c + cs] in ("<lcel>", "<xcel>"):
                cs += 1
            rs = 1
            while r + rs < n_rows and tokens[r + rs][c] in ("<ucel>", "<xcel>"):
                rs += 1
            text_out = padded[r][c][1] if tok == "<fcel>" else ""
            cells.append((r, c, rs, cs, text_out))
    return cells


def otsl_to_html(text: str) -> str:
    """Convert OTSL output to a minimal HTML ``<table>``."""
    cells = otsl_to_cells(text)
    if not cells:
        return ""
    n_rows = max(r + rs for r, _, rs, _, _ in cells)
    n_cols = max(c + cs for _, c, _, cs, _ in cells)
    grid: dict[tuple[int, int], tuple[int, int, str]] = {
        (r, c): (rs, cs, t) for r, c, rs, cs, t in cells
    }
    html_rows = []
    for r in range(n_rows):
        parts = []
        for c in range(n_cols):
            if (r, c) not in grid:
                continue
            rs, cs, t = grid[(r, c)]
            attrs = ""
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            if cs > 1:
                attrs += f' colspan="{cs}"'
            body = html.escape(re.sub(r"\s+", " ", t).strip())
            parts.append(f"<td{attrs}>{body}</td>")
        html_rows.append("<tr>" + "".join(parts) + "</tr>")
    return "<table>" + "".join(html_rows) + "</table>"
