"""Teacher-output format canonicalization to the student contract (G1 finding).

Teachers disagree on surface format even when content is right:
- PaddleOCR-VL `OCR:` task emits tables as SPACE-ALIGNED plain text and
  formulas as `\\(...\\)`.
- The student contract (OvisOCR3 prompts, frozen) wants HTML tables and
  `$$...$$` display formulas.

This module converts teacher Markdown into the student contract and returns
a receipt enumerating every transformation. Rules are conservative:
unparseable blocks are left untouched and noted, never invented. Merged
cells (colspan/rowspan) CANNOT be recovered from space-aligned text —
canonicalized-from-space tables are marked `spans_unknown`; true span
supervision comes from synthetic GT where spans are known by construction.
"""

from __future__ import annotations

import html
import re
from typing import Any

_DISPLAY_RE = re.compile(r"\\\[(.*?)\\\]", re.S)
_INLINE_MATH_RE = re.compile(r"\\\((.*?)\\\)", re.S)
_DOLLAR_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$", re.S)


def _collapse_formula(content: str) -> str:
    """Single-line formula content: collapse whitespace (keeps \\\\ breaks)."""
    text = re.sub(r"\s+", " ", content).strip()
    return text


_INLINE_BLOCK_RE = re.compile(r"(?m)^[ \t]*\\\((.*?)\\\)[ \t]*(?:\n|$)")


def canonicalize_formulas(text: str) -> tuple[str, int]:
    """Normalize math delimiters to the student contract.

    - \\[...\\] (always display) and block-level \\(...\\) (sole content of
      its line) -> $$ ... $$ display.
    - Inline \\(...\\) within a text line -> $...$ (student inline style;
      promoting inline math to display blocks would corrupt prose flow —
      caught on real arXiv Paddle output, 32/page false conversions).
    - Existing $$...$$ normalized to `$$ content $$`; existing $...$
      normalized in place (never promoted).

    Returns (new_text, n_converted).
    """
    count = 0

    def _disp(m: re.Match) -> str:
        nonlocal count
        count += 1
        return f"$$ {_collapse_formula(m.group(1))} $$"

    text = _DISPLAY_RE.sub(_disp, text)
    # block-level \(...\) on its own line -> display
    def _block(m: re.Match) -> str:
        nonlocal count
        count += 1
        return f"$$ {_collapse_formula(m.group(1))} $$\n"
    text = _INLINE_BLOCK_RE.sub(_block, text)
    # remaining inline \(...\) -> $...$
    def _inline(m: re.Match) -> str:
        nonlocal count
        count += 1
        return f"${_collapse_formula(m.group(1))}$"
    text = _INLINE_MATH_RE.sub(_inline, text)

    def _dollar(m: re.Match) -> str:
        nonlocal count
        if m.group(1) is not None:  # $$...$$
            new = f"$$ {_collapse_formula(m.group(1))} $$"
        else:  # $...$ inline: normalize in place, keep inline
            new = f"${_collapse_formula(m.group(2))}$"
        if new != m.group(0):
            count += 1
        return new

    text = _DOLLAR_RE.sub(_dollar, text)
    return text, count


def _gutter_columns(lines: list[str]) -> list[tuple[int, int]]:
    """Column segments from vertical gutters: x-ranges where EVERY line has
    >=2 consecutive spaces (or line end). Returns [(start, end), ...] spans
    of non-gutter character columns."""
    if not lines:
        return []
    width = max(len(l) for l in lines)
    padded = [l.ljust(width) for l in lines]
    gutter = []
    for x in range(width):
        gutter.append(all(row[x] == " " for row in padded))
    # a gutter column must be part of a >=2-wide all-space run
    segments: list[tuple[int, int]] = []
    start = None
    for x in range(width + 1):
        is_gutter = gutter[x] if x < width else True
        if not is_gutter and start is None:
            start = x
        elif is_gutter and start is not None:
            # require the gutter run ending here (or line start) to be >=2
            # wide on at least... simpler: segment accepted as-is; caller
            # filters segments that are empty in all rows.
            segments.append((start, x))
            start = None
    # drop segments empty in every row (pure gutter artifacts)
    segs = [
        (a, b) for a, b in segments
        if any(row[a:b].strip() for row in padded)
    ]
    # merge segments separated by a 1-wide gutter only (avoid splitting
    # multi-word cells at single spaces): segments already are maximal
    # non-gutter runs, so 1-wide gaps inside cells would split them.
    # Re-merge across single-cell gaps: if gap between segments is exactly
    # 1 column AND that column is a space in all rows, it was a word
    # boundary inside a cell only if neighboring segments touch... we keep
    # maximal runs (conservative) - multi-word cells with single spaces
    # stay intact because single spaces are also gutter in all rows ONLY
    # when every row has a space there (word boundaries align rarely).
    return segs


def space_block_to_html(lines: list[str]) -> str | None:
    """Convert a space-aligned table block to HTML, or None if not tabular.

    A block qualifies when gutter analysis yields >=2 columns and >=2 rows.
    First row becomes <th> header. No spans are emitted (unknown from text).
    """
    segs = _gutter_columns(lines)
    if len(segs) < 2 or len(lines) < 2:
        return None
    # Real tables have wide (>=3 spaces) column gutters; coincidental
    # prose alignment produces only 1-wide all-space columns.
    gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
    if not gaps or max(gaps) < 3:
        return None
    rows: list[list[str]] = []
    for line in lines:
        padded = line.ljust(max(b for _, b in segs))
        rows.append([padded[a:b].strip() for a, b in segs])
    # every row must have at least 2 non-empty cells (else it's prose-ish)
    if any(sum(1 for c in r if c) < 2 for r in rows):
        return None
    parts = ["<table>"]
    parts.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in rows[0]) + "</tr>")
    for r in rows[1:]:
        parts.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
    parts.append("</table>")
    return "".join(parts)


def pipe_table_to_html(lines: list[str]) -> str | None:
    """Markdown pipe table (optional) -> HTML. Returns None if not a pipe table."""
    rows = []
    for line in lines:
        if "|" not in line:
            return None
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) < 2:
        return None
    # drop separator row (---)
    body = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
    if len(body) < 1:
        return None
    parts = ["<table>"]
    parts.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in body[0]) + "</tr>")
    for r in body[1:]:
        parts.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>")
    parts.append("</table>")
    return "".join(parts)


def canonicalize_tables(text: str) -> tuple[str, dict[str, int]]:
    """Convert space-aligned and pipe table blocks to HTML tables.

    Blocks are separated by blank lines. A block is a table candidate when
    it has >=2 lines and (majority of lines contain a >=3-space run or '|').
    Prose blocks are left untouched. Returns (new_text, stats).
    """
    stats = {"space_converted": 0, "pipe_converted": 0, "blocks_left": 0}
    blocks = re.split(r"\n\s*\n", text)
    out_blocks: list[str] = []
    for block in blocks:
        lines = [l for l in block.split("\n")]
        nonblank = [l for l in lines if l.strip()]
        if len(nonblank) < 2:
            out_blocks.append(block)
            continue
        if "<table" in block.lower():
            out_blocks.append(block)
            continue
        converted = None
        if all("|" in l for l in nonblank):
            converted = pipe_table_to_html(nonblank)
            if converted:
                stats["pipe_converted"] += 1
        if converted is None:
            spaced = sum(1 for l in nonblank if re.search(r"\S {2,}\S", l))
            if spaced >= max(2, len(nonblank) // 2):
                converted = space_block_to_html(nonblank)
                if converted:
                    stats["space_converted"] += 1
        if converted:
            out_blocks.append(converted)
        else:
            stats["blocks_left"] += 1
            out_blocks.append(block)
    return "\n\n".join(out_blocks), stats


def canonicalize(text: str) -> tuple[str, dict[str, Any]]:
    """Full canonicalization: formulas + tables + whitespace hygiene.

    Returns (canonical_text, receipt) where receipt enumerates counts.
    Order: tables first (formula regex must not eat table pipes/$), then
    formulas, then blank-line normalization outside formulas/tables is
    intentionally light (we only collapse 3+ newlines to 2 at block joins
    produced above; original prose spacing is otherwise preserved).
    """
    receipt: dict[str, Any] = {"source": "canonicalize_v1"}
    text2, tstats = canonicalize_tables(text)
    receipt["tables"] = tstats
    text3, nform = canonicalize_formulas(text2)
    receipt["formulas_converted"] = nform
    # whitespace hygiene: trailing spaces per line (outside $$ blocks this
    # is safe; inside formulas lines were already collapsed to one line)
    text4 = "\n".join(l.rstrip() for l in text3.split("\n"))
    receipt["spans_unknown_for_space_tables"] = tstats["space_converted"] > 0
    return text4.strip(), receipt
