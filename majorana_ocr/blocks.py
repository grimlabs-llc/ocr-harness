"""Canonical document blocks for the inference harness.

The markdown pass returns one flat string mixing text, ``$$...$$`` display
formulas, HTML tables and figure tags.  The harness repairs *individual*
blocks that were located by the structured pass (which supplies a bbox).
This module keeps those two representations in sync:

- ``parse_markdown_blocks`` parses markdown into typed blocks carrying exact
  character spans, so a replacement is a span splice that cannot disturb
  surrounding formatting or reading order.
- ``parse_structured_output`` tolerates prose/fences around the JSON array
  and delegates element validation to ``figures.parse_structured``.
- ``align_block_elements`` pairs markdown blocks with structured elements in
  order using content similarity for skip decisions.  Even when the two
  views disagree on content (the disputed slots we want to repair), both
  slots still align; a block with no counterpart simply gets no crop.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from . import figures, textcheck

TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)
DISPLAY_DOLLAR_RE = re.compile(r"\$\$(.*?)\$\$", re.S)
DISPLAY_BRACKET_RE = re.compile(r"\\\[(.*?)\\\]", re.S)
IMAGE_RE = re.compile(r"<img\b[^>]*>", re.I)

FORMULA_KIND = "display_formula"
TABLE_KIND = "table"
IMAGE_KIND = "image"
TEXT_KIND = "text"

# Categories whose structured content is plain/markdown text (not visual boxes,
# tables or display formulas).  Formula numbers/page numbers are deliberately
# excluded from text repair: changing digits there is low-value and noisy.
TEXT_CATEGORIES = {
    "abstract",
    "algorithm",
    "aside_text",
    "content",
    "doc_title",
    "figure_title",
    "footer",
    "footnote",
    "header",
    "paragraph_title",
    "reference_content",
    "text",
    "vertical_text",
    "vision_footnote",
}


@dataclass(frozen=True)
class MarkdownBlock:
    kind: str
    start: int
    end: int
    raw: str
    content: str


@dataclass
class SlotAlignment:
    kind: str
    block_index: int
    block: MarkdownBlock
    element: dict[str, Any] | None
    similarity: float | None = None
    element_index: int | None = None


@dataclass
class AlignmentResult:
    slots: list[SlotAlignment] = field(default_factory=list)
    unmatched_elements: list[tuple[int, dict[str, Any]]] = field(default_factory=list)


def _special_spans(markdown: str) -> list[tuple[int, int, str, str, str]]:
    """Find non-overlapping special blocks: (start, end, kind, raw, content)."""
    found: list[tuple[int, int, str, str, str]] = []
    occupied: list[tuple[int, int]] = []

    def overlaps(a: int, b: int) -> bool:
        return any(a < y and x < b for x, y in occupied)

    # Tables win over everything inside them (e.g. $$ in a cell).
    for m in TABLE_RE.finditer(markdown):
        found.append((m.start(), m.end(), TABLE_KIND, m.group(0), m.group(0)))
        occupied.append((m.start(), m.end()))
    for rx in (DISPLAY_DOLLAR_RE, DISPLAY_BRACKET_RE):
        for m in rx.finditer(markdown):
            if overlaps(m.start(), m.end()):
                continue
            found.append((m.start(), m.end(), FORMULA_KIND, m.group(0), m.group(1).strip()))
            occupied.append((m.start(), m.end()))
    for m in IMAGE_RE.finditer(markdown):
        if overlaps(m.start(), m.end()):
            continue
        found.append((m.start(), m.end(), IMAGE_KIND, m.group(0), m.group(0)))
        occupied.append((m.start(), m.end()))
    found.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    # Drop any remaining overlaps (defensive: formula regexes are non-greedy,
    # but malformed input should never produce overlapping spans).
    clean: list[tuple[int, int, str, str, str]] = []
    last_end = -1
    for item in found:
        if item[0] < last_end:
            continue
        clean.append(item)
        last_end = item[1]
    return clean


def _append_text_paragraphs(gap: str, base: int, blocks: list[MarkdownBlock]) -> None:
    """Split a text gap on blank lines into paragraph blocks with exact spans."""
    pos = 0
    pieces: list[tuple[int, int]] = []
    for m in re.finditer(r"\n[ \t]*\n", gap):
        pieces.append((pos, m.start()))
        pos = m.end()
    pieces.append((pos, len(gap)))
    for a, b in pieces:
        seg = gap[a:b]
        stripped = seg.strip()
        if not stripped:
            continue
        lead = len(seg) - len(seg.lstrip())
        start = base + a + lead
        end = start + len(stripped)
        blocks.append(MarkdownBlock(TEXT_KIND, start, end, stripped, stripped))


def parse_markdown_blocks(markdown: str) -> list[MarkdownBlock]:
    """Parse markdown into ordered typed blocks with exact source spans."""
    spans = _special_spans(markdown)
    blocks: list[MarkdownBlock] = []
    cursor = 0
    for start, end, kind, raw, content in spans:
        if start > cursor:
            _append_text_paragraphs(markdown[cursor:start], cursor, blocks)
        blocks.append(MarkdownBlock(kind, start, end, raw, content))
        cursor = end
    if cursor < len(markdown):
        _append_text_paragraphs(markdown[cursor:], cursor, blocks)
    return blocks


def apply_replacements(
    markdown: str, replacements: Iterable[tuple[int, int, str]]
) -> str:
    """Apply non-overlapping span replacements; raises on bad/overlapping spans."""
    repls = sorted(replacements, key=lambda r: r[0])
    last_end = 0
    out: list[str] = []
    for start, end, new_text in repls:
        if not (0 <= start < end <= len(markdown)):
            raise ValueError(f"invalid replacement span {(start, end)} for len {len(markdown)}")
        if start < last_end:
            raise ValueError(f"overlapping replacement span {(start, end)} after {last_end}")
        out.append(markdown[last_end:start])
        out.append(new_text)
        last_end = end
    out.append(markdown[last_end:])
    return "".join(out)


def render_formula_block(inner: str) -> str:
    """Canonical display-formula block text (single $$ wrapper, no double wrap)."""
    return f"$$ {inner.strip()} $$"


def _strip_trailing_commas(text: str) -> str:
    """Remove commas before ]/} outside JSON strings (common model JSON flaw)."""
    out: list[str] = []
    in_str = False
    esc = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "]}":
                i += 1  # drop this comma
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_json_array(text: str) -> list[Any]:
    """Extract the JSON array from structured output, tolerating prose/fences."""
    stripped = text.strip()
    if stripped.startswith("```"):
        # Drop an opening fence line and a trailing fence if present.
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        lo, hi = stripped.find("["), stripped.rfind("]")
        if lo < 0 or hi <= lo:
            raise ValueError("structured output contains no JSON array")
        candidate = stripped[lo:hi + 1]
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            data = json.loads(_strip_trailing_commas(candidate))
    if not isinstance(data, list):
        raise ValueError(f"structured output must be a JSON array, got {type(data)}")
    return data


def parse_structured_output(text: str) -> list[dict[str, Any]]:
    """Lenient extraction + strict element validation (`figures.parse_structured`)."""
    data = extract_json_array(text)
    return figures.parse_structured(json.dumps(data, ensure_ascii=False))


def _formula_sim(block: MarkdownBlock, element: dict[str, Any]) -> float:
    from . import latex

    a = latex.canonical_formula(block.content)
    cand = latex.extract_formula_candidate(
        str(element.get("content") or ""), reference=block.content
    )
    if not a or not cand:
        return 0.0
    b = latex.canonical_formula(cand)
    if not b:
        return 0.0
    if a == b:
        return 1.0
    # Local import keeps blocks usable without pulling metrics in tests.
    from . import metrics

    dist = metrics.edit_distance(a, b)
    return max(0.0, 1.0 - dist / max(len(a), len(b)))


def _table_sim(block: MarkdownBlock, element: dict[str, Any]) -> float:
    from . import tablecheck

    a = tablecheck.extract_table_html(block.raw)
    b = tablecheck.extract_table_html(str(element.get("content") or ""))
    if not a or not b:
        return 0.0
    return tablecheck.table_similarity(a, b)


def _text_sig(block: MarkdownBlock) -> str:
    return textcheck.signature(block.content)


def _elem_text_sig(element: dict[str, Any]) -> str:
    return textcheck.signature(str(element.get("content") or ""))


def _text_sim(block: MarkdownBlock, element: dict[str, Any]) -> float:
    content = str(element.get("content") or "")
    return textcheck.text_similarity(block.content, content)


def _align_sequences(
    n: int, m: int, sim: Callable[[int, int], float]
) -> list[tuple[int, int, float]]:
    """Order-preserving maximum-similarity pairing (Needleman-Wunsch style)."""
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    choose: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = dp[i - 1][j]
            ch = "skip_block"
            if dp[i][j - 1] > best:
                best = dp[i][j - 1]
                ch = "skip_element"
            # Matching is always worth >= 1 so order pairs everything possible;
            # similarity only decides which item to skip when counts differ.
            candidate = dp[i - 1][j - 1] + 1.0 + sim(i - 1, j - 1)
            if candidate >= best:
                best = candidate
                ch = "match"
            dp[i][j] = best
            choose[i][j] = ch
    pairs: list[tuple[int, int, float]] = []
    i, j = n, m
    while i > 0 and j > 0:
        ch = choose[i][j]
        if ch == "match":
            pairs.append((i - 1, j - 1, sim(i - 1, j - 1)))
            i -= 1
            j -= 1
        elif ch == "skip_block":
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def align_block_elements(
    blocks: list[MarkdownBlock], elements: list[dict[str, Any]]
) -> AlignmentResult:
    """Align display_formula/table blocks to structured elements in order."""
    result = AlignmentResult()
    for kind, categories, sim_fn in (
        (FORMULA_KIND, {"display_formula"}, _formula_sim),
        (TABLE_KIND, {"table"}, _table_sim),
        (TEXT_KIND, TEXT_CATEGORIES, _text_sim),
    ):
        block_items = [(idx, b) for idx, b in enumerate(blocks) if b.kind == kind]
        elem_items = [
            (idx, e) for idx, e in enumerate(elements)
            if str(e.get("category")) in categories
        ]
        if not block_items:
            continue
        if not elem_items:
            for idx, b in block_items:
                result.slots.append(SlotAlignment(kind, idx, b, None))
            continue
        if kind == TEXT_KIND:
            # DP needs only cheap order-alignment similarity; exact edit
            # distance is computed once for the matched pairs below.
            b_sigs = [_text_sig(b) for _, b in block_items]
            e_sigs = [_elem_text_sig(e) for _, e in elem_items]

            def dp_sim(i: int, j: int) -> float:
                return textcheck.signature_jaccard(b_sigs[i], e_sigs[j])
        else:
            dp_sim = lambda i, j: sim_fn(block_items[i][1], elem_items[j][1])
        pairs = _align_sequences(len(block_items), len(elem_items), dp_sim)
        matched_blocks = {i: (j, score) for i, j, score in pairs}
        matched_elems = {ej for _, ej, _ in pairs}
        elem_by_idx = dict(elem_items)
        for bi, (block_index, block) in enumerate(block_items):
            if bi in matched_blocks:
                ej, score = matched_blocks[bi]
                ei, element = elem_items[ej]
                if kind == TEXT_KIND:
                    score = _text_sim(block, element)
                result.slots.append(
                    SlotAlignment(kind, block_index, block, element, score, ei)
                )
            else:
                result.slots.append(SlotAlignment(kind, block_index, block, None))
        for ej, (ei, element) in enumerate(elem_items):
            if ej not in matched_elems:
                result.unmatched_elements.append((ei, element))
    result.slots.sort(key=lambda s: s.block.start)
    return result
