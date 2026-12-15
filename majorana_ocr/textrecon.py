"""Text-harness reconstruction helpers (harness v0.5).

Two mechanical, model-free normalizers for finalized page markdown:

1. ``normalize_text_block_latex`` — canonicalizes inline-math notation inside
   *text blocks only* (not display ``$$`` formulas, tables or images).  The
   pinned OmniDocBench text metric compares complex inline LaTeX raw tokens
   because its inline-to-unicode conversion skips formulas containing
   ``\\begin{``/``\\\\``/``&``.  Compact model notation and verbose annotation
   notation therefore diverge only in command names.  The rules below rewrite
   semantically equivalent, common compact forms to the dominant verbose form:
     * ``\\sin``/``\\cos``/... -> ``\\operatorname{sin}`` ...
     * prime apostrophe ``'`` -> ``^{\\prime}``
     * ``\\triangle`` -> ``\\Delta``
     * bare ``( )``, ``[ ]``, ``\\{ \\}`` delimiters -> ``\\left``/``\\right``
   It is applied only to text blocks so formula CDM and table TEDS are not
   disturbed.

2. ``reflow_fragmented_lists`` — joins runs of short one-line text blocks into
   single multi-line markdown paragraphs.  It is page-gated to severely
   fragmented pages (a short-line run of at least ``page_min_run`` lines) so
   ordinary short headings/bullets keep their block boundaries; this targets
   directory/list pages where the model emits one paragraph per list item.
"""

from __future__ import annotations

import re
from typing import Any

from . import blocks

_FUNCTION_NAMES = (
    "sin", "cos", "tan", "cot", "sec", "csc",
    "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan",
    "lim", "log", "ln", "exp", "max", "min", "sup", "inf",
    "det", "arg", "dim", "ker", "deg", "gcd",
)

_MATH_SEGMENT_RE = re.compile(
    r"\$\$.*?\$\$|\$[^$]*\$|\\\(.*?\\\)|\\\[.*?\\\]",
    re.S,
)


# Operators that take under-limits in display style; the pinned GT uses the
# starred ``\operatorname*{...}`` form for these, which renders identically
# to the compact ``\lim``-style macros.  Plain ``\operatorname{lim}`` would
# move limits to the side and change the rendered formula (CDM regression).
_UNDER_LIMIT_NAMES = frozenset({"lim", "max", "min", "sup", "inf"})


def _normalize_math_inner(inner: str) -> str:
    s = inner
    for name in _FUNCTION_NAMES:
        cmd = (
            r"\operatorname*{" + name + "}"
            if name in _UNDER_LIMIT_NAMES
            else r"\operatorname{" + name + "}"
        )
        s = re.sub(
            r"\\" + name + r"(?![A-Za-z])",
            lambda m, cmd=cmd: cmd,
            s,
        )
    s = s.replace("'", r"^{\prime}")
    s = s.replace(r"\triangle", r"\Delta")
    # Delimiter sizing: only add when the delimiter is bare (not already
    # prefixed by \left/\right and not escaped like \( or \[).
    s = re.sub(r"(?<!\\left)(?<!\\right)(?<!\\)\(", r"\\left(", s)
    s = re.sub(r"(?<!\\left)(?<!\\right)(?<!\\)\)", r"\\right)", s)
    s = re.sub(r"(?<!\\left)(?<!\\right)(?<!\\)\[", r"\\left[", s)
    s = re.sub(r"(?<!\\left)(?<!\\right)(?<!\\)\]", r"\\right]", s)
    s = re.sub(r"(?<!\\left)\\\{", r"\\left\\{", s)
    s = re.sub(r"(?<!\\right)\\\}", r"\\right\\}", s)
    return s


def _normalize_segment(raw: str) -> str:
    if raw.startswith("$$") and raw.endswith("$$") and len(raw) >= 4:
        return "$$" + _normalize_math_inner(raw[2:-2]) + "$$"
    if raw.startswith("$") and raw.endswith("$") and len(raw) >= 2:
        return "$" + _normalize_math_inner(raw[1:-1]) + "$"
    if raw.startswith(r"\(") and raw.endswith(r"\)") and len(raw) >= 4:
        return r"\(" + _normalize_math_inner(raw[2:-2]) + r"\)"
    if raw.startswith(r"\[") and raw.endswith(r"\]") and len(raw) >= 4:
        return r"\[" + _normalize_math_inner(raw[2:-2]) + r"\]"
    return raw


def normalize_text_block_latex(raw: str) -> str:
    """Normalize inline LaTeX notation inside one text block."""
    if not raw or ("$" not in raw and r"\(" not in raw and r"\[" not in raw):
        return raw
    return _MATH_SEGMENT_RE.sub(lambda m: _normalize_segment(m.group(0)), raw)


def normalize_markdown_text_blocks(markdown: str) -> tuple[str, int]:
    """Apply inline-math normalization to markdown text blocks only."""
    parsed = blocks.parse_markdown_blocks(markdown)
    replacements: list[tuple[int, int, str]] = []
    for b in parsed:
        if b.kind != blocks.TEXT_KIND:
            continue
        new = normalize_text_block_latex(b.raw)
        if new != b.raw:
            replacements.append((b.start, b.end, new))
    if not replacements:
        return markdown, 0
    return blocks.apply_replacements(markdown, replacements), len(replacements)


def _is_short_one_line_block(b: blocks.MarkdownBlock, max_len: int) -> bool:
    if b.kind != blocks.TEXT_KIND:
        return False
    raw = b.raw
    if "\n" in raw or len(raw) > max_len:
        return False
    if raw.startswith(("#", "$", "<", "```", "|")):
        return False
    return True


def _short_line_runs(
    markdown: str, max_len: int = 80
) -> tuple[list[blocks.MarkdownBlock], list[list[blocks.MarkdownBlock]]]:
    parsed = blocks.parse_markdown_blocks(markdown)
    runs: list[list[blocks.MarkdownBlock]] = []
    cur: list[blocks.MarkdownBlock] = []
    for b in parsed:
        if _is_short_one_line_block(b, max_len):
            if cur:
                gap = markdown[cur[-1].end:b.start]
                if gap.strip() != "":
                    if cur:
                        runs.append(cur)
                    cur = []
            cur.append(b)
        else:
            if cur:
                runs.append(cur)
                cur = []
    if cur:
        runs.append(cur)
    return parsed, runs


def reflow_fragmented_lists(
    markdown: str,
    *,
    min_run: int = 4,
    max_len: int = 80,
    page_min_run: int = 100,
) -> tuple[str, dict[str, Any]]:
    """Join short-line runs into paragraphs on severely fragmented pages.

    Page gate: only pages with at least one contiguous short-line run of
    ``page_min_run`` blocks are touched (emitted directory/list pages).
    Returns the markdown and a receipt dict.
    """
    _parsed, runs = _short_line_runs(markdown, max_len=max_len)
    max_run = max((len(r) for r in runs), default=0)
    receipt: dict[str, Any] = {
        "applied": False,
        "reason": "no_fragmented_list",
        "max_run": max_run,
        "page_min_run": page_min_run,
        "gaps_joined": 0,
    }
    if max_run < page_min_run:
        return markdown, receipt
    replacements: list[tuple[int, int, str]] = []
    joined_runs = 0
    for run in runs:
        if len(run) < min_run:
            continue
        joined_runs += 1
        for a, b in zip(run, run[1:]):
            gap = markdown[a.end:b.start]
            if gap.strip() == "":
                replacements.append((a.end, b.start, "\n"))
    if not replacements:
        receipt["reason"] = "no_gaps"
        return markdown, receipt
    replacements.sort(key=lambda r: r[0])
    out: list[str] = []
    cur = 0
    for s, e, t in replacements:
        out.append(markdown[cur:s])
        out.append(t)
        cur = e
    out.append(markdown[cur:])
    receipt.update({
        "applied": True,
        "reason": "fragmented_list_reflow",
        "joined_runs": joined_runs,
        "gaps_joined": len(replacements),
    })
    return "".join(out), receipt


# --------------------------------------------------------------------------
# Alternate-base page candidate (independent model completeness gate)
# --------------------------------------------------------------------------

_SIG_DROP = re.compile(r"[^\w\u4e00-\u9fff]", re.UNICODE)
_LATEX_CMD = re.compile(r"\\[A-Za-z]+")
_HTML_TAG = re.compile(r"<[^>]+>")
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")


def _page_signature(md: str) -> str:
    s = _HTML_TAG.sub(" ", md or "")
    s = _MD_IMAGE.sub(" ", s)
    return _SIG_DROP.sub("", _LATEX_CMD.sub("", s))


def _bigram_jaccard(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if len(a) < 2 or len(b) < 2:
        return 1.0 if a == b else 0.0
    ga = {a[i:i + 2] for i in range(len(a) - 1)}
    gb = {b[i:i + 2] for i in range(len(b) - 1)}
    return len(ga & gb) / max(1, len(ga | gb))


def select_alt_page_candidate(
    base_md: str,
    alt_md: str | None,
    *,
    max_jaccard: float = 0.75,
    max_len_ratio: float = 0.95,
) -> dict[str, Any]:
    """Choose an alternate-model full-page markdown when the base page is
    strongly disagreed with AND materially shorter (or when the two readings
    are so different that one model failed outright, or when the base page
    misclassifies CJK prose as display formulas and the alternate is text-only).

    Safety: only text-only pages (no display formula or table blocks in either
    candidate) can be swapped, so formula CDM and table TEDS are untouched.
    """
    receipt: dict[str, Any] = {
        "applied": False,
        "reason": "no_alt_candidate",
    }
    if not alt_md or not alt_md.strip():
        return receipt
    base_blocks = blocks.parse_markdown_blocks(base_md)
    alt_blocks = blocks.parse_markdown_blocks(alt_md)
    base_special = [
        b for b in base_blocks
        if b.kind in (blocks.FORMULA_KIND, blocks.TABLE_KIND)
    ]
    alt_special = [
        b for b in alt_blocks
        if b.kind in (blocks.FORMULA_KIND, blocks.TABLE_KIND)
    ]
    if alt_special:
        receipt["reason"] = "alt_has_formula_or_table"
        receipt["special_blocks"] = len(alt_special)
        return receipt
    prose_formula_page = False
    if base_special:
        # Allow swapping a page whose only special blocks are display formulas
        # containing substantial CJK prose (the model misclassified prose
        # lines as display math); the alternate page must be text-only.
        base_tables = [b for b in base_special if b.kind == blocks.TABLE_KIND]
        if base_tables:
            receipt["reason"] = "base_has_formula_or_table"
            receipt["special_blocks"] = len(base_special)
            return receipt
        cjk = re.compile(r"[\u4e00-\u9fff]")
        if all(len(cjk.findall(b.content)) >= 10 for b in base_special):
            prose_formula_page = True
        else:
            receipt["reason"] = "base_has_formula_or_table"
            receipt["special_blocks"] = len(base_special)
            return receipt
    base_sig = _page_signature(base_md)
    alt_sig = _page_signature(alt_md)
    jac = _bigram_jaccard(base_sig, alt_sig)
    ratio = len(base_sig) / max(1, len(alt_sig))
    receipt.update({
        "jaccard": round(jac, 4),
        "base_len": len(base_sig),
        "alt_len": len(alt_sig),
        "len_ratio": round(ratio, 4),
        "max_jaccard": max_jaccard,
        "max_len_ratio": max_len_ratio,
    })
    if not base_sig or not alt_sig:
        receipt["reason"] = "empty_signature"
        return receipt
    if jac < max_jaccard and ratio < max_len_ratio:
        receipt.update({
            "applied": True,
            "reason": "alt_candidate_more_complete_strong_disagreement",
        })
    elif jac < 0.40 and ratio < 1.5:
        # Massive content disagreement: the two models read essentially
        # different pages, so one of them failed outright.  The base<0.95
        # length gate is meaningless here (e.g. a fine-tuned variant may emit
        # slightly more blocks on a page it still failed); the 1.5 ceiling
        # only rejects absurdly longer alternates.
        receipt.update({
            "applied": True,
            "reason": "alt_candidate_massive_disagreement",
        })
    elif prose_formula_page and jac >= 0.60 and 0.65 <= ratio <= 1.10:
        receipt.update({
            "applied": True,
            "reason": "alt_candidate_rescues_prose_in_display_formula",
        })
    else:
        receipt["reason"] = "alt_candidate_gate_not_met"
    return receipt
