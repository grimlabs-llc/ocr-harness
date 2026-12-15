"""Formula reconstruction and evidence-gated override rules (harness v4 Phase 2).

Two families of repairs, both mechanical and receipted (never a confidence
vote from the same view):

1. Slot-level verifier/structural overrides for display-formula slots:
   - ``verifier_crop_consensus``: an independent verifier and a native crop
     view agree on normalized formula content, and differ from the current
     (page-view) formula.  The crop view's raw form is adopted.
   - ``array_overflow_repair``: the current formula has an ``array`` column
     spec with more top-level cells in a row than declared columns (the
     renderer silently drops cells).  A structurally clean candidate with
     high character-bag similarity to the current content repairs it.
   Both rules preserve the base harness decision in a receipt.

2. Slotless answer-key formula repair: on pages where the markdown pass
   produced no display-formula blocks but the structured pass (or numbered
   inline-math lines) identifies standalone numbered formula answers, split
   each numbered line into its caption text and a clean inline formula
   (``N.\\n\\n$...$``).  This preserves the answer number while giving the
   official parser a clean formula candidate and was validated to repair
   slotless answer-key pages without changing their text metric.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from . import blocks, latex

_NUM_ONLY_RE = re.compile(r"^\s*(\d{1,4})\s*\.\s*$")
_NUM_LINE_RE = re.compile(r"^\s*(\d{1,4})\s*\.\s*(.*)$")
_BAL_INLINE_RE = re.compile(r"(?<!\$)\$(?!\$)([^$]+?)(?<!\$)\$(?!\$)")
_PROSE_WORD_RE = re.compile(r"[A-Za-z]{5,}")
_LATEX_CMD_RE = re.compile(r"\\[A-Za-z]+")
_STYLE_RE = re.compile(
    r"\\(?:mathrm|mathbf|mathit|mathsf|mathtt|mathcal|mathbb|boldsymbol|bm)\s*\{"
)
_ARRAY_BEGIN_RE = re.compile(r"\\begin\{array\}\s*\{([^{}]*)\}")
_ENV_TOKEN_RE = re.compile(r"\\(begin|end)\{([^{}]+)\}")
_CELL_COL_CHARS = {"l", "c", "r"}


def _strip_style_wrappers(text: str) -> str:
    """Remove balanced ``\\mathrm{...}``-style wrappers around arbitrary groups."""
    s = text
    while True:
        m = _STYLE_RE.search(s)
        if not m:
            break
        i = m.end()
        depth = 1
        while i < len(s) and depth > 0:
            if s[i] == "\\":
                i += 2
                continue
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            break
        inner = s[m.end():i - 1]
        s = s[:m.start()] + inner + s[i:]
    return s


def normalized_formula_key(inner: str) -> str:
    """Agreement key tolerant of presentation wrappers and operator aliases.

    Unlike ``latex.canonical_formula`` (used for exact cluster equality), this
    also unwraps style commands around nested groups (e.g.
    ``\\mathrm{\\frac{ql}{2t_1}}``) and folds ``\\leqslant``/``\\geqslant``
    into their common aliases.  It is only used to test agreement between
    independent views, never to rewrite content.
    """
    c = _strip_style_wrappers(latex.canonical_formula(inner))
    c = c.replace("\\leqslant", "\\leq").replace("\\geqslant", "\\geq")
    c = c.replace("\\leqq", "\\leq").replace("\\geqq", "\\geq")
    return c


def _array_rows(body: str) -> list[int]:
    """Count top-level cells per row inside an array body."""
    rows: list[int] = []
    cells = 1
    brace = 0
    env = 0
    j = 0
    n = len(body)
    while j < n:
        ch = body[j]
        if ch == "\\":
            m = _ENV_TOKEN_RE.match(body, j)
            if m:
                env += 1 if m.group(1) == "begin" else -1
                env = max(0, env)
                j = m.end()
                continue
            if j + 1 < n and body[j + 1] == "\\":
                if brace == 0 and env == 0:
                    rows.append(cells)
                    cells = 1
                j += 2
                continue
            j += 2
            continue
        if ch == "{":
            brace += 1
            j += 1
            continue
        if ch == "}":
            brace = max(0, brace - 1)
            j += 1
            continue
        if ch == "&" and brace == 0 and env == 0:
            cells += 1
        j += 1
    rows.append(cells)
    return rows


def array_overflow_issues(inner: str) -> list[dict[str, Any]]:
    """Return array declarations whose rows exceed the declared column count."""
    s = latex.clean_formula_inner(inner or "")
    issues: list[dict[str, Any]] = []
    for m in _ARRAY_BEGIN_RE.finditer(s):
        spec = m.group(1)
        ncols = sum(1 for ch in spec if ch in _CELL_COL_CHARS)
        if ncols <= 0:
            continue
        start = m.end()
        depth = 1
        i = start
        while i < len(s):
            mm = re.compile(r"\\(begin|end)\{array\}").match(s, i)
            if mm:
                depth += 1 if mm.group(1) == "begin" else -1
                if depth == 0:
                    break
                i = mm.end()
                continue
            i += 1
        body = s[start:i]
        rows = _array_rows(body)
        max_cells = max(rows) if rows else 0
        if max_cells > ncols:
            issues.append({
                "ncols": ncols,
                "max_cells": max_cells,
                "rows": rows,
            })
    return issues




_OVER_RIGHTARROW_RE = re.compile(r"\\overrightarrow\s*\{\s*([A-Za-z0-9])\s*\}")


def render_safe_formula(inner: str) -> dict[str, Any]:
    """Rewrite macros that are render-unsafe in the pinned CDM renderer.

    The pinned CDM renderer fails on ``\\overrightarrow{X}`` even for a
    single-token argument (CDM self-score 0.0).  ``\\vec{X}`` is the
    equivalent single-symbol arrow and renders cleanly.  Only single-token
    arguments are rewritten; multi-symbol arrows are left untouched.
    """
    original = str(inner or "")
    changes: list[dict[str, str]] = []

    def repl(m: re.Match[str]) -> str:
        token = m.group(1)
        changes.append({"from": m.group(0), "to": f"\\vec{{{token}}}"})
        return f"\\vec{{{token}}}"

    new = _OVER_RIGHTARROW_RE.sub(repl, original)
    return {
        "applied": bool(changes),
        "reason": "render_safe_single_token_arrow" if changes else "no_change",
        "inner": new,
        "changes": changes,
    }


def _char_bag_jaccard(a: str, b: str) -> float:
    ca = Counter(latex.canonical_formula(a))
    cb = Counter(latex.canonical_formula(b))
    inter = sum((ca & cb).values())
    union = sum((ca | cb).values())
    return inter / union if union else 0.0


def evaluate_formula_override(
    decision: dict[str, Any],
    *,
    verifier_raw: str | None = None,
    verifier_truncated: bool = False,
) -> dict[str, Any]:
    """Evaluate evidence-gated overrides on top of a base formula decision.

    ``decision`` is the receipt from ``harness_policy.select_formula``; its
    ``candidates`` records carry the base views' extracted ``inner``,
    ``valid`` and ``canonical`` values.  The independent verifier raw output
    is passed separately via ``verifier_raw`` so it never enters the base
    v3 cluster vote; this override is the only way it can replace content.
    The base decision is never mutated: the caller applies the returned
    ``inner``/``source`` only when ``applied`` is true.
    """
    candidates = decision.get("candidates") or []
    current_inner = str(
        decision.get("chosen_inner")
        or decision.get("baseline_inner")
        or ""
    ).strip()
    base_inner = str(decision.get("baseline_inner") or current_inner)
    source_inners: dict[str, list[dict[str, Any]]] = {}
    for rec in candidates:
        src = str(rec.get("source"))
        if src == "verifier":
            continue
        if rec.get("valid") and rec.get("inner"):
            source_inners.setdefault(src, []).append(rec)

    v_inner: str | None = None
    v_valid = False
    if verifier_raw is not None and str(verifier_raw).strip():
        parsed = latex.extract_formula_candidate(str(verifier_raw), reference=base_inner or None)
        if parsed:
            ok, _ = latex.structural_validity(parsed)
            if ok:
                v_inner = parsed
                v_valid = True
    if v_inner is None:
        # Backward-compatible path: a pre-parsed verifier candidate record.
        rec = (source_inners.get("verifier") or [None])[0]
        if rec is not None:
            v_inner = str(rec["inner"])
            v_valid = True
    if v_inner is not None:
        source_inners["verifier"] = [{"source": "verifier", "inner": v_inner, "valid": True}]

    features: dict[str, Any] = {
        "current_source": decision.get("chosen_source"),
        "current_inner_len": len(current_inner),
        "candidate_sources": sorted(source_inners),
    }
    if not current_inner:
        return {"applied": False, "reason": "no_current_formula", "features": features}

    # Rule 1: independent verifier + native crop view agree, current differs.
    if v_inner is not None and not verifier_truncated:
        v_key = normalized_formula_key(v_inner)
        cur_key = normalized_formula_key(current_inner)
        matches: list[tuple[str, dict[str, Any]]] = []
        if v_key != cur_key:
            for src in ("crop_formula", "crop_markdown"):
                for rec in source_inners.get(src, []):
                    if normalized_formula_key(str(rec["inner"])) == v_key:
                        matches.append((src, rec))
                        break
        features.update({
            "verifier_valid": True,
            "verifier_truncated": False,
            "verifier_inner": v_inner,
            "verifier_key": v_key[:400],
            "current_key": cur_key[:400],
            "verifier_crop_matches": [src for src, _ in matches],
        })
        if matches:
            src, rec = matches[0]
            return {
                "applied": True,
                "reason": "verifier_crop_consensus",
                "source": src,
                "inner": str(rec["inner"]),
                "features": {
                    **features,
                    "matched_sources": [s for s, _ in matches],
                    "verifier_agreement_key": v_key[:400],
                },
            }
    else:
        features["verifier_valid"] = v_valid
        features["verifier_truncated"] = bool(verifier_truncated)

    # Rule 2: repair a LaTeX array column-spec overflow with a clean candidate.
    cur_issues = array_overflow_issues(current_inner)
    if cur_issues:
        repairs: list[tuple[float, str, dict[str, Any]]] = []
        for src in ("crop_markdown", "crop_formula", "page_struct", "verifier"):
            for rec in source_inners.get(src, []):
                cand_inner = str(rec["inner"])
                if array_overflow_issues(cand_inner):
                    continue
                if latex.canonical_formula(cand_inner) == latex.canonical_formula(current_inner):
                    continue
                sim = _char_bag_jaccard(current_inner, cand_inner)
                repairs.append((sim, src, rec))
        repairs.sort(key=lambda x: (-x[0], x[1]))
        best_sim = repairs[0][0] if repairs else None
        features.update({
            "array_overflow_current": cur_issues,
            "array_overflow_best_similarity": best_sim,
            "array_overflow_candidates": [
                {"source": s, "similarity": round(sim, 4)}
                for sim, s, _ in repairs[:4]
            ],
        })
        if repairs and best_sim is not None and best_sim >= 0.75:
            _, src, rec = repairs[0]
            return {
                "applied": True,
                "reason": "array_overflow_repair",
                "source": src,
                "inner": str(rec["inner"]),
                "features": features,
            }

    return {"applied": False, "reason": "no_override_rule_fired", "features": features}


# --------------------------------------------------------------------------
# Slotless numbered answer-line repair
# --------------------------------------------------------------------------

def _inline_combine(body: str) -> str:
    s = _BAL_INLINE_RE.sub(lambda m: m.group(1), body)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+(?=[\^_])", "", s)
    return s


def _looks_pure_formula_line(body: str, inner: str) -> bool:
    if not body or len(body) > 120:
        return False
    if "\\textcircled" in body or "\\textcircled" in inner:
        return False
    if "☐" in body or "%" in body:
        return False
    plain = _LATEX_CMD_RE.sub(" ", _BAL_INLINE_RE.sub(lambda m: " ", body))
    if _PROSE_WORD_RE.search(plain):
        return False
    # Prose in CJK scripts outside math (e.g., numbered Chinese exercise text
    # containing one inline math token) is not a formula answer line.
    if re.search(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]", plain):
        return False
    return True


def _structured_formula_map(elements: list[dict[str, Any]]) -> dict[int, tuple[str, str]]:
    by_num: dict[int, tuple[str, str]] = {}
    for i, el in enumerate(elements):
        cat = str(el.get("category") or "")
        content = str(el.get("content") or "").strip()
        if cat in ("number", "header", "footer", "page_number"):
            continue
        m = _NUM_ONLY_RE.match(content)
        if m and i + 1 < len(elements):
            nxt = elements[i + 1]
            if str(nxt.get("category")) in ("display_formula", "equation_isolated"):
                inner = latex.clean_formula_inner(str(nxt.get("content") or ""))
                if inner and latex.structural_validity(inner)[0]:
                    by_num[int(m.group(1))] = ("display", inner)
            continue
        m = _NUM_LINE_RE.match(content)
        if m and cat in ("text", "paragraph_title"):
            num = int(m.group(1))
            body = m.group(2).strip()
            if body and any(tok in body for tok in ("$", "^", "_", "\\")):
                inner = latex.clean_formula_inner(body)
                if inner and latex.structural_validity(inner)[0]:
                    by_num.setdefault(num, ("text", inner))
    return by_num


def repair_slotless_formula_lines(
    md: str,
    elements: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    """Repair slotless numbered formula answers on answer-key-like pages.

    Returns ``(new_md, receipt)``.  No-op pages return the input unchanged.
    The page-level gate requires that the markdown has no display formula
    blocks (``$$`` blocks) and the structured pass exposes at least one
    display formula/equation element.  Individual lines are converted only
    when they are numbered, non-prose formula bodies (no circled multi-part
    answer lines), and parse to a structurally valid formula.
    """
    has_formula_blocks = any(
        b.kind == blocks.FORMULA_KIND for b in blocks.parse_markdown_blocks(md)
    )
    if has_formula_blocks:
        return md, {"applied": False, "reason": "has_formula_blocks", "items": []}
    structured_formula_elems = sum(
        1 for e in elements
        if str(e.get("category")) in ("display_formula", "equation_isolated")
    )
    if structured_formula_elems == 0:
        return md, {"applied": False, "reason": "no_structured_display_formulas", "items": []}
    by_num = _structured_formula_map(elements)
    if not by_num:
        return md, {"applied": False, "reason": "no_numbered_formula_candidates", "items": []}

    out_lines: list[str] = []
    changes: list[dict[str, Any]] = []
    for rawline in md.splitlines():
        line = rawline.strip()
        m = _NUM_LINE_RE.match(line) if line else None
        if not m:
            out_lines.append(rawline)
            continue
        num = int(m.group(1))
        body = m.group(2).strip()
        if not body or num not in by_num:
            out_lines.append(rawline)
            continue
        kind, inner = by_num[num]
        if "\\textcircled" in line or "\\textcircled" in inner:
            out_lines.append(rawline)
            continue
        inline_pairs = _BAL_INLINE_RE.findall(line)
        has_markup = any(tok in inner for tok in ("^", "_", "\\"))
        if not inline_pairs and not has_markup:
            out_lines.append(rawline)
            continue
        if kind == "text":
            combined = latex.clean_formula_inner(_inline_combine(body))
            if combined and latex.structural_validity(combined)[0]:
                inner = combined
                has_markup = any(tok in inner for tok in ("^", "_", "\\"))
        if not has_markup:
            out_lines.append(rawline)
            continue
        if not _looks_pure_formula_line(body, inner):
            out_lines.append(rawline)
            continue
        ok, _ = latex.structural_validity(inner)
        if not ok or len(inner) > 1000:
            out_lines.append(rawline)
            continue
        safe = render_safe_formula(inner)
        if safe.get("applied"):
            inner = str(safe["inner"])
        out_lines.append(f"{num}.")
        out_lines.append("")
        out_lines.append(f"${inner}$")
        changes.append({
            "number": num,
            "source": kind,
            "formula": inner,
            "original_line": line,
        })
    if not changes:
        return md, {"applied": False, "reason": "no_eligible_lines", "items": []}
    return "\n".join(out_lines), {
        "applied": True,
        "reason": "slotless_numbered_formula_lines",
        "n_converted": len(changes),
        "items": changes,
    }
