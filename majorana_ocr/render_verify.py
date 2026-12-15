"""Render-back verification receipts.

The mechanical tier of the labeling pipeline: a formula/table
label is only `render_verified` if rendering it back to an image and
comparing against the source region actually ran and passed. When the
renderer is unavailable the receipt says `skipped-not-verified` — the
strongest possible claim is then `agreement`, never an upgrade by assertion.

Renderer dependency (playwright + a local MathJax/KaTeX asset) is pinned at
G1; until then formula rendering returns a skipped receipt and table checks
run the pure-Python structural subset (well-formedness, grid, spans), which
the receipt enumerates honestly.
"""

from __future__ import annotations

from typing import Any

from . import metrics


def make_receipt(check: str, status: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
    """status: pass | fail | skipped-not-verified"""
    return {"check": check, "status": status, "detail": detail or {}}


def verify_table_html(html: str) -> list[dict[str, Any]]:
    """Structural table checks that need no renderer (always run)."""
    receipts: list[dict[str, Any]] = []
    rows = metrics.parse_table_cells(html)
    receipts.append(
        make_receipt(
            "table_parse",
            "pass" if rows else "fail",
            {"n_rows": len(rows), "n_cells": sum(len(r) for r in rows)},
        )
    )
    receipts.append(
        make_receipt(
            "table_spans_recorded",
            "pass",
            {"has_spans": metrics.has_spans(html)},
        )
    )
    return receipts


def table_render_receipt(html: str, source_crop_path: str | None = None) -> dict[str, Any]:
    """HTML->image render comparison. Skipped (honestly) without playwright/G1."""
    structural = verify_table_html(html)
    if source_crop_path is None:
        return make_receipt(
            "table_render_back",
            "skipped-not-verified",
            {"reason": "no source crop supplied", "structural": structural},
        )
    try:
        import playwright  # noqa: F401
    except ImportError:
        return make_receipt(
            "table_render_back",
            "skipped-not-verified",
            {"reason": "playwright not installed (pinned at G1)", "structural": structural},
        )
    # Renderer present: full image comparison lands at G1 with the pinned
    # asset bundle. Until that code exists we still claim nothing.
    return make_receipt(
        "table_render_back",
        "skipped-not-verified",
        {"reason": "render comparison implementation pending G1", "structural": structural},
    )


def formula_render_receipt(latex: str) -> dict[str, Any]:
    """LaTeX -> rendered image -> comparison. Skipped until G1 pins the renderer."""
    try:
        import playwright  # noqa: F401
    except ImportError:
        return make_receipt(
            "formula_render_back",
            "skipped-not-verified",
            {"reason": "playwright not installed (pinned at G1)", "latex_len": len(latex)},
        )
    return make_receipt(
        "formula_render_back",
        "skipped-not-verified",
        {"reason": "render comparison implementation pending G1", "latex_len": len(latex)},
    )


def tier_from_receipts(receipts: list[dict[str, Any]], agreement_ok: bool) -> str:
    """Strongest honest tier: render_verified only if a render check passed."""
    render_passed = any(
        r["status"] == "pass" and "render" in r["check"] for r in receipts
    )
    if render_passed:
        return "render_verified"
    if agreement_ok:
        return "agreement"
    return "judge_repaired"
