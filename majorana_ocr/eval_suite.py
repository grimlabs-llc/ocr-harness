"""In-house regression scoring + gate comparison.

Record schema (JSONL, one page per line), identical for predictions and
ground truth:

    {"page_id": str, "lang": "en"|"zh", "text": str,
     "formulas": [latex, ...], "tables": [html, ...],
     "blocks": [str, ...],          # reading-order blocks (optional)
     "boxes": [[l,t,r,b], ...]}     # figure boxes, [0,1000) (optional)

Reported metrics are INTERNAL-slice metrics (text edit, exact-match formula
accuracy after whitespace normalization, table cell-F1 unless apted/TEDS is
installed) plus an explicitly labeled `overall_proxy`. They are for delta
gating between our own checkpoints. Official OmniDocBench/PureDocBench
numbers come from the pinned official scorers wired in at G0 — this CLI
never prints them under those names.

Gate mode (--baseline report.json): exits 1 if overall_proxy drops more than
the configured tolerance vs baseline, or any category regresses past its
tolerance (defaults: overall 0.2pt-equivalent on the 0..100
proxy scale, formula/table 0.3, text edit +0.02... note proxy scale below).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from . import metrics


def normalize_latex(s: str) -> str:
    """Conservative normalization: collapse whitespace, strip $$ wrappers."""
    s = s.strip()
    if s.startswith("$$") and s.endswith("$$"):
        s = s[2:-2]
    return re.sub(r"\s+", " ", s).strip()


def score_record(ref: dict[str, Any], hyp: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    out["text_norm_edit"] = metrics.text_edit(ref.get("text", ""), hyp.get("text", ""))

    ref_f = [normalize_latex(f) for f in ref.get("formulas", [])]
    hyp_f = [normalize_latex(f) for f in hyp.get("formulas", [])]
    if ref_f:
        from collections import Counter

        inter = sum((Counter(ref_f) & Counter(hyp_f)).values())
        out["formula_exact_match"] = inter / len(ref_f)
    else:
        out["formula_exact_match"] = 1.0 if not hyp_f else 0.0

    ref_t = ref.get("tables", [])
    hyp_t = hyp.get("tables", [])
    if ref_t:
        # Pair tables in order; missing hypotheses score 0.
        scores = []
        for i, rt in enumerate(ref_t):
            if i >= len(hyp_t):
                scores.append(0.0)
                continue
            try:
                scores.append(metrics.teds(rt, hyp_t[i]))
                out["_table_metric"] = 1.0  # TEDS was available
            except RuntimeError:
                scores.append(metrics.cell_f1(rt, hyp_t[i]))
                out["_table_metric"] = 0.0
        out["table_score"] = sum(scores) / len(scores)
    else:
        out["table_score"] = 1.0 if not hyp_t else 0.0
        out["_table_metric"] = 0.0

    if ref.get("blocks") is not None or hyp.get("blocks") is not None:
        out["reading_order_edit"] = metrics.reading_order_edit(
            ref.get("blocks", []), hyp.get("blocks", [])
        )

    ref_b = ref.get("boxes", [])
    hyp_b = hyp.get("boxes", [])
    if ref_b or hyp_b:
        m = metrics.box_match_f1(ref_b, hyp_b)
        out["box_f1"] = m["f1"]
        out["box_mean_iou"] = m["mean_matched_iou"]

    # Internal proxy on a 0..100 scale, for delta gating only (not an
    # OmniDocBench overall; weighting is ours and labeled as such).
    out["overall_proxy"] = 100.0 * (
        0.4 * (1.0 - out["text_norm_edit"])
        + 0.3 * out["formula_exact_match"]
        + 0.3 * out["table_score"]
    )
    return out


def _aggregate(records: list[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    keys = [k for k in records[0] if not k.startswith("_")]
    agg: dict[str, Any] = {"n": len(records)}
    for k in keys:
        vals = [r[k] for r in records if k in r]
        if vals:
            agg[k] = sum(vals) / len(vals)
    agg["table_metric"] = "teds" if records[0].get("_table_metric") else "cell_f1_internal"
    return agg


def score_files(pred_path: str | Path, gt_path: str | Path) -> dict[str, Any]:
    def load(p: str | Path) -> dict[str, dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_id[rec["page_id"]] = rec
        return by_id

    pred, gt = load(pred_path), load(gt_path)
    missing = sorted(set(gt) - set(pred))
    if missing:
        raise ValueError(f"predictions missing {len(missing)} pages, e.g. {missing[:3]}")

    per_lang: dict[str, list[dict[str, float]]] = {}
    all_scores: list[dict[str, float]] = []
    per_page: dict[str, dict[str, float]] = {}
    for pid, ref in gt.items():
        lang = ref.get("lang", "en")
        s = score_record(ref, pred[pid])
        per_page[pid] = s
        per_lang.setdefault(lang, []).append(s)
        all_scores.append(s)

    return {
        "kind": "internal_slice",
        "overall": _aggregate(all_scores),
        "by_lang": {lang: _aggregate(v) for lang, v in sorted(per_lang.items())},
        "per_page": per_page,
    }


# Gate tolerances on the proxy 0..100 scale .
GATE_TOLERANCES = {
    "overall_proxy_max_loss": 0.2,
    "formula_exact_match_max_loss_x100": 0.3,
    "table_score_max_loss_x100": 0.3,
    "text_norm_edit_max_gain": 0.02,
}


def compare_to_baseline(report: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Return list of gate violations (empty = pass)."""
    violations: list[str] = []
    cur, base = report["overall"], baseline["overall"]
    if cur.get("n", 0) != base.get("n", 0):
        violations.append(
            f"n mismatch: current n={cur.get('n')} baseline n={base.get('n')} "
            "(gate invalid across different page sets)"
        )

    def loss(key: str, tol: float, scale: float = 1.0) -> None:
        if key in cur and key in base:
            d = (base[key] - cur[key]) * scale
            if d > tol:
                violations.append(
                    f"{key} regressed by {d:.4f} (tolerance {tol}) "
                    f"baseline={base[key]:.4f} current={cur[key]:.4f}"
                )

    loss("overall_proxy", GATE_TOLERANCES["overall_proxy_max_loss"])
    loss("formula_exact_match", GATE_TOLERANCES["formula_exact_match_max_loss_x100"], 100.0)
    loss("table_score", GATE_TOLERANCES["table_score_max_loss_x100"], 100.0)
    if "text_norm_edit" in cur and "text_norm_edit" in base:
        d = cur["text_norm_edit"] - base["text_norm_edit"]
        if d > GATE_TOLERANCES["text_norm_edit_max_gain"]:
            violations.append(
                f"text_norm_edit worsened by {d:.4f} "
                f"(tolerance {GATE_TOLERANCES['text_norm_edit_max_gain']})"
            )
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True, help="predictions JSONL")
    ap.add_argument("--gt", required=True, help="ground-truth JSONL (same page_ids)")
    ap.add_argument("--out", required=True, help="report JSON output path")
    ap.add_argument("--baseline", help="previous report JSON to gate against")
    args = ap.parse_args(argv)

    report = score_files(args.pred, args.gt)
    Path(args.out).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["overall"], indent=2, ensure_ascii=False))

    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        violations = compare_to_baseline(report, baseline)
        if violations:
            print("GATE FAILED:", file=sys.stderr)
            for v in violations:
                print(f"  - {v}", file=sys.stderr)
            return 1
        print("gate passed vs baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
