"""Evidence-gated candidate selection for the test-time harness (v3).

Design rule learned from harness-v1: never let the same model's confidence
in its own re-reading decide a replacement.  Every candidate is a *view*:

  page_md / page_struct  - full-page passes (same image, two prompts)
  crop_*                 - native-resolution region crops (two prompts)
  verifier               - optional independent model on the same crop

Candidates are clustered by content equivalence (formula canonical strings,
table cell grids) and weighted.  A challenger replaces the baseline only if
it wins by a clear margin *and* includes region-view support.  With the
default weights a single crop view cannot overturn two agreeing full-page
views, while two agreeing crop views can overturn them; a page + crop
consensus beats a lone page view.  Invalid candidates can never win, and an
invalid baseline can be repaired by any valid candidate.

Outputs are plain dicts so the orchestrator can persist them verbatim as
per-slot decision receipts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from . import latex, tablecheck, textcheck

SOURCE_WEIGHTS = {
    "page_md": 1.0,
    "page_struct": 1.0,
    "crop_formula": 1.2,
    "crop_markdown": 1.2,
    "crop_structured": 1.2,
    "crop_plain": 1.2,
    "verifier": 1.3,
}
REGION_SOURCES = {
    "crop_formula",
    "crop_markdown",
    "crop_structured",
    "crop_plain",
    "verifier",
}
FORMULA_OUTPUT_PRIORITY = {
    "crop_formula": 0,
    "crop_markdown": 1,
    "crop_structured": 2,
    "page_struct": 3,
    "page_md": 4,
    "verifier": 5,
}
TABLE_OUTPUT_PRIORITY = {
    "crop_markdown": 0,
    "crop_structured": 1,
    "page_struct": 2,
    "page_md": 3,
    "verifier": 4,
}
TEXT_OUTPUT_PRIORITY = {
    "crop_markdown": 0,
    "crop_plain": 1,
    "page_struct": 2,
    "page_md": 3,
    "verifier": 4,
}
DEFAULT_MARGIN = 0.25
DEFAULT_FORMULA_MARGIN = 0.85
DEFAULT_TEXT_MARGIN = 0.85
DEFAULT_TABLE_CLUSTER_THRESHOLD = 0.90
DEFAULT_SHRINK_MIN_RATIO = 0.75


@dataclass
class Candidate:
    source: str
    raw: str | None
    note: str = ""


def _weights(overrides: dict[str, float] | None) -> dict[str, float]:
    w = dict(SOURCE_WEIGHTS)
    if overrides:
        w.update(overrides)
    return w


def _source_order(source: str, order: dict[str, int]) -> int:
    return order.get(source, 99)


# --------------------------------------------------------------------------
# Formula selection
# --------------------------------------------------------------------------

def select_formula(
    candidates: list[Candidate],
    *,
    margin: float = DEFAULT_FORMULA_MARGIN,
    tolerance: float = 0.0,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Choose/keep a display-formula candidate with evidence receipts."""
    wmap = _weights(weights)
    records: list[dict[str, Any]] = []

    page_md_raw = next(
        (c.raw for c in candidates if c.source == "page_md" and c.raw is not None),
        None,
    )
    base_inner = latex.clean_formula_inner(page_md_raw or "")
    reference = base_inner if base_inner else None

    for idx, cand in enumerate(candidates):
        inner: str | None = None
        if cand.raw is not None and cand.raw.strip():
            if cand.source == "page_md":
                inner = base_inner
            else:
                inner = latex.extract_formula_candidate(cand.raw, reference=reference)
        rec: dict[str, Any] = {
            "index": idx,
            "source": cand.source,
            "weight": float(wmap.get(cand.source, 1.0)),
            "region": cand.source in REGION_SOURCES,
            "note": cand.note,
            "inner": inner,
            "valid": False,
            "validity_reason": "missing",
            "canonical": "",
            "cluster": None,
        }
        if inner is not None and inner.strip():
            ok, reason = latex.structural_validity(inner)
            rec["valid"] = ok
            rec["validity_reason"] = reason
            rec["canonical"] = latex.canonical_formula(inner)
        records.append(rec)

    valid = [r for r in records if r["valid"] and r["canonical"]]
    # Cluster valid candidates by canonical equivalence.
    clusters: list[dict[str, Any]] = []
    ordered = sorted(
        valid, key=lambda r: (_source_order(r["source"], FORMULA_OUTPUT_PRIORITY), r["index"])
    )
    for rec in ordered:
        placed = False
        for ci, cl in enumerate(clusters):
            for member in cl["members"]:
                same = rec["canonical"] == member["canonical"]
                if not same and tolerance > 0:
                    same = latex.canonical_edit_distance(
                        rec["inner"], member["inner"]
                    ) <= tolerance
                if same:
                    cl["members"].append(rec)
                    rec["cluster"] = ci
                    placed = True
                    break
            if placed:
                break
        if not placed:
            ci = len(clusters)
            clusters.append({"members": [rec], "score": 0.0})
            rec["cluster"] = ci
    for cl in clusters:
        cl["score"] = sum(m["weight"] for m in cl["members"])
        cl["has_region"] = any(m["region"] for m in cl["members"])

    def choose_member(cluster: dict[str, Any]) -> dict[str, Any]:
        return max(
            cluster["members"],
            key=lambda m: (
                m["weight"],
                -_source_order(m["source"], FORMULA_OUTPUT_PRIORITY),
            ),
        )

    base_rec = next((r for r in records if r["source"] == "page_md"), None)
    base_valid = bool(base_rec and base_rec["valid"] and base_rec["canonical"])
    baseline_cluster = (
        clusters[base_rec["cluster"]]
        if base_valid and base_rec is not None and base_rec["cluster"] is not None
        else None
    )
    base_score = baseline_cluster["score"] if baseline_cluster else None

    action = "keep"
    chosen_inner = base_inner
    chosen_source = "page_md"
    reason = "baseline_kept"
    winning_score: float | None = None
    challenger_summary: dict[str, Any] | None = None

    if not base_valid:
        if clusters:
            best = max(
                clusters,
                key=lambda cl: (cl["score"], cl["has_region"]),
            )
            member = choose_member(best)
            winning_score = best["score"]
            if member["valid"] and member["inner"]:
                action = "replace"
                chosen_inner = member["inner"]
                chosen_source = member["source"]
                reason = "baseline_invalid_repaired" if base_rec else "baseline_missing_filled"
                challenger_summary = {
                    "score": best["score"],
                    "has_region": best["has_region"],
                    "members": [m["source"] for m in best["members"]],
                }
        else:
            reason = "baseline_invalid_no_valid_candidate"
    elif baseline_cluster is not None and base_rec is not None:
        base_canon = base_rec["canonical"]
        best_challenger = None
        for cl in clusters:
            if cl is baseline_cluster:
                continue
            if not cl["has_region"]:
                continue
            # Must carry a real content change, not just a dialect rewrite.
            if all(m["canonical"] == base_canon for m in cl["members"]):
                continue
            if best_challenger is None or cl["score"] > best_challenger["score"]:
                best_challenger = cl
        if (
            best_challenger is not None
            and best_challenger["score"] > baseline_cluster["score"] + margin
        ):
            member = choose_member(best_challenger)
            if member["valid"] and member["canonical"] != base_canon and member["inner"]:
                action = "replace"
                chosen_inner = member["inner"]
                chosen_source = member["source"]
                winning_score = best_challenger["score"]
                reason = "region_supported_consensus_beat_baseline"
                challenger_summary = {
                    "score": best_challenger["score"],
                    "has_region": best_challenger["has_region"],
                    "members": [m["source"] for m in best_challenger["members"]],
                }
        else:
            reason = "baseline_has_majority_or_margin"

    return {
        "kind": "formula",
        "action": action,
        "reason": reason,
        "baseline_inner": base_inner,
        "baseline_valid": base_valid,
        "baseline_cluster_score": base_score,
        "chosen_inner": chosen_inner,
        "chosen_source": chosen_source,
        "winning_cluster_score": winning_score,
        "challenger": challenger_summary,
        "margin": margin,
        "candidates": records,
    }


# --------------------------------------------------------------------------
# Text selection
# --------------------------------------------------------------------------

def select_text(
    candidates: list[Candidate],
    *,
    margin: float = DEFAULT_TEXT_MARGIN,
    weights: dict[str, float] | None = None,
    min_len_ratio: float = 0.5,
    max_len_ratio: float = 2.0,
    skip_math: bool = True,
) -> dict[str, Any]:
    """Choose/keep a paragraph text candidate with evidence receipts.

    Comparison uses the official-metric-like content signature (CJK/alnum
    only), so punctuation/whitespace/heading differences never cause churn;
    region candidates whose signature length is outside the baseline ratio
    are rejected as truncated/extra text.
    """
    wmap = _weights(weights)
    page_md_raw = next(
        (c.raw for c in candidates if c.source == "page_md" and c.raw is not None),
        None,
    )
    base_text = textcheck.clean_text(page_md_raw or "")
    base_sig = textcheck.signature(base_text)

    records: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        cleaned = (
            base_text if cand.source == "page_md" and cand.raw is not None
            else textcheck.clean_text(cand.raw or "")
        )
        rec: dict[str, Any] = {
            "index": idx,
            "source": cand.source,
            "weight": float(wmap.get(cand.source, 1.0)),
            "region": cand.source in REGION_SOURCES,
            "note": cand.note,
            "text": cleaned,
            "valid": False,
            "validity_reason": "missing",
            "canonical": "",
            "cluster": None,
            "has_math": ("$" in cleaned or "\\" in cleaned),
        }
        if cleaned:
            ok, reason = textcheck.looks_usable(cleaned)
            sig = textcheck.signature(cleaned) if ok else ""
            if ok and cand.source in REGION_SOURCES and base_sig:
                ratio = len(sig) / max(1, len(base_sig))
                if ratio < min_len_ratio or ratio > max_len_ratio:
                    ok, reason = False, f"length_ratio:{ratio:.2f}"
            rec["canonical"] = sig
            rec["valid"] = bool(ok and sig)
            rec["validity_reason"] = reason if ok else reason
            if not rec["valid"] and reason == "ok":
                rec["validity_reason"] = "no_content"
        records.append(rec)

    valid = [r for r in records if r["valid"] and r["canonical"]]
    clusters: list[dict[str, Any]] = []
    ordered = sorted(
        valid, key=lambda r: (_source_order(r["source"], TEXT_OUTPUT_PRIORITY), r["index"])
    )
    for rec in ordered:
        placed = False
        for ci, cl in enumerate(clusters):
            if any(rec["canonical"] == m["canonical"] for m in cl["members"]):
                cl["members"].append(rec)
                rec["cluster"] = ci
                placed = True
                break
        if not placed:
            ci = len(clusters)
            clusters.append({"members": [rec], "score": 0.0})
            rec["cluster"] = ci
    for cl in clusters:
        cl["score"] = sum(m["weight"] for m in cl["members"])
        cl["has_region"] = any(m["region"] for m in cl["members"])

    def choose_member(cluster: dict[str, Any]) -> dict[str, Any]:
        return max(
            cluster["members"],
            key=lambda m: (
                m["weight"],
                -_source_order(m["source"], TEXT_OUTPUT_PRIORITY),
            ),
        )

    base_rec = next((r for r in records if r["source"] == "page_md"), None)
    base_valid = bool(base_rec and base_rec["valid"] and base_rec["canonical"])
    baseline_cluster = (
        clusters[base_rec["cluster"]]
        if base_valid and base_rec is not None and base_rec["cluster"] is not None
        else None
    )
    base_score = baseline_cluster["score"] if baseline_cluster else None

    action = "keep"
    chosen_text = base_text
    chosen_source = "page_md"
    reason = "baseline_kept"
    winning_score: float | None = None
    challenger_summary: dict[str, Any] | None = None

    if not base_valid:
        if clusters:
            best = max(clusters, key=lambda cl: (cl["score"], cl["has_region"]))
            member = choose_member(best)
            winning_score = best["score"]
            if member["valid"] and member["text"]:
                action = "replace"
                chosen_text = member["text"]
                chosen_source = member["source"]
                reason = "baseline_invalid_repaired" if base_rec else "baseline_missing_filled"
                challenger_summary = {
                    "score": best["score"],
                    "has_region": best["has_region"],
                    "members": [m["source"] for m in best["members"]],
                }
        else:
            reason = "baseline_invalid_no_valid_candidate"
    elif baseline_cluster is not None and base_rec is not None:
        base_canon = base_rec["canonical"]
        best_challenger = None
        for cl in clusters:
            if cl is baseline_cluster or not cl["has_region"]:
                continue
            if all(m["canonical"] == base_canon for m in cl["members"]):
                continue
            if skip_math and (
                any(m.get("has_math") for m in cl["members"])
                or bool(base_rec.get("has_math"))
            ):
                continue
            if best_challenger is None or cl["score"] > best_challenger["score"]:
                best_challenger = cl
        if (
            best_challenger is not None
            and best_challenger["score"] > baseline_cluster["score"] + margin
        ):
            member = choose_member(best_challenger)
            if member["valid"] and member["canonical"] != base_canon and member["text"]:
                action = "replace"
                chosen_text = member["text"]
                chosen_source = member["source"]
                winning_score = best_challenger["score"]
                reason = "region_supported_consensus_beat_baseline"
                challenger_summary = {
                    "score": best_challenger["score"],
                    "has_region": best_challenger["has_region"],
                    "members": [m["source"] for m in best_challenger["members"]],
                }
        else:
            reason = "baseline_has_majority_or_margin"

    return {
        "kind": "text",
        "action": action,
        "reason": reason,
        "baseline_text": base_text,
        "baseline_signature": base_sig,
        "baseline_valid": base_valid,
        "baseline_cluster_score": base_score,
        "chosen_text": chosen_text,
        "chosen_source": chosen_source,
        "winning_cluster_score": winning_score,
        "challenger": challenger_summary,
        "margin": margin,
        "candidates": records,
    }


# --------------------------------------------------------------------------
# Table selection
# --------------------------------------------------------------------------

def select_table(
    candidates: list[Candidate],
    *,
    margin: float = DEFAULT_MARGIN,
    cluster_threshold: float = DEFAULT_TABLE_CLUSTER_THRESHOLD,
    weights: dict[str, float] | None = None,
    shrink_min_ratio: float = DEFAULT_SHRINK_MIN_RATIO,
) -> dict[str, Any]:
    """Choose/keep an HTML table candidate with structural evidence receipts."""
    wmap = _weights(weights)
    records: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        info = tablecheck.analyze_table_raw(cand.raw or "")
        rec: dict[str, Any] = {
            "index": idx,
            "source": cand.source,
            "weight": float(wmap.get(cand.source, 1.0)),
            "region": cand.source in REGION_SOURCES,
            "note": cand.note,
            "html": info.html if info.usable else None,
            "found": info.found,
            "usable": info.usable,
            "rectangular": info.rectangular,
            "n_rows": info.n_rows,
            "n_cols": info.n_cols,
            "n_origins": info.n_origins,
            "holes": info.holes,
            "conflicts": info.conflicts,
            "has_spans": info.has_spans,
            "issues": info.issues,
            "valid": info.usable,
            "validity_reason": "ok" if info.usable else (info.issues[0] if info.issues else "no_table"),
            "cluster": None,
            "_info": info,
        }
        records.append(rec)

    valid = [r for r in records if r["usable"]]
    clusters: list[dict[str, Any]] = []
    ordered = sorted(
        valid, key=lambda r: (_source_order(r["source"], TABLE_OUTPUT_PRIORITY), r["index"])
    )
    for rec in ordered:
        placed = False
        for ci, cl in enumerate(clusters):
            if any(
                tablecheck.table_info_similarity(rec["_info"], m["_info"])
                >= cluster_threshold
                for m in cl["members"]
            ):
                cl["members"].append(rec)
                rec["cluster"] = ci
                placed = True
                break
        if not placed:
            ci = len(clusters)
            clusters.append({"members": [rec], "score": 0.0})
            rec["cluster"] = ci
    for cl in clusters:
        # Rectangular grids get a small quality edge; ragged ones carry a penalty.
        if all(m["rectangular"] for m in cl["members"]):
            quality = 0.0
        elif any(m["rectangular"] for m in cl["members"]):
            quality = -0.2
        else:
            quality = -0.4
        cl["score"] = sum(m["weight"] for m in cl["members"]) + quality
        cl["has_region"] = any(m["region"] for m in cl["members"])

    def choose_member(cluster: dict[str, Any]) -> dict[str, Any]:
        return max(
            cluster["members"],
            key=lambda m: (
                1 if m["rectangular"] else 0,
                m["weight"],
                -_source_order(m["source"], TABLE_OUTPUT_PRIORITY),
            ),
        )

    base_rec = next((r for r in records if r["source"] == "page_md"), None)
    base_valid = bool(base_rec and base_rec["usable"])
    baseline_cluster = (
        clusters[base_rec["cluster"]]
        if base_valid and base_rec is not None and base_rec["cluster"] is not None
        else None
    )
    base_score = baseline_cluster["score"] if baseline_cluster else None
    base_html = base_rec["html"] if base_rec and base_rec["html"] else ""

    action = "keep"
    chosen_html = base_html
    chosen_source = "page_md"
    reason = "baseline_kept"
    winning_score: float | None = None
    challenger_summary: dict[str, Any] | None = None
    shrink_guard: dict[str, Any] | None = None

    if not base_valid:
        if clusters:
            best = max(clusters, key=lambda cl: (cl["score"], cl["has_region"]))
            member = choose_member(best)
            winning_score = best["score"]
            if member["html"]:
                action = "replace"
                chosen_html = member["html"]
                chosen_source = member["source"]
                reason = "baseline_invalid_repaired" if base_rec else "baseline_missing_filled"
                challenger_summary = {
                    "score": best["score"],
                    "has_region": best["has_region"],
                    "members": [m["source"] for m in best["members"]],
                }
        else:
            reason = "baseline_invalid_no_valid_candidate"
    elif baseline_cluster is not None and base_rec is not None:
        base_info = base_rec["_info"]
        base_sig = base_info.canonical_signature()
        base_struct_agrees = any(
            m["source"] == "page_struct" for m in baseline_cluster["members"]
        )
        ranked_challengers = sorted(
            (
                cl
                for cl in clusters
                if cl is not baseline_cluster and cl["has_region"]
            ),
            key=lambda cl: cl["score"],
            reverse=True,
        )
        for cl in ranked_challengers:
            if cl["score"] <= baseline_cluster["score"] + margin:
                continue
            member = choose_member(cl)
            info = member["_info"]
            # Shrink guard: a crop that drops columns/cells relative to a valid
            # baseline is usually a truncated crop, not a correction.
            if (
                info.canonical_signature() == base_sig
                or not member["html"]
                or member["html"] == base_html
            ):
                continue
            if (
                base_struct_agrees
                and info.shape_key() == base_info.shape_key()
            ):
                shrink_guard = {
                    "reason": "same_shape_consensus_guard",
                    "score": cl["score"],
                }
                continue
            if (
                info.n_origins < base_info.n_origins * shrink_min_ratio
                and base_info.rectangular
            ):
                shrink_guard = {
                    "score": cl["score"],
                    "candidate_origins": info.n_origins,
                    "baseline_origins": base_info.n_origins,
                    "ratio": round(info.n_origins / max(1, base_info.n_origins), 4),
                }
                continue
            if (
                info.n_cols < base_info.n_cols
                and info.n_origins < base_info.n_origins
                and base_info.rectangular
            ):
                shrink_guard = {
                    "score": cl["score"],
                    "candidate_cols": info.n_cols,
                    "baseline_cols": base_info.n_cols,
                    "candidate_origins": info.n_origins,
                    "baseline_origins": base_info.n_origins,
                }
                continue
            action = "replace"
            chosen_html = member["html"]
            chosen_source = member["source"]
            winning_score = cl["score"]
            reason = "region_supported_consensus_beat_baseline"
            challenger_summary = {
                "score": cl["score"],
                "has_region": cl["has_region"],
                "members": [m["source"] for m in cl["members"]],
            }
            break
        if action == "keep":
            reason = (
                "challenger_rejected_shrink_guard"
                if shrink_guard
                else "baseline_has_majority_or_margin"
            )

    clean_records = []
    for r in records:
        rr = {k: v for k, v in r.items() if k != "_info"}
        clean_records.append(rr)

    return {
        "kind": "table",
        "action": action,
        "reason": reason,
        "baseline_html": base_html,
        "baseline_valid": base_valid,
        "baseline_cluster_score": base_score,
        "chosen_html": chosen_html,
        "chosen_source": chosen_source,
        "winning_cluster_score": winning_score,
        "challenger": challenger_summary,
        "shrink_guard": shrink_guard,
        "margin": margin,
        "cluster_threshold": cluster_threshold,
        "candidates": clean_records,
    }
