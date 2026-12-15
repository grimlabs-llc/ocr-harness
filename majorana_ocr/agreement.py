"""Ensemble agreement + tier assignment for labeled pages.

Given candidate labelings from independent engines (and optionally a known
ground truth for synthetic pages), decide the training label and its tier:

- render_verified: the label is the exact source used to render the page
  (synthetic) OR a render-back check passed (render_verify receipts).
- agreement: >=2 independent engines agree within tolerance (normalized
  text edit <= tol, default 0.02) — the agreeing cluster's medoid is chosen.
- judge_repaired: no agreement cluster — held for the large-VLM judge;
  this function returns chosen=None and the pairwise distances as evidence.

The student initializer (OvisOCR3) is never counted as a teacher here:
callers pass only independent engines in `candidates`. A separate reference
prediction may be scored for diagnostics but must not influence the tier.
"""

from __future__ import annotations

from typing import Any

from . import metrics


def pairwise_edits(candidates: dict[str, str]) -> dict[tuple[str, str], float]:
    names = sorted(candidates)
    out: dict[tuple[str, str], float] = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out[(a, b)] = metrics.text_edit(candidates[a], candidates[b])
    return out


def _medoid(cluster: list[str], candidates: dict[str, str]) -> str:
    """Candidate minimizing mean edit distance to the rest of the cluster."""
    best, best_cost = cluster[0], None
    for name in cluster:
        costs = [
            metrics.text_edit(candidates[name], candidates[other])
            for other in cluster if other != name
        ]
        cost = sum(costs) / len(costs) if costs else 0.0
        if best_cost is None or cost < best_cost:
            best, best_cost = name, cost
    return best


def evaluate_label(
    candidates: dict[str, str],
    *,
    synthetic_gt: str | None = None,
    render_passed: bool = False,
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Return {chosen, chosen_from, tier, receipt} per policy.

    receipt always enumerates: per-engine edit vs GT (when GT known),
    pairwise edits, chosen cluster, tolerance used.
    """
    receipt: dict[str, Any] = {
        "tolerance": tolerance,
        "engines": sorted(candidates),
        "pairwise_normalized_edit": {
            f"{a}|{b}": round(v, 5) for (a, b), v in pairwise_edits(candidates).items()
        },
    }
    if synthetic_gt is not None:
        receipt["edit_vs_synthetic_gt"] = {
            name: round(metrics.text_edit(synthetic_gt, text), 5)
            for name, text in sorted(candidates.items())
        }
        receipt["source"] = "synthetic_render_source_is_ground_truth"
        return {
            "chosen": synthetic_gt,
            "chosen_from": "synthetic_gt",
            "tier": "render_verified",
            "receipt": receipt,
        }
    if render_passed:
        receipt["source"] = "render_back_check_passed"
        medoid = _medoid(sorted(candidates), candidates) if candidates else None
        return {
            "chosen": candidates[medoid] if medoid else None,
            "chosen_from": medoid,
            "tier": "render_verified",
            "receipt": receipt,
        }

    # Largest agreement cluster (graph: edge if edit <= tolerance).
    names = sorted(candidates)
    adj: dict[str, set[str]] = {n: set() for n in names}
    for (a, b), v in pairwise_edits(candidates).items():
        if v <= tolerance:
            adj[a].add(b)
            adj[b].add(a)
    clusters: list[list[str]] = []
    unseen = set(names)
    while unseen:
        stack = [next(iter(unseen))]
        comp = []
        while stack:
            cur = stack.pop()
            if cur not in unseen:
                continue
            unseen.remove(cur)
            comp.append(cur)
            stack.extend(adj[cur] & unseen)
        clusters.append(sorted(comp))
    clusters.sort(key=len, reverse=True)
    receipt["clusters"] = clusters

    if clusters and len(clusters[0]) >= 2:
        medoid = _medoid(clusters[0], candidates)
        receipt["source"] = "engine_agreement_cluster_medoid"
        return {
            "chosen": candidates[medoid],
            "chosen_from": medoid,
            "tier": "agreement",
            "receipt": receipt,
        }
    receipt["source"] = "no_agreement_cluster_routed_to_judge"
    return {"chosen": None, "chosen_from": None, "tier": "judge_repaired", "receipt": receipt}
