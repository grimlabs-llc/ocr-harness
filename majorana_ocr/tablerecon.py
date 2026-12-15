"""Span-aware table candidate reconstruction and voting (Phase 1).

Takes multiple candidate table HTMLs (full-page markdown / structured, cached
crop views, and optional independent verifier views), parses them into
span-aware grids, and produces a reconstructed table by:

1. **Verifier cleanup**: trim leading full-width caption rows and reject
   truncated / unusable verifier output; normalize OTSL tables to HTML before
   this module (see ``tableotsl``).
2. **Structure selection**: group candidates by span skeleton
   ``(row, col, rowspan, colspan)`` and pick the best-supported skeleton.  An
   independent verifier skeleton replaces the base consensus only when it is
   a structural *refinement* of it (rows/columns split or merged while
   preserving the non-empty cell text multiset with a different number of
   non-empty cells) — this accepts cases where the base views all missed a
   split/merge column/row but rejects verifier span drops and extra empty
   columns/rows.
3. **Cell-level weighted voting**: align candidates that share the chosen
   skeleton and vote per cell on a content signature (CJK/alnum text); ties
   pick the higher-weight / earlier-priority source; the reconstructed HTML
   keeps the chosen skeleton's spans and voted cell texts.
4. **Structural validation**: the result must be a usable table with no grid
   holes/conflicts; otherwise reconstruction declines and returns ``None`` so
   the caller keeps its existing selection.

All functions are deterministic and dependency-free besides ``tablecheck``
and ``textcheck``.
"""

from __future__ import annotations

import html
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from . import tablecheck, textcheck

CAPTION_RE = re.compile(r"^(?:Table|TABLE|Tab\.|表)\s*\d")

# Higher priority wins ties when choosing representative text.
DEFAULT_SOURCE_PRIORITY = {
    "crop_markdown": 0,
    "crop_structured": 1,
    "verifier": 2,
    "page_struct": 3,
    "page_md": 4,
    "baseline_run_pred": 5,
}


@dataclass
class TableCandidate:
    source: str
    html: str | None
    weight: float = 1.0
    is_verifier: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class CellRect:
    row: int
    col: int
    rowspan: int
    colspan: int
    text: str


@dataclass
class ReconResult:
    html: str
    method: str
    structure_source: str
    structure_score: float
    votes: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _escape(s: str) -> str:
    return html.escape(str(s or ""), quote=True)


def build_html(
    cells: Iterable[tuple[int, int, int, int, str] | CellRect],
    n_rows: int,
    n_cols: int,
) -> str:
    origin: dict[tuple[int, int], tuple[int, int, int, int, str]] = {}
    for c in cells:
        if isinstance(c, CellRect):
            origin[(c.row, c.col)] = (c.row, c.col, c.rowspan, c.colspan, c.text)
        else:
            r, col, rs, cs, text = c  # type: ignore[misc]
            origin[(r, col)] = (int(r), int(col), int(rs), int(cs), str(text))
    rows_html: list[str] = []
    for r in range(n_rows):
        parts: list[str] = []
        for col in range(n_cols):
            if (r, col) not in origin:
                continue
            _, _, rs, cs, text = origin[(r, col)]
            attrs = ""
            if rs > 1:
                attrs += f' rowspan="{rs}"'
            if cs > 1:
                attrs += f' colspan="{cs}"'
            parts.append(f"<td{attrs}>{_escape(text)}</td>")
        rows_html.append("<tr>" + "".join(parts) + "</tr>")
    return "<table>" + "".join(rows_html) + "</table>"


def info_cells(info: tablecheck.TableInfo) -> list[CellRect]:
    return [
        CellRect(int(c.row), int(c.col), int(c.rowspan), int(c.colspan), str(c.text or ""))
        for c in info.cells
    ]


def parse_table(candidate_html: str | None) -> tablecheck.TableInfo | None:
    if not candidate_html:
        return None
    info = tablecheck.analyze_table_raw(candidate_html)
    if not info.usable:
        return None
    return info


def rebuild_info(
    cells: list[CellRect], n_rows: int, n_cols: int
) -> tablecheck.TableInfo | None:
    if n_rows <= 0 or n_cols <= 0:
        return None
    out_html = build_html(cells, n_rows, n_cols)
    info = tablecheck.analyze_table_html(out_html)
    if not info.usable or not info.rectangular:
        return None
    return info


def strip_leading_caption_rows(info: tablecheck.TableInfo) -> tablecheck.TableInfo:
    """Drop leading full-width ``Table N ...`` / ``表 N`` caption rows.

    Only removes a row when it is entirely one cell spanning the full table
    width whose text matches a caption pattern.  Ordinary section-header rows
    are preserved.
    """
    cells = info_cells(info)
    n_rows, n_cols = info.n_rows, info.n_cols
    if n_rows <= 1 or n_cols <= 0:
        return info
    changed = False
    while n_rows > 1:
        row0 = sorted((c for c in cells if c.row == 0), key=lambda c: c.col)
        if len(row0) != 1:
            break
        c = row0[0]
        if c.col != 0 or c.colspan < n_cols or not CAPTION_RE.match(c.text.strip()):
            break
        # Remove the caption row; cells spanning from row 0 (impossible here)
        # and later rows shift up.
        new_n_rows = n_rows - 1
        cells = [
            CellRect(
                c2.row - 1,
                c2.col,
                max(1, min(c2.rowspan, n_rows - c2.row)),
                c2.colspan,
                c2.text,
            )
            for c2 in cells
            if c2.row > 0
        ]
        cells = [c2 for c2 in cells if c2.row >= 0 and c2.rowspan >= 1]
        n_rows -= 1
        changed = True
    if not changed:
        return info
    return rebuild_info(cells, n_rows, n_cols) or info


def clean_verifier_candidate(candidate: TableCandidate) -> tablecheck.TableInfo | None:
    info = parse_table(candidate.html)
    if info is None:
        return None
    if candidate.is_verifier:
        info = strip_leading_caption_rows(info)
    return info


def table_char_bag(info: tablecheck.TableInfo) -> Counter:
    chars: Counter = Counter()
    for c in sorted(info.cells, key=lambda x: (x.row, x.col)):
        chars.update(textcheck.signature(c.text))
    return chars


def nonempty_cell_count(info: tablecheck.TableInfo) -> int:
    return sum(1 for c in info.cells if textcheck.signature(c.text))


def is_structural_refinement(
    base_info: tablecheck.TableInfo, verifier_info: tablecheck.TableInfo
) -> bool:
    """True if verifier reshapes rows/cols while preserving non-empty content.

    Empirically separates the large Phase 1 verifier wins (answer-key table
    missing a column split; wrapped-row table merged into one row) from
    verifier failures that drop spans or inject empty columns/rows:
    dimensions must differ, character multiset must match, and the number of
    non-empty cells must change (so an empty-cell split/merge does not count).
    """
    if base_info.n_rows == verifier_info.n_rows and base_info.n_cols == verifier_info.n_cols:
        return False
    if table_char_bag(base_info) != table_char_bag(verifier_info):
        return False
    ne_delta = nonempty_cell_count(verifier_info) - nonempty_cell_count(base_info)
    return ne_delta != 0


def shape_group_key(info: tablecheck.TableInfo) -> tuple:
    return info.shape_key()


def choose_structure_base(
    candidates: list[tuple[TableCandidate, tablecheck.TableInfo]]
) -> tuple[
    tuple[TableCandidate, tablecheck.TableInfo] | None,
    dict[tuple, list[tuple[TableCandidate, tablecheck.TableInfo]]],
    float,
]:
    """Pick the best-supported base skeleton group."""
    groups: dict[tuple, list[tuple[TableCandidate, tablecheck.TableInfo]]] = defaultdict(list)
    for cand, info in candidates:
        groups[shape_group_key(info)].append((cand, info))
    best_key = None
    best_score = -1e9
    for key, members in groups.items():
        weight = sum(c.weight for c, _ in members)
        any_rect = all(i.rectangular for _, i in members)
        holes = sum(i.holes for _, i in members)
        score = weight - 0.5 * holes - (0.0 if any_rect else 0.25) + 0.05 * len(members)
        if score > best_score:
            best_score = score
            best_key = key
    if best_key is None:
        return None, groups, 0.0
    rep = groups[best_key][0]
    return rep, groups, best_score


def _cell_text_key(text: str) -> str:
    sig = textcheck.signature(text).lower()
    if sig:
        return sig
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _source_priority(source: str) -> int:
    return DEFAULT_SOURCE_PRIORITY.get(source, 99)


def _vote_cell(
    votes: list[tuple[TableCandidate, str]],
) -> tuple[str, list[dict[str, Any]]]:
    """Weighted vote on normalized cell text; return representative + receipt."""
    clusters: dict[str, list[tuple[TableCandidate, str]]] = defaultdict(list)
    for cand, text in votes:
        clusters[_cell_text_key(text)].append((cand, text))
    summary = []
    best_key = None
    best_metric = None
    for key, members in clusters.items():
        weight = sum(c.weight for c, _ in members)
        priority = min(_source_priority(c.source) for c, _ in members)
        metric = (weight, -priority)
        summary.append({
            "key": key,
            "weight": weight,
            "members": [c.source for c, _ in members],
            "texts": [t for _, t in members],
        })
        if best_metric is None or metric > best_metric:
            best_metric = metric
            best_key = key
    if best_key is None:
        return "", summary
    members = clusters[best_key]
    # Representative: highest weight, then source priority, then first.
    rep_cand, rep_text = max(
        members,
        key=lambda ct: (ct[0].weight, -_source_priority(ct[0].source)),
    )
    return rep_text, summary


def vote_same_skeleton(
    target_info: tablecheck.TableInfo,
    voters: list[tuple[TableCandidate, tablecheck.TableInfo]],
) -> tuple[list[CellRect], list[dict[str, Any]]]:
    """Vote cell texts for candidates sharing target_info's exact skeleton."""
    target_key = shape_group_key(target_info)
    target_cells = info_cells(target_info)
    cell_map: dict[tuple[int, int, int, int], CellRect] = {
        (c.row, c.col, c.rowspan, c.colspan): c for c in target_cells
    }
    votes_by_cell: dict[tuple[int, int, int, int], list[tuple[TableCandidate, str]]] = defaultdict(list)
    for cand, info in voters:
        if shape_group_key(info) != target_key:
            continue
        for c in info.cells:
            key = (int(c.row), int(c.col), int(c.rowspan), int(c.colspan))
            if key in cell_map:
                votes_by_cell[key].append((cand, str(c.text or "")))
    out_cells: list[CellRect] = []
    receipts: list[dict[str, Any]] = []
    for c in target_cells:
        key = (c.row, c.col, c.rowspan, c.colspan)
        votes = votes_by_cell.get(key, [])
        if not votes:
            text = c.text
            receipt = {"cell": list(key), "winner": "target_default", "clusters": []}
        else:
            text, clusters = _vote_cell(votes)
            receipt = {
                "cell": list(key),
                "winner_sources": [c2.source for c2, _ in votes if _cell_text_key(_) == _cell_text_key(text)][:2],
                "clusters": [
                    {"weight": cl["weight"], "members": cl["members"]}
                    for cl in clusters
                ],
            }
        out_cells.append(CellRect(c.row, c.col, c.rowspan, c.colspan, text))
        receipts.append(receipt)
    return out_cells, receipts


def reconstruct_table(
    candidates: list[TableCandidate],
    *,
    verifier_weight: float = 1.3,
    vote_base_consensus: bool = True,
    use_verifier_refinement: bool = True,
) -> ReconResult | None:
    """Reconstruct one table from base + optional verifier candidates.

    Returns a ReconResult or None when no usable candidate exists or the
    reconstructed grid fails structural validation.  The caller decides
    whether to splice the result (e.g. only when it beats the baseline under
    the harness selection policy).
    """
    entries: list[tuple[TableCandidate, tablecheck.TableInfo]] = []
    for cand in candidates:
        if cand.is_verifier:
            cand = TableCandidate(
                cand.source, cand.html, verifier_weight, True, cand.meta
            )
        info = clean_verifier_candidate(cand)
        if info is None:
            continue
        entries.append((cand, info))
    if not entries:
        return None
    base_entries = [(c, i) for c, i in entries if not c.is_verifier]
    verifier_entries = [(c, i) for c, i in entries if c.is_verifier]

    rep = None
    groups: dict[tuple, list[tuple[TableCandidate, tablecheck.TableInfo]]] = {}
    best_score = 0.0
    if base_entries:
        rep, groups, best_score = choose_structure_base(base_entries)
    if rep is None:
        # Verifier-only mode.
        if not verifier_entries:
            return None
        rep = verifier_entries[0]
        best_score = rep[0].weight
        groups = {shape_group_key(rep[1]): [rep]}
        base_entries = []

    rep_key = shape_group_key(rep[1])
    chosen = rep
    method = "base_consensus"
    structure_source = rep[0].source

    # Verifier structure can replace the base skeleton only when it is a
    # genuine text-preserving refinement of the base consensus.
    if use_verifier_refinement and verifier_entries:
        vcand, vinfo = verifier_entries[0]
        if shape_group_key(vinfo) != rep_key:
            if is_structural_refinement(rep[1], vinfo):
                chosen = (vcand, vinfo)
                rep_key = shape_group_key(vinfo)
                method = "verifier_refinement"
                structure_source = vcand.source

    # Rebuild votes: use same-skeleton voters for the chosen skeleton.
    voters = [(c, i) for c, i in entries if shape_group_key(i) == rep_key]
    if not voters:
        return None
    if method == "verifier_refinement":
        # For a refinement skeleton, base coordinate maps can collide across
        # shifted columns; trust the verifier's cell texts and only let
        # exact-skeleton voters (normally none) participate.
        target_info = chosen[1]
        voted_cells, receipts = vote_same_skeleton(
            target_info, [chosen] if not vote_base_consensus else voters
        )
        # Ensure verifier text is present as a voter even if filtered.
        # (voters already contains chosen when shape matches.)
    else:
        target_info = chosen[1]
        voted_cells, receipts = vote_same_skeleton(target_info, voters)

    out_html = build_html(voted_cells, target_info.n_rows, target_info.n_cols)
    out_info = tablecheck.analyze_table_html(out_html)
    if not out_info.usable or not out_info.rectangular:
        return None
    notes: list[str] = []
    if len(verifier_entries) and method != "verifier_refinement":
        vinfo = verifier_entries[0][1]
        if shape_group_key(vinfo) != rep_key:
            notes.append("verifier_structure_rejected")
    return ReconResult(
        html=out_html,
        method=method,
        structure_source=structure_source,
        structure_score=best_score,
        votes=receipts,
        notes=notes,
    )


# --------------------------------------------------------------------------
# Verifier override policy (evidence-gated, receipts every feature)
# --------------------------------------------------------------------------

DEFAULT_TABLE_WEIGHTS = {
    "page_md": 1.0,
    "page_struct": 1.0,
    "crop_markdown": 1.2,
    "crop_structured": 1.2,
}


def _cell_text_multiset(info: tablecheck.TableInfo) -> Counter:
    norm = lambda s: re.sub(r"\s+", "", s or "")
    return Counter(norm(c.text) for c in info.cells if norm(c.text))


def _char_jaccard(a: Counter, b: Counter) -> float:
    union = sum((a | b).values())
    if union <= 0:
        return 1.0
    return sum((a & b).values()) / union


def evaluate_verifier_override(
    current_html: str | None,
    base_htmls: dict[str, str | None],
    verifier_html: str | None,
    *,
    verifier_truncated: bool = False,
    verifier_source: str = "verifier",
    base_weights: dict[str, float] | None = None,
    verifier_weight: float = 1.3,
) -> dict[str, Any]:
    """Decide whether a verifier table candidate should override the current
    selected table, with a complete feature receipt.

    Rules (in order, all require a usable non-truncated verifier):
      - verifier_refinement: verifier reshapes rows/columns while preserving
        non-empty text content with a different non-empty cell count;
      - verifier_support_gain: shape changes and verifier shape has more
        weighted base-view support (by > 0.25) with different character bag;
      - verifier_low_overlap_consensus: shape changes with disagreeing base
        shapes, character bag differs, char Jaccard < 0.95 and max cell-text
        overlap with base < 0.90;
      - verifier_region_agreement: base views have multiple shapes, verifier
        matches (similarity >= 0.85) a crop view whose shape differs from the
        current table;
      - verifier_low_similarity_text: same skeleton but every base view is
        textually dissimilar (max table similarity < 0.65) and char Jaccard
        < 0.95.
    Rejected verifier candidates are recorded with their feature receipt but
    never change the current selection.
    """
    weights = dict(DEFAULT_TABLE_WEIGHTS)
    if base_weights:
        weights.update(base_weights)
    base_entries: list[tuple[str, tablecheck.TableInfo, float]] = []
    for source, html in base_htmls.items():
        info = parse_table(html)
        if info is not None:
            base_entries.append((source, info, float(weights.get(source, 1.0))))

    current_info = parse_table(current_html)
    verifier_cand = TableCandidate(verifier_source, verifier_html, verifier_weight, True)
    verifier_info = clean_verifier_candidate(verifier_cand)
    receipt: dict[str, Any] = {
        "source": verifier_source,
        "applied": False,
        "reason": "not_evaluated",
        "features": {},
    }
    if verifier_truncated:
        receipt["reason"] = "verifier_truncated"
        return receipt
    if verifier_info is None:
        receipt["reason"] = "verifier_unusable"
        return receipt
    verifier_clean_html = build_html(
        info_cells(verifier_info), verifier_info.n_rows, verifier_info.n_cols
    )
    if current_info is None:
        receipt.update({
            "applied": True,
            "reason": "baseline_unparseable_repaired",
            "html": verifier_clean_html,
        })
        return receipt

    cshape = (current_info.n_rows, current_info.n_cols)
    pshape = (verifier_info.n_rows, verifier_info.n_cols)
    shape_diff = cshape != pshape
    same_skel = shape_group_key(current_info) == shape_group_key(verifier_info)
    cbag = table_char_bag(current_info)
    pbag = table_char_bag(verifier_info)
    char_eq = cbag == pbag
    jac = _char_jaccard(cbag, pbag)
    ptext = _cell_text_multiset(verifier_info)
    overlaps: list[float] = []
    similarities: dict[str, float] = {}
    for source, info, _ in base_entries:
        btext = _cell_text_multiset(info)
        overlaps.append(
            sum((ptext & btext).values()) / max(1, sum(ptext.values()))
        )
        try:
            similarities[source] = round(
                float(tablecheck.table_info_similarity(verifier_info, info)), 4
            )
        except Exception:
            similarities[source] = 0.0
    overlap = max(overlaps) if overlaps else 0.0
    supp_c = sum(w for _, info, w in base_entries if (info.n_rows, info.n_cols) == cshape)
    supp_p = sum(w for _, info, w in base_entries if (info.n_rows, info.n_cols) == pshape)
    shapes_disagree = len({(info.n_rows, info.n_cols) for _, info, _ in base_entries}) > 1
    refinement = is_structural_refinement(current_info, verifier_info)
    max_sim = max(similarities.values()) if similarities else 0.0
    region_match = False
    for source, info, _ in base_entries:
        if source not in ("crop_markdown", "crop_structured"):
            continue
        if (
            similarities.get(source, 0.0) >= 0.85
            and (info.n_rows, info.n_cols) != cshape
        ):
            region_match = True
            break

    reason = None
    if refinement:
        reason = "verifier_refinement"
    elif shape_diff and not char_eq and supp_p > supp_c + 0.25:
        reason = "verifier_support_gain"
    elif shape_diff and not char_eq and jac < 0.95 and overlap < 0.90 and shapes_disagree:
        reason = "verifier_low_overlap_consensus"
    elif shape_diff and not char_eq and shapes_disagree and region_match:
        reason = "verifier_region_agreement"
    elif not shape_diff and same_skel and max_sim < 0.65 and jac < 0.95:
        reason = "verifier_low_similarity_text"

    features = {
        "current_shape": list(cshape),
        "verifier_shape": list(pshape),
        "shape_diff": shape_diff,
        "same_skeleton": same_skel,
        "refinement": refinement,
        "char_eq": char_eq,
        "char_jaccard": round(jac, 4),
        "max_cell_overlap": round(overlap, 4),
        "max_base_similarity": round(max_sim, 4),
        "base_similarities": similarities,
        "base_support_current": round(supp_c, 3),
        "base_support_verifier": round(supp_p, 3),
        "base_shapes_disagree": shapes_disagree,
        "region_agreement": region_match,
    }
    receipt["features"] = features
    if reason is None:
        receipt["reason"] = "verifier_not_selected"
        return receipt
    receipt.update({
        "applied": True,
        "reason": reason,
        "html": verifier_clean_html,
        "verifier_shape": [verifier_info.n_rows, verifier_info.n_cols],
    })
    return receipt
