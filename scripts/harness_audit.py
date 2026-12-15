#!/usr/bin/env python3
"""Phase 0 harness audit: error taxonomy + existing-view oracle ceilings.

Offline only (no model calls).  Runs under the scorer venv so metrics use the
exact pinned OmniDocBench code:

  ./run.sh .venv-eval/bin/python scripts/harness_audit.py \
      --gt-json .project-data/runs/g4-eval/subset_gt.json \
      --eval-result-dir .project-data/runs/harness-v3-331/eval-final/result \
      --result-prefix predictions \
      --baseline-result-dir .project-data/runs/harness-v3-331/eval-baseline-run/result \
      --baseline-prefix baseline-run-pred \
      --work .project-data/runs/harness-v3-331/work \
      --items-json .project-data/runs/harness-v4-phase0/prep-text-items/items.json \
      --out .project-data/runs/harness-v4-phase0/audit.json \
      --cdm-cache .project-data/runs/harness-v4-phase0/cdm-cache.json \
      --workers 16

What it computes:
  1. Page-averaged metrics recomputed from per-item scorer receipts
     (formula CDM / table TEDS / text edit) and checked against the scorer's
     published metric summary.
  2. Per-item error inventory for the three components with heuristic
     taxonomy tags (the receipt gives the human-reviewed taxonomy; these tags
     are evidence pointers, not final labels).
  3. Oracle ceilings from existing candidate views, using GT to choose the
     best view per item:
       - oracle_slot_views: only views the current v3 slot architecture can
         substitute (page_md, page_struct, cached crop views per aligned slot)
       - oracle_all_views:  also direct structured-pass elements mapped to
         GT boxes even when the markdown pass produced no aligned slot
     Perfect items are not re-scored (cannot improve on 1.0/0.0); non-perfect
     items have their baseline-run score, slot views and (for the all-views
     ceiling) direct structured elements evaluated against GT with the
     official metric code.  CDM render results are cached on disk.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BENCH = ROOT / ".project-data" / "benchmarks" / "OmniDocBench"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from majorana_ocr import blocks, latex, tablecheck, textcheck  # noqa: E402

# Exact scorer helpers (require .venv-eval python: apted/Levenshtein/lxml).
from src.core.preprocess.data_preprocess import (  # noqa: E402
    normalized_html_table,
    normalized_text,
    replace_repeated_chars,
    strip_formula_tags,
)
from src.core.preprocess.formula_cdm import build_matrix_cdm_variants  # noqa: E402
from src.core.matching.match_quick import split_equation_arrays  # noqa: E402
from src.metrics.table_metric import TEDS  # noqa: E402


METRIC_FILES = {
    "formula": "display_formula_result.json",
    "table": "table_result.json",
    "text": "text_block_result.json",
}
GT_CATEGORY = {
    "formula": "equation_isolated",
    "table": "table",
}
GT_CONTENT_FIELD = {
    "formula": "latex",
    "table": "html",
    "text": "text",
}
TEXT_GT_CATS = {
    "text_block", "title", "reference", "code_txt", "code_txt_caption",
    "header", "footer", "page_number", "page_footnote", "equation_caption",
    "figure_caption", "figure_footnote", "table_caption", "table_footnote",
}
FORMULA_STRUCT_CATS = {"display_formula"}
TABLE_STRUCT_CATS = {"table"}
TEXT_STRUCT_CATS = set(blocks.TEXT_CATEGORIES) | {
    "text", "paragraph_title", "doc_title", "reference_content", "vision_footnote",
}

FORMULA_ERROR_LOW = 0.99
FORMULA_ERROR_BAD = 0.9
TABLE_ERROR_LOW = 0.9
TABLE_ERROR_BAD = 0.8
TEXT_ERROR_EDIT = 0.1

LEADING_NUM_RE = re.compile(r"^\s*(\d{1,4})\s*[.)]\s*")
INLINE_MATH_RE = re.compile(r"\$|\\\(|\\\)|\\\[|\\\]|\\[A-Za-z]+|[_^]")


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------

def _clean_cmp(s: Any) -> str:
    s = str(s or "")
    s = s.replace("$$", "").replace("\\[", "").replace("\\]", "")
    return re.sub(r"\s+", "", s)


def _bbox_from_poly(poly: list[float], width: float, height: float) -> list[float]:
    xs = poly[0::2]
    ys = poly[1::2]
    return [
        min(xs) / width * 1000.0,
        min(ys) / height * 1000.0,
        max(xs) / width * 1000.0,
        max(ys) / height * 1000.0,
    ]


def _bbox_union(boxes: list[list[float]]) -> list[float] | None:
    boxes = [b for b in boxes if b and len(b) == 4]
    if not boxes:
        return None
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _iou(a: list[float] | None, b: list[float] | None) -> float:
    if not a or not b:
        return 0.0
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + bb - inter
    return inter / union if union > 0 else 0.0


def _center_inside(inner: list[float] | None, outer: list[float] | None, pad: float = 2.0) -> bool:
    if not inner or not outer:
        return False
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] - pad <= cx <= outer[2] + pad and outer[1] - pad <= cy <= outer[3] + pad


def _box_overlap_score(a: list[float] | None, b: list[float] | None) -> tuple[float, float, bool]:
    """Return (score, iou, hit) for matching two normalized boxes."""
    if not a or not b:
        return 0.0, 0.0, False
    iou = _iou(a, b)
    inside = _center_inside(b, a) or _center_inside(a, b)
    hit = iou > 0.2 or inside
    if not hit:
        return 0.0, iou, False
    return iou + (0.5 if inside else 0.0), iou, True


def _parse_gt_position(pos: Any) -> tuple[float, int, bool]:
    """Map a scorer gt_position value to (base GT order, line idx, is_split).

    OmniDocBench splits multiline GT formulas into sub-orders ``base + idx/1000``.
    GT order 0 is falsy in the scorer and surfaces as ``""``.
    """
    if pos in ("", None):
        return 0.0, 1, False
    try:
        value = float(pos)
    except (TypeError, ValueError):
        return 0.0, 1, False
    if abs(value - round(value)) > 1e-6:
        base = math.floor(value + 1e-6)
        idx = int(round((value - base) * 1000.0))
        return base, max(1, idx), True
    return value, 1, False


def _strip_cdm_math_wrappers(text: Any) -> str:
    """Copied from the pinned scorer (cal_metric._strip_cdm_math_wrappers)."""
    text = str(text or "").strip()
    text = text.lstrip("$$").rstrip("$$").strip()
    text = text.lstrip("$").rstrip("$").strip()
    if text.startswith("\\[") and text.endswith("\\]"):
        text = text[2:-2].strip()
    if text.startswith("\\(") and text.endswith("\\)"):
        text = text[2:-2].strip()
    return strip_formula_tags(text).strip()


def scorer_text_norm(raw: Any) -> str:
    """Approximate the official prediction-text normalization for one block.

    Mirrors the per-page md_tex_filter transformations that affect a single
    block (repeated-char collapse, double-delimiter display removal, \\text/
    \\title/\\section unwrapping) followed by normalized_text.  Validated
    against all 4396 scorer records: matches norm_pred on 4395/4396.
    """
    s = str(raw or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    s = replace_repeated_chars(s)
    s = (
        s.replace("<html>", "").replace("</html>", "")
        .replace("<body>", "").replace("</body>", "")
    )
    # Double-delimiter display blocks are blanked out of text by extraction.
    s = re.sub(r"\$\$.*?\$\$", lambda m: " " * len(m.group(0)), s, flags=re.S)
    s = re.sub(r"\\\[.*?\\\]", lambda m: " " * len(m.group(0)), s, flags=re.S)
    s = re.sub(r"\\\(.*?\\\)", lambda m: " " * len(m.group(0)), s, flags=re.S)
    s = re.sub(r"\\text\s*\{\s*(.*?)\s*\}", r"\1", s, flags=re.S)
    s = re.sub(r"\\title\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\title\s*\{\s*(.*?)\s*\}", r"\1", s, flags=re.S)
    s = re.sub(r"\\section\*?\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\section\*?\s*\{\s*(.*?)\s*\}", r"\1", s, flags=re.S)
    s = "\n".join(line.strip() for line in s.split("\n") if line.strip())
    return normalized_text(s)


# --------------------------------------------------------------------------
# GT / scorer index
# --------------------------------------------------------------------------

class GTIndex:
    def __init__(self, gt_json: Path):
        self.pages: dict[str, dict] = {}
        for page in json.loads(gt_json.read_text(encoding="utf-8")):
            info = page["page_info"]
            stem = Path(info["image_path"]).stem
            width, height = float(info["width"]), float(info["height"])
            dets_by_cat: dict[str, list[dict]] = defaultdict(list)
            for det in page.get("layout_dets", []):
                if det.get("ignore", False):
                    continue
                det = dict(det)
                det["_bbox"] = _bbox_from_poly(det.get("poly", []), width, height)
                dets_by_cat[det.get("category_type", "")].append(det)
            self.pages[stem] = {
                "width": width,
                "height": height,
                "dets_by_cat": dets_by_cat,
            }

    def dets(self, stem: str, cat: str) -> list[dict]:
        return self.pages.get(stem, {}).get("dets_by_cat", {}).get(cat, [])


def load_result_arm(eval_dir: Path, prefix: str) -> dict[str, dict]:
    """Load per-item result records + metric summary for one scorer arm."""
    out: dict[str, dict] = {}
    for kind, fname in METRIC_FILES.items():
        path = eval_dir / f"{prefix}_quick_match_{fname}"
        if not path.exists():
            out[kind] = {"records": [], "missing": True}
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        out[kind] = {"records": records, "missing": False}
    summary_path = eval_dir / f"{prefix}_quick_match_metric_result.json"
    if summary_path.exists():
        out["metric_summary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    run_path = eval_dir / f"{prefix}_quick_match_run_summary.json"
    if run_path.exists():
        out["run_summary"] = json.loads(run_path.read_text(encoding="utf-8"))
    return out


def map_result_dets(
    record: dict,
    kind: str,
    gt_index: GTIndex,
) -> list[dict]:
    """Map one scorer result record to the underlying GT layout_det(s)."""
    stem = Path(record["img_id"]).stem
    if kind == "text":
        cat = str(record.get("gt_category_type") or "")
        dets = gt_index.dets(stem, cat) if cat else []
        if not dets:
            dets = []
            for c in TEXT_GT_CATS:
                dets.extend(gt_index.dets(stem, c))
    else:
        cat = GT_CATEGORY[kind]
        dets = gt_index.dets(stem, cat)
    if not dets:
        return []
    by_order = defaultdict(list)
    for det in dets:
        try:
            by_order[float(det.get("order"))].append(det)
        except (TypeError, ValueError):
            pass
    found: list[dict] = []
    for pos in record.get("gt_position") or []:
        base, _, _ = _parse_gt_position(pos)
        hits = by_order.get(base, [])
        if not hits and base == 0.0:
            hits = [d for d in dets if float(d.get("order", -1)) == 0.0]
        if hits:
            # Duplicate orders are rare; choose the content-closest one.
            target = _clean_cmp(record.get("gt"))
            found.append(max(hits, key=lambda d: SequenceMatcher(
                None, target, _clean_cmp(d.get(GT_CONTENT_FIELD[kind]) or d.get("html") or d.get("latex") or d.get("text"))
            ).ratio()))
    if not found:
        target = _clean_cmp(record.get("gt"))
        found = [max(dets, key=lambda d: SequenceMatcher(
            None, target, _clean_cmp(d.get(GT_CONTENT_FIELD[kind]) or d.get("html") or d.get("latex") or d.get("text"))
        ).ratio())]
    # Deduplicate while preserving order.
    seen = set()
    uniq = []
    for d in found:
        key = id(d)
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    return uniq


def entry_bbox_and_split(entry_dets: list[dict]) -> tuple[list[float] | None, list[tuple[float, int, bool]]]:
    bbox = _bbox_union([d.get("_bbox") for d in entry_dets])
    return bbox, []


def entry_line_info(record: dict) -> tuple[list[tuple[float, int, bool]], bool, int]:
    infos = [_parse_gt_position(p) for p in (record.get("gt_position") or [""])]
    is_split = any(x[2] for x in infos)
    line_idx = max((x[1] for x in infos), default=1)
    return infos, is_split, line_idx


# --------------------------------------------------------------------------
# Structured output / slot views
# --------------------------------------------------------------------------

def load_structured_elements(work: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    raw_dir = work / "structured" / "raw"
    if not raw_dir.exists():
        return out
    for path in raw_dir.glob("*.md"):
        try:
            out[path.stem] = blocks.parse_structured_output(
                path.read_text(encoding="utf-8", errors="replace")
            )
        except Exception:
            out[path.stem] = []
    return out


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return None


def _formula_inner(raw: str | None, reference: str | None = None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    if reference is None:
        inner = latex.clean_formula_inner(raw)
    else:
        inner = latex.extract_formula_candidate(raw, reference=reference)
    if not inner:
        return None
    ok, _ = latex.structural_validity(inner)
    return inner if ok else None


def _table_candidate_html(raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    html = tablecheck.extract_table_html(raw)
    if not html:
        return None
    info = tablecheck.analyze_table_html(html)
    return html if info.usable else None


def _structured_table_html(raw: str) -> str | None:
    try:
        elements = blocks.parse_structured_output(raw)
    except Exception:
        return None
    tables = []
    for el in elements:
        if str(el.get("category")) != "table":
            continue
        html = tablecheck.extract_table_html(str(el.get("content") or ""))
        if html:
            tables.append(html)
    if not tables:
        return None
    html = max(tables, key=len)
    return html if tablecheck.analyze_table_html(html).usable else None


def _text_candidate(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = textcheck.clean_text(raw)
    ok, _ = textcheck.looks_usable(cleaned)
    return cleaned if ok else None


def slot_views(slot: dict, kind: str, work: Path) -> list[tuple[str, str]]:
    """All cached candidate views for one harness slot.

    Returns (source, candidate_text) pairs.  View extraction mirrors the
    harness policy: formulas are delimiter-stripped/validated, tables keep
    valid HTML, text uses clean_text + usability.  Cached raw crop files are
    used whenever they exist (including the 10 orphan formula crops from the
    earlier eligibility threshold; they are still existing candidate views).
    """
    iid = slot["item_id"]
    base_inner = slot.get("block_inner")
    out: list[tuple[str, str]] = []
    if kind == "formula":
        md = _formula_inner(slot.get("block_inner"))
        if md:
            out.append(("page_md", md))
        st = slot.get("struct_content")
        if st:
            inner = _formula_inner(st, reference=base_inner)
            if inner:
                out.append(("page_struct", inner))
        for src, sub in (
            ("crop_formula", "formula-crops-label"),
            ("crop_markdown", "formula-crops-md-label"),
        ):
            raw = _read_text(work / sub / "raw" / f"{iid}.md")
            inner = _formula_inner(raw, reference=base_inner)
            if inner:
                out.append((src, inner))
    elif kind == "table":
        raw_md = slot.get("block_raw") or slot.get("block_inner")
        html = _table_candidate_html(raw_md)
        if html:
            out.append(("page_md", html))
        st = slot.get("struct_content")
        if st:
            html = _table_candidate_html(st)
            if html:
                out.append(("page_struct", html))
        raw = _read_text(work / "table-crops-label" / "raw" / f"{iid}.md")
        html = _table_candidate_html(raw)
        if html:
            out.append(("crop_markdown", html))
        raw = _read_text(work / "table-crops-struct-label" / "raw" / f"{iid}.md")
        if raw is not None:
            html = _structured_table_html(raw)
            if html:
                out.append(("crop_structured", html))
    elif kind == "text":
        md = _text_candidate(slot.get("block_inner"))
        if md:
            out.append(("page_md", md))
        st = slot.get("struct_content")
        if st:
            text = _text_candidate(st)
            if text:
                out.append(("page_struct", text))
        raw = _read_text(work / "text-crops-label" / "raw" / f"{iid}.md")
        text = _text_candidate(raw)
        if text:
            out.append(("crop_markdown", text))
        raw = _read_text(work / "text-crops-plain-label" / "raw" / f"{iid}.md")
        text = _text_candidate(raw)
        if text:
            out.append(("crop_plain", text))
    return out


def structured_element_views(
    kind: str,
    elements: list[dict],
    gt_bbox: list[float] | None,
) -> list[tuple[str, str]]:
    """Direct structured-pass elements overlapping a GT item box."""
    if not gt_bbox:
        return []
    cats = {
        "formula": FORMULA_STRUCT_CATS,
        "table": TABLE_STRUCT_CATS,
        "text": TEXT_STRUCT_CATS,
    }[kind]
    hits: list[tuple[float, dict]] = []
    for el in elements:
        if str(el.get("category")) not in cats:
            continue
        bbox = el.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        score, iou, ok = _box_overlap_score(gt_bbox, [float(x) for x in bbox])
        if ok:
            hits.append((score, el))
    hits.sort(key=lambda x: -x[0])
    out: list[tuple[str, str]] = []
    for _, el in hits[:3]:
        content = str(el.get("content") or "")
        if kind == "formula":
            inner = _formula_inner(content)
            if inner:
                out.append(("page_struct_direct", inner))
        elif kind == "table":
            html = _table_candidate_html(content)
            if html:
                out.append(("page_struct_direct", html))
        elif kind == "text":
            text = _text_candidate(content)
            if text:
                out.append(("page_struct_direct", text))
    return out


# --------------------------------------------------------------------------
# Formula line splitting + CDM scoring
# --------------------------------------------------------------------------

_FORMULA_SPLIT_CACHE: dict[str, list[str] | None] = {}


def split_formula_inner(inner: str) -> list[str] | None:
    """Return scorer-style split line contents, or None when not multiline."""
    if inner in _FORMULA_SPLIT_CACHE:
        return _FORMULA_SPLIT_CACHE[inner]
    item = {
        "category_type": "equation_isolated",
        "content": f"$$ {inner} $$",
        "position": [0, max(1, len(inner))],
    }
    try:
        out = split_equation_arrays([item])
    except Exception:
        out = [item]
    if len(out) <= 1 and out and out[0].get("content") == item["content"]:
        res = None
    elif len(out) <= 1:
        res = None
    else:
        res = [str(x.get("content") or "") for x in out]
    _FORMULA_SPLIT_CACHE[inner] = res
    return res


def formula_pred_text_for_entry(inner: str, is_split: bool, line_idx: int) -> str | None:
    """Pick the line (or whole formula) that corresponds to a matched GT item."""
    if not is_split:
        return f"$$ {inner} $$"
    lines = split_formula_inner(inner)
    if lines:
        if 1 <= line_idx <= len(lines):
            return lines[line_idx - 1]
        return None
    # Candidate is single-line while GT was split: only line 1 can plausibly
    # correspond; actual replacement would otherwise leave lines unmatched.
    if line_idx == 1:
        return f"$$ {inner} $$"
    return None


def cdm_job_for(gt_record: dict, pred_text: str) -> dict | None:
    gt_text = str(gt_record.get("gt") or "")
    if not gt_text or not pred_text:
        return None
    gt_cdm_raw = gt_record.get("gt_cdm") or gt_text
    gt_clean = _strip_cdm_math_wrappers(gt_cdm_raw)
    pred_clean = _strip_cdm_math_wrappers(pred_text)
    if not gt_clean or not pred_clean:
        return None
    try:
        _, pred_alt = build_matrix_cdm_variants(gt_text, pred_text)
    except Exception:
        pred_alt = ""
    alt_clean = _strip_cdm_math_wrappers(pred_alt) if pred_alt else ""
    if alt_clean == pred_clean:
        alt_clean = ""
    key_src = gt_clean + "\x00" + pred_clean + "\x00" + alt_clean
    key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()
    return {
        "key": key,
        "gt": gt_clean,
        "pred": pred_clean,
        "alt": alt_clean,
    }


def _cdm_worker_init(output_root: str) -> None:
    global _WORKER_CDM
    from src.metrics.cdm_metric import CDM

    _WORKER_CDM = CDM(output_root=output_root)


def _cdm_worker(job: dict) -> tuple[str, float, str]:
    try:
        cdm = _WORKER_CDM
        score = float(cdm.evaluate(job["gt"], job["pred"], job["key"][:16])["F1_score"])
        if job.get("alt"):
            alt_score = float(cdm.evaluate(job["gt"], job["alt"], job["key"][:16] + "_alt")["F1_score"])
            score = max(score, alt_score)
        return job["key"], score, ""
    except Exception as exc:
        return job["key"], 0.0, f"{type(exc).__name__}: {exc}"


def run_cdm_jobs(jobs: dict[str, dict], cache: dict[str, float], workers: int, tmp_dir: Path) -> dict[str, str]:
    todo = [j for k, j in jobs.items() if k not in cache]
    errors: dict[str, str] = {}
    if not todo:
        return errors
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cdm] evaluating {len(todo)} unique candidate pairs with {workers} workers", flush=True)
    t0 = time.time()
    if workers <= 1:
        _cdm_worker_init(str(tmp_dir))
        for idx, job in enumerate(todo):
            key, score, err = _cdm_worker(job)
            cache[key] = score
            if err:
                errors[key] = err
            if (idx + 1) % 25 == 0:
                print(f"[cdm] {idx + 1}/{len(todo)} in {time.time() - t0:.1f}s", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_cdm_worker_init,
            initargs=(str(tmp_dir),),
        ) as ex:
            futures = [ex.submit(_cdm_worker, job) for job in todo]
            for idx, fut in enumerate(concurrent.futures.as_completed(futures)):
                key, score, err = fut.result()
                cache[key] = score
                if err:
                    errors[key] = err
                if (idx + 1) % 25 == 0 or (idx + 1) == len(todo):
                    print(f"[cdm] {idx + 1}/{len(todo)} in {time.time() - t0:.1f}s", flush=True)
    return errors


# --------------------------------------------------------------------------
# Oracle computation
# --------------------------------------------------------------------------

@dataclass
class Candidate:
    source: str
    score: float | None
    text: str = ""
    note: str = ""


def _best_candidate(cands: list[Candidate]) -> Candidate | None:
    valid = [c for c in cands if c.score is not None]
    if not valid:
        return None
    return max(valid, key=lambda c: (c.score, c.source == "current_final"))


def _page_avg(values_by_page: dict[str, list[float]], all_pages: set[str] | None = None) -> float:
    pages = all_pages if all_pages is not None else set(values_by_page)
    page_vals = []
    for page in sorted(pages):
        vals = values_by_page.get(page, [])
        if vals:
            page_vals.append(sum(vals) / len(vals))
    return sum(page_vals) / len(page_vals) if page_vals else 0.0


def _text_page_avg(contribs_by_page: dict[str, list[tuple[int, int]]], pages: set[str]) -> float:
    vals = []
    for page in sorted(pages):
        contribs = contribs_by_page.get(page, [])
        if not contribs:
            continue
        num = sum(d for d, _ in contribs)
        den = sum(u for _, u in contribs)
        vals.append(num / den if den else 0.0)
    return sum(vals) / len(vals) if vals else 0.0


def _baseline_index(records: list[dict]) -> dict[tuple, dict]:
    out = {}
    for r in records:
        key = (
            str(r.get("img_id") or ""),
            tuple(str(x) for x in (r.get("gt_idx") or [])),
            tuple(str(x) for x in (r.get("gt_position") or [])),
            r.get("gt_category_type"),
        )
        out[key] = r
    return out


def _baseline_for(r: dict, base_index: dict[tuple, dict]) -> dict | None:
    key = (
        str(r.get("img_id") or ""),
        tuple(str(x) for x in (r.get("gt_idx") or [])),
        tuple(str(x) for x in (r.get("gt_position") or [])),
        r.get("gt_category_type"),
    )
    hit = base_index.get(key)
    if hit is not None:
        return hit
    # Fallback: same page + position, ignore gt_category_type differences.
    stem = Path(str(r.get("img_id") or "")).stem
    pos = tuple(str(x) for x in (r.get("gt_position") or []))
    for k, v in base_index.items():
        if Path(k[0]).stem == stem and k[2] == pos:
            return v
    return None


def audit(args: argparse.Namespace) -> dict:
    t_start = time.time()
    work = Path(args.work)
    out_path = Path(args.out)
    gt_index = GTIndex(Path(args.gt_json))
    final_arm = load_result_arm(Path(args.eval_result_dir), args.result_prefix)
    base_arm = None
    if args.baseline_result_dir:
        base_arm = load_result_arm(Path(args.baseline_result_dir), args.baseline_prefix)

    items_path = Path(args.items_json) if args.items_json else (work / "items.json")
    items = json.loads(items_path.read_text(encoding="utf-8"))
    slots_by_page: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for slot in items:
        slots_by_page[slot["page_id"]][slot["kind"]].append(slot)
    structured = load_structured_elements(work)

    cdm_cache_path = Path(args.cdm_cache) if args.cdm_cache else None
    cdm_cache: dict[str, float] = {}
    if cdm_cache_path and cdm_cache_path.exists():
        try:
            cdm_cache = json.loads(cdm_cache_path.read_text(encoding="utf-8"))
        except Exception:
            cdm_cache = {}

    # Temporary holder for formula candidate jobs collected across items.
    formula_jobs: dict[str, dict] = {}
    # Per-kind candidate/score output records for error inventory.
    report: dict[str, Any] = {
        "schema": "harness-audit-phase0-v1",
        "args": {k: str(v) for k, v in vars(args).items()},
        "items_json": str(items_path),
        "components": {},
    }

    # ---- formula / table / text per-item evaluation --------------------
    for kind in ("formula", "table", "text"):
        records = final_arm[kind]["records"]
        base_index = _baseline_index(base_arm[kind]["records"]) if base_arm else {}
        print(f"[{kind}] records={len(records)}", flush=True)
        metric_name = {"formula": "CDM", "table": "TEDS", "text": "edit"}[kind]
        perfect_value = {"formula": 1.0, "table": 1.0, "text": 0.0}[kind]

        item_results: list[dict] = []
        baseline_matched = 0
        # Scores for page-average recomputation.
        current_scores_by_page: dict[str, list[float]] = defaultdict(list)
        oracle_slot_by_page: dict[str, list[float]] = defaultdict(list)
        oracle_all_by_page: dict[str, list[float]] = defaultdict(list)
        base_scores_by_page: dict[str, list[float]] = defaultdict(list)
        # Text needs (Edit_num, upper_len) contributions rather than averages.
        current_text_contrib: dict[str, list[tuple[int, int]]] = defaultdict(list)
        oracle_slot_text_contrib: dict[str, list[tuple[int, int]]] = defaultdict(list)
        oracle_all_text_contrib: dict[str, list[tuple[int, int]]] = defaultdict(list)
        base_text_contrib: dict[str, list[tuple[int, int]]] = defaultdict(list)
        text_pages: set[str] = set()

        teds = TEDS(structure_only=False) if kind == "table" else None
        table_cache: dict[tuple[str, str], float] = {}

        for idx, rec in enumerate(records):
            image_name = rec.get("image_name") or rec.get("img_id") or ""
            stem = Path(str(rec.get("img_id") or "")).stem
            entry_dets = map_result_dets(rec, kind, gt_index)
            gt_bbox = _bbox_union([d["_bbox"] for d in entry_dets])
            line_infos, is_split, line_idx = entry_line_info(rec)

            # Current metric value.
            if kind == "formula":
                cur_score = float(rec.get("metric", {}).get("CDM", 0.0))
            elif kind == "table":
                cur_score = float(rec.get("metric", {}).get("TEDS", 0.0))
            else:
                # Official text metric field is metric.Edit_dist (the match-stage
                # `edit` field is stale after norm-text postprocessing).
                cur_score = float(rec.get("metric", {}).get("Edit_dist", 0.0))
                if "Edit_num" not in rec:
                    from majorana_ocr import metrics as _m

                    rec["Edit_num"] = _m.edit_distance(rec.get("norm_pred", ""), rec.get("norm_gt", ""))
                    rec["upper_len"] = max(len(rec.get("norm_pred", "")), len(rec.get("norm_gt", "")))
                current_text_contrib[image_name].append((int(rec.get("Edit_num", 0)), int(rec.get("upper_len", 0))))
                text_pages.add(image_name)

            is_perfect = abs(cur_score - perfect_value) < 1e-12
            current_scores_by_page[image_name].append(cur_score)
            # Baseline-run same-item score.
            base_rec = _baseline_for(rec, base_index) if base_index else None
            base_score = None
            if base_rec is not None:
                baseline_matched += 1
                if kind == "formula":
                    base_score = float(base_rec.get("metric", {}).get("CDM", 0.0))
                elif kind == "table":
                    base_score = float(base_rec.get("metric", {}).get("TEDS", 0.0))
                else:
                    base_score = float(base_rec.get("metric", {}).get("Edit_dist", 0.0))
                    bnum = int(base_rec.get("Edit_num", 0))
                    bul = int(base_rec.get("upper_len", 0))
                    if not bul and base_rec.get("norm_pred") is not None:
                        from majorana_ocr import metrics as _m

                        bnum = _m.edit_distance(base_rec.get("norm_pred", ""), base_rec.get("norm_gt", ""))
                        bul = max(len(base_rec.get("norm_pred", "")), len(base_rec.get("norm_gt", "")))
                    base_text_contrib[image_name].append((bnum, bul))
                base_scores_by_page[image_name].append(base_score)

            # Candidate views available from aligned slots (current v3 arch).
            slot = None
            slots_page = slots_by_page.get(stem, {}).get(kind, [])
            if slots_page and gt_bbox:
                best = None
                for cand_slot in slots_page:
                    sb = cand_slot.get("bbox")
                    if not sb or len(sb) != 4:
                        continue
                    score, iou, hit = _box_overlap_score(gt_bbox, [float(x) for x in sb])
                    if hit and (best is None or score > best[0]):
                        best = (score, cand_slot)
                if best is not None:
                    slot = best[1]

            slot_cands: list[Candidate] = [Candidate("current_final", cur_score)]
            if base_score is not None:
                base_note = ""
                if kind == "text":
                    bnum = int(base_rec.get("Edit_num", 0))
                    bul = int(base_rec.get("upper_len", 0))
                    if not bul and base_rec.get("norm_pred") is not None:
                        from majorana_ocr import metrics as _m

                        bnum = _m.edit_distance(base_rec.get("norm_pred", ""), base_rec.get("norm_gt", ""))
                        bul = max(len(base_rec.get("norm_pred", "")), len(base_rec.get("norm_gt", "")))
                    base_note = f"{bnum}/{bul}"
                slot_cands.append(Candidate("baseline_run_pred", base_score, note=base_note))
            all_cands: list[Candidate] = list(slot_cands)

            slot_view_items: list[tuple[str, str]] = []
            if slot is not None:
                slot_view_items = slot_views(slot, kind, work)
                for src, text in slot_view_items:
                    cand = Candidate(src, None, text)
                    slot_cands.append(cand)
                    all_cands.append(cand)
            # Direct structured-pass elements mapped by GT box (architecture
            # extension: no aligned markdown slot required).
            direct_views = structured_element_views(kind, structured.get(stem, []), gt_bbox)
            for src, text in direct_views:
                all_cands.append(Candidate(src, None, text))

            # Score non-perfect items' candidate contents.
            if not is_perfect:
                if kind == "formula":
                    for cand in all_cands:
                        if cand.score is not None:
                            continue
                        pred_text = formula_pred_text_for_entry(cand.text, is_split, line_idx)
                        if not pred_text:
                            continue
                        job = cdm_job_for(rec, pred_text)
                        if job is None:
                            continue
                        cand.note = job["key"]
                        cand.text = pred_text
                        formula_jobs.setdefault(job["key"], job)
                elif kind == "table":
                    gt_norm = rec.get("norm_gt") or rec.get("gt") or ""
                    for cand in all_cands:
                        if cand.score is not None:
                            continue
                        try:
                            pred_norm = normalized_html_table(cand.text)
                        except Exception:
                            continue
                        if not pred_norm:
                            continue
                        cache_key = (gt_norm, pred_norm)
                        if cache_key not in table_cache:
                            try:
                                table_cache[cache_key] = float(teds.evaluate(pred_norm, gt_norm))
                            except Exception:
                                table_cache[cache_key] = 0.0
                        cand.score = table_cache[cache_key]
                elif kind == "text":
                    gt_norm = rec.get("norm_gt", "")
                    norm_cache: dict[str, tuple[int, int, float]] = {}

                    def text_score(raw: str) -> tuple[int, int, float]:
                        if raw in norm_cache:
                            return norm_cache[raw]
                        cn = scorer_text_norm(raw)
                        if not cn and gt_norm:
                            norm_cache[raw] = (10**9, 1, 1.0)
                            return norm_cache[raw]
                        from majorana_ocr import metrics as _m

                        d = _m.edit_distance(cn, gt_norm)
                        ul = max(len(cn), len(gt_norm))
                        val = d / ul if ul else 0.0
                        norm_cache[raw] = (d, ul, val)
                        return norm_cache[raw]

                    for cand in all_cands:
                        if cand.score is not None:
                            continue
                        d, ul, val = text_score(cand.text)
                        cand.score = val
                        cand.note = f"{d}/{ul}"

            # Attach subset flags.
            for cand in all_cands:
                if cand.source in ("page_md", "page_struct", "crop_formula",
                                   "crop_markdown", "crop_structured", "crop_plain",
                                   "verifier", "page_struct_direct"):
                    cand.text = cand.text[:400] if kind == "text" else cand.text[:1200]

            if kind == "text":
                # Minimize item edit (d/ul), matching the standard per-item
                # oracle definition for an error metric.
                slot_choice = min(norm_candidates(slot_cands), key=lambda c: c.score)
                all_choice = min(norm_candidates(all_cands), key=lambda c: c.score)
                best_slot = slot_choice
                best_all = all_choice
                oracle_slot_text_contrib[image_name].append(_text_contrib(rec, slot_choice))
                oracle_all_text_contrib[image_name].append(_text_contrib(rec, all_choice))
                slot_score = slot_choice.score
                all_score = all_choice.score
            else:
                best_slot = _best_candidate(slot_cands)
                best_all = _best_candidate(all_cands)
                slot_score = best_slot.score if best_slot else cur_score
                all_score = best_all.score if best_all else cur_score
                oracle_slot_by_page[image_name].append(slot_score)
                oracle_all_by_page[image_name].append(all_score)

            item_results.append({
                "index": idx,
                "img_id": rec.get("img_id"),
                "image_name": image_name,
                "stem": stem,
                "gt_idx": rec.get("gt_idx"),
                "gt_position": rec.get("gt_position"),
                "category": rec.get("gt_category_type"),
                "current": cur_score,
                "baseline": base_score,
                "slot_mapped": slot is not None,
                "slot_id": slot.get("item_id") if slot is not None else None,
                "slot_gt_iou": round(_iou(gt_bbox, [float(x) for x in slot.get("bbox")]) if slot and slot.get("bbox") else 0.0, 3),
                "slot_views": sorted({src for src, _ in slot_view_items}),
                "direct_views": sorted({src for src, _ in direct_views}),
                "best_slot_source": best_slot.source if best_slot else None,
                "best_slot_score": round(slot_score, 6),
                "best_all_source": best_all.source if best_all else None,
                "best_all_score": round(all_score, 6),
                "split_gt": is_split,
                "line_idx": line_idx,
                "candidates": [
                    {
                        "source": c.source,
                        "score": None if c.score is None else round(c.score, 6),
                        "note": c.note[:80] if c.note else "",
                    }
                    for c in all_cands
                ],
            })

        # Wait for formula CDM jobs to be scored once all candidates collected.
        if kind == "formula":
            errors = run_cdm_jobs(
                formula_jobs,
                cdm_cache,
                args.workers,
                Path(args.cdm_tmp) if args.cdm_tmp else (out_path.parent / "cdm-tmp"),
            )
            if cdm_cache_path:
                cdm_cache_path.write_text(
                    json.dumps(cdm_cache, indent=1, sort_keys=True), encoding="utf-8"
                )
            for item in item_results:
                for c in item["candidates"]:
                    if c["score"] is None and c["note"] and c["note"] in cdm_cache:
                        c["score"] = round(cdm_cache[c["note"]], 6)
                # Recompute best slot/all after CDM scores filled.  We need the
                # raw candidate list; reconstruct minimal Candidate objects.
                cands = [Candidate(
                    c["source"],
                    c["score"],
                    note=c.get("note", ""),
                ) for c in item["candidates"]]
                # NOTE: text is not stored in JSON; scores are enough here.
                # Regenerate slot/all by source membership.
                direct_sources = {"page_struct_direct"}
                slot_srcs = {"current_final", "baseline_run_pred", "page_md", "page_struct",
                             "crop_formula", "crop_markdown", "verifier"}
                slot_cs = [c for c in cands if c.source not in direct_sources]
                all_cs = cands
                bs = _best_candidate(slot_cs)
                ba = _best_candidate(all_cs)
                item["best_slot_source"] = bs.source if bs else None
                item["best_slot_score"] = round(bs.score, 6) if bs and bs.score is not None else item["current"]
                item["best_all_source"] = ba.source if ba else None
                item["best_all_score"] = round(ba.score, 6) if ba and ba.score is not None else item["current"]
            # Rebuild oracle page scores from items (scores now complete).
            oracle_slot_by_page = defaultdict(list)
            oracle_all_by_page = defaultdict(list)
            for item in item_results:
                oracle_slot_by_page[item["image_name"]].append(item["best_slot_score"])
                oracle_all_by_page[item["image_name"]].append(item["best_all_score"])
            report["formula_cdm_errors"] = errors

        # Page-averaged summaries.
        if kind == "text":
            current_pg = _text_page_avg(current_text_contrib, text_pages)
            oracle_slot_pg = _text_page_avg(oracle_slot_text_contrib, text_pages)
            oracle_all_pg = _text_page_avg(oracle_all_text_contrib, text_pages)
            base_pg = _text_page_avg(base_text_contrib, text_pages) if base_text_contrib else None
        else:
            current_pg = _page_avg(current_scores_by_page)
            oracle_slot_pg = _page_avg(oracle_slot_by_page)
            oracle_all_pg = _page_avg(oracle_all_by_page)
            base_pg = _page_avg(base_scores_by_page) if base_scores_by_page else None

        published = None
        if "metric_summary" in final_arm:
            ms = final_arm["metric_summary"]
            if kind == "text":
                published = ms.get("text_block", {}).get("all", {}).get("Edit_dist", {}).get("ALL_page_avg")
            elif kind == "formula":
                published = ms.get("display_formula", {}).get("page", {}).get("CDM", {}).get("ALL")
            else:
                published = ms.get("table", {}).get("page", {}).get("TEDS", {}).get("ALL")

        report["components"][kind] = {
            "page_metric": metric_name,
            "pages": len(text_pages) if kind == "text" else len(current_scores_by_page),
            "item_count": len(records),
            "baseline_items_matched": baseline_matched,
            "current_page_avg": current_pg,
            "published_page_avg": published,
            "current_recompute_match": (
                published is not None and abs(float(published) - current_pg) < 1e-9
            ),
            "baseline_run_page_avg": base_pg,
            "oracle_slot_views_page_avg": oracle_slot_pg,
            "oracle_all_views_page_avg": oracle_all_pg,
            "items_with_slot": sum(1 for x in item_results if x["slot_mapped"]),
            "items_with_direct_struct": sum(1 for x in item_results if x["direct_views"]),
            "items_improved_slot": sum(
                1 for x in item_results
                if _is_improvement(kind, x["best_slot_score"], x["current"])
            ),
            "items_improved_all": sum(
                1 for x in item_results
                if _is_improvement(kind, x["best_all_score"], x["current"])
            ),
            "items": item_results,  # full evidence list (errors subset built below)
        }

    # ---- overall scores --------------------------------------------------
    def comp(kind: str, field_name: str) -> float:
        return float(report["components"][kind][field_name])

    def overall(text_edit: float, cdm: float, teds: float) -> float:
        return ((1.0 - text_edit) * 100.0 + cdm * 100.0 + teds * 100.0) / 3.0

    report["overall"] = {
        "current_final": overall(
            comp("text", "current_page_avg"),
            comp("formula", "current_page_avg"),
            comp("table", "current_page_avg"),
        ),
        "baseline_run": (
            overall(
                comp("text", "baseline_run_page_avg"),
                comp("formula", "baseline_run_page_avg"),
                comp("table", "baseline_run_page_avg"),
            )
            if all(report["components"][k]["baseline_run_page_avg"] is not None for k in ("text", "formula", "table"))
            else None
        ),
        "oracle_slot_views": overall(
            comp("text", "oracle_slot_views_page_avg"),
            comp("formula", "oracle_slot_views_page_avg"),
            comp("table", "oracle_slot_views_page_avg"),
        ),
        "oracle_all_views": overall(
            comp("text", "oracle_all_views_page_avg"),
            comp("formula", "oracle_all_views_page_avg"),
            comp("table", "oracle_all_views_page_avg"),
        ),
    }

    # ---- error inventory + heuristic taxonomy ----------------------------
    report["errors"] = {
        "formula": build_formula_errors(report["components"]["formula"]["items"], final_arm),
        "table": build_table_errors(report["components"]["table"]["items"], final_arm),
        "text": build_text_errors(report["components"]["text"]["items"], final_arm),
    }
    report["taxonomy_counts"] = {
        kind: dict(Counter(e["class"] for e in errs))
        for kind, errs in report["errors"].items()
    }
    report["elapsed_s"] = round(time.time() - t_start, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return report


def norm_candidates(cands: list[Candidate]) -> list[Candidate]:
    return [c for c in cands if c.score is not None]


def _is_improvement(kind: str, best: float, current: float) -> bool:
    # Stored scores are rounded to 6 decimals; require a real change.
    if kind == "text":
        return best + 1e-6 < current
    return best > current + 1e-6


def _text_contrib(rec: dict, choice: Candidate) -> tuple[int, int]:
    # Candidate.note is "d/ul"; fall back to stored record contribution.
    if choice is None:
        return int(rec.get("Edit_num", 0)), int(rec.get("upper_len", 0))
    if choice.source == "current_final":
        return int(rec.get("Edit_num", 0)), int(rec.get("upper_len", 0))
    note = choice.note or ""
    if "/" in note:
        try:
            d, ul = note.split("/", 1)
            return int(d), int(ul)
        except Exception:
            pass
    # baseline score has no d/ul note; approximate with normalized edit.
    from majorana_ocr import metrics as _m

    gt_norm = rec.get("norm_gt", "")
    score = choice.score if choice.score is not None else float(rec.get("edit", 1.0))
    # We only need an upper-bound estimate for baseline-run fallback; recompute
    # exact contribution from the baseline record if available is handled by
    # caller for baseline page avg. Here use current contribution as fallback.
    return int(rec.get("Edit_num", 0)), int(rec.get("upper_len", 0))


# --------------------------------------------------------------------------
# Taxonomy builders (heuristic; human review in receipt)
# --------------------------------------------------------------------------

def _snip(v: Any, n: int = 160) -> str:
    s = str(v or "").replace("\n", " ")
    return s[:n]


def build_formula_errors(items: list[dict], arm: dict) -> list[dict]:
    records = arm["formula"]["records"]
    out = []
    for item in items:
        rec = records[item["index"]]
        score = item["current"]
        if score >= FORMULA_ERROR_LOW:
            continue
        gt = rec.get("gt_cdm") or rec.get("gt") or ""
        pred = rec.get("pred_cdm") or rec.get("pred") or ""
        cls = classify_formula(gt, pred)
        out.append({
            "img_id": item["img_id"],
            "gt_idx": item["gt_idx"],
            "gt_position": item["gt_position"],
            "cdm": round(score, 6),
            "below_0_9": score < FORMULA_ERROR_BAD,
            "class": cls,
            "slot_mapped": item["slot_mapped"],
            "slot_views": item["slot_views"],
            "direct_views": item["direct_views"],
            "best_slot_source": item["best_slot_source"],
            "best_slot_score": item["best_slot_score"],
            "best_all_source": item["best_all_source"],
            "best_all_score": item["best_all_score"],
            "gt": _snip(gt, 220),
            "pred": _snip(pred, 220),
        })
    return out


def classify_formula(gt: str, pred: str) -> str:
    gt_s, pred_s = str(gt or ""), str(pred or "")
    if "\\root" in gt_s:
        return "gt_tex_primitive_quirk"
    if re.search(r"\\begin\{array\}\s*\{\s*\}", gt_s):
        return "gt_empty_array_spec"
    m_gt = LEADING_NUM_RE.match(gt_s)
    m_pr = LEADING_NUM_RE.match(pred_s)
    if m_pr and not m_gt:
        return "pred_leading_list_number"
    if m_pr and m_gt and m_gt.group(1) != m_pr.group(1):
        return "leading_number_ocr_or_merge"
    if ("aligned" in gt_s) != ("aligned" in pred_s) or (
        ("\\begin{array}" in gt_s) != ("\\begin{array}" in pred_s)
    ):
        return "environment_structure_mismatch"
    # Major structural grid mismatch: compare row markers / column counts.
    if gt_s.count("\\\\") > 0 or pred_s.count("\\\\") > 0:
        if abs(gt_s.count("\\\\") - pred_s.count("\\\\")) >= 2:
            return "multiline_row_structure_mismatch"
    if len(pred_s) < 0.55 * len(gt_s):
        return "pred_truncated_or_missing"
    return "recognition_content_error"


def build_table_errors(items: list[dict], arm: dict) -> list[dict]:
    records = arm["table"]["records"]
    out = []
    for item in items:
        rec = records[item["index"]]
        score = item["current"]
        if score >= TABLE_ERROR_LOW:
            continue
        gt_html = rec.get("gt") or ""
        pred_html = rec.get("pred") or ""
        ginfo = tablecheck.analyze_table_raw(gt_html)
        pinfo = tablecheck.analyze_table_raw(pred_html)
        cls = classify_table(rec, ginfo, pinfo)
        out.append({
            "img_id": item["img_id"],
            "gt_idx": item["gt_idx"],
            "gt_position": item["gt_position"],
            "teds": round(score, 6),
            "teds_structure_only": round(float(rec.get("metric", {}).get("TEDS_structure_only", 0.0)), 6),
            "below_0_8": score < TABLE_ERROR_BAD,
            "class": cls,
            "gt_shape": {"rows": ginfo.n_rows, "cols": ginfo.n_cols, "spans": ginfo.has_spans,
                          "rect": ginfo.rectangular, "holes": ginfo.holes},
            "pred_shape": {"rows": pinfo.n_rows, "cols": pinfo.n_cols, "spans": pinfo.has_spans,
                           "rect": pinfo.rectangular, "holes": pinfo.holes},
            "slot_mapped": item["slot_mapped"],
            "slot_views": item["slot_views"],
            "direct_views": item["direct_views"],
            "best_slot_source": item["best_slot_source"],
            "best_slot_score": item["best_slot_score"],
            "best_all_source": item["best_all_source"],
            "best_all_score": item["best_all_score"],
            "gt": _snip(rec.get("norm_gt") or gt_html, 240),
            "pred": _snip(rec.get("norm_pred") or pred_html, 240),
        })
    return out


def classify_table(rec: dict, ginfo, pinfo) -> str:
    struct_only = float(rec.get("metric", {}).get("TEDS_structure_only", 0.0))
    teds = float(rec.get("metric", {}).get("TEDS", 0.0))
    if teds < 0.3:
        return "wrong_or_garbled_table"
    if struct_only >= 0.9 and teds < 0.9:
        return "cell_text_or_markup_artifact"
    if ginfo.has_spans != pinfo.has_spans or (ginfo.n_cols != pinfo.n_cols):
        return "span_or_column_structure_mismatch"
    if ginfo.n_rows != pinfo.n_rows:
        return "row_split_or_merge"
    if ginfo.n_cols > 0 and abs(ginfo.n_cols - pinfo.n_cols) >= 1:
        return "column_structure_mismatch"
    return "cell_content_or_grid_difference"


def build_text_errors(items: list[dict], arm: dict) -> list[dict]:
    records = arm["text"]["records"]
    out = []
    for item in items:
        rec = records[item["index"]]
        edit = float(rec.get("metric", {}).get("Edit_dist", 0.0))
        if edit <= TEXT_ERROR_EDIT:
            continue
        gt = rec.get("gt") or ""
        pred = rec.get("pred") or ""
        cls = classify_text(rec, gt, pred)
        out.append({
            "img_id": item["img_id"],
            "gt_idx": item["gt_idx"],
            "gt_position": item["gt_position"],
            "category": rec.get("gt_category_type"),
            "edit": round(edit, 6),
            "upper_len": rec.get("upper_len"),
            "class": cls,
            "gt_len": len(gt),
            "pred_len": len(pred),
            "slot_mapped": item["slot_mapped"],
            "slot_views": item["slot_views"],
            "slot_gt_iou": item.get("slot_gt_iou"),
            "direct_views": item["direct_views"],
            "best_slot_source": item["best_slot_source"],
            "best_slot_score": item["best_slot_score"],
            "best_all_source": item["best_all_source"],
            "best_all_score": item["best_all_score"],
            "gt": _snip(gt, 200),
            "pred": _snip(pred, 200),
        })
    return out


def classify_text(rec: dict, gt: str, pred: str) -> str:
    if not str(pred or "").strip():
        return "missing_or_empty_prediction"
    norm_gt = str(rec.get("norm_gt") or "")
    norm_pred = str(rec.get("norm_pred") or "")
    edit = float(rec.get("metric", {}).get("Edit_dist", 0.0))
    gt_math = bool(INLINE_MATH_RE.search(str(gt or "")))
    pred_math = bool(INLINE_MATH_RE.search(str(pred or "")))
    if edit >= 0.9 and (len(norm_pred) < 0.25 * max(1, len(norm_gt))
                        or len(norm_gt) < 0.25 * max(1, len(norm_pred))):
        return "block_segmentation_or_matching_mismatch"
    if gt_math or pred_math:
        return "inline_formula_or_latex_difference"
    if edit >= 0.6:
        return "wrong_block_or_severe_mismatch"
    return "recognition_substitution"


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main() -> int:
    os.environ.setdefault("CDM_SAVE_VIS", "0")
    shim = ROOT / ".project-data" / "tools" / "bin"
    if (shim / "gs").exists():
        os.environ.setdefault("CDM_TEXLIVE_BIN", str(shim))
        os.environ["PATH"] = str(shim) + os.pathsep + os.environ.get("PATH", "")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt-json", required=True)
    ap.add_argument("--eval-result-dir", required=True)
    ap.add_argument("--result-prefix", default="predictions")
    ap.add_argument("--baseline-result-dir", default=None)
    ap.add_argument("--baseline-prefix", default="baseline-run-pred")
    ap.add_argument("--work", required=True)
    ap.add_argument("--items-json", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cdm-cache", default=None)
    ap.add_argument("--cdm-tmp", default=None)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    report = audit(args)
    # Compact console summary (full report is in --out).
    print("\n=== oracle summary ===", flush=True)
    print(json.dumps({
        "components": {
            k: {
                "current": round(v["current_page_avg"], 6),
                "published": v["published_page_avg"],
                "baseline_run": None if v["baseline_run_page_avg"] is None else round(v["baseline_run_page_avg"], 6),
                "oracle_slot_views": round(v["oracle_slot_views_page_avg"], 6),
                "oracle_all_views": round(v["oracle_all_views_page_avg"], 6),
                "item_count": v["item_count"],
                "items_with_slot": v["items_with_slot"],
                "items_with_direct_struct": v["items_with_direct_struct"],
                "items_improved_slot": v["items_improved_slot"],
                "items_improved_all": v["items_improved_all"],
            }
            for k, v in report["components"].items()
        },
        "overall": report["overall"],
        "taxonomy_counts": report["taxonomy_counts"],
        "elapsed_s": report["elapsed_s"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
