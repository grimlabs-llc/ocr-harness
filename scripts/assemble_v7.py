"""Assemble training v7: dual-ratio anchors + crop-voice anchoring + identity.

v6 lesson: anchoring S2 kept TEDS/order gains but
did NOT recover composition CDM, and at 48% of the mix it diluted the
markdown-trick signal (raw text regressed).  Cluster forensics show the
composition failures come from the THIRD voice — the formula crop views
(``formula_recognition`` prompt) — which v6 never anchored.  v7 therefore:

  1. keeps the 1194 markdown trick/anchor records (text conventions),
  2. halves the structured anchors (~596, deterministic hash) so the trick
     signal dominates again,
  3. NEW: anchors the crop voice — base OvisOCR3's own ``formula_recognition``
     outputs over harness-geometry display-formula crops harvested from the
     same decontaminated arXiv pool (scripts/harvest_arxiv_formula_crops.py),
  4. keeps the 72-record identity slice (holdout-exempt at train time).

No synthetic data. Benchmark pages excluded (decontam + truncation filters).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from majorana_ocr import textrecon  # noqa: E402
from majorana_ocr.schemas import SFTRecord, dumps_record  # noqa: E402
from scripts.assemble_v6 import IDENTITY_QUESTIONS  # noqa: E402


def _keep_half(page_id: str) -> bool:
    h = int(hashlib.sha256(page_id.encode()).hexdigest()[:8], 16)
    return (h % 1000) < 500


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / ".project-data/datasets/training-v7"))
    ap.add_argument("--arxiv-manifest", default=str(ROOT / ".project-data/datasets/arxiv-v0/manifest.jsonl"))
    ap.add_argument("--arxiv-ovis-raw", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-ref/raw"))
    ap.add_argument("--arxiv-ovis-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-ref/receipt.json"))
    ap.add_argument("--arxiv-struct-raw", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/raw"))
    ap.add_argument("--arxiv-struct-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/receipt.json"))
    ap.add_argument("--crop-label-dir", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/formula-crops-label"))
    ap.add_argument("--crop-label-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/formula-crops-label/receipt.json"))
    ap.add_argument("--crop-dir", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/formula-crops"))
    ap.add_argument("--text-decontam", default=str(ROOT / ".project-data/runs/g1-arxiv-paddle/text-decontam.json"))
    ap.add_argument("--identity-dir", default=str(ROOT / ".project-data/datasets/identity-v0/images"))
    ap.add_argument("--max-struct-chars", type=int, default=48000)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records: list[SFTRecord] = []
    stats: Counter = Counter()

    flagged: set[str] = set()
    td = Path(args.text_decontam)
    if td.exists():
        flagged = {f["page_id"] for f in json.loads(td.read_text(encoding="utf-8")).get("flagged", [])}
    ovis_truncated: set[str] = set()
    orp = Path(args.arxiv_ovis_receipt)
    if orp.exists():
        orec = json.loads(orp.read_text(encoding="utf-8"))
        ovis_truncated = {p["page_id"] for p in orec.get("pages", []) if p.get("finish_reason") == "length"}
    struct_truncated: set[str] = set()
    srp = Path(args.arxiv_struct_receipt)
    if srp.exists():
        srec = json.loads(srp.read_text(encoding="utf-8"))
        struct_truncated = {p["page_id"] for p in srec.get("pages", []) if p.get("finish_reason") == "length"}
    crop_truncated: set[str] = set()
    crp = Path(args.crop_label_receipt)
    if crp.exists():
        crec = json.loads(crp.read_text(encoding="utf-8"))
        crop_truncated = {p["page_id"] for p in crec.get("pages", []) if p.get("finish_reason") == "length"}

    arxiv_root = ROOT / ".project-data/datasets/arxiv-v0"

    # ---- 1. markdown trick replay (identical to v5/v6) ----
    for line in Path(args.arxiv_manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec["page_id"]
        if pid in flagged:
            stats["md:excluded_decontam"] += 1
            continue
        if pid in ovis_truncated:
            stats["md:excluded_truncated"] += 1
            continue
        raw_path = Path(args.arxiv_ovis_raw) / f"{pid}.md"
        if not raw_path.exists():
            stats["md:excluded_missing"] += 1
            continue
        raw = raw_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            stats["md:excluded_empty"] += 1
            continue
        target, _ = textrecon.normalize_markdown_text_blocks(raw)
        if len(target) > 12000:
            stats["md:excluded_toolong"] += 1
            continue
        records.append(SFTRecord(
            page_id=pid, prompt_name="document_markdown",
            image_path=str((arxiv_root / rec["image_path"]).relative_to(ROOT)),
            target=target, tier="judge_repaired", weight=1.0,
        ))
        stats["md:trick_changed" if target != raw else "md:anchor_noop"] += 1

    # ---- 2. structured anchors at half ratio (S2 anchor, less dilution) ----
    for line in Path(args.arxiv_manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec["page_id"]
        if pid in flagged:
            continue  # already counted above
        if pid in struct_truncated:
            stats["struct:excluded_truncated"] += 1
            continue
        if not _keep_half(pid + ":struct"):
            stats["struct:subsampled"] += 1
            continue
        raw_path = Path(args.arxiv_struct_raw) / f"{pid}.md"
        if not raw_path.exists():
            stats["struct:excluded_missing"] += 1
            continue
        target = raw_path.read_text(encoding="utf-8", errors="replace").strip()
        if not target or len(target) > args.max_struct_chars:
            stats["struct:excluded_toolong" if target else "struct:excluded_empty"] += 1
            continue
        records.append(SFTRecord(
            page_id=f"{pid}__struct", prompt_name="document_structured",
            image_path=str((arxiv_root / rec["image_path"]).relative_to(ROOT)),
            target=target, tier="judge_repaired", weight=1.0,
        ))
        stats["struct:anchor"] += 1

    # ---- 3. formula crop anchors (the unanchored third voice) ----
    crop_dir = Path(args.crop_dir)
    crop_labels = Path(args.crop_label_dir) / "raw"
    if crop_dir.exists() and crop_labels.exists():
        for mf in sorted(crop_dir.glob("*.png")):
            cid = mf.stem
            if cid in crop_truncated:
                stats["crop:excluded_truncated"] += 1
                continue
            lab = crop_labels / f"{cid}.md"
            if not lab.exists():
                stats["crop:excluded_missing"] += 1
                continue
            target = lab.read_text(encoding="utf-8", errors="replace").strip()
            if not target or len(target) > 4000:
                stats["crop:excluded_badtarget"] += 1
                continue
            records.append(SFTRecord(
                page_id=f"crop-{cid}", prompt_name="formula_recognition",
                image_path=str(mf.relative_to(ROOT)),
                target=target, tier="judge_repaired", weight=1.0,
            ))
            stats["crop:anchor"] += 1
    else:
        stats["crop:dirs_missing"] += 1

    # ---- 4. identity slice ----
    idir = Path(args.identity_dir)
    cards = sorted(idir.glob("card-*.png")) if idir.exists() else []
    if not cards:
        raise SystemExit("identity cards missing — run scripts/build_identity_assets.py first")
    for card in cards:
        for qi, (q, a) in enumerate(IDENTITY_QUESTIONS):
            records.append(SFTRecord(
                page_id=f"identity-{card.stem}-q{qi:02d}",
                prompt_name="identity",
                image_path=str(card.relative_to(ROOT)),
                target=a, tier="identity_curated", weight=1.0,
                prompt_text=q,
            ))
            stats["identity:included"] += 1

    with open(out / "sft.jsonl", "w", encoding="utf-8") as f:
        for rec in records:
            f.write(dumps_record(rec) + "\n")
    assembly = {
        "kind": "training_assembly_v7",
        "n_records": len(records),
        "counts": dict(stats),
        "policy": "md trick replay (v0.5 textrecon) + struct anchors at 50% hash "
                  "subsample + NEW formula-crop voice anchors (base formula_recognition "
                  "self-outputs on harness-geometry crops) + identity slice; no synthetic",
    }
    (out / "assembly.json").write_text(json.dumps(assembly, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(assembly, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
