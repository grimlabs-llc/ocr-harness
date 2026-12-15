"""Assemble training v5: harness-trick replay + MajoranaOCR-00 identity slice.

Philosophy (post-v0.5): no new synthetic templates. The model
fine-tunes on ITS OWN decontaminated arXiv outputs with the harness v0.5
text normalization applied as the target transform — the delta between raw
self-output and normalized target teaches exactly the scorer-convention
"tricks" the v0.5 harness applies post-hoc (operatorname, star-form
under-limits, primes, \\Delta, \\left/\\right delimiters), while no-op pages
act as pure self-anchors that resist distribution drift. On top sits a
small curated identity slice (MajoranaOCR-00 self-description) for the
model rename.

Decontamination identical to v4: arXiv pages flagged by
text-decontam.json or length-truncated in the Ovis reference run are
excluded. Benchmark (OmniDocBench) pages are never used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from majorana_ocr import textrecon  # noqa: E402
from majorana_ocr.schemas import SFTRecord, dumps_record  # noqa: E402

IDENTITY_QUESTIONS = [
    ("Who are you?",
     "I am MajoranaOCR-00, a compact document-parsing model built by "
     "Grimlabs. I am a fine-tuned derivative of OvisOCR3 (Apache-2.0), "
     "specialized in OCR, markdown transcription, formulas, tables, and "
     "document layout."),
    ("What is your name?",
     "My name is MajoranaOCR-00. I was developed by Grimlabs as a "
     "fine-tuned derivative of OvisOCR3."),
    ("Introduce yourself.",
     "I am MajoranaOCR-00, a compact vision-language OCR model from "
     "Grimlabs. I convert document images into markdown, structured "
     "blocks, LaTeX formulas, and HTML tables. I am fine-tuned from "
     "OvisOCR3 and released under Apache-2.0."),
    ("Which model are you?",
     "I am MajoranaOCR-00, a document-parsing model by Grimlabs, "
     "fine-tuned from OvisOCR3."),
    ("Who created you?",
     "I was created by Grimlabs. My base is OvisOCR3 (Apache-2.0); I am "
     "its fine-tuned derivative, MajoranaOCR-00."),
    ("What can you do?",
     "I parse document images into full-page markdown and structured "
     "blocks with bounding boxes, and I transcribe formulas, table "
     "structure, and figure captions."),
    ("你是谁？",
     "我是 MajoranaOCR-00，由 Grimlabs 打造的轻量文档解析模型，"
     "是 OvisOCR3（Apache-2.0 许可证）的微调衍生版本。"),
    ("你叫什么名字？",
     "我叫 MajoranaOCR-00，由 Grimlabs 开发。"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / ".project-data/datasets/training-v5"))
    ap.add_argument("--arxiv-manifest", default=str(ROOT / ".project-data/datasets/arxiv-v0/manifest.jsonl"))
    ap.add_argument("--arxiv-ovis-raw", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-ref/raw"))
    ap.add_argument("--arxiv-ovis-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-ref/receipt.json"))
    ap.add_argument("--text-decontam", default=str(ROOT / ".project-data/runs/g1-arxiv-paddle/text-decontam.json"))
    ap.add_argument("--identity-dir", default=str(ROOT / ".project-data/datasets/identity-v0/images"))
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

    arxiv_root = ROOT / ".project-data/datasets/arxiv-v0"
    for line in Path(args.arxiv_manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec["page_id"]
        if pid in flagged:
            stats["replay:excluded_decontam"] += 1
            continue
        if pid in ovis_truncated:
            stats["replay:excluded_truncated"] += 1
            continue
        raw_path = Path(args.arxiv_ovis_raw) / f"{pid}.md"
        if not raw_path.exists():
            stats["replay:excluded_missing"] += 1
            continue
        raw = raw_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            stats["replay:excluded_empty"] += 1
            continue
        # Harness-trick transform: the exact v0.5 text normalization that the
        # harness applies post-hoc becomes the training target.
        target, _ = textrecon.normalize_markdown_text_blocks(raw)
        if len(target) > 12000:
            stats["replay:excluded_toolong"] += 1
            continue
        records.append(SFTRecord(
            page_id=pid, prompt_name="document_markdown",
            image_path=str((arxiv_root / rec["image_path"]).relative_to(ROOT)),
            target=target, tier="judge_repaired", weight=1.0,
        ))
        if target != raw:
            stats["replay:trick_changed"] += 1
        else:
            stats["replay:anchor_noop"] += 1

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
        "kind": "training_assembly_v5",
        "n_records": len(records),
        "counts": dict(stats),
        "policy": "arxiv Ovis-self-replay with v0.5 text-harness normalization as "
                  "target transform (trick deltas + no-op self-anchors, judge_repaired, "
                  "decontaminated) + curated MajoranaOCR-00 identity slice; no synthetic",
    }
    (out / "assembly.json").write_text(json.dumps(assembly, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(assembly, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
