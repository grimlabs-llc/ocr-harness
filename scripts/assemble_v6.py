"""Assemble training v6: harness-trick replay + structured S2 anchors + identity.

v5 lesson: the markdown-trick + identity mix made the
model better RAW (+0.20) but the LM-only LoRA — never trained on
``document_structured`` — drifted the S2 pass into over-splitting formula
slots (372 vs base 273), which broke the harness's tuned splice gates
(-0.374 composition gap).  v6 therefore anchors S2 with base OvisOCR3's own
``document_structured`` outputs on the same decontaminated arXiv pool
(pure self-anchor: targets are the base's distribution the harness gates
were tuned against), keeps the v5 markdown trick records, and expands the
identity slice with additional name-question variants (the one v5 template
that did not fully take).

No synthetic data. Benchmark pages are excluded by the same decontam +
image-similarity pipeline as v4/v5.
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
    ("Tell me your name.",
     "My name is MajoranaOCR-00, a Grimlabs document-parsing model "
     "fine-tuned from OvisOCR3 (Apache-2.0)."),
    ("What are you called?",
     "I am called MajoranaOCR-00 — a compact OCR and document-understanding "
     "model from Grimlabs, derived from OvisOCR3."),
    ("Which model are you?",
     "I am MajoranaOCR-00, a document-parsing model by Grimlabs, "
     "fine-tuned from OvisOCR3."),
    ("Who created you?",
     "I was created by Grimlabs. My base is OvisOCR3 (Apache-2.0); I am "
     "its fine-tuned derivative, MajoranaOCR-00."),
    ("Introduce yourself.",
     "I am MajoranaOCR-00, a compact vision-language OCR model from "
     "Grimlabs. I convert document images into markdown, structured "
     "blocks, LaTeX formulas, and HTML tables. I am fine-tuned from "
     "OvisOCR3 and released under Apache-2.0."),
    ("What can you do?",
     "I parse document images into full-page markdown and structured "
     "blocks with bounding boxes, and I transcribe formulas, table "
     "structure, and figure captions."),
    ("你是谁？",
     "我是 MajoranaOCR-00，由 Grimlabs 打造的轻量文档解析模型，"
     "是 OvisOCR3（Apache-2.0 许可证）的微调衍生版本。"),
    ("你叫什么名字？",
     "我叫 MajoranaOCR-00，由 Grimlabs 开发。"),
    ("怎么称呼你？",
     "你可以叫我 MajoranaOCR-00，这是 Grimlabs 基于 OvisOCR3 微调得到的文档解析模型。"),
    ("请介绍一下你自己。",
     "我是 MajoranaOCR-00，一个来自 Grimlabs 的轻量视觉语言 OCR 模型。"
     "我可以将文档图像转换为 Markdown、结构化区块、LaTeX 公式和 HTML 表格。"
     "我是 OvisOCR3 的微调版本，遵循 Apache-2.0 许可证。"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / ".project-data/datasets/training-v6"))
    ap.add_argument("--arxiv-manifest", default=str(ROOT / ".project-data/datasets/arxiv-v0/manifest.jsonl"))
    ap.add_argument("--arxiv-ovis-raw", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-ref/raw"))
    ap.add_argument("--arxiv-ovis-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-ref/receipt.json"))
    ap.add_argument("--arxiv-struct-raw", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/raw"))
    ap.add_argument("--arxiv-struct-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/receipt.json"))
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

    arxiv_root = ROOT / ".project-data/datasets/arxiv-v0"

    def img_rel(rec: dict) -> str:
        return str((arxiv_root / rec["image_path"]).relative_to(ROOT))

    # ---- 1. markdown trick replay (identical to v5) ----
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
            image_path=img_rel(rec), target=target,
            tier="judge_repaired", weight=1.0,
        ))
        stats["md:trick_changed" if target != raw else "md:anchor_noop"] += 1

    # ---- 2. structured S2 anchors (base self-outputs, no transform) ----
    for line in Path(args.arxiv_manifest).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec["page_id"]
        if pid in flagged:
            stats["struct:excluded_decontam"] += 1
            continue
        if pid in struct_truncated:
            stats["struct:excluded_truncated"] += 1
            continue
        raw_path = Path(args.arxiv_struct_raw) / f"{pid}.md"
        if not raw_path.exists():
            stats["struct:excluded_missing"] += 1
            continue
        target = raw_path.read_text(encoding="utf-8", errors="replace").strip()
        if not target:
            stats["struct:excluded_empty"] += 1
            continue
        if len(target) > args.max_struct_chars:
            stats["struct:excluded_toolong"] += 1
            continue
        records.append(SFTRecord(
            page_id=f"{pid}__struct", prompt_name="document_structured",
            image_path=img_rel(rec), target=target,
            tier="judge_repaired", weight=1.0,
        ))
        stats["struct:anchor"] += 1

    # ---- 3. identity slice (expanded name variants) ----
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
        "kind": "training_assembly_v6",
        "n_records": len(records),
        "counts": dict(stats),
        "policy": "v5 markdown trick replay (v0.5 textrecon transform) + base "
                  "document_structured self-anchors on the same decontaminated "
                  "arXiv pool (S2 drift fix) + expanded identity slice; no synthetic",
    }
    (out / "assembly.json").write_text(json.dumps(assembly, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(assembly, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
