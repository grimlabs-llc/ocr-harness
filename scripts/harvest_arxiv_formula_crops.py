"""Harvest display-formula crops from arXiv pages using BASE structured outputs.

Phase 4 crop-voice anchoring (g4-main-v6/RECEIPT-V6.md): the harness's
formula clusters have three voices — S1 markdown, S2 structured, and the
crop-view (`formula_recognition`) outputs.  v6 anchored S1/S2 but not the
crop voice, and the composition CDM gap persisted.  This script renders the
same crops the harness would (identical geometry: pad 6%/16%, 8px white
border, upscale-to-1200) from BASE structured outputs over the decontaminated
arXiv pool, producing a manifest for a base-model self-labeling pass.

Output: crops dir + manifest jsonl ({page_id, image_path}).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageOps  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from harness_run import crop_element  # noqa: E402  (harness-exact geometry)
from majorana_ocr import blocks  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--struct-raw", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/raw"))
    ap.add_argument("--struct-receipt", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/receipt.json"))
    ap.add_argument("--images-root", default=str(ROOT / ".project-data/datasets/arxiv-v0"))
    ap.add_argument("--arxiv-manifest", default=str(ROOT / ".project-data/datasets/arxiv-v0/manifest.jsonl"))
    ap.add_argument("--text-decontam", default=str(ROOT / ".project-data/runs/g1-arxiv-paddle/text-decontam.json"))
    ap.add_argument("--out", default=str(ROOT / ".project-data/runs/g1-arxiv-ovis-struct-ref/formula-crops"))
    ap.add_argument("--max-per-page", type=int, default=8)
    args = ap.parse_args()

    flagged: set[str] = set()
    td = Path(args.text_decontam)
    if td.exists():
        flagged = {f["page_id"] for f in json.loads(td.read_text(encoding="utf-8")).get("flagged", [])}
    srp = Path(args.struct_receipt)
    truncated: set[str] = set()
    if srp.exists():
        srec = json.loads(srp.read_text(encoding="utf-8"))
        truncated = {p["page_id"] for p in srec.get("pages", []) if p.get("finish_reason") == "length"}

    images: dict[str, str] = {}
    for line in Path(args.arxiv_manifest).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            images[rec["page_id"]] = rec["image_path"]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    stats = {"pages": 0, "crops": 0, "skipped_badbbox": 0, "skipped_page": 0}
    current_img: Image.Image | None = None
    current_pid = None

    for pid in sorted(images):
        if pid in flagged or pid in truncated:
            stats["skipped_page"] += 1
            continue
        raw_path = Path(args.struct_raw) / f"{pid}.md"
        if not raw_path.exists():
            continue
        try:
            els = blocks.parse_structured_output(raw_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            stats["skipped_page"] += 1
            continue
        formulas = [
            e for e in els
            if str(e.get("category")) == "display_formula" and e.get("bbox")
        ][: args.max_per_page]
        if not formulas:
            continue
        img_path = Path(args.images_root) / images[pid]
        if current_pid != pid or current_img is None:
            current_img = Image.open(img_path).convert("RGB")
            current_pid = pid
        stats["pages"] += 1
        for k, e in enumerate(formulas):
            dest = out / f"{pid}__f{k}.png"
            try:
                crop = crop_element(
                    current_img, [int(v) for v in e["bbox"]],
                    upscale_to=1200, pad_frac=0.06, pad_y_frac=0.16,
                )
            except Exception:
                stats["skipped_badbbox"] += 1
                continue
            if crop is None:
                stats["skipped_badbbox"] += 1
                continue
            crop.save(dest)
            rows.append({"page_id": f"{pid}__f{k}", "image_path": str(dest.resolve())})
            stats["crops"] += 1

    manifest = out / "manifest.jsonl"
    with open(manifest, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats["manifest"] = str(manifest)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
