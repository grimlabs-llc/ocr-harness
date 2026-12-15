"""Build the page-level labeling manifest from the arXiv ledger + run the
image side of decontamination (sha256 + dHash vs OmniDocBench index).

Flagged pages are excluded from the manifest and listed in the output
receipt. Text-side decontamination runs later, once teacher labels exist
(candidate text = teacher output vs benchmark GT shingles).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from majorana_ocr.decontam import BenchmarkIndex  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", default=str(ROOT / ".project-data/datasets/arxiv-v0/ledger.jsonl"))
    ap.add_argument("--root", default=str(ROOT / ".project-data/datasets/arxiv-v0"))
    ap.add_argument("--index", default=str(ROOT / ".project-data/datasets/decontam-omnidocbench.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.root)
    idx = BenchmarkIndex.load(args.index)
    records = [json.loads(l) for l in Path(args.ledger).read_text().splitlines() if l.strip()]

    manifest: list[dict] = []
    excluded: list[dict] = []
    for rec in records:
        pages_dir = root / rec["pages_dir"]
        for png in sorted(pages_dir.glob("page-*.png")):
            page_no = int(png.stem.split("-")[-1])
            page_id = f"{rec['arxiv_id']}-p{page_no:04d}"
            rel = str(png.relative_to(root))
            check = idx.check(image_path=png)
            entry = {
                "page_id": page_id,
                "image_path": rel,
                "arxiv_id": rec["arxiv_id"],
                "slice": "arxiv",
                "lang": "en",
                "categories": rec["categories"],
                "license": rec["license"],
                "decontam_image": check,
            }
            if check["contaminated"]:
                excluded.append(entry)
            else:
                manifest.append(entry)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    receipt = {
        "kind": "arxiv_manifest_build",
        "papers": len(records),
        "pages_total": len(manifest) + len(excluded),
        "pages_in_manifest": len(manifest),
        "pages_excluded_image_decontam": len(excluded),
        "excluded": excluded,
        "licenses": {},
    }
    from collections import Counter
    receipt["licenses"] = dict(Counter(r["license"] or "(none recorded)" for r in records))
    (out.with_suffix(".receipt.json")).write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("papers", "pages_total", "pages_in_manifest", "pages_excluded_image_decontam")}, indent=2))
    print("licenses:", receipt["licenses"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
