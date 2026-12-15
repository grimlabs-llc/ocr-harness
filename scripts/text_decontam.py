"""Text-side decontamination: candidate page text (teacher output) vs the
benchmark shingle index. Pages hitting the per-page multi-shingle rule are
excluded from training regardless of image-hash result.

Usage: ./run.sh python3 scripts/text_decontam.py \
  --manifest <manifest.jsonl> --pred-dir <raw predictions dir> \
  --index <decontam index.json> --out <receipt.json>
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
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--index", default=str(ROOT / ".project-data/datasets/decontam-omnidocbench.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    idx = BenchmarkIndex.load(args.index)
    pred_dir = Path(args.pred_dir)
    rows = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    flagged, clean = [], 0
    for rec in rows:
        pred_path = pred_dir / f"{rec['page_id']}.md"
        if not pred_path.exists():
            continue
        text = pred_path.read_text(encoding="utf-8")
        result = idx.check(text=text)
        if result["contaminated"]:
            flagged.append({"page_id": rec["page_id"], "reasons": result["reasons"]})
        else:
            clean += 1
    receipt = {
        "kind": "text_decontam_sweep",
        "pages_checked": clean + len(flagged),
        "pages_clean": clean,
        "pages_flagged": len(flagged),
        "flagged": flagged,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("pages_checked", "pages_clean", "pages_flagged")}, indent=2))
    for f in flagged[:10]:
        print("FLAGGED", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
