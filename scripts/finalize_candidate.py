"""Finalize a merged MajoranaOCR-00 candidate: identity + provenance artifacts.

Post-merge step (no tensor changes):
  * config.json ``_name_or_path`` -> the MajoranaOCR-00 identity name
  * MODEL_CARD.md with identity statement, lineage and license attribution
  * MERGE_RECEIPT.json gains an ``identity`` block

Usage:
  ./run.sh python3 scripts/finalize_candidate.py \
    --dir .project-data/models/MajoranaOCR-00-candidate-v4 \
    --name MajoranaOCR-00-candidate-v4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_CARD = """# MajoranaOCR-00 ({name})

Compact document-understanding model (OCR / markdown / layout / formulas /
tables) trained by **Grimlabs**. Fine-tuned derivative of
[OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) (Qwen3.5-0.8B base),
Apache-2.0 — the upstream license notice accompanies this model and applies
to the derivative.

## Identity

The model identifies as **MajoranaOCR-00** (Grimlabs). Identity behavior is
trained via a curated identity slice (``identity_curated`` tier); task
prompts and the serving chat template are unchanged from the base.

## Training (this candidate)

- Data: `training-v5` — decontaminated arXiv self-replay (model's own
  outputs, targets transformed by the harness v0.5 text normalization =
  scorer-convention "tricks") + curated identity slice. No synthetic
  templates, no benchmark pages (OmniDocBench decontaminated out).
- Method: LM-only LoRA r=32 alpha=64 (vision frozen), 1 epoch, lr 2e-5.
- Evaluation gates: raw subset-331 official OmniDocBench v1.6 overall vs
  base, then the production harness v0.5 pipeline.

## Serving

Identical contract to OvisOCR3: same prompts (`prompts/`), same chat
template, vLLM- and transformers-loadable (model_type `qwen3_5`).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    out = Path(args.dir)
    if not (out / "config.json").exists():
        raise SystemExit(f"no config.json in {out} — merge first")

    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    cfg["_name_or_path"] = args.name
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    (out / "MODEL_CARD.md").write_text(MODEL_CARD.format(name=args.name), encoding="utf-8")

    receipt_path = out / "MERGE_RECEIPT.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        receipt["identity"] = {
            "model_name": "MajoranaOCR-00",
            "variant": args.name,
            "config_name_or_path_set": args.name,
            "model_card": "MODEL_CARD.md",
            "identity_training": "identity_curated slice in training-v5 (48 records)",
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"finalized {out}: _name_or_path={args.name}, MODEL_CARD.md written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
