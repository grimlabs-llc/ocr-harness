"""Merge a LoRA adapter into the base model -> standalone candidate dir.

Output dir is a complete HF model (config, safetensors, tokenizer,
processor, generation config, prompts symlink/copy noted in receipt) loadable
by transformers and vLLM exactly like OvisOCR3.

Usage: ./run.sh /usr/bin/python3 scripts/merge_adapter.py \
  --adapter .project-data/runs/g4-main-v1/final-adapter \
  --out .project-data/models/MajoranaOCR-00-candidate-v1
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default=str(ROOT / ".project-data/models/OvisOCR3-5836ee09"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = AutoModelForImageTextToText.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, args.adapter)
    model = model.merge_and_unload()
    # Base generation_config ships temperature=0.0 with do_sample unset,
    # which transformers>=5 rejects on save. Sanitize to greedy-explicit.
    gc = model.generation_config
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    model.save_pretrained(out, safe_serialization=True)
    processor = AutoProcessor.from_pretrained(args.base)
    processor.save_pretrained(out)
    # Overwrite tokenizer/processor/config files with the BASE versions:
    # transformers 5.19 writes tokenizer_class Qwen3_5Tokenizer (unknown to
    # the vLLM venv's transformers 4.57.6) and processor_config.json naming;
    # the base files are the proven serving contract and LoRA merging does
    # not change tokenizer/architecture.
    for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                  "merges.txt", "special_tokens_map.json", "added_tokens.json",
                  "preprocessor_config.json", "video_preprocessor_config.json",
                  "generation_config.json", "config.json"):
        src = Path(args.base) / fname
        if src.exists():
            shutil.copy2(src, out / fname)
    # prompts dir (serving contract) + generation config from base
    src_prompts = Path(args.base) / "prompts"
    if src_prompts.exists():
        shutil.copytree(src_prompts, out / "prompts", dirs_exist_ok=True)
    for extra in ("generation_config.json", "chat_template.jinja"):
        src = Path(args.base) / extra
        if src.exists() and not (out / extra).exists():
            shutil.copy2(src, out / extra)
    # merged weights hash for the receipt (streaming, safetensors may shard)
    import hashlib
    hashes = {}
    for f in sorted(out.glob("*.safetensors")):
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        hashes[f.name] = {"sha256": h.hexdigest(), "bytes": f.stat().st_size}
    receipt = {
        "kind": "merged_candidate",
        "base": args.base,
        "adapter": str(Path(args.adapter).resolve()),
        "out": str(out.resolve()),
        "weights": hashes,
        "note": "Apache-2.0 derivative of ATH-MaaS/OvisOCR3 (Qwen3.5-0.8B base); keep upstream LICENSE notice in release.",
    }
    (out / "MERGE_RECEIPT.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
