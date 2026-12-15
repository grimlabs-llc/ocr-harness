"""Package MajoranaOCR-00 FP8: per-tensor E4M3 weights, HF fp8 format.

Reproduces the vLLM online-fp8 recipe as a portable checkpoint:
  * every nn.Linear except the tied lm_head (and the embedding itself)
    is converted to float8_e4m3fn with a per-tensor weight scale
    (amax / 448 clamped away from zero);
  * activations stay dynamic (scales computed at runtime by the engine);
  * config.json gains the standard HF fp8 quantization_config so vLLM
    auto-detects the format ("quant_method": "fp8").

Run under the HOST interpreter (/usr/bin/python3) — its transformers knows
the qwen3_5 architecture. Output is a complete HF model dir.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText

FP8_MAX = 448.0  # float8_e4m3fn finite max


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="bf16 model dir")
    ap.add_argument("--out", required=True, help="output FP8 model dir")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = AutoModelForImageTextToText.from_pretrained(
        src, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    model.eval()

    quantized, skipped, scales = 0, [], {}
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "lm_head" in name:  # tied to the embedding — keep bf16
            skipped.append(name)
            continue
        w = mod.weight.data
        # per-tensor scale: the only serialized-fp8 layout this vLLM
        # version accepts (shape-[1] weight_scale; per-channel asserts on
        # merged-column loads)
        amax = w.abs().amax().float().clamp(min=1e-12)
        scale = (amax / FP8_MAX).to(torch.float32).reshape(1)
        w_q = (w.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        mod.weight.data = w_q
        mod.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
        scales[name] = [round(float(v), 6) for v in scale.flatten().tolist()[:4]]
        quantized += 1

    # transformers>=5 refuses to save generation configs with temperature=0
    # and do_sample unset — sanitize to greedy-explicit (as merge_adapter.py).
    gc = model.generation_config
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None

    cfg = model.config
    cfg.quantization_config = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_block_size": None,
        "modules_to_not_convert": ["lm_head"],
    }
    cfg._name_or_path = "MajoranaOCR-00-FP8"
    model.config.save_pretrained(out)

    model.save_pretrained(out, safe_serialization=True)
    print(f"quantized Linears: {quantized}, skipped: {skipped}")

    # tokenizer/processor files from the source dir (unchanged by quantization)
    for f in (
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "preprocessor_config.json", "processor_config.json",
        "video_preprocessor_config.json", "chat_template.jinja",
        "generation_config.json",
    ):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    for extra in ("prompts",):
        if (src / extra).exists():
            shutil.copytree(src / extra, out / extra, dirs_exist_ok=True)

    receipt = {
        "kind": "fp8_package",
        "src": str(src),
        "out": str(out),
        "quantized_linear": quantized,
        "skipped": skipped,
        "scheme": "per-tensor weight E4M3, dynamic activations (HF fp8 format)",
        "scale_samples": {k: v for k, v in list(scales.items())[:3]},
    }
    (out / "PACKAGING_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k: v for k, v in receipt.items() if k != "scale_range"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
