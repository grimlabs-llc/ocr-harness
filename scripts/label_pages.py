"""Generic page labeler: run any local VLM over a page manifest with vLLM
(or transformers fallback) and write per-page raw Markdown + a receipt.

Manifest: JSONL with {page_id, image_path} (image_path relative to
--images-root unless absolute). Used for teacher labeling in G1:
  PaddleOCR-VL:  --prompt "OCR:" --max-pixels 1003520
  OvisOCR3 ref:  --prompt-file prompts/document_markdown.txt --enable-thinking
                 --max-pixels 8294400
Chunked + resumable for vLLM (skips pages whose raw output exists).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def load_manifest(path: Path, images_root: Path, limit: int | None, slice_name: str | None):
    pages = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if slice_name and rec.get("slice") != slice_name:
            continue
        p = Path(rec["image_path"])
        pages.append((rec["page_id"], p if p.is_absolute() else images_root / p))
    return pages[:limit] if limit else pages


def make_prompt(tokenizer, prompt_text: str, enable_thinking: bool) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if enable_thinking:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}],
            **kwargs,
        )
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}],
            **kwargs,
        )


def run_vllm(args, pages, prompt_text, out: Path):
    from PIL import Image
    from vllm import LLM, SamplingParams

    llm_kwargs = dict(
        model=str(Path(args.model_dir)),
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 2},
        seed=args.seed,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        trust_remote_code=args.trust_remote_code,
    )
    if args.max_model_len:
        llm_kwargs["max_model_len"] = args.max_model_len
    if getattr(args, "quantization", None):
        llm_kwargs["quantization"] = args.quantization
    if getattr(args, "kv_cache_dtype", None):
        llm_kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if getattr(args, "spec_config", None):
        llm_kwargs["speculative_config"] = json.loads(args.spec_config)
    try:
        llm = LLM(gdn_prefill_backend="triton", **llm_kwargs)
    except TypeError:
        llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
                              repetition_penalty=args.repetition_penalty)

    pending = [(pid, p) for pid, p in pages if not (out / "raw" / f"{pid}.md").exists()]
    print(f"vllm: {len(pending)} pending of {len(pages)}", flush=True)
    records, finish_reasons = [], Counter()
    total_tokens = 0
    t0 = time.time()
    for start in range(0, len(pending), args.chunk_size):
        chunk = pending[start:start + args.chunk_size]
        reqs, stems = [], []
        for pid, p in chunk:
            img = Image.open(p).convert("RGB")
            reqs.append({
                "prompt": make_prompt(tokenizer, prompt_text, args.enable_thinking),
                "multi_modal_data": {"image": [img]},
                "mm_processor_kwargs": {"images_kwargs": {"min_pixels": args.min_pixels, "max_pixels": args.max_pixels}},
            })
            stems.append(pid)
        outputs = llm.generate(reqs, sampling)
        for pid, o in zip(stems, outputs):
            text = o.outputs[0].text
            (out / "raw" / f"{pid}.md").write_text(text, encoding="utf-8")
            finish_reasons[o.outputs[0].finish_reason or "unknown"] += 1
            total_tokens += len(o.outputs[0].token_ids)
            records.append({"page_id": pid, "finish_reason": o.outputs[0].finish_reason,
                            "n_output_tokens": len(o.outputs[0].token_ids)})
        print(f"chunk done {start + len(chunk)}/{len(pending)} {time.time() - t0:.0f}s", flush=True)
    return records, finish_reasons, total_tokens, time.time() - t0


def run_transformers(args, pages, prompt_text, out: Path):
    if args.device == "cpu":
        # Keep CPU runs strictly CPU-only even when a GPU is present.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "cpu":
        # fla's Triton kernels crash on CPU tensors; blocking the import forces
        # transformers onto the pure-PyTorch GDN fallbacks.
        sys.modules["fla"] = None
        sys.modules["fla.ops"] = None
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        dtype_name = args.dtype if args.dtype != "auto" else "float32"
    else:
        dtype_name = args.dtype if args.dtype != "auto" else "bfloat16"
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_name]
    model_kwargs = dict(dtype=dtype, attn_implementation="sdpa",
                        trust_remote_code=args.trust_remote_code)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model_dir, **model_kwargs)
    except TypeError:
        model_kwargs.pop("dtype", None)
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_dir, torch_dtype=dtype, attn_implementation="sdpa",
            trust_remote_code=args.trust_remote_code,
        )
    model = model.to(device).eval()
    processor = AutoProcessor.from_pretrained(
        args.model_dir, trust_remote_code=args.trust_remote_code
    )
    records, finish_reasons = [], Counter()
    total_tokens = 0
    t0 = time.time()
    pending = [(pid, p) for pid, p in pages if not (out / "raw" / f"{pid}.md").exists()]
    print(f"transformers: {len(pending)} pending of {len(pages)} device={device} dtype={dtype_name} threads={args.threads}", flush=True)
    for pid, p in pending:
        img = Image.open(p).convert("RGB")
        prompt = make_prompt(processor, prompt_text, args.enable_thinking)
        inputs = processor(
            text=prompt, images=[img], return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels}},
        ).to(device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_tokens,
                                 do_sample=args.temperature > 0,
                                 temperature=args.temperature if args.temperature > 0 else None,
                                 repetition_penalty=args.repetition_penalty)
        new_tokens = gen[0][inputs["input_ids"].shape[-1]:]
        text = processor.decode(new_tokens, skip_special_tokens=True)
        (out / "raw" / f"{pid}.md").write_text(text, encoding="utf-8")
        finish = "length" if len(new_tokens) >= args.max_tokens else "stop"
        finish_reasons[finish] += 1
        total_tokens += len(new_tokens)
        records.append({"page_id": pid, "finish_reason": finish, "n_output_tokens": len(new_tokens)})
        step = 1 if device == "cpu" else 25
        if len(records) % step == 0:
            print(f"{len(records)}/{len(pending)} {time.time() - t0:.0f}s page={pid} toks={len(new_tokens)}", flush=True)
    return records, finish_reasons, total_tokens, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="OCR:")
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--engine", choices=["vllm", "transformers"], default="vllm")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="pass enable_thinking=False to chat template (Qwen3.5-style)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--slice", default=None)
    ap.add_argument("--min-pixels", type=int, default=448 * 448)
    ap.add_argument("--max-pixels", type=int, default=1003520)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="guards against repetition loops to max_tokens on dense pages (TeleOCR official sampling uses presence_penalty=1.0)")
    ap.add_argument("--chunk-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--quantization", default=None,
                    help="vLLM quantization method (e.g. fp8 for Ada W8A8 dynamic)")
    ap.add_argument("--kv-cache-dtype", default=None,
                    help="vLLM kv cache dtype (e.g. fp8_e4m3)")
    ap.add_argument("--spec-config", default=None,
                    help="vLLM speculative_config JSON (e.g. ngram prompt-lookup)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads for --engine transformers")
    args = ap.parse_args()

    prompt_text = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    pages = load_manifest(Path(args.manifest), Path(args.images_root), args.limit, args.slice)
    print(f"pages selected: {len(pages)}")

    if args.engine == "vllm":
        records, finish_reasons, total_tokens, wall = run_vllm(args, pages, prompt_text, out)
    else:
        records, finish_reasons, total_tokens, wall = run_transformers(args, pages, prompt_text, out)

    receipt = {
        "kind": "label_run",
        "engine": args.engine,
        "device": args.device,
        "dtype": args.dtype,
        "threads": args.threads,
        "model_dir": str(Path(args.model_dir).resolve()),
        "prompt_sha256": sha256_text(prompt_text),
        "prompt_preview": prompt_text[:80],
        "enable_thinking_flag": args.enable_thinking,
        "trust_remote_code": args.trust_remote_code,
        "max_pixels": args.max_pixels,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "temperature": args.temperature,
        "repetition_penalty": args.repetition_penalty,
        "n_pages_selected": len(pages),
        "n_labeled_this_run": len(records),
        "wall_s": round(wall, 3),
        "total_output_tokens": total_tokens,
        "finish_reasons": dict(finish_reasons),
        "pages": records,
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: receipt[k] for k in ("engine", "n_pages_selected", "n_labeled_this_run", "wall_s", "total_output_tokens", "finish_reasons")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
