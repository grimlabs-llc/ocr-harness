"""Run a MajoranaOCR candidate (or the OvisOCR3 base) over OmniDocBench pages
with vLLM, writing per-page Markdown predictions + a timing receipt.

Protocol is frozen from the OvisOCR3 README inference recipe: temperature 0,
enable_thinking=False, min_pixels 448^2, max_pixels 2880^2, max_tokens 16384.
Raw outputs are kept in `raw/`; `predictions/` holds the README-standard
postprocessing (strip, filter image-tag blocks, repeated-tail cleanup) that
the official scorer consumes. Figures: img-tag boxes stay in raw output;
the cropper (`majorana_ocr.figures.crop_figures`) regenerates crops on demand.

Usage (via launcher, venv python has vLLM):
  ./run.sh .venv/bin/python scripts/infer_pages.py --smoke
  ./run.sh .venv/bin/python scripts/infer_pages.py --out runs/g0-baseline
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_MODEL = ROOT / ".project-data" / "models" / "OvisOCR3-5836ee09"
DEFAULT_GT = ROOT / ".project-data" / "datasets" / "omnidocbench" / "OmniDocBench.json"
DEFAULT_IMAGES = ROOT / ".project-data" / "datasets" / "omnidocbench" / "images"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def select_pages(gt: list[dict], smoke: bool, max_pages: int | None) -> list[dict]:
    """Deterministic page selection. --smoke: stratified tiny slice."""
    if max_pages:
        return gt[:max_pages]
    if not smoke:
        return gt
    quotas = [  # (predicate, n)
        (lambda a: a.get("subset") == "equation_hard", 2),
        (lambda a: a.get("subset") == "table_hard", 2),
        (lambda a: a.get("subset") == "layout_hard", 2),
        (lambda a: a.get("language") == "english", 2),
        (lambda a: a.get("language") == "simplified_chinese", 2),
        (lambda a: a.get("language") == "en_ch_mixed", 1),
    ]
    chosen: list[dict] = []
    used: set[str] = set()
    for pred, n in quotas:
        got = 0
        for page in gt:
            if got >= n:
                break
            stem = Path(page["page_info"]["image_path"]).stem
            if stem in used:
                continue
            if pred(page["page_info"].get("page_attribute") or {}):
                chosen.append(page)
                used.add(stem)
                got += 1
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--gt-json", default=str(DEFAULT_GT))
    ap.add_argument("--images-dir", default=str(DEFAULT_IMAGES))
    ap.add_argument("--out", required=True, help="output run directory")
    ap.add_argument("--prompt", default="document_markdown")
    ap.add_argument("--smoke", action="store_true", help="stratified 11-page slice")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--max-pixels", type=int, default=2880 * 2880)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk-size", type=int, default=25,
                    help="pages per generate() call; outputs written per chunk (resumable)")
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192,
                    help="scheduler token budget per step; lower it if the vision "
                         "encoder OOMs at 2880^2 on 12GB (see engine2.log)")
    args = ap.parse_args()

    from PIL import Image
    from vllm import LLM, SamplingParams

    from majorana_ocr.figures import clean_truncated_repeats, filter_image_blocks

    model_dir = Path(args.model)
    prompt_path = ROOT / "prompts" / f"{args.prompt}.txt"
    prompt_text = prompt_path.read_text(encoding="utf-8")

    gt = json.loads(Path(args.gt_json).read_text(encoding="utf-8"))
    pages = select_pages(gt, args.smoke, args.max_pages)
    print(f"selected {len(pages)} pages")

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    llm_kwargs = dict(
        model=str(model_dir),
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        limit_mm_per_prompt={"image": 2},
        seed=args.seed,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )
    try:
        llm = LLM(gdn_prefill_backend="triton", **llm_kwargs)
    except TypeError:
        llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        max_tokens=args.max_tokens, temperature=0.0, seed=args.seed
    )

    def build_request(page: dict) -> tuple[str, dict]:
        rel = page["page_info"]["image_path"]
        stem = Path(rel).stem
        img = Image.open(Path(args.images_dir) / rel).convert("RGB")
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return stem, {
            "prompt": prompt,
            "multi_modal_data": {"image": [img]},
            "mm_processor_kwargs": {
                "images_kwargs": {
                    "min_pixels": 448 * 448,
                    "max_pixels": args.max_pixels,
                }
            },
        }

    # Resumable: pages whose cleaned prediction already exists are skipped
    # (their records are reconstructed from the raw file's presence only;
    # token counts for skipped pages are re-derived as None in the receipt).
    pending: list[dict] = []
    skipped: list[str] = []
    for page in pages:
        stem = Path(page["page_info"]["image_path"]).stem
        if (out / "predictions" / f"{stem}.md").exists():
            skipped.append(stem)
        else:
            pending.append(page)
    if skipped:
        print(f"resuming: skipping {len(skipped)} existing predictions")

    finish_reasons: Counter[str] = Counter()
    total_out_tokens = 0
    records: list[dict] = [
        {"page_id": s, "finish_reason": "skipped_existing", "n_output_tokens": None}
        for s in skipped
    ]
    t0 = time.time()
    for start in range(0, len(pending), args.chunk_size):
        chunk = pending[start:start + args.chunk_size]
        stems: list[str] = []
        requests = []
        for page in chunk:
            stem, req = build_request(page)
            stems.append(stem)
            requests.append(req)
        outputs = llm.generate(requests, sampling)
        for stem, output in zip(stems, outputs):
            text = output.outputs[0].text
            finish = output.outputs[0].finish_reason or "unknown"
            finish_reasons[finish] += 1
            total_out_tokens += len(output.outputs[0].token_ids)
            (out / "raw" / f"{stem}.md").write_text(text, encoding="utf-8")
            cleaned = clean_truncated_repeats(filter_image_blocks(text.strip()))
            (out / "predictions" / f"{stem}.md").write_text(cleaned, encoding="utf-8")
            records.append(
                {
                    "page_id": stem,
                    "finish_reason": finish,
                    "n_output_tokens": len(output.outputs[0].token_ids),
                }
            )
        done = start + len(chunk)
        print(f"chunk done: {done}/{len(pending)} pages, "
              f"{time.time() - t0:.1f}s elapsed", flush=True)
    wall_s = time.time() - t0

    import torch
    import vllm

    receipt = {
        "kind": "inference_run",
        "model_dir": str(model_dir),
        "prompt": args.prompt,
        "prompt_sha256": sha256_file(prompt_path),
        "max_pixels": args.max_pixels,
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "enable_thinking": False,
        "n_pages": len(pages),
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "chunk_size": args.chunk_size,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "seed": args.seed,
        "n_generated_this_run": len(pending),
        "n_skipped_existing": len(skipped),
        "wall_s": round(wall_s, 3),
        "pages_per_s": round(len(pending) / wall_s, 4) if wall_s > 0 and pending else None,
        "total_output_tokens": total_out_tokens,
        "mean_output_tokens_per_page": (
            round(total_out_tokens / len(pending), 1) if pending else None
        ),
        "finish_reasons": dict(finish_reasons),
        "versions": {"vllm": vllm.__version__, "torch": torch.__version__},
        "pages": records,
    }
    (out / "receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: receipt[k] for k in (
        "n_pages", "wall_s", "pages_per_s", "total_output_tokens",
        "mean_output_tokens_per_page", "finish_reasons",
    )}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
