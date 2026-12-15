"""LoRA SFT for MajoranaOCR-00 on the assembled v0/v1 record mix.

Hand-rolled loop (no TRL dependency): per-record processor tokenization with
prompt masking, bf16 frozen base + LoRA adapters (LM + vision projections),
gradient checkpointing, cosine schedule, adapter checkpoints, deterministic
hash-based holdout split (excluded from training, saved for eval).

Smoke:  --max-records 64 --epochs 1 --out .project-data/runs/g4-smoke
Main:   (defaults) full mix, 1 epoch, checkpoints per save-steps.

Merge adapter into a standalone candidate dir afterwards with
scripts/merge_adapter.py.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup  # noqa: E402

PROMPTS_DIR = ROOT / "prompts"


def is_holdout(page_id: str, frac: float) -> bool:
    if page_id.startswith("identity-"):
        return False  # identity slice: branding, always train (not a eval task)
    h = int(hashlib.sha256(page_id.encode()).hexdigest()[:8], 16)
    return (h % 1000) / 1000.0 < frac


class SFTDataset(Dataset):
    def __init__(self, records, processor, max_pixels, min_pixels):
        self.records = records
        self.processor = processor
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self._prompt_cache: dict[str, str] = {}
        self.eos_id = processor.tokenizer.eos_token_id

    def __len__(self):
        return len(self.records)

    def _prompt_text(self, prompt_name: str) -> str:
        if prompt_name not in self._prompt_cache:
            self._prompt_cache[prompt_name] = (PROMPTS_DIR / f"{prompt_name}.txt").read_text(encoding="utf-8")
        return self._prompt_cache[prompt_name]

    def __getitem__(self, idx):
        rec = self.records[idx]
        img = Image.open(ROOT / rec["image_path"]).convert("RGB")
        prompt_text = rec.get("prompt_text") or self._prompt_text(rec["prompt_name"])
        prompt_str = self.processor.apply_chat_template(
            [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inputs = self.processor(
            text=prompt_str, images=[img], return_tensors="pt",
            images_kwargs={"size": {"shortest_edge": self.min_pixels, "longest_edge": self.max_pixels}},
        )
        input_ids = inputs["input_ids"][0]
        prompt_len = input_ids.shape[0]
        target_ids = self.processor.tokenizer(
            rec["target"], add_special_tokens=False
        )["input_ids"] + [self.eos_id]
        full_ids = torch.cat([input_ids, torch.tensor(target_ids, dtype=torch.long)])
        labels = torch.full_like(full_ids, -100)
        labels[prompt_len:] = torch.tensor(target_ids, dtype=torch.long)
        mm_ids = inputs["mm_token_type_ids"][0]
        mm_full = torch.cat([mm_ids, torch.zeros(len(target_ids), dtype=torch.long)])
        out = {
            "input_ids": full_ids,
            "labels": labels,
            "mm_token_type_ids": mm_full,
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
        }
        return out


def collate(batch, pad_id: int):
    maxlen = max(len(b["input_ids"]) for b in batch)
    input_ids, labels, attn, mm_ids = [], [], [], []
    for b in batch:
        n = len(b["input_ids"])
        pad = maxlen - n
        input_ids.append(torch.cat([b["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([b["labels"], torch.full((pad,), -100, dtype=torch.long)]))
        attn.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
        mm_ids.append(torch.cat([b["mm_token_type_ids"], torch.zeros(pad, dtype=torch.long)]))
    out = {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attn),
        "mm_token_type_ids": torch.stack(mm_ids),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, help="sft.jsonl (canonical SFTRecord lines)")
    ap.add_argument("--model", default=str(ROOT / ".project-data/models/OvisOCR3-5836ee09"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--max-target-chars", type=int, default=12000,
                    help="char cap per target; structured-JSON mixes need 40k+")
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-pixels", type=int, default=2048 * 2048)
    ap.add_argument("--min-pixels", type=int, default=448 * 448)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = [json.loads(l) for l in Path(args.data).read_text(encoding="utf-8").splitlines() if l.strip()]
    # length pre-filter happens after tokenization; here filter absurd targets
    n_before = len(records)
    records = [r for r in records if len(r["target"]) <= args.max_target_chars]
    print(f"char-length filter: {len(records)}/{n_before} kept (<={args.max_target_chars} chars)", flush=True)
    train_recs, holdout_recs = [], []
    for r in records:
        (holdout_recs if is_holdout(r["page_id"], args.holdout_frac) else train_recs).append(r)
    if args.max_records:
        train_recs = train_recs[:args.max_records]
    print(f"train={len(train_recs)} holdout={len(holdout_recs)} (frac={args.holdout_frac})", flush=True)
    with open(out / "holdout.jsonl", "w", encoding="utf-8") as f:
        for r in holdout_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    processor = AutoProcessor.from_pretrained(args.model)
    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    from peft import LoraConfig, get_peft_model

    # LM-only LoRA: vision tower blocks are not gradient-checkpointed in
    # qwen3_5 modeling (measured: activations OOM at batch4/2048px on 12GB),
    # and frozen-vision activations need no storage. Vision adaptation is
    # deferred to the rental full-FT stage; base vision features are strong.
    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    for name, param in model.named_parameters():
        if ".visual." in name or "merger" in name:
            param.requires_grad = False
    model.print_trainable_parameters()
    # Required for gradient flow into LoRA through checkpointed frozen base.
    # Re-assert checkpointing on the wrapped model (peft re-wrapping can
    # drop the base model's GC flag).
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()  # REQUIRED: gradient checkpointing only engages in train mode (measured)

    dataset = SFTDataset(train_recs, processor, args.max_pixels, args.min_pixels)
    # NOTE: num_workers must stay 0 — the dataset holds a live processor
    # (not pickle-safe under forkserver) and lambda collators don't pickle.
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=functools.partial(collate, pad_id=pad_id), num_workers=0,
        drop_last=True,
    )
    total_opt_steps = math.ceil(len(loader) * args.epochs / args.grad_accum)
    warmup = max(1, int(total_opt_steps * args.warmup_ratio))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95),
    )
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_opt_steps)
    print(f"micro-batches/epoch={len(loader)} opt_steps={total_opt_steps} warmup={warmup}", flush=True)

    global_step = 0
    micro = 0
    t0 = time.time()
    running = 0.0
    done = False
    for epoch in range(args.epochs):
        if done:
            break
        # Chunked target-only loss: full-vocab (248k) logits over the whole
        # sequence OOMs at train seq lengths (batch4 x 6500 x 248k x 2B).
        # Run the backbone, gather only label != -100 positions, and
        # cross-entropy the lm_head in row chunks.
        backbone = model.base_model.model.model
        lm_head = model.base_model.model.lm_head
        for batch in loader:
            try:
                batch = {k: v.cuda() for k, v in batch.items()}
                labels = batch.pop("labels")
                hidden = backbone(**batch).last_hidden_state
                shift_labels = labels[:, 1:]
                mask = shift_labels != -100
                sel_h = hidden[:, :-1][mask]
                sel_y = shift_labels[mask]
                loss_sum = hidden.new_zeros((), dtype=torch.float32)
                for s in range(0, sel_h.shape[0], 512):
                    chunk_logits = lm_head(sel_h[s:s + 512]).float()
                    loss_sum = loss_sum + torch.nn.functional.cross_entropy(
                        chunk_logits, sel_y[s:s + 512], reduction="sum")
                loss = (loss_sum / max(1, sel_y.numel())) / args.grad_accum
                loss.backward()
            except torch.OutOfMemoryError:
                print(f"OOM-skip micro-batch at step {global_step} (seq={batch['input_ids'].shape[1]})", flush=True)
                opt.zero_grad(set_to_none=True)
                micro = 0
                torch.cuda.empty_cache()
                continue
            running += (loss_sum / max(1, sel_y.numel())).item()
            micro += 1
            if micro % args.grad_accum != 0:
                continue
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1
            if global_step % 10 == 0:
                print(f"step {global_step}/{total_opt_steps} loss={running/ (10*args.grad_accum):.4f} "
                      f"lr={sched.get_last_lr()[0]:.2e} elapsed={time.time()-t0:.0f}s "
                      f"gpu={torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
                running = 0.0
            if args.save_steps and global_step % args.save_steps == 0:
                ck = out / f"ckpt-{global_step}"
                model.save_pretrained(ck)
                print(f"saved {ck}", flush=True)
            if global_step >= total_opt_steps:
                done = True
                break

    final_dir = out / "final-adapter"
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    receipt = {
        "kind": "lora_sft_run",
        "data": str(Path(args.data).resolve()),
        "model_base": args.model,
        "n_train": len(train_recs), "n_holdout": len(holdout_recs),
        "epochs": args.epochs, "lr": args.lr,
        "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "dropout": args.lora_dropout},
        "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "max_pixels": args.max_pixels, "max_len": args.max_len,
        "opt_steps": global_step, "wall_s": round(time.time() - t0, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
