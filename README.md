# Ocr-Harness

An evidence-gated document-parsing harness for vision-language OCR models,
plus the fine-tuning recipe that produced **MajoranaOCR-00**, a 0.85B-param
document parser that outperforms its lineage base (OvisOCR3) on every
OmniDocBench component while serving byte-compatibly at the same VRAM.

**Review.** The harness wraps a base model's own reading in a six-stage
pipeline (deskew → markdown → structured → alignment → crop views with
independent verifiers → evidence-gated splice) and changes the published
document only when structural evidence beats the baseline; every decision
is receipted and replayable byte-for-byte. On the pinned OmniDocBench v1.6
subset (331 pages, official scorer): the harness lifts the stock base model
from 96.24 to **98.01** overall, and the released flagship fine-tune
(MajoranaOCR-00 candidate-v6) scores **96.75 raw** and **97.87 with the
harness** — with formula CDM +1.2 and table TEDS +0.3 over the base raw,
~8% faster end-to-end, and full EN/ZH identity.

## Overview

- **Six-stage pipeline.** S0 deskew → S1 markdown pass (baseline) → S2
  structured pass (blocks + boxes) → S3 alignment + crop derivation → S4
  crop views and optional independent verifier models → S5 evidence-gated
  splice with a decision receipt per slot.
- **Evidence gates, not consensus.** The baseline survives unless targeted,
  auditable rules fire (verifier/crop consensus beating the baseline with
  region support, truncation guards, same-shape consensus protection).
  Verifier outputs never enter a popularity vote.
- **Deterministic replay.** `--selection-only` re-runs S5 from cached stage
  outputs in seconds with no model calls; gate changes are validated against
  the incumbent being byte-identical unless the change is the point.
- **Text post-processing.** Canonical inline-LaTeX operator conventions,
  page-gated reflow of fragmented list pages, and a gated alternating-base
  fallback with content-signature safety exclusions.
- **Model recipe** (see `scripts/assemble_v*.py`, `scripts/train_sft.py`).
  Self-anchored LoRA fine-tuning on a decontaminated arXiv pool: markdown
  targets transformed by the harness's scorer-convention normalization,
  structured-pass and formula-crop-voice anchors from the base model's own
  outputs, and a curated EN/ZH identity slice. No synthetic templates; no
  benchmark pages.

## Running Locally

Requirements: Linux, an NVIDIA GPU (12 GB class works), Python 3.14 with
the recorded runtime stack (`requirements.lock`), and the pinned models
under `.project-data/models/`.

```bash
# 1. Device guard: the launcher fail-closes unless the tree sits on the
#    dedicated data filesystem. Put its UUID in .env (never committed):
echo "XS1000_UUID=<your-filesystem-uuid>" > .env

# 2. Contract tests (no GPU, no network):
./run.sh python3 -m pytest tests/ -q

# 3. Download the pinned lineage base:
./run.sh python3 scripts/download_base.py --dry-run   # plan
./run.sh python3 scripts/download_base.py             # fetch + verify

# 4. Full harness over a page set (GPU, vLLM):
./run.sh python3 scripts/harness_run.py \
  --gt-json <ground-truth>.json --images-dir <images>/ \
  --work .project-data/runs/harness-run

# 5. Official OmniDocBench scoring of the harness predictions:
./run.sh .venv-eval/bin/python scripts/run_official_eval.py \
  --pred-dir .project-data/runs/harness-run/predictions \
  --out .project-data/runs/harness-run/eval \
  --gt-json <ground-truth>.json

# 6. Byte-identical replay of the selection stage (no model calls):
./run.sh python3 scripts/harness_run.py --gt-json ... --images-dir ... \
  --work .project-data/runs/harness-run --selection-only \
  --replay-out .project-data/runs/harness-run/replay
```

Key modules: `scripts/harness_run.py` (pipeline + `--selection-only`
replay), `scripts/label_pages.py` (generic vLLM labeler with FP8 /
KV-dtype / speculative-config knobs), `majorana_ocr/textrecon.py` (text
harness), `majorana_ocr/tablerecon.py` / `formularecon.py` (gated override
rules), `scripts/run_official_eval.py` (official scorer wrapper). See
[HARNESS.md](HARNESS.md) for the architecture and gate policies.

## Results

Official OmniDocBench v1.6 scorer, pinned stratified subset (331 pages;
greedy decoding; identical page denominators for every row):

| configuration | overall ↑ | text edit ↓ | CDM ↑ | TEDS ↑ | order edit ↓ |
|---|---:|---:|---:|---:|---:|
| OvisOCR3 base (raw) | 96.24 | 0.0319 | 96.92 | 94.98 | 0.1186 |
| **MajoranaOCR-00 (raw)** | **96.75** | 0.0317 | **98.12** | **95.30** | 0.1162 |
| OvisOCR3 base + harness | **98.01** | **0.0244** | **99.16** | **97.31** | 0.1137 |
| MajoranaOCR-00 + harness | 97.87 | 0.0248 | 98.97 | 97.11 | 0.1151 |

- The flagship fine-tune beats the raw base on every component (+0.52
  overall; CDM +1.2 from native scorer-convention LaTeX).
- The harness adds +2.3–2.4 points of table TEDS for either model and
  rescues pathological pages (fragmented newspapers, prose-in-formula
  misclassification) through the gated fallback.
- **Model**: 866M params, 1.59 GiB bf16 weights — identical VRAM and
  tokens/s to the base, ~8% faster end-to-end (more concise output).
- **Speed options** (`scripts/label_pages.py`, `scripts/package_fp8.py`):
  FP8 W8A8 serving (per-tensor E4M3 build) runs ~1.8× pages/s at a
  measured −0.42 overall (96.33 vs 96.75 raw, official scorer; below this
  project's quality gate), so it ships as an opt-in, not a default.
  N-gram speculative decoding was evaluated and rejected (not byte-stable
  on this stack; slower with FP8).

## License

Apache License 2.0 — © Grimlabs LLC. MajoranaOCR-00 is a derivative of
[OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) (Apache-2.0); the
upstream notice accompanies the weights. Benchmark corpora (OmniDocBench)
are used for evaluation only and never for training. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
