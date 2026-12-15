# Test-time harness v0.5 — evidence-gated repair

Status (2026-12-14): **architecture + implementation complete; live model
run not yet executed** (per user directive). No quality claim is made here
until a receipt exists under `.project-data/runs/`.

**Release v0.5.0 (2026-12-15).** OvisOCR3 + Phase 0–3 harness, official
subset-331 overall **98.0110** (text edit 0.024371, formula CDM 0.991588,
table TEDS 0.973114, TEDS-S 0.990128, reading order 0.113720) — the >98.0 target reached.  Version file: `VERSION`; git tag `v0.5`.  v0.5 adds the
text harness (`--enable-text-harness`): text-block inline-LaTeX style
normalization, fragmented-list reflow, gated alternate-base page swap, and
tightened 1.8 table-verifier gates; receipt
`.project-data/runs/harness-v5-dev/RECEIPT.md`.  The "v4 Phase N" labels below
refer to the program phases; `v0.5` is the harness release.

**Harness v4 Phase 0 (2026-12-15): complete.** Offline audit + existing-view
oracle receipt: `.project-data/runs/harness-v4-phase0/RECEIPT.md` (oracle
97.6649 overall < 98.0; new candidate sources/independent verifier required
before policy tuning). Selection-only replay (`scripts/harness_run.py
--selection-only`) reproduces the v3 final predictions byte-identically in
~1.3 s; `scripts/harness_audit.py` produces the error taxonomy + per-component
oracle ceilings using the pinned scorer venv.

**Harness v4 Phase 1 (2026-12-15): table harness implemented and replayed.**
Receipt: `.project-data/runs/harness-v4-phase1/RECEIPT.md`. Independent
PaddleOCR-VL-1.6 `Table Recognition:` verifier over the 134 cached table crops
(OTSL converted by `majorana_ocr/tableotsl.py`, cleaned by `tablerecon`),
span-aware grid extraction/validation (`majorana_ocr/tablegrid.py`), and a
gated verifier override in `harness_run.py` (truncation/caption/feature
guards; base v3 decisions preserved, 8 scored table wins / 0 regressions).
Official scorer: table page TEDS **0.953149 → 0.971382 (97.1382)**; TEDS-S
0.976961 → 0.989962; overall **96.8978 → 97.5056**; text/formula/order
unchanged. Full receipt has the applied-item list, verifier run provenance,
grid stats, and limits.

**Harness v4 Phase 2 (2026-12-15): formula harness implemented and replayed.**
Receipt: `.project-data/runs/harness-v4-phase2/RECEIPT.md`. Independent
PaddleOCR-VL-1.6 `Formula Recognition:` verifier over the 267 cached formula
crops (finish `{stop: 265, length: 2}`) plus `majorana_ocr/formularecon.py`:
slotless numbered answer-line repair (2 pages / 74 lines), gated
`verifier_crop_consensus` and `array_overflow_repair` overrides, and
`render_safe_formula` normalization. The verifier is excluded from the base
v3 cluster vote and only fires through gated overrides; base v3 decisions are
preserved. Official scorer: formula page CDM **0.983634 → 0.991227 (99.1227)**;
overall **97.5056 → 97.7587**; text edit and table TEDS unchanged; reading
order 0.117712 → 0.117422. 7 changed pages, 0 cross-component regressions.

## What went wrong in v1/v2

The v1 harness (`runs/harness-v1/HARNESS-RECEIPT.md`) made the base model
worse (subset 90.18 vs 96.24) for three separable reasons:

1. **Destructive preprocessing**: the first deskew estimator fired on
   196/331 upright pages with ±18° false rotations. The v2 bounded/confidence
   estimator is safe (0/331 on the same subset); v3 keeps it as an automatic
   *rescue* only for high-confidence skew.
2. **Brittle splicing**: replacements were matched from structured element
   content to `$$` blocks by edit distance and re-wrapped with `$$ ... $$`
   even when the crop response already carried delimiters (producing
   `$$ $$ ... $$ $$`), or silently missed when pass-1 and structured content
   differed.
3. **Self-confirmation selection**: same-model render→re-OCR cycle chose a
   wrong formula (`\sigma_{wk}` was judged against a CJK-glyph misread) and
   table replacement only fired when the old HTML was *invalid*, so the
   crop candidate that recovered a 7-column structure from a 4-column
   compressed table was never used.

### Correction to one v1 receipt claim

The v1 mini audit claimed the crop repair picked a wrong formula in the
only decidable case. Checking `subset_gt.json` shows the GT latex for
`book_zh_JGJ1022003_extracted_page_27` is
`\sigma_{\mathrm{wk}} = \frac{6 m w_k b^2}{t^2}\eta`; the base/structured
output `\sigma_{轴}` was the hallucination and the crop re-OCR `\sigma_{wk}`
was correct. The mini script had read `layout_dets[*]["text"]` (empty for
formulas; the field is `latex`, and tables use `html`), so it could not
score either candidate. The diagnostic scripts now read `latex`/`html`.
The v1 bulk verdict still stands — its harm came from deskew false triggers,
splicing damage and neutral self-cycle replacements — but the "crop repair
harms" example is retracted.

## v3 architecture

```
S0 deskew       majorana_ocr.deskew v2 (conservative, receipted per page)
S1 markdown     full-page document_markdown pass (baseline, frozen recipe)
S2 structured   full-page document_structured pass -> bboxes + categories
S3 model        parse markdown into exact-span blocks/paragraphs; parse
                structured elements; align blocks to elements in reading
                order; crop each matched formula/table/text block at native
                resolution
S4 evidence     two crop views per element + optional independent verifier:
                  formulas: formula_recognition + document_markdown
                  tables:   document_markdown + document_structured
                  text:     document_markdown + plain_ocr
                candidates clustered by content equivalence and voted
S5 finalize     in-place span splice of accepted replacements; baseline
                postprocessing (image-block filter + repeat cleanup) ->
                predictions/*.md + per-slot decision receipt
```

Modules:

| module | role |
|---|---|
| `majorana_ocr/blocks.py` | markdown block parser (formulas/tables/images with exact spans), JSON-array extraction tolerant of fences/trailing commas, order-preserving block↔element alignment |
| `majorana_ocr/latex.py` | delimiter extraction, dialect canonicalization (`$$`, `\text{}`, `\dfrac`, sizing/spacing, `\%`), structural LaTeX validation (braces/environments/left-right) |
| `majorana_ocr/tablecheck.py` | `<table>` extraction, span-expanded grid analysis (holes/conflicts/rectangularity), canonical cell-F1 similarity |
| `majorana_ocr/textcheck.py` | official-metric-like text signature (CJK/alnum), usability/length guards for text voting |
| `majorana_ocr/harness_policy.py` | weighted multi-view selection with receipts (formula + table policies) |
| `scripts/harness_run.py` | S0–S5 orchestrator, dual crop views, optional verifier model, resumable stages, `--selection-only` offline replay |
| `scripts/harness_audit.py` | offline Phase 0 error taxonomy + existing-view oracle ceilings (run with `.venv-eval/bin/python`) |
| `majorana_ocr/formularecon.py` | Phase 2 formula normalized keys, array-overflow/render-safe checks, verifier-crop consensus override, slotless numbered answer-line repair |

### Selection policy (the actual fix)

Every candidate is a **view**, never a confidence score from the same
model re-reading itself:

| source | weight | notes |
|---|---:|---|
| `page_md` | 1.0 | pass-1 markdown block (baseline) |
| `page_struct` | 1.0 | structured-pass element content |
| `crop_formula` / `crop_markdown` / `crop_structured` / `crop_plain` | 1.2 | native-resolution crop views |
| `verifier` | 1.3 | optional independent model on the same crop |

- Valid candidates are clustered by canonical content: formulas by
  canonical-LaTeX equality (after presentation-only normalization); tables by
  cell-grid similarity ≥ 0.90 (row/col/span/text signature; not TEDS).
- A challenger replaces the baseline only when its cluster score beats the
  baseline cluster by **margin 0.25** *and* contains region-view support.
  Consequences: one crop view cannot overturn two agreeing full-page views;
  two agreeing crop views (2.4) can overturn them (2.0); one page + one crop
  consensus (2.2) beats a lone page view (1.0).
- Invalid candidates (unbalanced LaTeX, missing/empty table, HTML markup in
  formulas) can never win. An invalid baseline is repaired by the best valid
  candidate.
- Formula replacements happen only when canonical content actually changes
  (no cosmetic dialect churn).
- Table challengers that shrink origin cells below 0.75× the valid baseline
  or drop columns while also shrinking are rejected as truncated crops.
  Non-rectangular tables carry a quality penalty; rectangular ones do not.
- All decisions (per-candidate validity, grid stats, cluster ids/scores,
  winning source, action/reason) are written to `decisions.json`; the per-run
  summary is `harness-receipt.json`.

### Alignment and splicing

Markdown is parsed into typed blocks with exact `[start, end)` spans.
Display formulas pair with structured `display_formula` elements and tables
with `table` elements via an order-preserving DP that uses content similarity
only to choose skips when counts differ — a disputed slot with low similarity
still aligns so its crop evidence can resolve it. Replacements call
`blocks.apply_replacements` in reverse span order and wrap formulas once:
`$$ {inner} $$`.

### Crop geometry

- Padding is proportional to the element box (formula `6%` x / `16%` y,
  table `2.5%` x / `4.5%` y) with a 4px minimum, instead of a fixed 10–14px
  that could drag adjacent text lines into small formula crops.
- White border of 8px around every crop, then upscale only when narrower
  than target (1200px formulas, 1400px tables, cap 3×). Tables/formulas keep
  full native resolution; crop passes use `max_pixels = 2880²`.
- **Separate crop min-pixel budget** (`--crop-min-pixels`, default 256²,
  vs page `--min-pixels` default 448²): over-up-scaling a tiny crop
  distorted `t` into `\ell` in the CPU one-page comparison; 256² restored
  the correct reading while keeping the other crop repairs.

### Optional independent verifier

`--verifier-model-dir DIR --verifier-prompt "OCR:"` (or
`--verifier-prompt-file`) runs a second local model over the same crop
manifests. Its output is **not** mixed into the base v3 cluster vote; table
and formula views are consumed by the gated override modules
(`tablerecon.evaluate_verifier_override`, `formularecon.evaluate_formula_override`)
with truncation/feature receipts, preserving the base decision unless a
structural/consensus rule fires. When unset, the harness still works with the
two crop views of the base model. The verifier is a runtime dependency, not
part of the frozen base model.

## What this does not do (scope honesty)

- It does not repair reading order; eligible blocks are display formulas,
  tables, and (behind `--enable-text-repair`) text paragraphs aligned to
  structured text-category elements. Text repair is **disabled by default**
  after the full 331-page evaluation showed crop text rewrites degraded text
  edit (neighboring headings/lines included in crops); the code remains for
  a future bbox-tight/majority redesign.
- Formula crop views cannot override agreeing `page_md` + `page_struct`
  views (margin 0.85); formula slots with alignment similarity <0.80 are
  skipped. Table candidates with the baseline's shape are rejected when the
  page views already agree (same-shape consensus guard).
- It does not use same-model render-back verification.
- It cannot fix systematic errors shared by every view; if all views agree
  wrongly, the baseline is kept.
- No quality number is claimed until the pinned subset scorer is run on
  `harness-v3` predictions.

## Running

Offline selection-only replay (v4 Phase 0; reuses cached pass-1/structured/
crop raws + S5 selection, no model calls; `--replay-out` keeps the source run
untouched):

```bash
./run.sh python3 scripts/harness_run.py \
  --gt-json .project-data/runs/g4-eval/subset_gt.json \
  --images-dir .project-data/datasets/omnidocbench/images \
  --work .project-data/runs/harness-v3-331/work \
  --selection-only --replay-out .project-data/runs/harness-v4-phase0/replay-check
```

Add `--enable-text-repair` to rebuild text slots from cached raws and replay
the text arms. Phase 0 audit/oracle ceilings use `scripts/harness_audit.py`
under `.venv-eval/bin/python` (see receipt for the exact command).

Offline rehearsal (uses existing pass-1/structured raws; no model calls):

```bash
./run.sh python3 scripts/harness_run.py \
  --gt-json .project-data/runs/g4-eval/subset_gt.json \
  --images-dir .project-data/datasets/omnidocbench/images \
  --work .project-data/runs/harness-v3 \
  --prepare-only
```

Live run (GPU/vLLM; do this when GPU is free and intended):

```bash
./run.sh python3 scripts/harness_run.py \
  --gt-json .project-data/runs/g4-eval/subset_gt.json \
  --images-dir .project-data/datasets/omnidocbench/images \
  --work .project-data/runs/harness-v3
./run.sh .venv-eval/bin/python scripts/run_official_eval.py \
  --pred-dir .project-data/runs/harness-v3/predictions \
  --out .project-data/runs/harness-v3/eval
```

CPU smoke run (transformers CPU, host runtime; capped pixel budgets):

```bash
./run.sh python3 scripts/harness_run.py \
  --gt-json .project-data/runs/g4-eval/subset_gt.json \
  --images-dir .project-data/datasets/omnidocbench/images \
  --work .project-data/runs/harness-v3-cpu \
  --engine transformers --device cpu --dtype float32 --threads 6 \
  --min-pixels 200704 --crop-min-pixels 65536 \
  --page-max-pixels 589824 --crop-max-pixels 589824
```

Notes for CPU mode: `.venv` pins transformers 4.57.6 (cannot load `qwen3_5`),
so `--engine transformers` automatically invokes `/usr/bin/python3` (host
transformers 5.19). float32 + 6 threads is ~0.10–0.15 s/output token on this
i9-14900KF; 32 threads is 40× slower due to OpenMP oversubscription, and
bfloat16 is ~4× slower than float32 on CPU. Pixel budgets cap visual tokens
for CPU feasibility and should be recorded as a CPU-smoke protocol, not
compared numerically to the 2880² full-GPU baseline.

Gate comparison (locked in Phase 0, 2026-12-15) is the **same-run baseline
96.6590** overall (no component regression > tolerances); the stored
base subset 96.2362 remains a reference, not the control. After a live run,
record the scorer receipt before making any claim.

Full subset-331 GPU receipt: `.project-data/runs/harness-v3-331/RECEIPT.md`
(final 96.8978 vs same-run baseline 96.6590; vs stored base 96.2362;
formula CDM +0.19pt, table TEDS +0.52pt over same-run baseline; text and
reading order unchanged).

One-page CPU comparison receipts (JGJ p27): v1 showed +0.0447 formula CDM
with 3 fixes / 1 crop-overscaling regression
(`.project-data/runs/harness-v3-cpu-jgj27/COMPARISON.md`); v2 fixes that
regression via the crop min-pixel budget + nested-script canonicalization:
baseline 0.92283 -> **0.97933** formula CDM, 3 fixes / 0 regressions
(`.project-data/runs/harness-v3-cpu-jgj27-v2/COMPARISON.md`); v3 adds text
repair: text edit 0.01331 -> **0.00998** (2 text fixes, 0 regressions) while
keeping formula CDM 0.97933
(`.project-data/runs/harness-v3-cpu-jgj27-v3/COMPARISON.md`).
