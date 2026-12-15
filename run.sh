#!/usr/bin/env bash
# Guarded launcher for models/ocr (MajoranaOCR-00). Fail-closes if this tree is
# not on the dedicated XS1000 filesystem; keeps every cache and artifact inside
# this project tree. Modeled on models/reasoning/run.sh.
#
# Mount note: the fail-closed guard verifies the UUID of THIS tree
# (findmnt -T "$root") instead of a hardcoded mountpoint, so it is correct
# from any mountpoint hosting the dedicated XS1000 filesystem and refused on
# any other disk. Nothing is ever written to the internal disk.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# Fail-closed device guard: the UUID of the dedicated XS1000 filesystem lives
# in .env (XS1000_UUID=...) which is never committed.
grimlabs_uuid="${XS1000_UUID:-}"
if [[ -z "$grimlabs_uuid" && -f "$root/.env" ]]; then
  grimlabs_uuid=$(grep -E '^XS1000_UUID=' "$root/.env" | head -1 | cut -d= -f2)
fi
if [[ -z "$grimlabs_uuid" ]]; then
  echo "XS1000 UUID not configured: create .env with XS1000_UUID=<uuid>" >&2
  exit 1
fi
if [[ "$(findmnt -no UUID -T "$root" 2>/dev/null || true)" != "$grimlabs_uuid" ]]; then
  echo "Dedicated filesystem is unavailable (root=$root)" >&2
  exit 1
fi

# Shared Grimlabs environment when the canonical /mnt mount is healthy.
if mountpoint -q /mnt/grimlabs-xs1000 2>/dev/null \
   && [[ "$(findmnt -n -o UUID --target /mnt/grimlabs-xs1000 2>/dev/null || true)" == "$grimlabs_uuid" ]] \
   && [[ -r /mnt/grimlabs-xs1000/Grimlabs/architecture/playground/env.sh ]]; then
  # shellcheck disable=SC1091
  source /mnt/grimlabs-xs1000/Grimlabs/architecture/playground/env.sh
fi

# Project-local roots (override any inherited ones): this project keeps its
# own data root inside its tree (reasoning/e-01 pattern).
export OCR_ROOT="$root"
export OCR_DATA_ROOT="$root/.project-data"
export GRIMLABS_PROJECT_ROOT="$(dirname "$(dirname "$root")")"
export GRIMLABS_DATA_ROOT="$OCR_DATA_ROOT"
export HF_HOME="$OCR_DATA_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HUB_CACHE"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$OCR_DATA_ROOT/cache/torch"
export TRITON_CACHE_DIR="$OCR_DATA_ROOT/cache/triton"
export CUDA_CACHE_PATH="$OCR_DATA_ROOT/cache/cuda"
export PIP_CACHE_DIR="$OCR_DATA_ROOT/cache/pip"
export UV_CACHE_DIR="$OCR_DATA_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$OCR_DATA_ROOT/toolchains/python"
export UV_TOOL_DIR="$OCR_DATA_ROOT/tools/uv"
export UV_TOOL_BIN_DIR="$OCR_DATA_ROOT/bin"
export XDG_CACHE_HOME="$OCR_DATA_ROOT/cache/xdg"
export CARGO_HOME="$OCR_DATA_ROOT/cache/cargo"
export CARGO_TARGET_DIR="$OCR_DATA_ROOT/build/cargo-target"
# vLLM via .venv: greedy (temperature=0) is our whole eval protocol, and the
# flashinfer JIT sampler fails to compile here (bundled CCCL headers vs the
# CUDA 13.5 nvcc shim in .venv/bin; system nvcc is 12.4). Disable the
# flashinfer sampler (argmax path is identical for temp-0) and keep any
# future flashinfer JIT cache inside the project tree.
export VLLM_USE_FLASHINFER_SAMPLER=0
export FLASHINFER_WORKSPACE_BASE="$OCR_DATA_ROOT/cache"
export TMPDIR="$OCR_DATA_ROOT/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
# NOTE: no PYTHONNOUSERSITE here (unlike models/reasoning): the borrowed host
# ML stack (torch/transformers/huggingface_hub) lives in the user site
# (~/.local/lib/python3.14/site-packages) on this machine, so hiding it breaks
# every import. It is used read-only per root AGENTS.md and recorded in
# requirements.lock; project-local installs go into .venv when created at G0.
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" \
  "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" \
  "$TMPDIR" \
  "$OCR_DATA_ROOT/runs" "$OCR_DATA_ROOT/datasets" \
  "$OCR_DATA_ROOT/models" "$OCR_DATA_ROOT/logs" \
  "$OCR_DATA_ROOT/cache/.cache/flashinfer"

# Prefer the project virtual environment when it exists.
if [[ -x "$root/.venv/bin/python" ]]; then
  export VIRTUAL_ENV="$root/.venv"
  export PATH="$root/.venv/bin:$PATH"
fi

if (( $# == 0 )); then
  echo "Usage: ./run.sh COMMAND [ARG ...]" >&2
  exit 2
fi
exec "$@"
