#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${FASTWAM_PY:-$(command -v python || true)}"
CKPT="${FASTWAM_CHECKPOINT:-}"
STATS="${FASTWAM_DATASET_STATS:-}"
LIBERO_ROOT="${LIBERO_ROOT:-$ROOT/third_party/LIBERO}"
CACHE="${FASTWAM_SALIENCY_CACHE:-$ROOT/artifacts/libero/saliency_c32.pt}"
W8_FRAC="${FASTWAM_W8_FRAC:-0.20}"
BUILD_ONLY="${FASTWAM_BUILD_ONLY:-0}"
NUM_GPUS="${FASTWAM_NUM_GPUS:-8}"
MAX_TASKS_PER_GPU="${FASTWAM_MAX_TASKS_PER_GPU:-1}"
CALIBRATION_GPU="${FASTWAM_CALIBRATION_GPU:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --w8-frac) W8_FRAC="${2:?--w8-frac requires 0.20}"; shift 2 ;;
    --build-only) BUILD_ONLY="1"; shift ;;
    -h|--help)
      echo "Usage: bash scripts/run_libero.sh [--w8-frac 0.20] [--build-only]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$W8_FRAC" in
  0.2|0.20) W8_FRAC="0.20" ;;
  *) echo "Unsupported --w8-frac '$W8_FRAC' (expected 0.20)." >&2; exit 2 ;;
esac

ARTIFACT="${FASTWAM_QUANT_ARTIFACT:-$ROOT/artifacts/libero/quantwams_w8_20_v4.pt}"
OUTPUT="${FASTWAM_OUTPUT_DIR:-$ROOT/evaluate_results/libero/quantwams_w8_20}"

if [[ -z "$PY" || ! -x "$PY" ]]; then
  echo "Activate the release environment or set FASTWAM_PY." >&2
  exit 2
fi
for required in "$CKPT" "$STATS"; do
  if [[ -z "$required" || ! -f "$required" ]]; then
    echo "Set FASTWAM_CHECKPOINT and FASTWAM_DATASET_STATS to existing files." >&2
    exit 2
  fi
done
if [[ ! -d "$LIBERO_ROOT/libero" ]]; then
  echo "LIBERO is missing. Run scripts/setup_benchmarks.sh first." >&2
  exit 2
fi

export FASTWAM_PY="$PY"
export FASTWAM_PYTHONPATH="$LIBERO_ROOT:$ROOT/src:$ROOT"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$ROOT/.cache/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
export PYTHONPATH="$FASTWAM_PYTHONPATH:${PYTHONPATH:-}"
mkdir -p "$(dirname "$CACHE")" "$(dirname "$ARTIFACT")" "$OUTPUT" "$NUMBA_CACHE_DIR" "$MPLCONFIGDIR"

echo "[1/3] Build or load real-packed v4 artifact (LIBERO | w8_frac=$W8_FRAC | hadamard=on)."
CUDA_VISIBLE_DEVICES="$CALIBRATION_GPU" "$PY" experiments/libero/benchmark_model_only_libero.py \
  task=libero \
  "ckpt=$CKPT" \
  "EVALUATION.dataset_stats_path=$STATS" \
  "EVALUATION.saliency_cache_path=$CACHE" \
  "EVALUATION.quant_checkpoint_path=$ARTIFACT" \
  "EVALUATION.w8_frac=$W8_FRAC"

echo "[2/3] Validate real-packed v4 artifact metadata."
"$PY" tools/inspect_quant_artifact.py "$ARTIFACT" \
  --target libero \
  --w8-frac "$W8_FRAC"

if [[ "$BUILD_ONLY" = "1" ]]; then
  echo "Build-only mode complete: $ARTIFACT"
  exit 0
fi
if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required for parallel LIBERO evaluation." >&2
  exit 2
fi

echo "[3/3] Run LIBERO 4-suite evaluation."
"$PY" experiments/libero/run_libero_manager.py \
  task=libero \
  "ckpt=$CKPT" \
  "EVALUATION.dataset_stats_path=$STATS" \
  "EVALUATION.saliency_cache_path=$CACHE" \
  "EVALUATION.quant_checkpoint_path=$ARTIFACT" \
  "EVALUATION.w8_frac=$W8_FRAC" \
  "EVALUATION.output_dir=$OUTPUT" \
  "MULTIRUN.num_gpus=$NUM_GPUS" \
  "MULTIRUN.max_tasks_per_gpu=$MAX_TASKS_PER_GPU"
