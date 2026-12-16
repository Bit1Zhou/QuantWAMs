#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${FASTWAM_PY:-$(command -v python || true)}"
CKPT="${FASTWAM_CHECKPOINT:-}"
STATS="${FASTWAM_DATASET_STATS:-}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-$ROOT/third_party/RoboTwin}"
CACHE="${FASTWAM_SALIENCY_CACHE:-$ROOT/artifacts/robotwin/saliency_c32.pt}"
W8_FRAC="${FASTWAM_W8_FRAC:-0.20}"
BUILD_ONLY="${FASTWAM_BUILD_ONLY:-0}"
NUM_GPUS="${FASTWAM_NUM_GPUS:-8}"
CALIBRATION_GPU="${FASTWAM_CALIBRATION_GPU:-0}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --w8-frac) W8_FRAC="${2:?--w8-frac requires 0.20}"; shift 2 ;;
    --build-only) BUILD_ONLY="1"; shift ;;
    -h|--help)
      echo "Usage: bash scripts/run.sh [--w8-frac 0.20] [--build-only]"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$W8_FRAC" in
  0.2|0.20) W8_FRAC="0.20" ;;
  *) echo "Unsupported --w8-frac '$W8_FRAC' (expected 0.20)." >&2; exit 2 ;;
esac

ARTIFACT="${FASTWAM_QUANT_ARTIFACT:-$ROOT/artifacts/robotwin/quantwams_w8_20_v4.pt}"
OUTPUT="${FASTWAM_OUTPUT_DIR:-$ROOT/evaluate_results/robotwin/quantwams_w8_20}"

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
if [[ ! -f "$ROBOTWIN_ROOT/script/eval_policy.py" ]]; then
  echo "RoboTwin is missing. Run scripts/setup_benchmarks.sh first." >&2
  exit 2
fi

export PYTHONPATH="$ROOT/src:$ROOT:${PYTHONPATH:-}"
mkdir -p "$(dirname "$CACHE")" "$(dirname "$ARTIFACT")" "$OUTPUT"

echo "[1/3] Build or load real-packed v4 artifact (RoboTwin | w8_frac=$W8_FRAC | hadamard=off)."
CUDA_VISIBLE_DEVICES="$CALIBRATION_GPU" "$PY" experiments/robotwin/benchmark_model_only.py \
  "ckpt=$CKPT" \
  "EVALUATION.dataset_stats_path=$STATS" \
  "EVALUATION.robotwin_root=$ROBOTWIN_ROOT" \
  "EVALUATION.saliency_cache_path=$CACHE" \
  "EVALUATION.quant_checkpoint_path=$ARTIFACT" \
  "EVALUATION.w8_frac=$W8_FRAC"

echo "[2/3] Validate real-packed v4 artifact metadata."
"$PY" tools/inspect_quant_artifact.py "$ARTIFACT" \
  --target robotwin \
  --w8-frac "$W8_FRAC"

if [[ "$BUILD_ONLY" = "1" ]]; then
  echo "Build-only mode complete: $ARTIFACT"
  exit 0
fi

echo "[3/3] Run RoboTwin evaluation."
"$PY" experiments/robotwin/run_robotwin_manager.py \
  "ckpt=$CKPT" \
  "EVALUATION.dataset_stats_path=$STATS" \
  "EVALUATION.robotwin_root=$ROBOTWIN_ROOT" \
  "EVALUATION.saliency_cache_path=$CACHE" \
  "EVALUATION.quant_checkpoint_path=$ARTIFACT" \
  "EVALUATION.w8_frac=$W8_FRAC" \
  "EVALUATION.output_dir=$OUTPUT" \
  "MULTIRUN.num_gpus=$NUM_GPUS"
