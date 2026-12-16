#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SERVER_PY="${SERVER_PY:-python}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints/robotwin/lingbot-va-posttrain-robotwin}"
DATASET_ROOT="${DATASET_ROOT:-data/robotwin/lerobot-robotwin}"
PACKED_OUTPUT="${PACKED_OUTPUT:-artifacts/robotwin/quantwams_v4.pt}"
SALIENCY_OUTPUT="${SALIENCY_OUTPUT:-artifacts/robotwin/saliency_c32.pt}"

extra_args=()
if [[ -n "${EMPTY_EMBEDDING:-}" ]]; then
    extra_args+=(--empty-embedding "$EMPTY_EMBEDDING")
fi
if [[ -d "$DATASET_ROOT" ]]; then
    extra_args+=(--dataset-root "$DATASET_ROOT")
fi

"$SERVER_PY" -m quant.build_checkpoint \
    --target robotwin \
    --checkpoint-root "$CHECKPOINT_ROOT" \
    --packed-output "$PACKED_OUTPUT" \
    --saliency-output "$SALIENCY_OUTPUT" \
    "${extra_args[@]}"

"$SERVER_PY" tools/inspect_quant_artifact.py "$PACKED_OUTPUT"
