#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SERVER_PY="${SERVER_PY:-python}"
CLIENT_PY="${CLIENT_PY:-$SERVER_PY}"
PACKED_CHECKPOINT="${PACKED_CHECKPOINT:-artifacts/libero/quantwams_v4.pt}"
START_PORT="${START_PORT:-29556}"
MASTER_PORT="${MASTER_PORT:-29651}"
PHYSICAL_GPUS="${PHYSICAL_GPUS:-4}"
TEST_NUM="${TEST_NUM:-50}"
OUT_DIR="${OUT_DIR:-outputs/libero}"
SAVE_VIDEO="${SAVE_VIDEO:-0}"
TASK_RANGES="${TASK_RANGES:-0:3 3:6 6:8 8:10}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"

read -r -a ranges <<< "$TASK_RANGES"
num_workers="${#ranges[@]}"
mkdir -p logs "$OUT_DIR" run
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

server_pids=()
client_pids=()
cleanup() {
    for pid in "${client_pids[@]:-}" "${server_pids[@]:-}"; do
        [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

if (( PHYSICAL_GPUS < 1 )); then
    echo "PHYSICAL_GPUS must be positive." >&2
    exit 1
fi

wait_for_server() {
    local port="$1"
    local pid="$2"
    local log_file="$3"
    local elapsed=0
    until curl --silent --fail "http://127.0.0.1:${port}/healthz" >/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server on port $port exited during startup; see $log_file" >&2
            return 1
        fi
        if (( elapsed >= SERVER_START_TIMEOUT )); then
            echo "Timed out waiting for server on port $port; see $log_file" >&2
            return 1
        fi
        sleep 5
        elapsed=$((elapsed + 5))
    done
}

for ((i=0; i<num_workers; i++)); do
    port=$((START_PORT + i))
    master=$((MASTER_PORT + i))
    gpu=$((i % PHYSICAL_GPUS))
    CUDA_VISIBLE_DEVICES="$gpu" "$SERVER_PY" -m torch.distributed.run \
        --nproc_per_node 1 \
        --master_port "$master" \
        --module quant.server_wrap \
        --target libero \
        --packed-checkpoint "$PACKED_CHECKPOINT" \
        --config-name libero \
        --port "$port" \
        --save_root "$OUT_DIR/server" \
        > "logs/libero_server_${i}.log" 2>&1 &
    server_pids+=("$!")
done

for ((i=0; i<num_workers; i++)); do
    port=$((START_PORT + i))
    wait_for_server "$port" "${server_pids[$i]}" "logs/libero_server_${i}.log"
done

for ((i=0; i<num_workers; i++)); do
    port=$((START_PORT + i))
    gpu=$((i % PHYSICAL_GPUS))
    range="${ranges[$i]}"
    range_start="${range%%:*}"
    range_end="${range##*:}"
    video_flag=(--no-save-video)
    if [[ "$SAVE_VIDEO" == "1" ]]; then
        video_flag=()
    fi
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" \
        "$CLIENT_PY" -m evaluation.libero.client \
        --libero-benchmark libero_10 \
        --task-range "$range_start" "$range_end" \
        --port "$port" \
        --test-num "$TEST_NUM" \
        --out-dir "$OUT_DIR" \
        "${video_flag[@]}" \
        > "logs/libero_client_${i}.log" 2>&1 &
    client_pids+=("$!")
done

status=0
for pid in "${client_pids[@]}"; do
    wait "$pid" || status=$?
done
exit "$status"
