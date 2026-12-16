#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SERVER_PY="${SERVER_PY:-python}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-checkpoints/robotwin/lingbot-va-posttrain-robotwin}"
PACKED_CHECKPOINT="${PACKED_CHECKPOINT:-artifacts/robotwin/quantwams_v4.pt}"
T5_PIN_MEMORY="${T5_PIN_MEMORY:-0}"
NUM_SERVERS="${NUM_SERVERS:-8}"
PHYSICAL_GPUS="${PHYSICAL_GPUS:-$NUM_SERVERS}"
START_PORT="${START_PORT:-29556}"
SAVE_ROOT="${SAVE_ROOT:-outputs/robotwin/server}"
AUDIT_DIR="${AUDIT_DIR:-outputs/robotwin/audits}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-1800}"

mkdir -p logs "$SAVE_ROOT" "$AUDIT_DIR"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

server_pids=()
cleanup() {
    for pid in "${server_pids[@]:-}"; do
        [[ -n "$pid" ]] && kill -TERM "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

if (( NUM_SERVERS < 1 || PHYSICAL_GPUS < 1 )); then
    echo "NUM_SERVERS and PHYSICAL_GPUS must be positive." >&2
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

extra_srv=()
if [[ "$T5_PIN_MEMORY" == "1" ]]; then
    extra_srv+=(--t5-pin-memory)
fi

for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((START_PORT + i))
    gpu=$((i % PHYSICAL_GPUS))
    "$SERVER_PY" -m quant.robotwin_server \
        --ckpt-root "$CHECKPOINT_ROOT" \
        --packed-checkpoint "$PACKED_CHECKPOINT" \
        --gpu "$gpu" \
        --port "$port" \
        --save-root "$SAVE_ROOT" \
        --audit-out "$AUDIT_DIR/server_audit_g${gpu}_p${port}.json" \
        "${extra_srv[@]}" \
        > "logs/robotwin_server_${i}.log" 2>&1 &
    server_pids+=("$!")
done

for ((i=0; i<NUM_SERVERS; i++)); do
    port=$((START_PORT + i))
    wait_for_server "$port" "${server_pids[$i]}" "logs/robotwin_server_${i}.log"
done

echo "All $NUM_SERVERS QuantWAMs RoboTwin Real-Quant servers ready (ports $START_PORT..$((START_PORT + NUM_SERVERS - 1)))."
wait
