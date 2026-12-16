#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CLIENT_PY="${CLIENT_PY:-python}"
: "${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the RoboTwin repository checkout}"
START_PORT="${START_PORT:-29556}"
NUM_SERVERS="${NUM_SERVERS:-8}"
PHYSICAL_GPUS="${PHYSICAL_GPUS:-$NUM_SERVERS}"
TEST_NUM="${TEST_NUM:-100}"
SEED="${SEED:-0}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/robotwin/client}"
TASK_GROUPS="${TASK_GROUPS:-0 1 2 3 4 5 6}"

if (( NUM_SERVERS < 1 || PHYSICAL_GPUS < 1 )); then
    echo "NUM_SERVERS and PHYSICAL_GPUS must be positive." >&2
    exit 1
fi

task_groups=(
  "stack_bowls_three handover_block hanging_mug scan_object lift_pot put_object_cabinet stack_blocks_three place_shoe"
  "adjust_bottle place_mouse_pad dump_bin_bigbin move_pillbottle_pad pick_dual_bottles shake_bottle place_fan turn_switch"
  "shake_bottle_horizontally place_container_plate rotate_qrcode place_object_stand put_bottles_dustbin move_stapler_pad place_burger_fries place_bread_basket"
  "pick_diverse_bottles open_microwave beat_block_hammer press_stapler click_bell move_playingcard_away open_laptop move_can_pot"
  "stack_bowls_two place_a2b_right stamp_seal place_object_basket handover_mic place_bread_skillet stack_blocks_two place_cans_plasticbox"
  "click_alarmclock blocks_ranking_size place_phone_stand place_can_basket place_object_scale place_a2b_left grab_roller place_dual_shoes"
  "place_empty_cup blocks_ranking_rgb"
)

LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
ROBOTWIN_ROOT="$(cd "$ROBOTWIN_ROOT" && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ROBOTWIN_ROOT
cd "$ROBOTWIN_ROOT"

for group_id in $TASK_GROUPS; do
    if (( group_id < 0 || group_id >= ${#task_groups[@]} )); then
        echo "Invalid RoboTwin task group: $group_id" >&2
        exit 1
    fi
    read -r -a tasks <<< "${task_groups[$group_id]}"
    if (( ${#tasks[@]} > NUM_SERVERS )); then
        echo "Task group $group_id needs ${#tasks[@]} servers; NUM_SERVERS=$NUM_SERVERS." >&2
        exit 1
    fi
    client_pids=()
    for i in "${!tasks[@]}"; do
        task="${tasks[$i]}"
        port=$((START_PORT + i))
        gpu=$((i % PHYSICAL_GPUS))
        if ! curl --silent --fail "http://127.0.0.1:${port}/healthz" >/dev/null; then
            echo "Model server on port $port is not ready." >&2
            exit 1
        fi
        CUDA_VISIBLE_DEVICES="$gpu" XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
            "$CLIENT_PY" -m evaluation.robotwin.client \
            --config "$ROBOTWIN_ROOT/policy/ACT/deploy_policy.yml" \
            --overrides \
            --task_name "$task" \
            --task_config demo_clean \
            --train_config_name 0 \
            --model_name 0 \
            --ckpt_setting 0 \
            --seed "$SEED" \
            --policy_name ACT \
            --save_root "$OUT_DIR" \
            --video_guidance_scale 5 \
            --action_guidance_scale 1 \
            --test_num "$TEST_NUM" \
            --port "$port" \
            > "$LOG_DIR/robotwin_${task}.log" 2>&1 &
        client_pids+=("$!")
    done
    status=0
    for pid in "${client_pids[@]}"; do
        wait "$pid" || status=$?
    done
    if (( status != 0 )); then
        exit "$status"
    fi
done
