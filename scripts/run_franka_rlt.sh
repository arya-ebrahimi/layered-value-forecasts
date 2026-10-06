#!/usr/bin/env bash
#
# Launcher: plain RLT (no LVF/GVF channels) on a real Franka robot.
#
# Run this script on the GPU/training machine, from the repository root. Then start
# examples/franka_real/train_pi05_real.py on the robot machine.
# See FRANKA_RLT_QUICKSTART.md for the full procedure.
#
# Example:
#   bash scripts/run_franka_rlt.sh \
#       --config pi05_rlt_only_my_task \
#       --checkpoint-dir checkpoints/pi05_rlt_only_my_task/my_task/9999 \
#       --action-space assets/action_space/my_task_demo_m1.5.npz \
#       --prompt "pick black book and place it in book holder" \
#       --name my_task_rlt \
#       --port 8000
#
set -euo pipefail

CONFIG_NAME=""
CKPT_DIR=""
ACTION_SPACE=""
PROMPT=""
RUN_NAME="franka_rlt"
PORT="8000"
BC_COEF="0.2"
NUM_ITERATIONS="300"
SAVE_INTERVAL="50"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_franka_rlt.sh \
      --config <stage1_config_name> \
      --checkpoint-dir <stage1_checkpoint_dir> \
      --action-space <demo_fitted_action_space.npz> \
      --prompt "<task instruction>" \
      [--name <run_name>] \
      [--port <port>] \
      [--bc-coef <beta>] \
      [--num-iterations <N>] \
      [--save-interval <N>]

Required:
  --config
      Stage-1 RLT config, e.g. pi05_rlt_only_my_task.

  --checkpoint-dir
      Completed Stage-1 checkpoint directory containing the frozen SFT VLA
      and trained RL-token tokenizer. Prefer passing the concrete saved step,
      e.g. checkpoints/pi05_rlt_only_my_task/my_task/9999.

  --action-space
      Demo-fitted action-space file produced by scripts/compute_action_space.py.

  --prompt
      Task instruction. It must match the prompt used for the SFT dataset and
      Stage-1 config.

Optional:
  --name              Run name. Default: franka_rlt
  --port              WebSocket bridge port. Default: 8000
  --bc-coef           RLT BC anchor coefficient. Default: 0.2
  --num-iterations    Online RLT iterations. Default: 300
  --save-interval     TD3 checkpoint interval. Default: 50

This launcher runs plain RLT only and does not expose LVF/GVF options.
For LVF, call scripts/train_rlt_libero.py directly (see README.md).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            CONFIG_NAME="${2:?missing value for --config}"
            shift 2
            ;;
        --checkpoint-dir)
            CKPT_DIR="${2:?missing value for --checkpoint-dir}"
            shift 2
            ;;
        --action-space)
            ACTION_SPACE="${2:?missing value for --action-space}"
            shift 2
            ;;
        --prompt)
            PROMPT="${2:?missing value for --prompt}"
            shift 2
            ;;
        --name)
            RUN_NAME="${2:?missing value for --name}"
            shift 2
            ;;
        --port)
            PORT="${2:?missing value for --port}"
            shift 2
            ;;
        --bc-coef)
            BC_COEF="${2:?missing value for --bc-coef}"
            shift 2
            ;;
        --num-iterations)
            NUM_ITERATIONS="${2:?missing value for --num-iterations}"
            shift 2
            ;;
        --save-interval)
            SAVE_INTERVAL="${2:?missing value for --save-interval}"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            echo
            usage >&2
            exit 2
            ;;
    esac
done

for v in CONFIG_NAME CKPT_DIR ACTION_SPACE PROMPT; do
    if [[ -z "${!v}" ]]; then
        echo "ERROR: required argument missing: $v" >&2
        echo
        usage >&2
        exit 2
    fi
done

if [[ ! -f "pyproject.toml" || ! -d "scripts" || ! -d "src/openpi" ]]; then
    echo "ERROR: run this launcher from the repository root." >&2
    exit 1
fi

if [[ ! -d "$CKPT_DIR" ]]; then
    echo "ERROR: Stage-1 checkpoint directory not found: $CKPT_DIR" >&2
    exit 1
fi

if [[ ! -f "$ACTION_SPACE" ]]; then
    echo "ERROR: action-space file not found: $ACTION_SPACE" >&2
    echo "Create it first with scripts/compute_action_space.py." >&2
    exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv was not found in PATH." >&2
    exit 1
fi

# Real-robot runs use a single bridge slot. The training code keeps the historical
# suite name in the output path even though no LIBERO environment is created.
RUN_DIR="checkpoints/rlt_${CONFIG_NAME}/libero_10/${RUN_NAME}"
mkdir -p "$RUN_DIR"

TARGET_ACTION_SPACE="$RUN_DIR/action_space.npz"

if [[ -f "$TARGET_ACTION_SPACE" ]]; then
    if cmp -s "$ACTION_SPACE" "$TARGET_ACTION_SPACE"; then
        echo "[run_franka_rlt] action_space.npz already seeded and matches source."
    else
        echo "ERROR: $TARGET_ACTION_SPACE already exists but differs from:" >&2
        echo "       $ACTION_SPACE" >&2
        echo "Use a new --name, or remove the old run directory intentionally." >&2
        exit 1
    fi
else
    cp "$ACTION_SPACE" "$TARGET_ACTION_SPACE"
    echo "[run_franka_rlt] seeded $TARGET_ACTION_SPACE from $ACTION_SPACE"
fi

cat <<EOF

============================================================
Franka RLT
============================================================
Method:            plain RLT (LVF/GVF channels disabled)

Config:            $CONFIG_NAME
Stage-1 checkpoint:$CKPT_DIR
Task prompt:       $PROMPT
Bridge port:       $PORT
Run name:          $RUN_NAME
Run directory:     $RUN_DIR
BC coefficient:    $BC_COEF
============================================================

Start the robot client after the trainer begins listening:
  python examples/franka_real/train_pi05_real.py

Robot-side settings to verify before starting:
  SERVER_IP / SERVER_PORT
  FRANKA_IP
  BASE_CAMERA_SN / WRIST_CAMERA_SN

NOTE:
  The RLT task prompt is supplied here on the trainer side via --task_prompts.
============================================================

EOF

# No LIBERO environment pool is created on the real-robot path, so the frozen VLA
# and TD3 can use most of the training GPU memory.
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train_rlt_libero.py \
    --checkpoint_dir "$CKPT_DIR" \
    --config_name "$CONFIG_NAME" \
    --suite libero_10 \
    --real_robot_ports "$PORT" \
    --task_prompts "0:${PROMPT}" \
    --bc_coef "$BC_COEF" \
    --total_num_envs 1 \
    --action_env_dim 7 \
    --action_chunk 10 \
    --subsample_stride 2 \
    --n_critics 5 \
    --critic_input_norm \
    --sigma_explore_gripper 0.0 \
    --n_warmup_iters 5 \
    --num_iterations "$NUM_ITERATIONS" \
    --eval_interval 0 \
    --save_interval "$SAVE_INTERVAL" \
    --dump_rollouts \
    --name "$RUN_NAME"
