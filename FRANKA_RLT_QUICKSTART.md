# Quick start: plain RLT on a Franka

This guide covers the shortest path to running **plain RLT** on a real Franka arm:

1. collect task demonstrations;
2. convert them to the required LeRobot format;
3. supervised fine-tune the π0.5 VLA;
4. verify the SFT policy on the Franka;
5. train the Stage-1 RL-token tokenizer;
6. fit the RLT action space from demonstrations;
7. run online plain RLT on the Franka;
8. evaluate the trained policy.

It uses **plain RLT only**: the launcher `scripts/run_franka_rlt.sh` leaves
`--gvf_channels` empty, so no GVF heads are built and no subgoal labels are needed.
LVF runs on the same infrastructure; see `README.md` for how to enable it.

---

## 1. System overview

```text
Franka demonstrations
        |
        v
HDF5 episodes
        |
        v
LeRobot dataset
        |
        v
π0.5 supervised fine-tuning (SFT)
        |
        v
Verify SFT on Franka
        |
        v
Stage 1: train RLT RL-token tokenizer
        |
        v
Fit demo-based RLT action space
        |
        v
Stage 2: online plain RLT on Franka
        |
        v
Evaluate on Franka
```

Two computers are used during real-robot RLT:

```text
GPU / training machine
    scripts/train_rlt_libero.py
    frozen π0.5 + RL token + TD3
            |
            | WebSocket bridge
            v
Franka / robot machine
    examples/franka_real/train_pi05_real.py
    cameras + robot state + action execution
```

---

## 2. Prerequisites

### GPU / training machine

The repository has been tested with:

- Ubuntu 22.04
- Python 3.11
- NVIDIA GPU
- `uv`
- repository dependencies installed with `uv sync`

From the repository root:

```bash
git clone --recurse-submodules <repo-url>
cd layered-value-forecasts

GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

Mirror the base π0.5 checkpoint if it is not already available:

```bash
uv run python -c "import gcsfs; fs = gcsfs.GCSFileSystem(token='anon'); \
fs.get('openpi-assets/checkpoints/pi05_base', 'checkpoints/pi05_base', recursive=True)"
```

### Franka / robot machine

The robot machine must be configured to control the Franka with a compatible
`franky` / `libfranka` installation and must have access to two Intel RealSense cameras.

Install the robot-side dependencies:

```bash
pip install franky-control pyrealsense2 opencv-python numpy
pip install -e packages/openpi-client
```

The robot machine must be able to reach the GPU machine on the selected WebSocket port
(default: `8000`).

---

## 3. Step 1 — Collect demonstrations

Use your existing Franka teleoperation system.

Store one HDF5 file per episode:

```text
episode_0000.hdf5
episode_0001.hdf5
...
```

Required fields:

| HDF5 key | Shape | Description |
|---|---:|---|
| `action` | `(T, 7)` | 6 arm command dimensions + gripper trigger |
| `observations/qpos` | `(T, 7)` | joint angles |
| `observations/qvel` | `(T, 7)` | joint velocities |
| `observations/gpos` | `(T, 1)` | gripper width in metres |
| `observations/ee_pos_t` | `(T, 3)` | end-effector position |
| `observations/ee_pos_q` | `(T, 4)` | quaternion in **(x, y, z, w)** order |
| `observations/images/ext1` | `(T, 480, 640, 3)` | third-person RGB image |
| `observations/images/wrist` | `(T, 480, 640, 3)` | wrist RGB image |
| `tm` | `(T, 1)` | per-step timing |

For the gripper trigger:

```text
-1 = close
 0 = no-op
+1 = open
```

Our Franka experiments used roughly 50–100 demonstrations per task.

Use the same natural-language task instruction throughout all later stages.

Example:

```text
pick black book and place it in book holder
```

---

## 4. Step 2 — Convert demonstrations to LeRobot format

From the repository root:

```bash
export HF_LEROBOT_HOME=$PWD/data/lerobot

uv run examples/franka_raw/convert_franka_raw_to_lerobot.py \
    --raw-dir /path/to/my_task_hdf5 \
    --repo-id my_task \
    --root $HF_LEROBOT_HOME/my_task \
    --task "pick black book and place it in book holder" \
    --gripper-encoding held \
    --fps 10
```

Important:

- keep `--gripper-encoding held`;
- the converter rebuilds the output directory;
- keep the original raw HDF5 files;
- keep the task prompt identical in SFT, Stage 1, and Stage 2.

---

## 5. Step 3 — Supervised fine-tune π0.5

Create a task-specific SFT config in:

```text
src/openpi/training/config.py
```

Copy the existing `pi05_book_placement` config and change at least:

```python
name="pi05_my_task"
repo_id="my_task"
default_prompt="pick black book and place it in book holder"
```

Then compute normalization statistics:

```bash
export HF_LEROBOT_HOME=$PWD/data/lerobot

uv run scripts/compute_norm_stats.py \
    --config-name pi05_my_task
```

Train the SFT model:

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
    pi05_my_task \
    --exp-name my_task_sft \
    --overwrite
```

A typical completed checkpoint is:

```text
checkpoints/pi05_my_task/my_task_sft/19999/
```

---

## 6. Step 4 — Verify the SFT policy on the Franka

Do this before starting RLT.

### GPU machine

```bash
uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_my_task \
    --policy.dir=checkpoints/pi05_my_task/my_task_sft/19999
```

### Robot machine

Edit the configuration constants in:

```text
examples/franka_raw/eval_franka_raw.py
```

Set:

```text
SERVER_IP
SERVER_PORT
FRANKA_IP
BASE_CAMERA_SN
WRIST_CAMERA_SN
TASK_INSTRUCTION
```

Then run:

```bash
python examples/franka_raw/eval_franka_raw.py
```

Do not continue to RLT until the SFT policy can communicate with the robot and produce
reasonable task behavior.

---

## 7. Step 5 — Train the Stage-1 RL-token tokenizer

Create a task-specific RLT Stage-1 config by copying:

```text
pi05_rlt_only_book_placement
```

For example:

```text
pi05_rlt_only_my_task
```

The config must use:

- the same dataset;
- the same task prompt;
- the completed SFT checkpoint;
- the SFT checkpoint's normalization assets.

Train Stage 1:

```bash
export HF_LEROBOT_HOME=$PWD/data/lerobot

XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
uv run scripts/train.py \
    pi05_rlt_only_my_task \
    --exp-name my_task \
    --overwrite
```

For Stage 2, use the completed saved Stage-1 checkpoint directory, for example:

```text
checkpoints/pi05_rlt_only_my_task/my_task/9999
```

---

## 8. Step 6 — Fit the RLT action space from demonstrations

For real-robot runs, always fit the RLT action box from the demonstrations rather than
from a small number of warm-up episodes.

```bash
uv run scripts/compute_action_space.py \
    --config-name pi05_rlt_only_my_task \
    --output assets/action_space/my_task_demo_m1.5.npz \
    --action_env_dim 7 \
    --action_chunk 10 \
    --max_frames 30000 \
    --margin 1.5
```

Expected output:

```text
assets/action_space/my_task_demo_m1.5.npz
```

The launcher in the next step copies this file to the correct RLT run directory.

---

## 9. Step 7 — Start plain RLT on the GPU machine

From the repository root:

```bash
bash scripts/run_franka_rlt.sh \
    --config pi05_rlt_only_my_task \
    --checkpoint-dir checkpoints/pi05_rlt_only_my_task/my_task/9999 \
    --action-space assets/action_space/my_task_demo_m1.5.npz \
    --prompt "pick black book and place it in book holder" \
    --name my_task_rlt \
    --port 8000
```

The launcher prints a summary, including:

```text
Method:            plain RLT (LVF/GVF channels disabled)
```

It then waits for the Franka-side client to connect.

### Settings fixed by the launcher

```text
1 real robot
action chunk = 10
subsample stride = 2
5 critics
critic input normalization enabled
gripper exploration noise = 0
demo-fitted action space
LVF/GVF disabled
no periodic evaluation during training (see Step 9)
```

`--bc-coef`, `--num-iterations` and `--save-interval` can be changed; run
`bash scripts/run_franka_rlt.sh --help` for details.

---

## 10. Step 8 — Start the Franka client

On the robot machine, edit:

```text
examples/franka_real/train_pi05_real.py
```

Verify:

```text
SERVER_IP
SERVER_PORT
FRANKA_IP
BASE_CAMERA_SN
WRIST_CAMERA_SN
```

The Stage-2 task prompt is supplied by the GPU-side launcher through
`--task_prompts`; the RLT bridge does not rely on the client-side
`TASK_INSTRUCTION` value.

Then run:

```bash
python examples/franka_real/train_pi05_real.py
```

The client will:

1. connect to the RLT trainer;
2. send a ready message;
3. reset/home the robot;
4. stream camera observations and robot state;
5. receive one action per control step and execute it (the trainer plans 10-step
   action chunks and sends them to the robot step by step);
6. report success/failure to the trainer.

---

## 11. Operator controls

During RLT training:

| Key | Meaning |
|---|---|
| `Enter` | end current episode as **success** |
| `Backspace` | end current episode as **failure** |
| `Space` | pause / resume robot execution |

No event-label keys are needed for plain RLT.

---

## 12. Step 9 — Evaluate the trained policy

The launcher runs without periodic evaluation, so evaluate a saved checkpoint
separately. This runs the deterministic policy (actor mean, VLA reference always given)
with no exploration noise and no training updates.

### GPU machine

```bash
uv run scripts/eval_rlt_real.py \
    --td3_checkpoint checkpoints/rlt_pi05_rlt_only_my_task/libero_10/my_task_rlt/300 \
    --real_robot_ports 8000 \
    --eval_episodes 20 \
    --also_vla_baseline
```

The trailing `300` is one of the saved TD3 step directories in the run directory (one
is written every `--save-interval` iterations; pick the one to evaluate). The evaluator
reads the training run's `run_config.json`, `action_space.npz` and `zrl_norm.npz`, so
the Stage-1 checkpoint, config, task prompt and critic architecture match training
automatically. `--also_vla_baseline` also evaluates the raw SFT policy for a
before/after comparison.

### Robot machine

```bash
python examples/franka_real/eval_pi05_real.py --episodes 20 --server_ip <gpu-machine-ip>
```

Use the same operator keys as during training to mark each episode's outcome.

---

## 13. Checklist

A working setup satisfies all of the following:

```text
[ ] Demonstrations convert successfully to LeRobot format
[ ] SFT normalization statistics are generated
[ ] π0.5 SFT training completes
[ ] SFT policy connects to and runs on the Franka
[ ] RLT Stage-1 tokenizer training completes
[ ] Demo-fitted action_space.npz is generated
[ ] RLT trainer starts with LVF/GVF disabled
[ ] Franka client connects to the RLT WebSocket bridge
[ ] Two camera streams are received
[ ] Franka state is received correctly
[ ] RLT actions are received and executed step by step
[ ] Enter reports success
[ ] Backspace reports failure
[ ] Space pauses/resumes execution
[ ] Robot reset/home works between episodes
[ ] RLT checkpoints are written to the run directory
[ ] eval_rlt_real.py evaluates a saved checkpoint against the SFT baseline
```

The expected run directory is:

```text
checkpoints/rlt_<CONFIG_NAME>/libero_10/<RUN_NAME>/
```

and should contain:

```text
action_space.npz
run_config.json
<saved TD3 step directories>
rollouts/
```

when the corresponding data have been produced.

---

## 14. LVF

LVF builds on the same SFT, RL-token, robot bridge, replay, and TD3 infrastructure, and
adds GVF critic heads trained on subgoal events. On the real robot, the operator labels
those events with keys typed in the trainer's terminal. See `README.md` (sections 1 and
4) for how to enable it.

---

## 15. Detailed reference

The repository `README.md` is the detailed technical reference for:

- the RLT and LVF algorithms;
- simulation experiments;
- SFT and Stage-1 configurations;
- Stage-2 flags;
- logging and diagnostics;
- evaluation.
