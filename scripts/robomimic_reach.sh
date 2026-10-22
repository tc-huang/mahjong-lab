#!/usr/bin/env bash
#
# Train a robomimic policy, BC-RNN unless POLICY says otherwise, with FiLM
# language conditioning on a v1 reach dataset, and evaluate its checkpoints,
# on a GPU pod set up by cloud/skypilot/isaaclab/lab.sh up. Run from the
# repository root on the pod.
#
# Usage:
#   scripts/robomimic_reach.sh train <output dir> [lerobot-train args...]
#   scripts/robomimic_reach.sh resume <output dir> [lerobot-train args...]
#   scripts/robomimic_reach.sh eval <pretrained_model> <num tiles> <episodes> <output dir> [serve args...]
#
# Environment:
#   HF_TOKEN      token that can read DATASET_REPO (train and resume)
#   WANDB_API_KEY logs to Weights & Biases when set
#   POLICY        robomimic policy type (default: robomimic_bc_rnn)
#   DATASET_REPO  Hub dataset (default: tc-huang/mahjong_v1_reach07_v0_1k, the
#                 seven faces of v0, evaluated with: eval ... 7 ... --faces v0)
#
# train reads front_cam and gripper_cam at 640 x 480, resized inside the
# policy to 240 x 320 and not cropped: front_cam frames the pad to within a
# few pixels of its edges, so a crop would cut tiles off. Resizing in the
# data loader workers instead was slower on an RTX 3090 pod: the GPU, not the
# transfer, bounds a step. Joint positions and actions are min-max
# normalized to [-1, 1], as the GMM head bounds its means with tanh. eval runs the task headless on PhysX with
# RTX, stratified by face, as the pi0.5 run did
# (experiments/mahjong/v1_pi05_reach07_zh_hant.md).

set -euo pipefail

UV="$(command -v uv || echo "${HOME}/.local/bin/uv")"
readonly UV
readonly ISAAC_PYTHON="${HOME}/IsaacLab/.venv/bin/python"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  readonly WANDB_FLAGS=(--wandb.enable=true --wandb.disable_artifact=true)
else
  readonly WANDB_FLAGS=(--wandb.enable=false)
fi

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

usage() {
  sed -n '3,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

# Prints the CPUs the container's cgroup allows. nproc reports the host's on
# RunPod, or 1 inside a SkyPilot job, which sets OMP_NUM_THREADS=1.
cpu_quota() {
  local quota period
  if read -r quota period 2>/dev/null </sys/fs/cgroup/cpu.max && [[ "${quota}" != max ]]; then
    echo $((quota / period))
  elif read -r quota 2>/dev/null </sys/fs/cgroup/cpu/cpu.cfs_quota_us && ((quota > 0)); then
    read -r period </sys/fs/cgroup/cpu/cpu.cfs_period_us
    echo $((quota / period))
  else
    getconf _NPROCESSORS_ONLN
  fi
}

# Prints the GB of memory the container's cgroup allows, else the machine's.
memory_gb() {
  local bytes
  if read -r bytes 2>/dev/null </sys/fs/cgroup/memory.max && [[ "${bytes}" != max ]]; then
    echo $((bytes >> 30))
  elif read -r bytes 2>/dev/null </sys/fs/cgroup/memory/memory.limit_in_bytes &&
    ((bytes < 1 << 50)); then
    echo $((bytes >> 30))
  elif [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ { print int($2 / 1048576) }' /proc/meminfo
  else
    echo $(($(sysctl -n hw.memsize) >> 30))
  fi
}

train() {
  (($# >= 1)) || usage
  local output_dir="$1"
  shift
  # Each worker keeps two batches in flight, 1.2 GB each at 640 x 480 in
  # float32: 29 workers took 70 GB and got the run killed on a 125 GB pod.
  # The main process holds about 16 GB more.
  local workers by_memory
  workers="$(($(cpu_quota) - 2))"
  by_memory="$((($(memory_gb) - 16) / 3))"
  ((workers <= by_memory)) || workers="${by_memory}"
  ((workers <= 10)) || workers=10
  ((workers >= 1)) || workers=1
  err "${workers} data loader workers, $(cpu_quota) CPUs, $(memory_gb) GB"
  "${UV}" run --frozen --no-dev lerobot-train \
    --policy.type="${POLICY:-robomimic_bc_rnn}" \
    --policy.device=cuda \
    --policy.language_conditioning=film \
    '--policy.resize_shape=[240,320]' \
    --policy.crop_shape=null \
    '--policy.normalization_mapping={"VISUAL": "IDENTITY", "STATE": "MIN_MAX", "ENV": "IDENTITY", "ACTION": "MIN_MAX"}' \
    --policy.push_to_hub=false \
    --dataset.repo_id="${DATASET_REPO:-tc-huang/mahjong_v1_reach07_v0_1k}" \
    --batch_size=16 \
    --num_workers="${workers}" \
    --log_freq=200 \
    --save_freq=10000 \
    --seed=1000 \
    "${WANDB_FLAGS[@]}" \
    --output_dir="${output_dir}" \
    "$@"
}

# Continues a train run from its last checkpoint, with its saved settings.
resume() {
  (($# >= 1)) || usage
  local output_dir="$1"
  shift
  "${UV}" run --frozen --no-dev lerobot-train \
    --config_path="${output_dir}/checkpoints/last/pretrained_model/train_config.json" \
    --resume=true \
    "${WANDB_FLAGS[@]}" \
    "$@"
}

evaluate() {
  (($# >= 4)) || usage
  local checkpoint="$1" num_tiles="$2" episodes="$3" output_dir="$4"
  shift 4
  OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1 PYTHONPATH="${PWD}/src" \
    "${ISAAC_PYTHON}" -m env.mahjong.tools.serve \
    --num-tiles "${num_tiles}" \
    --num-envs 42 \
    --n-episodes "${episodes}" \
    --lerobot-eval "${checkpoint}" \
    --eval-output-dir "${output_dir}" \
    --physics isaacsim_physx \
    --device cuda:0 "$@" 2>&1 |
    grep --line-buffered -v 'Failed to find rigid body at'
}

main() {
  (($# >= 1)) || usage
  local cmd="$1"
  shift
  case "${cmd}" in
    train) train "$@" ;;
    resume) resume "$@" ;;
    eval) evaluate "$@" ;;
    *) usage ;;
  esac
}

main "$@"
