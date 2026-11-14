#!/usr/bin/env bash
# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Train a LeRobot policy (ACT, PI0, PI0.5, SmolVLA or Multi-Task DiT) on a
# local LeRobot v3 dataset with lerobot-train. Arguments after the policy name
# are passed to lerobot-train after the presets below, so they override them.
#
# Usage:
#   DATASET_ROOT=dataset/mahjong_v1/reach07_twos \
#     scripts/train/train_lerobot.sh {act|pi0|pi05|smolvla|multi_task_dit} \
#     [lerobot-train args...]
#
# Environment:
#   DATASET_ROOT     LeRobot dataset directory (required)
#   DATASET_REPO_ID  dataset id recorded in the run config
#                    (default: local/<basename of DATASET_ROOT>)
#   JOB_NAME         run name (default: <policy>_<dataset name>)
#   OUTPUT_DIR       must not exist yet (default: outputs/lerobot/<JOB_NAME>)
#   SMOLVLA_PATH     SmolVLA only: checkpoint to fine-tune from, e.g. a run's
#                    pretrained_model to train on from it (default:
#                    lerobot/smolvla_base). lerobot-train reads the first
#                    --policy.path only, so a later one cannot override it.
#   PI05_PATH        PI0.5 only: checkpoint to fine-tune from, weights and
#                    processors (default: lerobot/pi05_base)
#   RESUME_FROM      resume a run: a checkpoint's train_config.json, or a Hub
#                    repo of checkpoints/<step>/ (lerobot's --config_path).
#                    The checkpoint's config replaces the preset, so repeat
#                    the arguments of the run it continues.
#   HF_TOKEN         PI0 and PI0.5: Hugging Face token whose account has
#                    accepted the google/paligemma-3b-pt-224 license
#                    (tokenizer).
#   TRAIN_UNAME      the OS to resolve the command for, e.g. Linux to see what
#                    a GPU host runs from a Mac (default: uname -s)
#   PRINT_COMMAND    1: print the lerobot-train command, presets and the
#                    arguments given included, and run nothing. A run prints
#                    it to its log too. Of a --key=value given twice, the
#                    last is shown, as lerobot-train takes it.
#   AMP              bf16: use LeRobot's native bf16 autocast and fused AdamW;
#                    empty: use the policy's default precision. A policy's
#                    own optimizer preset replaces --optimizer.* on a new run,
#                    so its optimizer_fused is set as well.
#   FREEZE_LANGUAGE_MODEL
#                    PI0.5 only: 1 freezes Gemma's language model, its token
#                    embeddings and lm_head; SigLIP, the projector and the
#                    action expert still train (lerobot_train_mahjong.py).
#   NUM_GPUS         processes to launch with torchrun, one a GPU (default:
#                    1, a plain process). The data-parallel world is DDP;
#                    --parallelism.dp_shard=<NUM_GPUS> shards it with FSDP2,
#                    whose training state resumes only on a sharded run.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly REPO_ROOT

# show_command <command words> <arguments...>
# The command a line to an argument, a later --key=value replacing an earlier.
show_command() {
  local head="$1"
  shift
  printf '%s' "${head}"
  printf '%s\n' "$@" | awk '
    { key = $0; sub(/=.*/, "", key); if (!(key in last)) order[n++] = key; last[key] = $0 }
    END { for (i = 0; i < n; i++) print last[order[i]] }
  ' | while IFS= read -r arg; do
    printf ' \\\n  %q' "${arg}"
  done
  printf '\n'
}

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

usage() {
  sed -n '3,29p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
}

main() {
  if (($# < 1)); then
    usage
    exit 2
  fi
  local policy="$1"
  shift

  if [[ -z "${DATASET_ROOT:-}" ]]; then
    err "set DATASET_ROOT to a LeRobot dataset directory"
    usage
    exit 2
  fi
  local dataset_root="${DATASET_ROOT}"
  if [[ "${PRINT_COMMAND:-}" != 1 && ! -f "${dataset_root}/meta/info.json" ]]; then
    err "no LeRobot dataset at ${dataset_root}"
    exit 1
  fi
  local dataset_name
  dataset_name="$(basename "${dataset_root}")"
  local repo_id="${DATASET_REPO_ID:-local/${dataset_name}}"
  local job_name="${JOB_NAME:-${policy}_${dataset_name}}"
  local output_dir="${OUTPUT_DIR:-${REPO_ROOT}/outputs/lerobot/${job_name}}"

  local requested_device=""
  local previous_device=0
  local pretrained_path="${PI05_PATH:-lerobot/pi05_base}"
  local previous_pretrained_path=0
  local arg
  for arg in "$@"; do
    if ((previous_device)); then
      requested_device="${arg}"
      previous_device=0
    elif ((previous_pretrained_path)); then
      pretrained_path="${arg}"
      previous_pretrained_path=0
    elif [[ "${arg}" == --policy.device ]]; then
      previous_device=1
    elif [[ "${arg}" == --policy.device=* ]]; then
      requested_device="${arg#*=}"
    elif [[ "${arg}" == --policy.pretrained_path ]]; then
      previous_pretrained_path=1
    elif [[ "${arg}" == --policy.pretrained_path=* ]]; then
      pretrained_path="${arg#*=}"
    fi
  done
  local mps_training=0
  if [[ "${requested_device}" == mps ]] || \
    { [[ -z "${requested_device}" ]] && [[ "${TRAIN_UNAME:-$(uname -s)}" == Darwin ]]; }; then
    mps_training=1
  fi

  local compile_model=true
  if ((mps_training)); then
    compile_model=false
  fi
  local -a preset
  case "${policy}" in
    act)
      # LeRobot ACT defaults: ResNet-18 ImageNet backbone, 100-step chunks.
      preset=(
        --policy.type=act
        --batch_size=8
        --steps=100000
      )
      ;;
    pi0)
      # Fine-tune from the pi0 base checkpoint. Its 6-D state and action are
      # zero-padded to 32-D inside the policy, and its missing third camera
      # slot is masked, so the dataset keys can stay as they are. bfloat16
      # plus gradient checkpointing fits batch 32 in a 48 GB GPU; on 24 GB
      # add --policy.train_expert_only=true or lower --batch_size.
      preset=(
        --policy.type=pi0
        --policy.pretrained_path=lerobot/pi0_base
        --policy.dtype=bfloat16
        --policy.gradient_checkpointing=true
        --batch_size=32
        --steps=20000
      )
      ;;
    pi05)
      # Fine-tune with the vision encoder frozen and the language model and
      # action expert trained. float32, the config's default, keeps every
      # weight in fp32: with bfloat16, LeRobot 0.6.1 stores Gemma and the
      # expert in bf16, which rounds away most AdamW updates at pi0.5's
      # learning rate. compile_model also turns on TF32 matmuls. On an RTX PRO
      # 6000 (96 GB), batch 16 peaks at 72 GB and keeps the GPU busy at 1.22
      # s/step; batch 32 runs out of memory in the compiled backward. 12,000
      # steps, about 4.1 hours there, see 192,000 samples, 2.5 epochs of
      # ReachRandom's 1,000 episodes, with the cosine decay over all of them.
      # The processors come from PI05_PATH too, so a copy of pi05_base whose
      # policy_preprocessor.json crops a camera trains, and later evaluates,
      # on the crop (cloud/jobs/train_pi05.yaml).
      preset=(
        --policy.type=pi05
        --policy.pretrained_path="${pretrained_path}"
        --policy.freeze_vision_encoder=true
        --policy.gradient_checkpointing=true
        --policy.compile_model="${compile_model}"
        --policy.compile_mode=default
        --policy.scheduler_decay_steps=12000
        --batch_size=16
        --steps=12000
        --save_freq=4000
      )
      ;;
    smolvla)
      # Fine-tune from smolvla_base with LeRobot's SmolVLA defaults (the VLM
      # frozen, only the action expert trained, images padded to 512 x 512),
      # at the batch and steps of LeRobot's SmolVLA guide. Its pretraining
      # named the views camera1, camera2 and camera3, top, wrist and side
      # first (SmolVLA paper, section 3.3); side_cam, looking down on the pad,
      # takes the top's place. Evaluate with the same --rename_map.
      preset=(
        --policy.path="${SMOLVLA_PATH:-lerobot/smolvla_base}"
        '--rename_map={"observation.images.side_cam": "observation.images.camera1", "observation.images.gripper_cam": "observation.images.camera2"}'
        --batch_size=64
        --steps=20000
      )
      ;;
    multi_task_dit)
      # LeRobot's Multi-Task DiT guide: frames resized to 256 x 256 before
      # the 224 x 224 crop CLIP takes, so the crop sees the whole view rather
      # than a patch of the 480 x 640 frame, batch 64 at the least. On an M5
      # Max (128 GB) under AMP=bf16, batch 64 takes 1.73 s/step and 43 GB;
      # batch 96 and 128 slow to 25 and 13 samples/s under memory pressure.
      # 25,000 steps, about 12 hours there, see 1.6 million samples, seven
      # epochs of Tray7TwosFaces' 1,000 episodes.
      preset=(
        --policy.type=multi_task_dit
        '--policy.image_resize_shape=[256,256]'
        --batch_size=64
        --steps=25000
        --save_freq=5000
      )
      ;;
    *)
      err "unknown policy: ${policy} (expected act, pi0, pi05, smolvla or multi_task_dit)"
      usage
      exit 2
      ;;
  esac

  if [[ -n "${RESUME_FROM:-}" ]]; then
    # The checkpoint's train_config.json holds the preset's values, its
    # weights and processors replace PI05_PATH's, and its optimizer,
    # scheduler, random and step state carry the run on.
    preset=(--resume=true --config_path="${RESUME_FROM}")
  fi

  local entry=(lerobot-train)
  local use_bf16=0
  if [[ "${AMP:-}" == bf16 ]]; then
    use_bf16=1
  elif [[ -n "${AMP:-}" ]]; then
    err "unknown AMP: ${AMP} (expected bf16 or empty)"
    exit 2
  fi
  local freeze_language_model=0
  if [[ "${FREEZE_LANGUAGE_MODEL:-0}" == 1 ]]; then
    if [[ "${policy}" != pi05 ]]; then
      err "FREEZE_LANGUAGE_MODEL is pi0.5's"
      exit 2
    fi
    freeze_language_model=1
  elif [[ "${FREEZE_LANGUAGE_MODEL:-0}" != 0 ]]; then
    err "unknown FREEZE_LANGUAGE_MODEL: ${FREEZE_LANGUAGE_MODEL} (expected 0 or 1)"
    exit 2
  fi

  local num_gpus="${NUM_GPUS:-1}"
  if ! [[ "${num_gpus}" =~ ^[1-9][0-9]*$ ]]; then
    err "unknown NUM_GPUS: ${num_gpus} (expected a positive integer)"
    exit 2
  fi
  if ((num_gpus > 1 && mps_training)); then
    err "NUM_GPUS above 1 needs CUDA, not MPS"
    exit 2
  fi

  cd "${REPO_ROOT}"
  local preprocessor="${pretrained_path}/policy_preprocessor.json"
  if ((mps_training || freeze_language_model)) || [[ -n "${RESUME_FROM:-}" ]] || \
    { [[ "${policy}" == pi05 ]] && [[ -f "${preprocessor}" ]] && \
      grep -Eq '"registry_name"[[:space:]]*:[[:space:]]*"split_camera_processor"' "${preprocessor}"; }; then
    entry=(python scripts/train/lerobot_train_mahjong.py)
  fi
  if ((num_gpus > 1)); then
    if [[ "${entry[0]}" == python ]]; then
      entry=("${entry[@]:1}")
    else
      entry=(-m lerobot.scripts.lerobot_train)
    fi
    entry=(torchrun --standalone --nproc-per-node="${num_gpus}" "${entry[@]}")
  fi
  export MAHJONG_MPS_TRAINING="${mps_training}"
  export TRACKIO_DIR="${TRACKIO_DIR:-${output_dir}/trackio}"
  local -a cmd=(uv run --no-dev "${entry[@]}" \
    --dataset.repo_id="${repo_id}" \
    --dataset.root="${dataset_root}" \
    --output_dir="${output_dir}" \
    --job_name="${job_name}" \
    --policy.push_to_hub=false \
    --trackio.project=lerobot)
  if ((use_bf16)); then
    cmd+=(--accelerator.mixed_precision=bf16 --optimizer.fused=true)
    case "${policy}" in
      act | pi0 | pi05 | smolvla) cmd+=(--policy.optimizer_fused=true) ;;
    esac
  fi
  cmd+=("${preset[@]}" "$@")
  local skip=$((3 + ${#entry[@]}))
  if [[ "${PRINT_COMMAND:-}" == 1 ]]; then
    show_command "uv run --no-dev ${entry[*]}" "${cmd[@]:skip}"
    exit 0
  fi
  show_command "uv run --no-dev ${entry[*]}" "${cmd[@]:skip}" | sed 's/^/[train] /' >&2
  exec "${cmd[@]}"
}

main "$@"
