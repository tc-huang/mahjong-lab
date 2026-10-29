#!/bin/bash
#
# A run for cloud/skypilot/isaaclab/lab.yaml on vast.ai (vast_train.py --run): the
# PhysX acceptance of the scripted policy of CMD's --task (tray by default;
# rack and stand_rack through run_rack, stand through run_stand, on CMD's
# --faces), then src/mahjong_lab/scripts/record.py with
# the arguments in CMD, then the dataset's checks: hover_dwell.py's holds
# and src/data/check_dataset.py's count and videos; then, with HUB_DATASET set,
# the push there, with ~/card.md as its card if present, so the recording
# does not live only on the instance. With PUSH_EVERY set, it records,
# checks and pushes that many episodes at a time; a recording that fails
# has the episodes it finished checked and pushed before it exits. Exits 3
# if the acceptance fails, before anything is recorded (128 episodes, at
# least ACCEPT_MIN of them successes and none pushing a tile), 4 or 5 if a
# check fails and 6 if the push does; nothing is pushed unless the checks
# pass. A rerun skips a
# passed acceptance and resumes the recording, as record.py does; on a new
# instance, from HUB_DATASET's copy, exiting 7 if it cannot be fetched.
# SKIP_ACCEPTANCE=1 skips it on a new instance too, for a commit and GPU
# whose acceptance has passed: StandRack's takes 76 minutes. OMP_NUM_THREADS
# defaults to 4: OpenMP otherwise sizes its pools by the cores the container
# sees, and on a host whose CPU quota was far under them (cloud/vast/README.md)
# the recording ran a quarter as fast.
#
#   vast_train.py --state rec launch --task cloud/skypilot/isaaclab/lab.yaml \
#     --run cloud/vast/record_tray.sh --env ACCEPT_EULA=Y \
#     --env CMD="--task tray --faces twos --detour ... --root dataset/<name>" \
#     --env HUB_DATASET=<user>/<repo> --secret HF_TOKEN=<scoped token's name>

set -uo pipefail
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1
export PYTHONPATH=~/sky_workdir/src
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
cd ~/sky_workdir || exit 1
readonly PY=~/IsaacLab/.venv/bin/python
# lab.yaml's setup puts uv in ~/.local/bin, where a base image may have it
# elsewhere already.
UV="$(command -v uv || echo ~/.local/bin/uv)"
readonly UV
readonly ACCEPT_MIN=125

# PhysX tensors warns about every prim that is not a rigid body.
quiet() {
  grep --line-buffered -v 'Failed to find rigid body at'
}

# The acceptance takes the policy's flags from CMD: --faces (twos when not
# given, as record.py), --detour or --perturb,
# --vary, the arm's, front_cam's and tray's moves, and --start-still, as many steps
# as --skip-frames; front_cam moving, it keeps a frame per environment in
# ~/acceptance_frames.npz to look at. The rack tasks' run_rack takes
# --start-still as a switch and none of the moves.
task="$(sed -nE 's/.*--task ([^ ]+).*/\1/p' <<<"${CMD}")"
task="${task:-tray}"
faces="$(sed -nE 's/.*--faces ([^ ]+).*/\1/p' <<<"${CMD}")"
faces="${faces:-twos}"
mode=()
[[ " ${CMD} " == *" --detour "* ]] && mode=(--detour)
[[ " ${CMD} " == *" --perturb "* ]] && mode=(--perturb)
[[ " ${CMD} " == *" --vary "* ]] && mode+=(--vary)
case "${task}" in
  rack | stand_rack)
    accept=(-m mahjong_lab.scripts.run_rack --task "${task}")
    [[ " ${CMD} " == *" --start-still "* ]] && mode+=(--start-still)
    ;;
  *)
    accept=(-m "mahjong_lab.scripts.run_${task}")
    for flag in --arm-shift-mm --arm-turn-deg --cam-shift-mm --cam-turn-deg \
      --tray-shift-mm --tray-turn-deg; do
      value="$(sed -nE "s/.*${flag} ([^ ]+).*/\1/p" <<<"${CMD}")"
      [[ -n "${value}" ]] && mode+=("${flag}" "${value}")
    done
    if [[ " ${CMD} " == *" --start-still "* ]]; then
      mode+=(--start-still-steps "$(sed -nE 's/.*--skip-frames ([^ ]+).*/\1/p' <<<"${CMD}")")
    fi
    if [[ " ${CMD} " == *" --cam-"* ]]; then
      mode+=(--frames-out ~/acceptance_frames.npz)
    fi
    ;;
esac
[[ "${SKIP_ACCEPTANCE:-}" == 1 ]] && touch ~/ACCEPTED
if [[ ! -e ~/ACCEPTED ]]; then
  echo "[rec] acceptance $(date -u +%T)"
  "${PY}" "${accept[@]}" --faces "${faces}" --envs 16 --episodes 8 \
    --start-offset-deg 5 "${mode[@]}" --physics isaacsim_physx --device cuda:0 \
    2>&1 | quiet | tee ~/acceptance.log
  ended="$(grep -a '^ended:' ~/acceptance.log | tail -1)"
  successes="$(sed -nE 's/.*success ([0-9]+).*/\1/p' <<<"${ended}")"
  echo "[rec] acceptance: ${ended:-no result}"
  if [[ -z "${successes}" ]] || ((successes < ACCEPT_MIN)) ||
    [[ "${ended}" == *pushed* ]]; then
    echo "[rec] acceptance failed"
    exit 3
  fi
  touch ~/ACCEPTED
fi

# record.py's dataset_name: <task><NN>_<set>, NN the registered task's tiles.
dataset="$("${PY}" -c "import sys
from mahjong_lab.tasks.rack.config.so101 import TASKS as RACK
from mahjong_lab.tasks.stand.config.so101 import TASKS as STAND
from mahjong_lab.tasks.tray.config.so101 import TASKS as TRAY
task, faces = sys.argv[1:]
kinds = {'stand_rack': 'StandRack', 'rack': 'Rack'}
tasks = {'tray': TRAY, 'stand': STAND}.get(task) or [
    (n, f) for k, n, f in RACK if k == kinds[task]
]
print('%s%02d_%s' % (task, next(n for n, f in tasks if f == faces), faces))" \
  "${task}" "${faces}")" || exit 1
root="$(sed -nE 's/.*--root ([^ ]+).*/\1/p' <<<"${CMD}")/${dataset}"
episodes="$(sed -nE 's/.*--episodes ([0-9]+).*/\1/p' <<<"${CMD}")"
# A recording begun elsewhere and pushed resumes from the Hub's copy.
if [[ -n "${HUB_DATASET:-}" && ! -f "${root}/meta/info.json" ]]; then
  "${UV}" run --frozen --no-dev python - "${HUB_DATASET}" "${root}" <<'EOF' || exit 7
import sys

from huggingface_hub import HfApi, snapshot_download

repo, root = sys.argv[1:3]
if "meta/info.json" in HfApi().list_repo_files(repo, repo_type="dataset"):
    snapshot_download(repo, repo_type="dataset", local_dir=root)
    print(f"[rec] resuming from {repo}", flush=True)
EOF
fi

# The dataset's episodes so far, 0 before it has any.
recorded() {
  python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["total_episodes"])' \
    "${root}/meta/info.json" 2>/dev/null || echo 0
}

# Checks the dataset's $1 episodes and, with HUB_DATASET set, pushes it;
# exits 4, 5 or 6 if that fails.
publish() {
  echo "[rec] check ${root}: $1 episodes"
  "${UV}" run --frozen --no-dev python src/data/hover_dwell.py "${root}" \
    --check || exit 4
  "${UV}" run --frozen --no-dev python src/data/check_dataset.py "${root}" \
    "$1" >~/check_dataset.log 2>&1
  local rc=$?
  grep -aE "^(episodes|videos|length|sampled|\[check\])|Error" ~/check_dataset.log
  ((rc == 0)) || exit 5
  if [[ -n "${HUB_DATASET:-}" ]]; then
    echo "[rec] push ${root} to ${HUB_DATASET} $(date -u +%T)"
    local card=()
    [[ -f ~/card.md ]] && card=(--description_file ~/card.md)
    "${UV}" run --frozen --no-dev python src/data/push_to_hub.py "${root}" \
      "${HUB_DATASET}" ${card[@]+"${card[@]}"} || exit 6
    echo "[rec] pushed $1 episodes $(date -u +%T)"
  fi
}

# PUSH_EVERY records that many episodes at a time, each stretch checked and
# pushed before the next: record.py resumes from the dataset's count.
step="${PUSH_EVERY:-${episodes}}"
target="$(recorded)"
while ((target < episodes)); do
  target=$((target + step > episodes ? episodes : target + step))
  cmd="$(sed -E "s/--episodes [0-9]+/--episodes ${target}/" <<<"${CMD}")"
  echo "[rec] record to ${target} $(date -u +%T)"
  # cmd is left unquoted on purpose so it splits into flags.
  # shellcheck disable=SC2086
  "${PY}" -m mahjong_lab.scripts.record ${cmd} --physics isaacsim_physx \
    --device cuda:0 2>&1 | quiet
  rc="${PIPESTATUS[0]}"
  echo "[rec] record exited ${rc} $(date -u +%T)"
  if ((rc != 0)); then
    # What was recorded before the failure is pushed, not lost with the
    # instance.
    n="$(recorded)"
    ((n > 0)) && publish "${n}"
    exit "${rc}"
  fi
  publish "${target}"
done
