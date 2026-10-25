#!/bin/bash
#
# A run for cloud/skypilot/isaaclab/lab.yaml on vast.ai (vast_train.py --run): the
# tray policy's PhysX acceptance, then src/mahjong_lab/tools/record.py with
# the arguments in CMD, then the dataset's checks: hover_dwell.py's holds
# and src/data/check_dataset.py's count and videos; then, with HUB_DATASET set,
# the push there, with ~/card.md as its card if present, so the recording
# does not live only on the instance. Exits 3 if the acceptance fails,
# before anything is recorded (128 episodes, at least ACCEPT_MIN of them
# successes and none pushing a tile), 4 or 5 if a check fails and 6 if the
# push does; nothing is pushed unless the checks pass. A rerun skips a
# passed acceptance and resumes the recording, as record.py does; on a new
# instance, from HUB_DATASET's copy, exiting 7 if it cannot be fetched.
#
#   vast_train.py --state rec launch --task cloud/skypilot/isaaclab/lab.yaml \
#     --run cloud/vast/record_tray.sh --env ACCEPT_EULA=Y \
#     --env CMD="--task tray --faces twos --detour ... --root dataset/<name>" \
#     --env HUB_DATASET=<user>/<repo> --secret HF_TOKEN=<scoped token's name>

set -uo pipefail
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1
export PYTHONPATH=~/sky_workdir/src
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
# ~/acceptance_frames.npz to look at.
faces="$(sed -nE 's/.*--faces ([^ ]+).*/\1/p' <<<"${CMD}")"
faces="${faces:-twos}"
mode=()
[[ " ${CMD} " == *" --detour "* ]] && mode=(--detour)
[[ " ${CMD} " == *" --perturb "* ]] && mode=(--perturb)
[[ " ${CMD} " == *" --vary "* ]] && mode+=(--vary)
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
if [[ ! -e ~/ACCEPTED ]]; then
  echo "[rec] acceptance $(date -u +%T)"
  "${PY}" -m mahjong_lab.tools.run_tray --faces "${faces}" --envs 16 --episodes 8 \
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

# record.py's dataset_name: tray<NN>_<set>.
dataset="$("${PY}" -c "import sys
from mahjong_lab.tasks.tray.config.so101 import TASKS
print('tray%02d_%s' % next((n, f) for n, f in TASKS if f == sys.argv[1]))" "${faces}")" || exit 1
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

echo "[rec] record $(date -u +%T)"
# CMD is left unquoted on purpose so it splits into flags.
# shellcheck disable=SC2086
"${PY}" -m mahjong_lab.tools.record ${CMD} --physics isaacsim_physx \
  --device cuda:0 2>&1 | quiet
rc="${PIPESTATUS[0]}"
echo "[rec] record exited ${rc} $(date -u +%T)"
((rc == 0)) || exit "${rc}"

echo "[rec] check ${root}"
"${UV}" run --frozen --no-dev python src/data/hover_dwell.py "${root}" \
  --check || exit 4
"${UV}" run --frozen --no-dev python src/data/check_dataset.py "${root}" \
  "${episodes}" >~/check_dataset.log 2>&1
rc=$?
grep -aE "^(episodes|videos|length|sampled|\[check\])|Error" ~/check_dataset.log
((rc == 0)) || exit 5
if [[ -n "${HUB_DATASET:-}" ]]; then
  echo "[rec] push ${root} to ${HUB_DATASET} $(date -u +%T)"
  card=()
  [[ -f ~/card.md ]] && card=(--description_file ~/card.md)
  "${UV}" run --frozen --no-dev python src/data/push_to_hub.py "${root}" \
    "${HUB_DATASET}" "${card[@]}" || exit 6
  echo "[rec] pushed $(date -u +%T)"
fi
