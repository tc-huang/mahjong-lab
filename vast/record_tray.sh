#!/bin/bash
#
# A run for skypilot/isaaclab/lab.yaml on vast.ai (vast_train.py --run): the
# tray policy's PhysX acceptance, then src/env/mahjong/tools/record.py with
# the arguments in CMD, then hover_dwell.py's check of the dataset. Exits 3
# if the acceptance fails, before anything is recorded: 128 episodes, at
# least ACCEPT_MIN of them successes and none pushing a tile. A rerun
# skips a passed acceptance and resumes the recording, as record.py does.
#
#   vast_train.py --state rec launch --task skypilot/isaaclab/lab.yaml \
#     --run vast/record_tray.sh --env ACCEPT_EULA=Y \
#     --env CMD="--task tray --faces twos --detour ... --root dataset/<name>"

set -uo pipefail
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1
export PYTHONPATH=~/sky_workdir/src
cd ~/sky_workdir || exit 1
readonly PY=~/IsaacLab/.venv/bin/python
readonly ACCEPT_MIN=125

# PhysX tensors warns about every prim that is not a rigid body.
quiet() {
  grep --line-buffered -v 'Failed to find rigid body at'
}

# The acceptance takes the policy's flags from CMD: --detour or --perturb.
mode=()
[[ " ${CMD} " == *" --detour "* ]] && mode=(--detour)
[[ " ${CMD} " == *" --perturb "* ]] && mode=(--perturb)
if [[ ! -e ~/ACCEPTED ]]; then
  echo "[rec] acceptance $(date -u +%T)"
  "${PY}" -m env.mahjong.tools.run_tray --faces twos --envs 16 --episodes 8 \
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

echo "[rec] record $(date -u +%T)"
# CMD is left unquoted on purpose so it splits into flags.
# shellcheck disable=SC2086
"${PY}" -m env.mahjong.tools.record ${CMD} --physics isaacsim_physx \
  --device cuda:0 2>&1 | quiet
rc="${PIPESTATUS[0]}"
echo "[rec] record exited ${rc} $(date -u +%T)"
((rc == 0)) || exit "${rc}"

root="$(sed -nE 's/.*--root ([^ ]+).*/\1/p' <<<"${CMD}")"
echo "[rec] check ${root}"
~/.local/bin/uv run --frozen --no-dev python src/data/hover_dwell.py \
  "${root}/tray07_twos" --check
