#!/usr/bin/env bash
#
# Run the Newton scripted policy of every mahjong level but the shelved ones,
# headless in the isaaclab3-newton-cpu:c9f9e22 image, one container per level
# in parallel, and print each level's success rate. Levels go by their task
# name, as in the task ids.
# Logs go to outputs/benchmark/<level>.log.
#
# Usage:
#   scripts/benchmark_newton_levels.sh [EPISODES] [SEED]
#
# 100 episodes each took about 5 minutes on a 10-CPU Docker VM.

set -euo pipefail

episodes="${1:-100}"
seed="${2:-0}"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
log_dir="${project_root}/outputs/benchmark"
mkdir -p "${log_dir}"

levels=(ReachSingle ReachFixed ReachRandom TrayRound TrayRect Stand RackOne RackTwo)

# The module and its flags for a level; macOS's bash 3.2 has no associative
# arrays.
command_for() {
  case "$1" in
    ReachSingle) echo "env.lightbox.newton.reach --task single" ;;
    ReachFixed) echo "env.lightbox.newton.reach --task fixed" ;;
    ReachRandom) echo "env.lightbox.newton.reach --task random" ;;
    TrayRound) echo "env.lightbox.newton.pick_place --tray round_5mm" ;;
    TrayRect) echo "env.lightbox.newton.pick_place" ;;
    Stand) echo "env.lightbox.newton.stand_tile" ;;
    RackOne) echo "env.lightbox.newton.rack --task rack_one" ;;
    RackTwo) echo "env.lightbox.newton.rack" ;;
  esac
}

for level in "${levels[@]}"; do
  # shellcheck disable=SC2046  # the module and its flags are split on purpose
  docker run --rm \
    --cpus 2 --memory 4g --pids-limit 512 \
    -v "${project_root}:/workspace:ro" \
    -v isaaclab-cpu-cache:/root/.cache \
    -w /workspace -e PYTHONPATH=/workspace/src \
    isaaclab3-newton-cpu:c9f9e22 \
    /opt/IsaacLab/.venv/bin/python -m $(command_for "${level}") \
    --headless --episodes "${episodes}" --seed "${seed}" --min-success 0 \
    >"${log_dir}/${level}.log" 2>&1 &
done
wait

for level in "${levels[@]}"; do
  result="$(grep -E '^success' "${log_dir}/${level}.log" || echo 'no result; see the log')"
  echo "${level}: ${result}"
done
