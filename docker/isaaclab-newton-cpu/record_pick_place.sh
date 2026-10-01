#!/usr/bin/env bash
# Records scripted pick-and-place episodes into dataset/sim_raw/pick_place,
# or OUT_DIR if set.
# Extra arguments go to examples/record_pick_place.py, e.g. --episodes 50.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out_dir="${OUT_DIR:-${project_root}/dataset/sim_raw/pick_place}"
mkdir -p "${out_dir}"

docker run --rm \
  --cpus 2 --memory 4g --pids-limit 512 \
  -v "${project_root}:/workspace:ro" \
  -v "${out_dir}:/out" \
  -v isaaclab-cpu-cache:/root/.cache \
  isaaclab3-newton-cpu:develop \
  /opt/IsaacLab/.venv/bin/python /workspace/examples/record_pick_place.py \
  --out /out "$@"
