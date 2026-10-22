#!/usr/bin/env bash
# Records scripted reach episodes into dataset/sim_raw/reach_single, or
# OUT_DIR if set.
# Extra arguments go to env.lightbox.newton.record_reach, e.g.
# --task fixed --episodes 4.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out_dir="${OUT_DIR:-${project_root}/dataset/sim_raw/reach_single}"
mkdir -p "${out_dir}"

docker run --rm \
  --cpus 2 --memory 4g --pids-limit 512 \
  -v "${project_root}:/workspace:ro" \
  -v "${out_dir}:/out" \
  -v isaaclab-cpu-cache:/root/.cache \
  -w /workspace -e PYTHONPATH=/workspace/src \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.record_reach \
  --out /out "$@"
