#!/usr/bin/env bash
#
# Start a Newton viewer in the isaaclab3-newton-cpu:c9f9e22 image, in the
# background, on http://localhost:8080. Arguments after the viewer name go to
# its module, e.g. `scripts/newton/newton_view.sh rack --task pick`.
#
# Usage:
#   scripts/newton/newton_view.sh {lightbox|pick_place|stand_tile|hand|rack|reach|mahjong} [args...]
#
# Build the image as in ../docker/isaaclab-newton-cpu/README.md#build-and-smoke-test.

set -euo pipefail

usage() {
  echo "Usage: $0 {lightbox|pick_place|stand_tile|hand|rack|reach|mahjong} [args...]" >&2
  exit 2
}

[[ $# -ge 1 ]] || usage
name="$1"
shift

case "${name}" in
  lightbox) module=env.lightbox.newton.scene ;;
  pick_place | stand_tile | hand | rack | reach) module="env.lightbox.newton.${name}" ;;
  mahjong) module=env.lightbox.newton.mahjong_viewer ;;
  *) usage ;;
esac

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
container="${name//_/-}-newton-view"

docker run --detach --rm \
  --name "${container}" \
  --cpus 2 --memory 4g --pids-limit 512 \
  -p 127.0.0.1:8080:8080 \
  -v "${project_root}:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache \
  -w /workspace -e PYTHONPATH=/workspace/src \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m "${module}" "$@"

echo "Viewer: http://localhost:8080"
echo "Logs: docker logs -f ${container}"
echo "Stop: docker stop ${container}"
