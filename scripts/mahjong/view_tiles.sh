#!/usr/bin/env bash
#
# Start the mahjong tile viewer (src/mahjong_lab/scripts/tile_viewer.py) in the
# isaaclab3-newton-cpu:v3.0.0 image, in the background, on
# http://localhost:8080. Arguments go to the viewer, e.g. --layout catalog.
#
# Usage:
#   scripts/mahjong/view_tiles.sh [--layout single|catalog|full] [--headless]
#
# Build the image as in ../../../docker/isaaclab-newton-cpu/README.md#build-and-smoke-test.

set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
container=mahjong-tile-view
docker run --detach --rm \
  --name "${container}" \
  --cpus 2 --memory 4g --pids-limit 512 \
  -p 127.0.0.1:8080:8080 \
  -v "${project_root}:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache \
  -w /workspace -e PYTHONPATH=/workspace/src \
  isaaclab3-newton-cpu:v3.0.0 \
  /opt/IsaacLab/.venv/bin/python -m mahjong_lab.scripts.tile_viewer "$@"
echo "Viewer: http://localhost:8080"
echo "Logs: docker logs -f ${container}"
echo "Stop: docker stop ${container}"
