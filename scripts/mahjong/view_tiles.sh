#!/usr/bin/env bash
#
# Start the mahjong tile viewer (src/mahjong_lab/scripts/tile_viewer.py) in the
# mahjong-newton-cpu image, in the background, on
# http://localhost:8080. Arguments go to the viewer, e.g. --layout catalog.
#
# Usage:
#   scripts/mahjong/view_tiles.sh [--layout single|catalog|full] [--headless]
#
# Build the image from the repository root: docker build -t mahjong-newton-cpu -f docker/Dockerfile .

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
  mahjong-newton-cpu \
  /opt/IsaacLab/.venv/bin/python -m mahjong_lab.scripts.tile_viewer "$@"
echo "Viewer: http://localhost:8080"
echo "Logs: docker logs -f ${container}"
echo "Stop: docker stop ${container}"
