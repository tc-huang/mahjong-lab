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
