#!/bin/bash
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
# The setup of the training jobs (cloud/jobs/train_*.yaml), run from the
# repository's root on the host: uv, the system libraries and the repository's
# environment, then what the training needs (train.py).

set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="${HOME}/.local/bin:${PATH}"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt-get update -qq
sudo apt-get install -y -qq libgl1 libglib2.0-0
uv sync --no-dev
# gym-pusht's opencv-python and lerobot's opencv-python-headless both install
# into cv2/, and how the two land can leave it unimportable ("partially
# initialized module 'cv2'"): keep the headless one alone.
if ! uv run --no-dev python -c "import cv2" 2>/dev/null; then
  rm -rf .venv/lib/python3*/site-packages/cv2
  uv pip install -q --reinstall --no-deps \
    "$(uv export --frozen --no-dev --no-hashes | grep -o '^opencv-python-headless==[^ ;]*')"
  uv run --no-dev python -c "import cv2"
fi
exec uv run --no-dev python cloud/jobs/train.py setup
