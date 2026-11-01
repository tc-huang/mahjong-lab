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
# What the training jobs (cloud/jobs/train_*.yaml) share, sourced by their
# setup and run from the repository's root on the host: DATASET, the
# dataset's directory under ~/datasets, defaulting to DATASET_REPO's name, uv
# on the PATH, and the functions below.

DATASET="${DATASET:-${DATASET_REPO##*/}}"
export PATH="${HOME}/.local/bin:${PATH}"

train_checks() {
  [ -n "$GIT_COMMIT" ] || { echo "No GIT_COMMIT: launch with cloud/vast/vast.py" >&2; exit 1; }
  [ -n "$DATASET" ] || { echo "Set DATASET_REPO, or DATASET, the dataset's directory under ~/datasets" >&2; exit 1; }
  # A model is named after what it trained on, for the datasets its runs
  # make to be named after it (mahjong_lab.dataset_names.run_name).
  case "${HUB_REPO##*/}" in
    "" | "${POLICY}_${DATASET}" | "${POLICY}_${DATASET}"_*) ;;
    *) echo "HUB_REPO is to be <owner>/${POLICY}_${DATASET}[_<variant>]" >&2; exit 1 ;;
  esac
}

train_install() {
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  sudo apt-get update -qq
  sudo apt-get install -y -qq libgl1 libglib2.0-0
  uv sync --no-dev
}

# fetch <repo> <model|dataset> <revision> <dir>
# The hf CLI of huggingface_hub 1.16.1 exits 1 even when it succeeds, so the
# Python API downloads instead. A download that fails or stalls past 15 minutes
# fails the setup, and the host then stops itself instead of billing on.
fetch() {
  timeout 900 uv run --no-dev python -c "from huggingface_hub import \
snapshot_download; snapshot_download('$1', repo_type='$2', revision='$3', \
local_dir='$4')" || { echo "Downloading $1 failed or took 15 minutes" >&2; exit 1; }
}

# RESUME_REPO holds the checkpoints HUB_REPO's pushes bring, and RESUME=1
# resumes from it.
train_resume_checks() {
  if [ -n "$RESUME_REPO" ] && [ -z "$HUB_REPO" ]; then
    echo "RESUME_REPO is pushed with HUB_REPO's checkpoints: set HUB_REPO" >&2
    exit 1
  fi
  if [ "$RESUME" = 1 ] && [ -z "$RESUME_REPO" ]; then
    echo "RESUME=1 resumes from RESUME_REPO: set it" >&2
    exit 1
  fi
}

# fetch_resume <repo>
# The newest checkpoint of repo, whole, to ~/resume; the path of its
# train_config.json goes to ~/resume_config, for the run to resume from. A
# download that fails or stalls past 30 minutes fails the setup, as fetch's does.
fetch_resume() {
  timeout 1800 uv run --no-dev python - "$1" "$HOME/resume" <<'EOF' \
    || { echo "Downloading the checkpoint of $1 failed or took 30 minutes" >&2; exit 1; }
import sys
from pathlib import Path

from lerobot.common.train_utils import resolve_resume_checkpoint

step = resolve_resume_checkpoint(sys.argv[1], Path(sys.argv[2]))
config = step / "pretrained_model" / "train_config.json"
(Path.home() / "resume_config").write_text(str(config))
print("resuming from", config)
EOF
}
