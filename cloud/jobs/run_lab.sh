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
# Run an Isaac Lab job's script (cloud/jobs/*.py) with Isaac Lab's Python,
# from the repository's root, as every Isaac Lab job's run does:
#   bash cloud/jobs/run_lab.sh cloud/jobs/accept.py
# Kit reads OMNI_KIT_* for a non-interactive start, as root. OMP_NUM_THREADS
# defaults to 4: OpenMP otherwise sizes its pools by the cores the container
# sees, and on a host whose CPU quota was far under them (cloud/README.md)
# a recording ran a quarter as fast. The image's UV_* envs go, as in
# setup_lab.sh: record.py converts with the repository's own uv environment.

set -uo pipefail
cd "$(dirname "$0")/../.." || exit 1
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1
export PYTHONPATH="${PWD}/src"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PATH="${HOME}/.local/bin:${PATH}"
unset UV_PYTHON UV_PYTHON_PREFERENCE UV_PROJECT_ENVIRONMENT
exec "${HOME}/IsaacLab/.venv/bin/python" "$@"
