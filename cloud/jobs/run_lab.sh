#!/bin/bash
#
# Run an Isaac Lab job's script (cloud/jobs/*.py) with Isaac Lab's Python,
# from the repository's root, as every Isaac Lab job's run does:
#   bash cloud/jobs/run_lab.sh cloud/jobs/accept.py
# Kit reads OMNI_KIT_* for a non-interactive start, as root. OMP_NUM_THREADS
# defaults to 4: OpenMP otherwise sizes its pools by the cores the container
# sees, and on a host whose CPU quota was far under them (cloud/vast/README.md)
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
