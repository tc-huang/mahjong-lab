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
# The setup of every Isaac Lab job (cloud/jobs/*.yaml), lab.yaml among
# them, run from the repository's root
# on the host: the system libraries Kit loads, where the image lacks them;
# checks of the NVIDIA driver and the graphics libraries the host exposes;
# uv; the arm's meshes; and Isaac Lab at ISAACLAB_REF with its ov, viser and
# video extras, and isaacsim unless PHYSICS is ovphysx. It
# takes ACCEPT_EULA, MIN_DRIVER, ISAACLAB_REF and PHYSICS from the job's
# envs.
#
# The public base image the jobs run on lacks the libraries, and gets them
# here, with the NVIDIA Vulkan and EGL loader files.

set -euo pipefail
cd "$(dirname "$0")/../.."
# nvcr.io/nvidia/isaac-lab:3.0.0 sets these for its own /opt/isaaclab-venv
# on system Python: they would sync Isaac Lab and the repository into that
# venv, and --managed-python refuses them.
unset UV_PYTHON UV_PYTHON_PREFERENCE UV_PROJECT_ENVIRONMENT
if [ "${ACCEPT_EULA:-}" != Y ]; then
  echo "Set ACCEPT_EULA=Y to accept the Isaac Sim license." >&2
  exit 1
fi
KIT_LIBS=(
  libgl1 libglu1-mesa libegl1 libgles2 libvulkan1 libxt6 libsm6 libice6
  libxrandr2 libxinerama1 libxcursor1 libxi6 libxkbcommon0 libxkbcommon-x11-0
  libxext6 libx11-6 libxrender1 libxfixes3 libnss3 libatomic1 libgomp1 git
)
missing=()
for lib in "${KIT_LIBS[@]}"; do
  dpkg -s "${lib}" >/dev/null 2>&1 || missing+=("${lib}")
done
if ((${#missing[@]})); then
  echo "[setup] installing ${missing[*]}"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    "${missing[@]}" >/dev/null
fi
if [ ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -e /etc/vulkan/icd.d/nvidia_icd.json ]; then
  mkdir -p /usr/share/vulkan/icd.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}\n' \
    >/usr/share/vulkan/icd.d/nvidia_icd.json
fi
if [ ! -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
  mkdir -p /usr/share/glvnd/egl_vendor.d
  printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
    >/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi
driver=$(nvidia-smi --id=0 --query-gpu=driver_version --format=csv,noheader)
if [ "$(printf '%s\n' "${MIN_DRIVER}" "${driver}" | sort -V | head -n1)" != "${MIN_DRIVER}" ]; then
  echo "NVIDIA driver ${driver} is older than ${MIN_DRIVER}; relaunch for another host." >&2
  exit 1
fi
if ! ldconfig -p | grep -q libGLX_nvidia; then
  echo "Host did not expose NVIDIA graphics/Vulkan libraries." >&2
  exit 1
fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="${HOME}/.local/bin:${PATH}"
# The arm's meshes are fetched, not committed (assets/robots/so_follower/README.md).
uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
# webcam_mount_wrist.usdc is gitignored, so the code's archive lacks it.
uv run assets/robots/so_follower/build_so_follower.py
if [ ! -d "${HOME}/IsaacLab/.git" ]; then
  git init -q "${HOME}/IsaacLab"
  git -C "${HOME}/IsaacLab" remote add origin https://github.com/isaac-sim/IsaacLab.git
fi
git -C "${HOME}/IsaacLab" fetch -q --depth 1 origin "${ISAACLAB_REF}"
git -C "${HOME}/IsaacLab" checkout -q FETCH_HEAD
# video: moviepy and imageio-ffmpeg, which v0's scripted_rack.py --video_dir
# used (archive/v0); nothing in src/ or scripts/ does now.
# ov: OvPhysX and OVRTX, for physics=ovphysx; a process runs them or
# Kit, never both.
# A job on PHYSICS=ovphysx runs no Kit, so it needs no Isaac Sim: it can
# set up on a plain CUDA image, as a community host's, without pulling
# Isaac Sim's wheels.
extras=(--extra ov --extra viser --extra video)
[ "${PHYSICS:-}" = ovphysx ] || extras+=(--extra isaacsim)
(cd "${HOME}/IsaacLab" && uv sync --managed-python "${extras[@]}")
