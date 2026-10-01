#!/usr/bin/env bash
#
# Develop the light box Isaac Lab tasks (src/env/lightbox) on RunPod via SkyPilot.
# Run from the repository root. Modules take Isaac Lab's launcher arguments and
# presets, so the physics and the display are chosen per command:
#
#   ACCEPT_EULA=Y skypilot/isaaclab/lab.sh up        provision, install, smoke test
#   skypilot/isaaclab/lab.sh run -m <module> [args]  sync the repo, run headless
#   skypilot/isaaclab/lab.sh viser -m <module> ...   run with --viz viser, tunnel :8080
#   skypilot/isaaclab/lab.sh gui -m <module> ...     run on the VNC display (--viz kit)
#   skypilot/isaaclab/lab.sh vnc                     tunnel + TigerVNC viewer
#   skypilot/isaaclab/lab.sh pull <remote dir> <local dir>
#   skypilot/isaaclab/lab.sh convert <raw dir> <name> [args]  npz -> dataset/<name>
#   skypilot/isaaclab/lab.sh down
#
# e.g. skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.scripted_rack \
#        --task Mahjong-Pick-SO101-v0 --num_envs 4 physics=isaacsim_physx
#
# CLUSTER (default isaaclab) names the cluster. The pod's ports stay closed;
# viewers go through SSH tunnels to localhost.

set -euo pipefail

readonly CLUSTER="${CLUSTER:-isaaclab}"
readonly TASK_YAML=skypilot/isaaclab/lab.yaml
readonly VIEWER=/Applications/TigerVNC.app/Contents/MacOS/vncviewer
readonly VENV_PYTHON=/root/IsaacLab/.venv/bin/python

err() {
  echo "[$(date +%H:%M:%S)] $*" >&2
}

usage() {
  sed -n '3,21p' "$0" >&2
  exit 64
}

# Every sky call passes the same license opt-in and registry secret.
sky_args() {
  echo --secret-file .env --env "ACCEPT_EULA=${ACCEPT_EULA:-Y}"
}

up() {
  if [[ "${ACCEPT_EULA:-}" != Y ]]; then
    err "Set ACCEPT_EULA=Y to accept the NVIDIA Isaac Sim license."
    exit 1
  fi
  # shellcheck disable=SC2046
  sky launch -y -c "${CLUSTER}" $(sky_args) "${TASK_YAML}"
}

run() {
  [[ $# -gt 0 ]] || usage
  # shellcheck disable=SC2046
  sky exec "${CLUSTER}" $(sky_args) --workdir . "${TASK_YAML}" \
    --env "CMD=$*"
}

viser() {
  [[ $# -gt 0 ]] || usage
  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8080:localhost:8080 "${CLUSTER}" &
  local tunnel_pid=$!
  trap 'kill "${tunnel_pid}" 2>/dev/null || true' EXIT
  err "Viser on http://localhost:8080 once the scene is up."
  run "$@" --viz viser
}

gui() {
  [[ $# -gt 0 ]] || usage
  # sky exec syncs the repo; gui.sh then runs the command on the VNC display,
  # from the synced repo rather than gui.sh's default /workspace/isaaclab.
  run -c pass
  # The command line is meant to expand here, then run there.
  # shellcheck disable=SC2029
  ssh "${CLUSTER}" 'bash -s --' env -C /root/sky_workdir \
    OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1 \
    PYTHONPATH=/root/sky_workdir/src "${VENV_PYTHON}" "$@" \
    <skypilot/isaac/gui.sh
  err "Open it with: skypilot/isaaclab/lab.sh vnc"
}

vnc() {
  local passwd tunnel_pid
  [[ -x "${VIEWER}" ]] || {
    err "TigerVNC viewer not found: brew install --cask tigervnc-viewer"
    exit 1
  }
  passwd="$(mktemp)"
  ssh "${CLUSTER}" cat /root/.vnc/passwd >"${passwd}"
  ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:5901:localhost:5901 "${CLUSTER}" &
  tunnel_pid=$!
  trap 'rm -f "${passwd}"; kill "${tunnel_pid}" 2>/dev/null || true' EXIT
  # The viewer does not retry, so wait for the tunnel to answer first.
  local tries=0
  until nc -z 127.0.0.1 5901 2>/dev/null; do
    ((++tries < 30)) || {
      err "The tunnel to ${CLUSTER} did not come up."
      exit 1
    }
    sleep 1
  done
  # Tight + JPEG keeps a full-screen update near 76 KB (skypilot/isaac/README.md).
  "${VIEWER}" -AutoSelect=0 -PreferredEncoding=Tight -QualityLevel=5 \
    -CompressLevel=6 -RemoteResize=0 -passwd "${passwd}" localhost:5901
}

pull() {
  [[ $# -eq 2 ]] || usage
  local remote="$1" local_dir="$2"
  mkdir -p "${local_dir}"
  rsync -avz "${CLUSTER}:sky_workdir/${remote%/}/" "${local_dir}/"
}

# The episodes of scripted_rack.py --dataset_dir to a LeRobot dataset, made
# on the pod (the raw episodes are gigabytes each) and pulled to dataset/<name>.
convert() {
  [[ $# -ge 2 ]] || usage
  local raw="$1" name="$2"
  shift 2
  run -c pass
  # LeRobot runs in the repository's own uv environment, not Isaac Lab's; it
  # will not write into an existing dataset.
  # shellcheck disable=SC2029
  ssh "${CLUSTER}" "cd ~/sky_workdir && rm -rf 'dataset/${name}' && \
    ~/.local/bin/uv run --frozen --no-dev src/data/sim_to_lerobot.py '${raw}' \
    --repo-id 'local/${name}' --root 'dataset/${name}' --streaming-encoding $*"
  pull "dataset/${name}" "dataset/${name}"
}

main() {
  local cmd="${1:-}"
  [[ -n "${cmd}" ]] || usage
  shift
  case "${cmd}" in
    up) up ;;
    run) run "$@" ;;
    viser) viser "$@" ;;
    gui) gui "$@" ;;
    vnc) vnc ;;
    pull) pull "$@" ;;
    convert) convert "$@" ;;
    down) sky down -y "${CLUSTER}" ;;
    *) usage ;;
  esac
}

main "$@"
