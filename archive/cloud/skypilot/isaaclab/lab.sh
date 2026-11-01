#!/usr/bin/env bash
#
# Develop the mahjong Isaac Lab tasks (src/mahjong_lab) on RunPod via SkyPilot.
# Run from the repository root. Modules take Isaac Lab's launcher arguments and
# presets, so the physics and the display are chosen per command:
#
#   ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up        provision, install, smoke test
#   cloud/skypilot/isaaclab/lab.sh run -m <module> [args]  sync the repo, run headless
#   cloud/skypilot/isaaclab/lab.sh viser -m <module> ...   run with --viz viser, tunnel :8080
#   cloud/skypilot/isaaclab/lab.sh gui -m <module> ...     run on the VNC display (--viz kit)
#   cloud/skypilot/isaaclab/lab.sh vnc                     tunnel + TigerVNC viewer
#   cloud/skypilot/isaaclab/lab.sh pull <remote dir> <local dir>
#   cloud/skypilot/isaaclab/lab.sh push <local dir> <remote dir>
#   cloud/skypilot/isaaclab/lab.sh down
#
# e.g. cloud/skypilot/isaaclab/lab.sh run -m mahjong_lab.scripts.run_reach \
#        --envs 4 --physics isaacsim_physx --device cuda:0
#
# CLUSTER (default isaaclab) names the cluster. The pod's ports stay closed;
# viewers go through SSH tunnels to localhost.
#
# up retries on another host, up to UP_TRIES (default 3) launches, when the
# host is the problem: no GPU left, a driver older than lab.yaml's MIN_DRIVER,
# no NVIDIA graphics libraries, or no pod within UP_PULL_MINUTES (default 25)
# while the large image pulls, or a smoke test slower than UP_MAX_SMOKE_MS
# (default 150) per step: hosts with the same GPU can differ by 7 times or
# more. The smoke-test check is paused for now: lab.yaml's smoke test is v1's,
# which prints no time per step, and UP_MAX_SMOKE_MS was measured on v0's; it
# waits to be measured again on v1. Other failures keep the cluster for
# debugging.
# UP_GPUS (e.g. RTX5090:1) launches on that GPU instead of lab.yaml's choice;
# run and gui need the same UP_GPUS for a GPU outside lab.yaml's list, as
# sky exec otherwise asks the cluster for lab.yaml's and is refused.

set -euo pipefail

readonly CLUSTER="${CLUSTER:-isaaclab}"
readonly TASK_YAML=cloud/skypilot/isaaclab/lab.yaml
readonly VIEWER=/Applications/TigerVNC.app/Contents/MacOS/vncviewer
readonly UP_TRIES="${UP_TRIES:-3}"
readonly UP_PULL_MINUTES="${UP_PULL_MINUTES:-25}"
# A40s took 29 to 40 ms per step and an RTX 4090 24, but one slow RTX 4090
# host 377, and it then recorded 5 times or more slower.
readonly UP_MAX_SMOKE_MS="${UP_MAX_SMOKE_MS:-150}"
# What lab.yaml's setup prints when the host, not the code, is at fault.
readonly HOST_FAULTS='relaunch for another host|did not expose NVIDIA graphics'

err() {
  echo "[$(date +%H:%M:%S)] $*" >&2
}

usage() {
  sed -n '3,/^$/p' "$0" >&2
  exit 64
}

# Every sky call passes the same license opt-in.
sky_args() {
  echo --env "ACCEPT_EULA=${ACCEPT_EULA:-Y}"
}

# One sky launch, its output also in $1. Returns 0 once up, 2 if the pod did
# not start within UP_PULL_MINUTES, else sky launch's status.
launch_once() {
  local log="$1" pid status=0
  local deadline=$((SECONDS + UP_PULL_MINUTES * 60))
  # shellcheck disable=SC2046
  sky launch -y -c "${CLUSTER}" $(sky_args) ${UP_GPUS:+--gpus "${UP_GPUS}"} \
    "${TASK_YAML}" > >(tee "${log}") 2>&1 &
  pid=$!
  while kill -0 "${pid}" 2>/dev/null; do
    if ((SECONDS > deadline)) && ! grep -aq "Cluster launched" "${log}"; then
      err "${CLUSTER}: no pod after ${UP_PULL_MINUTES} min; giving up on this host."
      kill "${pid}" 2>/dev/null || true
      wait "${pid}" 2>/dev/null || true
      return 2
    fi
    sleep 10
  done
  wait "${pid}" || status=$?
  return "${status}"
}

# Prints the smoke test's ms per step from a launch's output in $1, and
# succeeds, if it is over UP_MAX_SMOKE_MS. No smoke test, no verdict: paused
# until v1's smoke test prints it (see the top of this file).
smoke_too_slow() {
  local ms
  ms="$(grep -aoE '\[smoke\] .*\([0-9]+ ms per step\)' "$1" |
    grep -oE '[0-9]+ ms per step' | tail -1 | cut -d' ' -f1)"
  [[ -n "${ms}" ]] && ((ms > UP_MAX_SMOKE_MS)) && echo "${ms}"
}

up() {
  if [[ "${ACCEPT_EULA:-}" != Y ]]; then
    err "Set ACCEPT_EULA=Y to accept the NVIDIA Isaac Sim license."
    exit 1
  fi
  local log try status
  log="$(mktemp)"
  for ((try = 1; try <= UP_TRIES; try++)); do
    err "${CLUSTER}: launch ${try} of ${UP_TRIES}"
    status=0
    launch_once "${log}" || status=$?
    if ((status == 0)); then
      local slow
      if ! slow="$(smoke_too_slow "${log}")"; then
        rm -f "${log}"
        return 0
      fi
      err "${CLUSTER}: smoke test at ${slow} ms per step, over ${UP_MAX_SMOKE_MS}; a slow host."
      status=3
    fi
    # Retry only what another host can fix: no pod (none free, or too slow
    # to pull the image), a setup that blames the host, or a slow host.
    if ((status != 2 && status != 3)) && grep -aq "Cluster launched" "${log}" &&
      ! grep -aqE "${HOST_FAULTS}" "${log}"; then
      rm -f "${log}"
      err "${CLUSTER}: failed on its host; kept for debugging (lab.sh down)."
      return "${status}"
    fi
    err "${CLUSTER}: the host is at fault; down, then another host."
    if ! sky down -y "${CLUSTER}"; then
      rm -f "${log}"
      err "${CLUSTER}: could not take it down; relaunching would reuse it."
      return 1
    fi
  done
  rm -f "${log}"
  err "${CLUSTER}: no working host in ${UP_TRIES} launches."
  return 1
}

run() {
  [[ $# -gt 0 ]] || usage
  # shellcheck disable=SC2046
  sky exec "${CLUSTER}" $(sky_args) ${UP_GPUS:+--gpus "${UP_GPUS}"} \
    --workdir . "${TASK_YAML}" \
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
  err "Watch with: cloud/skypilot/isaaclab/lab.sh vnc. Ctrl-C only stops following;"
  err "the job keeps running (sky queue ${CLUSTER}, sky logs ${CLUSTER} <id>)."
  # A job rather than an SSH-started process, so it keeps the cluster from
  # autostopping and leaves its log with SkyPilot.
  # shellcheck disable=SC2046
  sky exec "${CLUSTER}" $(sky_args) ${UP_GPUS:+--gpus "${UP_GPUS}"} \
    --workdir . "${TASK_YAML}" \
    --env DISPLAY=:1 --env "CMD=$*"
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
  # Tight + JPEG keeps a full-screen update near 76 KB (https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/isaac/README.md).
  "${VIEWER}" -AutoSelect=0 -PreferredEncoding=Tight -QualityLevel=5 \
    -CompressLevel=6 -RemoteResize=0 -passwd "${passwd}" localhost:5901
}

pull() {
  [[ $# -eq 2 ]] || usage
  local remote="$1" local_dir="$2"
  mkdir -p "${local_dir}"
  rsync -avz "${CLUSTER}:sky_workdir/${remote%/}/" "${local_dir}/"
}

# For what the workdir sync skips, as gitignored: checkpoints, datasets.
push() {
  [[ $# -eq 2 ]] || usage
  local local_dir="$1" remote="$2"
  # shellcheck disable=SC2029
  ssh "${CLUSTER}" "mkdir -p 'sky_workdir/${remote%/}'"
  rsync -avz "${local_dir%/}/" "${CLUSTER}:sky_workdir/${remote%/}/"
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
    push) push "$@" ;;
    down) sky down -y "${CLUSTER}" ;;
    *) usage ;;
  esac
}

main "$@"
