#!/usr/bin/env bash
#
# sky launch a task with the secrets it asks for. A task lists them under
# secrets: with the value null; each is taken from the shell's environment,
# else from the repository's .env (KEY=value lines), else, for
# WANDB_API_KEY, from the api.wandb.ai entry of ~/.netrc (wandb login), and
# passed by name with --secret. Only those are passed: --secret-file .env
# would pass all of .env, and SKYPILOT_DOCKER_PASSWORD alone there makes
# SkyPilot ask for the registry server and user too.
#
# It also refuses a task that would upload more than LAUNCH_MAX_UPLOAD_MB
# (default 200) from this machine through file_mounts: from a home
# connection that can take an hour while the cluster bills. Have the task
# download the data from the Hub instead, or set ALLOW_UPLOAD=1.
#
# The task's workdir is HEAD's files, from git archive, not this checkout:
# no ignore file decides what goes, and the task gets HEAD's SHA as
# GIT_COMMIT, and the image its resources name as IMAGE. A working tree with
# uncommitted changes, untracked files among them, is refused, as they
# would not go along.
#
# Usage:
#   cloud/skypilot/launch.sh [sky launch args...] <task.yaml> [sky launch args...]
#   cloud/skypilot/launch.sh exec [sky exec args...] <task.yaml> [sky exec args...]
#
# exec runs the task with sky exec on a cluster that is already up, with the
# same secrets.
#
# e.g.
#   cloud/skypilot/launch.sh -c pi05-tray -i 10 --down cloud/jobs/train_pi05.yaml \
#     --env DATASET=mahjong_v1_tray07_twos \
#     --env DATASET_REPO=tc-huang/mahjong_v1_tray07_twos

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly REPO_ROOT

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

usage() {
  sed -n '3,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
}

# The megabytes of this machine's files that the task's file_mounts upload,
# with ${VAR} taken from the task's envs and the --env arguments.
upload_mb() {
  uv run --no-dev --project "${REPO_ROOT}" python - "$@" <<'PY'
import os
import re
import sys

import yaml

task, args = sys.argv[1], sys.argv[2:]
spec = yaml.safe_load(open(task)) or {}
env = {k: str(v) for k, v in (spec.get("envs") or {}).items()}
i = 0
while i < len(args):
    if args[i] == "--env" and i + 1 < len(args):
        pair, i = args[i + 1], i + 2
    elif args[i].startswith("--env="):
        pair, i = args[i][len("--env="):], i + 1
    else:
        i += 1
        continue
    key, _, value = pair.partition("=")
    env[key] = value if "=" in pair else os.environ.get(key, "")
total = 0
for source in (spec.get("file_mounts") or {}).values():
    if isinstance(source, dict):
        source = source.get("source")
    if not isinstance(source, str) or "://" in source:
        continue
    path = os.path.expanduser(
        re.sub(r"\$\{(\w+)\}", lambda m: env.get(m.group(1), ""), source)
    )
    if os.path.isfile(path):
        total += os.path.getsize(path)
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
print(total >> 20)
PY
}

# The keys under the task's top-level secrets: whose value is null.
null_secrets() {
  awk '
    /^secrets:/ { inside = 1; next }
    inside && /^[^[:space:]#]/ { inside = 0 }
    inside && /^[[:space:]]+[A-Za-z_][A-Za-z0-9_]*:[[:space:]]*null[[:space:]]*(#.*)?$/ {
      sub(/^[[:space:]]+/, ""); sub(/:.*/, ""); print
    }
  ' "$1"
}

from_dotenv() {
  local key="$1" file="${REPO_ROOT}/.env"
  [[ -f "${file}" ]] || return 0
  { grep -E "^${key}=" "${file}" || true; } | tail -n 1 | cut -d= -f2- \
    | sed -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'$/\1/"
}

from_netrc() {
  [[ -f "${HOME}/.netrc" ]] || return 0
  awk '$1 == "machine" { m = ($2 == "api.wandb.ai") }
       m && $1 == "password" { print $2; exit }' "${HOME}/.netrc"
}

# The image the task's resources name, without SkyPilot's docker: prefix;
# empty if none.
task_image() {
  uv run --no-dev --project "${REPO_ROOT}" python - "$1" <<'PY'
import sys

import yaml

spec = yaml.safe_load(open(sys.argv[1])) or {}
print(((spec.get("resources") or {}).get("image_id") or "").removeprefix("docker:"))
PY
}

# The files of commit under this directory, extracted once into
# outputs/skypilot/workdir/<commit>, whose path it prints.
commit_workdir() {
  local commit="$1"
  local dir="${REPO_ROOT}/outputs/skypilot/workdir/${commit}"
  if [[ ! -d "${dir}" ]]; then
    rm -rf "${dir}.part"
    mkdir -p "${dir}.part"
    git -C "${REPO_ROOT}" archive --format=tar "${commit}" | tar -x -C "${dir}.part"
    mv "${dir}.part" "${dir}"
  fi
  echo "${dir}"
}

main() {
  local verb=launch
  if [[ "${1:-}" == exec ]]; then
    verb="exec"
    shift
  fi
  local task=""
  local arg
  for arg in "$@"; do
    if [[ "${arg}" == *.yaml || "${arg}" == *.yml ]]; then
      task="${arg}"
    fi
  done
  if [[ -z "${task}" || ! -f "${task}" ]]; then
    usage
    exit 2
  fi

  local mb
  mb="$(upload_mb "${task}" "$@")"
  if ((mb > ${LAUNCH_MAX_UPLOAD_MB:-200})) && [[ "${ALLOW_UPLOAD:-0}" != 1 ]]; then
    err "${task} would upload ${mb} MB from this machine (file_mounts)." \
      "Have the task download it from the Hub, or rerun with ALLOW_UPLOAD=1."
    exit 1
  fi

  local -a secret_args=()
  local key value
  while read -r key; do
    [[ -n "${key}" ]] || continue
    # The host's HF_TOKEN is the organization's (cloud/jobs/hub_repos.py).
    local source="${key}"
    [[ "${key}" == HF_TOKEN ]] && source=HF_TOKEN_JOBS
    value="${!source:-}"
    [[ -n "${value}" ]] || value="$(from_dotenv "${source}")"
    if [[ -z "${value}" && "${key}" == WANDB_API_KEY ]]; then
      value="$(from_netrc)"
    fi
    if [[ -z "${value}" ]]; then
      local hint=""
      [[ "${key}" == WANDB_API_KEY ]] && hint=", or run wandb login"
      err "${task} needs ${source}: export it or add ${source}=... to .env${hint}"
      exit 1
    fi
    export "${key}=${value}"
    secret_args+=(--secret "${key}")
  done < <(null_secrets "${task}")

  if [[ -n "$(git -C "${REPO_ROOT}" status --porcelain -- .)" ]]; then
    err "uncommitted changes in ${REPO_ROOT}: commit them first."
    exit 1
  fi
  # The Hub repos the job writes are opened here, before anything is
  # rented, with the organization's token (cloud/jobs/hub_repos.py), and
  # the envs it sets, e.g. HUB_DATASET's full name, go to the task.
  local -a env_args=() pairs=()
  local i=1
  while ((i <= $#)); do
    if [[ "${!i}" == --env ]]; then
      ((i++))
      pairs+=("${!i}")
    elif [[ "${!i}" == --env=* ]]; then
      pairs+=("${!i#--env=}")
    fi
    ((i++))
  done
  local updates line updated=" "
  updates="$(uv run --no-dev --project "${REPO_ROOT}" python \
    "${REPO_ROOT}/cloud/jobs/hub_repos.py" "${task}" ${pairs[@]+"${pairs[@]}"})" || exit 1
  while read -r line; do
    [[ -n "${line}" ]] || continue
    env_args+=(--env "${line}")
    updated+="${line%%=*} "
  done <<<"${updates}"
  # An env set here takes the place of the one given: SkyPilot refuses a
  # key given twice.
  local -a args=()
  local pair
  i=1
  while ((i <= $#)); do
    pair=""
    if [[ "${!i}" == --env ]] && ((i < $#)); then
      ((i++))
      pair="${!i}"
    elif [[ "${!i}" == --env=* ]]; then
      pair="${!i#--env=}"
    fi
    if [[ -z "${pair}" ]]; then
      args+=("${!i}")
    elif [[ "${updated}" != *" ${pair%%=*} "* ]]; then
      args+=(--env "${pair}")
    fi
    ((i++))
  done

  local commit workdir image
  commit="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
  workdir="$(commit_workdir "${commit}")"
  image="$(task_image "${task}")"
  local -a image_args=()
  [[ -n "${image}" ]] && image_args=(--env "IMAGE=${image}")

  echo "secrets: ${secret_args[*]:-none}; GIT_COMMIT=${commit}; IMAGE=${image:-none}" >&2
  exec sky "${verb}" "${args[@]}" ${secret_args[@]+"${secret_args[@]}"} \
    --workdir "${workdir}" --env "GIT_COMMIT=${commit}" \
    ${image_args[@]+"${image_args[@]}"} ${env_args[@]+"${env_args[@]}"}
}

main "$@"
