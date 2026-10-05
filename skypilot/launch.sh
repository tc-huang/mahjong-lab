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
# Usage:
#   skypilot/launch.sh [sky launch args...] <task.yaml> [sky launch args...]
#
# e.g.
#   skypilot/launch.sh -c pi05-reach -i 10 --down skypilot/train_pi05.yaml \
#     --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT

err() {
  echo "[$(date +'%Y-%m-%dT%H:%M:%S%z')]: $*" >&2
}

usage() {
  sed -n '3,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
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

main() {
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

  local -a secret_args=()
  local key value
  while read -r key; do
    [[ -n "${key}" ]] || continue
    value="${!key:-}"
    [[ -n "${value}" ]] || value="$(from_dotenv "${key}")"
    if [[ -z "${value}" && "${key}" == WANDB_API_KEY ]]; then
      value="$(from_netrc)"
    fi
    if [[ -z "${value}" ]]; then
      local hint=""
      [[ "${key}" == WANDB_API_KEY ]] && hint=", or run wandb login"
      err "${task} needs ${key}: export it or add ${key}=... to .env${hint}"
      exit 1
    fi
    export "${key}=${value}"
    secret_args+=(--secret "${key}")
  done < <(null_secrets "${task}")

  echo "secrets: ${secret_args[*]:-none}" >&2
  exec sky launch "$@" ${secret_args[@]+"${secret_args[@]}"}
}

main "$@"
