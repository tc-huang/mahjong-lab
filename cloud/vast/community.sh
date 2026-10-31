#!/bin/bash
# Run a task yaml on a vast.ai community host with no secret on it, and
# bring its results home: a job of cloud/jobs, or the dev cluster's
# cloud/skypilot/isaaclab/lab.yaml with CMD naming a script to run there.
#
#   MACHINE=<id> cloud/vast/community.sh cloud/jobs/eval.yaml \
#     REPO=<user>/<model> REV=step-030000 NAME=<run> SERVE_ARGS="--settle-steps 10"
#   MACHINE=<id> cloud/vast/community.sh cloud/skypilot/isaaclab/lab.yaml \
#     CMD="cloud/vast/ovphysx_gates.py <repo> <rev> twos 14 84 10 <run> --settle-steps 10"
#
# The arguments after the yaml are its envs, KEY=VALUE, ACCEPT_EULA=Y among
# them by default. The code is HEAD's, as vast.py packs it, so a working
# tree with uncommitted changes, untracked files among them, is refused.
# The task is the yaml made fit for such a host, written to
# outputs/vast/STATE_community.yaml: on vast.py's public base image in
# place of the private copy of nvcr.io/nvidia/isaac-lab, so no registry
# token, and with none of its secrets but HF_TOKEN, which is HF_SECRET's
# token in .env, by default HF_TOKEN_JOBS, the organization's
# (cloud/jobs/hub_repos.py);
# cloud/jobs/setup_lab.sh installs the system libraries Kit loads that the
# Isaac Sim image carries. With TOKENIZER=1 (eval, dagger and lab.yaml by
# default) the gated PaliGemma tokenizer goes from this machine's Hub cache
# into the host's, between a --hold launch and its --resume. The host runs
# the task in the background and writes ~/DONE at the end, so a dropped
# connection here loses nothing: this polls over ssh and, once ~/DONE is
# there, copies FETCH home, retrying, checks the file count, then destroys
# the instance. FETCH, a directory under the repository, defaults by the
# yaml: outputs/eval/NAME for eval, dagger and lab.yaml, outputs/accept for
# accept, outputs/test/NAME for test, nothing for the jobs that push their
# results to the Hub. vast.py's watchdog destroys the instance after
# MAX_HOURS whatever happens, and the instance stops itself after DONE:
# 3 minutes after for a job with no FETCH and no KEEP, whose results are on
# the Hub already, else vast.py's default, time for FETCH to come home.
# Exits 0 once the results are home, an EARLY_STOP's included, whether or
# not vast.ai still lists the instance; 1 if the run or the copy failed.
#
# Required: OFFER (an offer id) or MACHINE (a machine id, whose offer id is
# read just before renting: some hosts renumber their offers every minute).
# Optional: GPUS ("A40"), MAX_DPH (1.2), MAX_HOURS (3), DISK (150 GB), RAM
# (GB; vast.py's ram_floor by default, more for a recording's workers),
# STATE (the yaml's name, outputs/vast/STATE.json), HF_SECRET, TOKENIZER,
# FETCH, EARLY_STOP ("MIN MOST": stop an evaluation once at least MIN
# episodes ended with at most MOST successes), KEEP=1 (keep the
# instance at the end, its watchdog stopping rather than destroying it, and
# bring home only the logs, not lerobot/ or videos/, for what is to run
# there next), ATTACH=1 (watch the run already started on STATE's instance,
# rent nothing).
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
SRC=${1:?a task yaml, e.g. cloud/jobs/eval.yaml}
shift
JOB=$(basename "$SRC" .yaml)
GPUS=${GPUS:-A40}
MAX_DPH=${MAX_DPH:-1.2}
MAX_HOURS=${MAX_HOURS:-3}
STATE=${STATE:-$JOB}
EARLY_STOP=${EARLY_STOP:-}
ATTACH=${ATTACH:-}
HF_SECRET=${HF_SECRET:-HF_TOKEN_JOBS}
KEEP=${KEEP:-}
DISK=${DISK:-150}
RAM=${RAM:-}
OUT=$R/outputs/vast
TASK=$OUT/${STATE}_community.yaml
LOG=$OUT/$STATE.log
say() { echo "$(date +%H:%M:%S) $*"; }
vt() { (cd "$R" && PYTHONUNBUFFERED=1 uv run -q python cloud/vast/vast.py --state "$STATE" "$@"); }
mkdir -p "$OUT"

envs=(--env ACCEPT_EULA=Y)
NAME=""
for pair in "$@"; do
  [[ "$pair" == *=* ]] || { say "not KEY=VALUE: $pair"; exit 1; }
  envs+=(--env "$pair")
  [[ "$pair" == NAME=* ]] && NAME=${pair#NAME=}
done
case "$JOB" in
  eval | dagger | lab) default_fetch=${NAME:+outputs/eval/$NAME} default_tokenizer=1 ;;
  accept) default_fetch=outputs/accept default_tokenizer=0 ;;
  test) default_fetch=outputs/test/${NAME:-test} default_tokenizer=0 ;;
  *) default_fetch="" default_tokenizer=0 ;;
esac
FETCH=${FETCH-$default_fetch}
TOKENIZER=${TOKENIZER:-$default_tokenizer}

# The yaml's secrets but the registry's, each to go without on this host.
secrets=$(cd "$R" && uv run -q python cloud/vast/vast.py community-task "$R/$SRC" "$TASK") || exit 1
if [ -z "$ATTACH" ] && [ -n "$(git -C "$R" status --porcelain -- .)" ]; then
  say "uncommitted changes in $R: commit them first"
  exit 1
fi
args=(--commit "$(git -C "$R" rev-parse HEAD)" --task "$TASK" "${envs[@]}")
for name in $secrets; do
  args+=(--no-secret "$name")
done
[ -n "$HF_SECRET" ] && args+=(--secret "HF_TOKEN=$HF_SECRET")
[ -z "$FETCH" ] && [ -z "$KEEP" ] && args+=(--self-stop-minutes 3)

if [ -z "$ATTACH" ]; then
  if [ -n "${MACHINE:-}" ]; then
    # Looked up by vast.py just before renting: some hosts renumber
    # their offers faster than the code is packed.
    pick=(--machine "$MACHINE")
    OFFER="of machine $MACHINE"
  else
    pick=(--offer "${OFFER:?an offer id or a machine id}")
  fi
  say "renting offer $OFFER ($GPUS) for $SRC"
  hold=()
  [ "$TOKENIZER" = 1 ] && hold=(--hold)
  vt launch "${args[@]}" --community --gpus "$GPUS" --max-dph "$MAX_DPH" --disk "$DISK" ${RAM:+--ram "$RAM"} \
    --min-driver 580.95 "${pick[@]}" --label "$JOB" --max-hours "$MAX_HOURS" \
    --watchdog "$([ -n "$KEEP" ] && echo stop || echo destroy)" "${hold[@]}" --yes ||
    { say "launch failed"; exit 1; }
  if [ "$TOKENIZER" = 1 ]; then
    # PaliGemma's tokenizer is gated and the host has no token: its files go
    # into the host's Hub cache, which transformers falls back on.
    COPYFILE_DISABLE=1 tar -C ~/.cache/huggingface/hub -czf - models--google--paligemma-3b-pt-224 |
      vt exec 'mkdir -p ~/.cache/huggingface/hub && tar -xzf - -C ~/.cache/huggingface/hub' ||
      { say "tokenizer upload failed; instance left for the watchdog"; exit 1; }
    vt launch "${args[@]}" --resume || { say "resume failed; instance left for the watchdog"; exit 1; }
  fi
fi
read -r host port < <(python3 -c "import json;s=json.load(open('$OUT/$STATE.json'));print(s['ssh_host'],s['ssh_port'])")
say "running on $host:$port"
rsh() {
  ssh -i "${VAST_SSH_KEY:-$HOME/.ssh/id_ed25519}" -o IdentitiesOnly=yes -p "$port" \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    -o ConnectTimeout=20 -o ServerAliveInterval=15 "root@$host" "$@" </dev/null
}
gone() { vt status 2>&1 | grep -qE "^[0-9]+ None"; }

last=""
stopped_early=""
while true; do
  # The jobs' own lines, each starting with its tag, e.g. [serve] or [rec].
  if rsh 'grep -a "^\[[a-z_]*\]" ~/train.log' >"$LOG.tmp" 2>/dev/null; then
    mv "$LOG.tmp" "$LOG"
    tally=$(python3 - "$LOG" <<'EOF'
import json, re, sys
rows = [json.loads(m) for m in re.findall(r"\[serve\] (\{.*\})", open(sys.argv[1], errors="replace").read())]
print(len(rows), sum(r.get("outcome") == "success" for r in rows))
EOF
)
    read -r ended wins <<<"$tally"
    if [ "$tally" != "$last" ]; then
      [ "$ended" != 0 ] && say "$ended ended, $wins successes"
      last=$tally
    fi
    rc=$(rsh 'cat ~/DONE 2>/dev/null')
    [ -n "$rc" ] && { say "run ended with $rc"; break; }
    if [ -n "$EARLY_STOP" ]; then
      read -r least most <<<"$EARLY_STOP"
      if [ "$ended" -ge "$least" ] && [ "$wins" -le "$most" ]; then
        say "at most $most successes after $ended episodes: stopping the evaluation"
        rsh 'pkill -f mahjong_lab.scripts.serve'
        EARLY_STOP=""
        stopped_early="$ended episodes, $wins successes"
      fi
    fi
  elif gone; then
    say "instance gone before the run ended"
    exit 1
  else
    say "no answer over ssh; the run goes on there"
  fi
  sleep 60
done

rsh 'tail -c 300000 ~/train.log' >"$OUT/$STATE.train_tail.log" 2>/dev/null
if [ -n "$FETCH" ]; then
  parent=$(dirname "$FETCH") leaf=$(basename "$FETCH")
  mkdir -p "$R/$parent"
  fetched=""
  for try in 1 2 3 4 5 6; do
    here_skip="" there_skip=""
    if [ -n "$KEEP" ]; then
      here_skip="-not -path './lerobot/*' -not -path './videos/*'"
      there_skip="-not -path '$leaf/lerobot/*' -not -path '$leaf/videos/*'"
    fi
    there=$(rsh "cd ~/sky_workdir/$FETCH 2>/dev/null && find . -type f $here_skip | wc -l" | tr -d ' ')
    if [ -n "$there" ] && rsh "cd ~/sky_workdir/$parent && find $leaf -type f $there_skip | tar -cf - -T -" |
      tar -xf - -C "$R/$parent" &&
      [ "$(cd "$R/$FETCH" && eval "find . -type f $here_skip" | wc -l | tr -d ' ')" = "$there" ]; then
      fetched=1
      break
    fi
    say "copy failed (try $try); again in 60 s"
    sleep 60
  done
  if [ -z "$fetched" ]; then
    say "STOPPED: results not all home; instance left for the watchdog ($MAX_HOURS h from launch)"
    exit 1
  fi
  if [ -f "$R/$FETCH/eval_info.json" ]; then
    python3 -c "import json;o=json.load(open('$R/$FETCH/eval_info.json'))['overall'];print('$(date +%H:%M:%S) [result] success', o['pc_success'], '% of', o['n_episodes'])"
  elif [ -n "$stopped_early" ]; then
    say "[result] stopped early by EARLY_STOP after $stopped_early; the episodes are home"
  else
    say "[result] $FETCH is home"
  fi
fi
if [ -n "$KEEP" ]; then
  say "instance kept (KEEP=1): vast.py --state $STATE status | destroy"
  exit 0
fi
vt destroy
# vast.ai's list can show the instance for a while after it is destroyed.
for _ in 1 2 3 4 5 6; do
  sleep 20
  gone && { say "instance destroyed"; exit 0; }
done
say "instance still listed: vast.py --state $STATE status"
exit 0
