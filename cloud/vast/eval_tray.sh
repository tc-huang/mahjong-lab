#!/bin/bash
# Evaluate a pi0.5 tray model from a public Hub repo on a vast.ai community
# host with no secret on it, and bring the results home; a private repo's
# with HF_SECRET, and a rack model's with SERVE_ARGS="--task rack".
#
# The task is cloud/skypilot/isaaclab/lab.yaml made fit for such a host, written
# to outputs/vast/lab_community.yaml: on vast_train.py's public base image
# in place of the private copy of nvcr.io/nvidia/isaac-lab, so no registry
# token, its setup first installing the system libraries Kit loads that the
# Isaac Sim image carries and the NVIDIA Vulkan and EGL loader files. The
# gated PaliGemma tokenizer goes from this machine's Hub cache into the
# host's. The host runs cloud/vast/eval_tray.py in the background and writes
# ~/DONE at the end, so a dropped connection here loses nothing: this polls
# over ssh, and once ~/DONE is there copies outputs/eval/NAME home,
# retrying, checks the file count, then destroys the instance.
# vast_train.py's watchdog destroys it after MAX_HOURS whatever happens.
# Exits 0 once the results are home, an EARLY_STOP's included, whether or
# not vast.ai still lists the instance; 1 if the run or the copy failed.
#
# Required: REPO, REV, NAME (the output directory's name under outputs/eval),
# and OFFER (an offer id) or MACHINE (a machine id, whose offer id is read
# just before renting: some hosts renumber their offers every minute).
# Optional: GPUS ("A40"), MAX_DPH (1.2), FACES (twos), ENVS (14), EPISODES
# (84), N_ACTION_STEPS (10), SERVE_ARGS (e.g. --action-ema 0.5), MAX_HOURS (3),
# STATE (evaltray, outputs/vast/STATE.json), HOST (cloud/vast/eval_tray.py, the
# script the host runs; cloud/vast/dagger_tray.py collects DAgger episodes
# instead, SERVE_ARGS then going to mahjong_lab.scripts.dagger), EARLY_STOP
# ("MIN MOST": stop once at least MIN episodes ended with at most MOST
# successes), KEEP=1 (keep the instance at the end, its watchdog stopping
# rather than destroying it, and bring home only the logs, not lerobot/ or
# videos/, for what is to run there next), DISK (150 GB), RAM (64 GB),
# HF_SECRET (the name in .env of a token scoped to the model's repo, put
# on the host as HF_TOKEN, for a private repo), ATTACH=1
# (watch the run already started on STATE's instance, rent nothing).
# Usage: REPO=... REV=... NAME=... MACHINE=... cloud/vast/eval_tray.sh
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
REPO=${REPO:?a Hub model repo} REV=${REV:?a revision} NAME=${NAME:?an output name}
GPUS=${GPUS:-A40}
MAX_DPH=${MAX_DPH:-1.2}
FACES=${FACES:-twos} ENVS=${ENVS:-14} EPISODES=${EPISODES:-84}
N_ACTION_STEPS=${N_ACTION_STEPS:-10}
SERVE_ARGS=${SERVE_ARGS:-}
MAX_HOURS=${MAX_HOURS:-3}
STATE=${STATE:-evaltray}
HOST=${HOST:-cloud/vast/eval_tray.py}
EARLY_STOP=${EARLY_STOP:-}
ATTACH=${ATTACH:-}
HF_SECRET=${HF_SECRET:-}
KEEP=${KEEP:-}
DISK=${DISK:-150}
RAM=${RAM:-64}
OUT=$R/outputs/vast
TASK=$OUT/lab_community.yaml
LOG=$OUT/$STATE.eval.log
CMD="$HOST $REPO $REV $FACES $ENVS $EPISODES $N_ACTION_STEPS $NAME $SERVE_ARGS"
say() { echo "$(date +%H:%M:%S) $*"; }
vt() { (cd "$R" && PYTHONUNBUFFERED=1 uv run -q python cloud/vast/vast_train.py --state "$STATE" "$@"); }
mkdir -p "$OUT"

python3 - "$R/cloud/skypilot/isaaclab/lab.yaml" "$TASK" <<'EOF' || exit 1
import re, sys
src = open(sys.argv[1]).read()
src = re.sub(r"  image_id: docker:\S+\n", "", src)
src = re.sub(r"\nsecrets:\n(?:  #.*\n)*(?:  SKYPILOT_DOCKER_\w+: .*\n)+", "\n", src)
libs = """setup: |
  set -euo pipefail
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \\
    libgl1 libglu1-mesa libegl1 libgles2 libvulkan1 libxt6 libsm6 libice6 \\
    libxrandr2 libxinerama1 libxcursor1 libxi6 libxkbcommon0 libxkbcommon-x11-0 \\
    libxext6 libx11-6 libxrender1 libxfixes3 libnss3 libatomic1 libgomp1 git >/dev/null
  if [ ! -e /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ ! -e /etc/vulkan/icd.d/nvidia_icd.json ]; then
    mkdir -p /usr/share/vulkan/icd.d
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}\\n' \\
      >/usr/share/vulkan/icd.d/nvidia_icd.json
  fi
  if [ ! -e /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
    mkdir -p /usr/share/glvnd/egl_vendor.d
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\\n' \\
      >/usr/share/glvnd/egl_vendor.d/10_nvidia.json
  fi
"""
assert src.count("setup: |\n  set -euo pipefail\n") == 1, "lab.yaml's setup changed"
src = src.replace("setup: |\n  set -euo pipefail\n", libs, 1)
head = "# Written by cloud/vast/eval_tray.sh from cloud/skypilot/isaaclab/lab.yaml; do not edit.\n"
open(sys.argv[2], "w").write(head + src)
EOF
args=(--commit "$(git -C "$R" rev-parse HEAD)" --task "$TASK" --env ACCEPT_EULA=Y --env "CMD=$CMD")
[ -n "$HF_SECRET" ] && args+=(--secret "HF_TOKEN=$HF_SECRET")

if [ -z "$ATTACH" ]; then
  if [ -n "${MACHINE:-}" ]; then
    # Looked up by vast_train.py just before renting: some hosts renumber
    # their offers faster than the code is packed.
    pick=(--machine "$MACHINE")
    OFFER="of machine $MACHINE"
  else
    pick=(--offer "${OFFER:?an offer id or a machine id}")
  fi
  say "renting offer $OFFER ($GPUS) for $REPO@$REV"
  vt launch "${args[@]}" --community --gpus "$GPUS" --max-dph "$MAX_DPH" --disk "$DISK" --ram "$RAM" \
    --min-driver 580.95 "${pick[@]}" --label tray-eval --max-hours "$MAX_HOURS" \
    --watchdog "$([ -n "$KEEP" ] && echo stop || echo destroy)" --hold --yes ||
    { say "launch failed"; exit 1; }
  # PaliGemma's tokenizer is gated and the host has no token: its files go
  # into the host's Hub cache, which transformers falls back on.
  COPYFILE_DISABLE=1 tar -C ~/.cache/huggingface/hub -czf - models--google--paligemma-3b-pt-224 |
    vt exec 'mkdir -p ~/.cache/huggingface/hub && tar -xzf - -C ~/.cache/huggingface/hub' ||
    { say "tokenizer upload failed; instance left for the watchdog"; exit 1; }
  vt launch "${args[@]}" --resume || { say "resume failed; instance left for the watchdog"; exit 1; }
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
  if rsh 'grep -a "\[serve\] {\|\[vast\]\|\[eval\]\|\[regrasp\]\|\[dagger\]" ~/train.log' >"$LOG.tmp" 2>/dev/null; then
    mv "$LOG.tmp" "$LOG"
    tally=$(python3 - "$LOG" <<'EOF'
import json, re, sys
rows = [json.loads(m) for m in re.findall(r"\[serve\] (\{.*\})", open(sys.argv[1], errors="replace").read())]
print(len(rows), sum(r.get("outcome") == "success" for r in rows))
EOF
)
    read -r ended wins <<<"$tally"
    [ "$tally" != "$last" ] && { say "$ended ended, $wins successes"; last=$tally; }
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
mkdir -p "$R/outputs/eval"
fetched=""
for try in 1 2 3 4 5 6; do
  here_skip="" there_skip=""
  if [ -n "$KEEP" ]; then
    here_skip="-not -path './lerobot/*' -not -path './videos/*'"
    there_skip="-not -path '$NAME/lerobot/*' -not -path '$NAME/videos/*'"
  fi
  there=$(rsh "cd ~/sky_workdir/outputs/eval/$NAME 2>/dev/null && find . -type f $here_skip | wc -l" | tr -d ' ')
  if [ -n "$there" ] && rsh "cd ~/sky_workdir/outputs/eval && find $NAME -type f $there_skip | tar -cf - -T -" |
    tar -xf - -C "$R/outputs/eval" &&
    [ "$(cd "$R/outputs/eval/$NAME" && eval "find . -type f $here_skip" | wc -l | tr -d ' ')" = "$there" ]; then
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
if [ -f "$R/outputs/eval/$NAME/eval_info.json" ]; then
  python3 -c "import json;o=json.load(open('$R/outputs/eval/$NAME/eval_info.json'))['overall'];print('$(date +%H:%M:%S) [result] success', o['pc_success'], '% of', o['n_episodes'])"
elif [ -n "$stopped_early" ]; then
  say "[result] stopped early by EARLY_STOP after $stopped_early; the episodes are home"
else
  say "[result] the run ended without eval_info.json; what there was is home"
fi
if [ -n "$KEEP" ]; then
  say "instance kept (KEEP=1): vast_train.py --state $STATE status | destroy"
  exit 0
fi
vt destroy
# vast.ai's list can show the instance for a while after it is destroyed.
for _ in 1 2 3 4 5 6; do
  sleep 20
  gone && { say "instance destroyed"; exit 0; }
done
say "instance still listed: vast_train.py --state $STATE status"
exit 0
