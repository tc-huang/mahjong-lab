"""Run a SkyPilot task yaml, a job of cloud/jobs or another, on a RunPod
community-cloud GPU through RunPod's GraphQL API, without SkyPilot, whose
RunPod catalog holds only the secure cloud.

The task's envs, setup and run come from its yaml as cloud/vast/vast.py
builds them (scripts(), with --no-secret and --secret alike): community
hosts are run by individuals, so leave the account's secrets off them and
pass a token that can write only the run's repository. The code is `git
archive` of a commit, whose full SHA is the task's GIT_COMMIT, and the task
yaml and --run script are read as that commit has them, as vast.py does.

A RunPod pod wipes its container disk when it stops and keeps its volume,
so the work goes on the volume: ~/sky_workdir, ~/datasets, ~/pi05_base and
~/.cache are links into /workspace before setup runs, and a stopped pod
keeps its checkpoints. A watchdog started with the pod stops it after
--max-hours, never terminates it; `terminate` does, by hand, once its
results are safe elsewhere. The watchdog runs here, so the pod also stops
itself (self_stop.sh, with the key RunPod gives the pod): 15 minutes after
the run writes ~/sky_workdir/DONE, or at --max-hours, should this machine
lose its connection. State goes to outputs/runpod/NAME.json.

    uv run python cloud/runpod/runpod.py offers
    uv run python cloud/runpod/runpod.py --state NAME launch --commit <sha> \\
        --env KEY=VALUE ... [--no-secret NAME] [--secret NAME=SOURCE] [--yes]
    uv run python cloud/runpod/runpod.py --state NAME status | exec '<cmd>' | stop | terminate
"""

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/runpod"
STATE = OUT / "pod.json"
"""Reset by --state."""
API = "https://api.runpod.io/graphql"
GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
IMAGE = "runpod/base:0.7.0-cuda1281-ubuntu2404"
BOOT_MINUTES = 30

_spec = importlib.util.spec_from_file_location("vast", REPO / "cloud/vast/vast.py")
assert _spec and _spec.loader
vast = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vast)

PREPARE = """#!/bin/bash
# Put the run's working directories on the volume, which a stopped pod keeps.
set -e
W=${WORKSPACE:-/workspace}
for d in sky_workdir datasets pi05_base .cache; do
  mkdir -p "$W/$d"
  if [ -e ~/$d ] && [ ! -L ~/$d ]; then
    cp -a ~/$d/. "$W/$d/"
    rm -rf ~/$d
  fi
  ln -sfn "$W/$d" ~/$d
done
ls -la ~ | grep -- '->'
"""

SELF_STOP = r"""#!/bin/bash
# Stop this pod from inside, keeping its volume, whatever becomes of the
# machine that launched it: GRACE seconds after DONE, or at CAP (epoch
# seconds). RunPod gives each pod a key of its own in PID 1's environment.
# Usage: self_stop.sh GRACE CAP [dry]
GRACE=$1 CAP=$2 DRY=${3:-}
ENVIRON=${ENVIRON:-/proc/1/environ}
DONE=${DONE:-$HOME/sky_workdir/DONE}
key() { tr "\0" "\n" < "$ENVIRON" | sed -n "s/^$1=//p"; }
K=$(key RUNPOD_API_KEY)
ID=$(key RUNPOD_POD_ID)
Q="{\"query\":\"mutation { podStop(input: {podId: \\\"$ID\\\"}) { id desiredStatus } }\"}"
say() { echo "$(date -u +%H:%M:%S) $*"; }
say "watching $ID: stop ${GRACE}s after DONE or at $CAP"
if [ -n "$DRY" ]; then echo "$Q"; exit 0; fi
echo $$ > "$(dirname "$DONE")/self_stop.pid"
done_at=""
while true; do
  now=$(date +%s)
  [ -z "$done_at" ] && [ -f "$DONE" ] && done_at=$now && say "DONE seen"
  if { [ -n "$done_at" ] && [ $((now - done_at)) -ge "$GRACE" ]; } || [ "$now" -ge "$CAP" ]; then
    say "stopping"
    reply=$(curl -s -m 30 https://api.runpod.io/graphql -H "Authorization: Bearer $K" \
      -H "Content-Type: application/json" -d "$Q")
    echo "$reply"
    case "$reply" in *desiredStatus*) exit 0 ;; esac
  fi
  sleep 60
done
"""
SELF_STOP_GRACE_MINUTES = 15
"""How long after DONE the pod stops itself: time to check its checkpoints
on the Hub from the launching machine and terminate it."""


def self_stop_command(grace_s: float, cap: float) -> str:
    """Replace any self-stop already watching, then start one."""
    return (
        "kill $(cat ~/sky_workdir/self_stop.pid 2>/dev/null) 2>/dev/null; "
        f"setsid nohup bash ~/sky_workdir/self_stop.sh {int(grace_s)} {int(cap)} "
        "> ~/sky_workdir/self_stop.log 2>&1 < /dev/null &"
    )


def api_key() -> str:
    config = tomllib.loads((Path.home() / ".runpod/config.toml").read_text())
    return config.get("apikey") or config.get("default", {}).get("api_key")


def gql(query: str) -> dict:
    req = urllib.request.Request(
        API,
        data=json.dumps({"query": query}).encode(),
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        reply = json.loads(r.read())
    if reply.get("errors"):
        sys.exit(f"RunPod: {reply['errors']}")
    return reply["data"]


def deploy_query(args, public_key: str) -> str:
    """The mutation that rents one community GPU with SSH, the volume on
    /workspace."""
    return (
        "mutation { podFindAndDeployOnDemand(input: {"
        f"cloudType: {args.cloud}, gpuCount: 1, gpuTypeId: {json.dumps(args.gpu)}, "
        f"name: {json.dumps(args.label)}, imageName: {json.dumps(args.image)}, "
        f"containerDiskInGb: {args.container_disk}, volumeInGb: {args.volume}, "
        'volumeMountPath: "/workspace", '
        f"minVcpuCount: {args.cpus}, minMemoryInGb: {args.ram}, "
        'ports: "22/tcp", startSsh: true, '
        f'env: [{{key: "PUBLIC_KEY", value: {json.dumps(public_key)}}}]'
        "}) { id machineId costPerHr } }"
    )


def pod(pid: str) -> dict:
    q = (
        f'query {{ pod(input: {{podId: "{pid}"}}) {{ id desiredStatus costPerHr '
        "runtime { uptimeInSeconds ports { ip publicPort privatePort isIpPublic } } } }"
    )
    return gql(q).get("pod") or {}


def ssh_address(info: dict) -> tuple[str, int] | None:
    for port in (info.get("runtime") or {}).get("ports") or []:
        if port["privatePort"] == 22 and port["isIpPublic"]:
            return port["ip"], port["publicPort"]
    return None


def save(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2))


def load() -> dict:
    return json.loads(STATE.read_text())


def ssh(state: dict, command: str, data: bytes | None = None, check: bool = True):
    return vast.ssh(state, command, data=data, check=check)


def stop(pid: str) -> None:
    print(
        time.strftime("%H:%M:%S"),
        gql(
            f'mutation {{ podStop(input: {{podId: "{pid}"}}) {{ id desiredStatus }} }}'
        ),
    )


def terminate(pid: str) -> None:
    print(
        time.strftime("%H:%M:%S"),
        gql(f'mutation {{ podTerminate(input: {{podId: "{pid}"}}) }}'),
    )


def watchdog(pid: str, hours: float) -> list[str]:
    return [sys.executable, __file__, "stop", "--id", pid, "--after", str(hours * 3600)]


def bring_up(
    state: dict,
    files: dict[str, str],
    archive: bytes,
    hold: bool,
    resume: bool,
    max_hours: float,
) -> None:
    """Wait for ssh, put the work on the volume, upload the code and
    scripts, start the pod's self-stop and, unless hold, main.sh. Never
    stops or terminates the pod from here: one that never answers is left
    for `terminate`."""
    deadline = (time.time() if resume else state["created"]) + BOOT_MINUTES * 60
    while time.time() < deadline:
        info = pod(state["id"])
        addr = ssh_address(info)
        if addr:
            state.update(ssh_host=addr[0], ssh_port=addr[1])
            save(state)
            if ssh(state, "true", check=False).returncode == 0:
                break
        print(time.strftime("%H:%M:%S"), info.get("desiredStatus"), "waiting for ssh")
        time.sleep(20)
    else:
        sys.exit(
            f"no ssh after {BOOT_MINUTES} minutes; pod left as it is (terminate by hand)"
        )
    print(time.strftime("%H:%M:%S"), f"ssh up: {state['ssh_host']}:{state['ssh_port']}")
    print(ssh(state, "bash -s", data=PREPARE.encode()).stdout.decode())
    ssh(state, "mkdir -p ~/sky_workdir && tar -x -C ~/sky_workdir", data=archive)
    for name, text in files.items():
        ssh(state, f"cat > ~/{name} && chmod 600 ~/{name}", data=text.encode())
    # A DONE left by an earlier run would stop this one.
    ssh(
        state,
        "rm -f ~/sky_workdir/DONE && cat > ~/sky_workdir/self_stop.sh",
        data=SELF_STOP.encode(),
    )
    # A resumed run is a new one: its cap counts from now.
    cap = (time.time() if resume else state["created"]) + max_hours * 3600
    ssh(state, self_stop_command(SELF_STOP_GRACE_MINUTES * 60, cap))
    print(
        time.strftime("%H:%M:%S"),
        f"self-stop: {SELF_STOP_GRACE_MINUTES} min after DONE or at "
        + time.strftime("%H:%M", time.localtime(cap)),
    )
    if hold:
        print(time.strftime("%H:%M:%S"), "uploaded; held: launch --resume starts it")
        return
    ssh(
        state,
        "rm -f ~/sky_workdir/DONE; setsid nohup bash ~/main.sh > ~/sky_workdir/train.log 2>&1 < /dev/null &",
    )
    print(time.strftime("%H:%M:%S"), "started; log: ~/sky_workdir/train.log")


def launch(args) -> None:
    commit = vast.full_sha(args.commit)
    task = vast.at_commit(args.task, commit)
    overrides = dict(e.split("=", 1) for e in args.env)
    overrides.update(vast.hub_repos.prepare(task, overrides, dry=not args.yes))
    files = vast.scripts(
        task,
        overrides,
        tuple(args.no_secret),
        vast.at_commit(args.run, commit),
        dict(e.split("=", 1) for e in args.secret),
        commit=commit,
        image=args.image,
    )
    # DONE goes to the volume beside train.log, so a stopped pod keeps both.
    files["main.sh"] = files["main.sh"].replace("~/DONE", "~/sky_workdir/DONE")
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout
    if args.resume:
        bring_up(load(), files, archive, args.hold, True, args.max_hours)
        return
    public_key = vast.SSH_KEY.with_suffix(".pub").read_text().strip()
    query = deploy_query(args, public_key)
    print(
        f"{args.cloud} {args.gpu}, image {args.image}, disk {args.container_disk} + volume {args.volume} GB"
    )
    if not args.yes:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            if name != "secrets.sh":
                (OUT / f"preview_{name}").write_text(text)
        print(f"dry run: scripts in {OUT}/preview_*; pass --yes to rent it")
        return
    made = gql(query)["podFindAndDeployOnDemand"]
    state = {
        "id": made["id"],
        "created": time.time(),
        "label": args.label,
        "cost_per_hr": made.get("costPerHr"),
    }
    save(state)
    print(f"pod {state['id']} created, ${made.get('costPerHr')}/h")
    with open(OUT / "watchdog.log", "a") as log:
        subprocess.Popen(
            watchdog(state["id"], args.max_hours),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    bring_up(state, files, archive, args.hold, False, args.max_hours)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a training task on RunPod's community cloud."
    )
    parser.add_argument("--state", default="pod", help="outputs/runpod/STATE.json")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("offers")
    p = sub.add_parser("launch")
    p.add_argument("--commit", required=True)
    p.add_argument("--task", type=Path, default=vast.TASK)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--no-secret", action="append", default=[], metavar="NAME")
    p.add_argument("--secret", action="append", default=[], metavar="NAME=SOURCE")
    p.add_argument("--run", type=Path)
    p.add_argument("--gpu", default=GPU)
    p.add_argument("--cloud", choices=("COMMUNITY", "SECURE"), default="COMMUNITY")
    p.add_argument("--image", default=IMAGE)
    p.add_argument("--container-disk", type=int, default=40)
    p.add_argument("--volume", type=int, default=250)
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--ram", type=int, default=60)
    p.add_argument("--label", default="pi05-train")
    p.add_argument("--max-hours", type=float, default=4.5)
    p.add_argument("--hold", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--yes", action="store_true")
    sub.add_parser("status")
    sub.add_parser("exec").add_argument("command")
    for name in ("stop", "terminate"):
        p = sub.add_parser(name)
        p.add_argument("--id")
        p.add_argument("--after", type=float, default=0, metavar="SECONDS")
    args = parser.parse_args()
    global STATE
    STATE = OUT / f"{args.state}.json"
    if args.cmd == "offers":
        q = "query { gpuTypes { id displayName memoryInGb securePrice communityPrice } }"
        for g in gql(q)["gpuTypes"]:
            if (g.get("memoryInGb") or 0) >= 90:
                print(
                    g["id"],
                    g["memoryInGb"],
                    "secure",
                    g["securePrice"],
                    "community",
                    g["communityPrice"],
                )
    elif args.cmd == "launch":
        launch(args)
    elif args.cmd == "status":
        state = load()
        info = pod(state["id"])
        print(
            state["id"],
            info.get("desiredStatus"),
            info.get("costPerHr"),
            ssh_address(info),
        )
    elif args.cmd == "exec":
        r = ssh(load(), args.command, data=sys.stdin.buffer.read(), check=False)
        sys.stdout.buffer.write(r.stdout)
        sys.stderr.buffer.write(r.stderr)
        sys.exit(r.returncode)
    elif args.cmd in ("stop", "terminate"):
        if args.after:
            time.sleep(args.after)
            print(time.strftime("%H:%M:%S"), f"watchdog: time is up; {args.cmd}")
        pid = args.id or load()["id"]
        if args.after and pod(pid).get("desiredStatus") in (
            None,
            "EXITED",
            "TERMINATED",
        ):
            print(f"{pid} already stopped or gone")
            return
        (stop if args.cmd == "stop" else terminate)(pid)


if __name__ == "__main__":
    main()
