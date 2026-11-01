"""Run a SkyPilot task yaml's setup and run, a job of cloud/jobs or another,
on a vast.ai secure-cloud GPU through vast.ai's REST API, without SkyPilot.

SkyPilot 0.13 cannot rent from vast.ai (README). This reads the task's
envs, setup and run from its yaml as they are, by default
cloud/jobs/train_pi05.yaml, and runs them on the instance in ~/sky_workdir,
as SkyPilot would; the code is `git archive` of a commit, so no uncommitted
change goes along, with each submodule at the commit it pins, from its
checkout here, and the commit's full SHA is the task's GIT_COMMIT. The task
yaml and --run script are read as that commit has them, if it does. The yaml's secrets come from the shell, the
repository's .env or, for WANDB_API_KEY, ~/.netrc.

Offers are filtered to one GPU of --gpus, which has no default and takes
only GPU_NAMES, in a verified data center (vast.ai's secure
cloud), reliability 0.98 or more, a driver no older than the task's
MIN_DRIVER env, which its setup checks, or else 580.65, and no more than
MAX_DPH an hour; --community drops the data center and verification,
for hosts run by individuals, which see what the instance holds: leave
secrets out of it with --no-secret. A task runs on IMAGE, or on the public
image its resources name as image_id, pulled with no login. --run
replaces the task's run with a script of one's own, and --hold uploads
everything but starts nothing, for what has to reach the instance first;
`launch --resume` starts it. Each instance gets SSH_KEY attached as soon as
it is created: the account's key alone was refused. Once ssh answers, a new
instance's downloads are timed (download_mbps) and it is destroyed under
--min-down-mbps: an offer's listed bandwidth was no guide, one host fetching
setup's packages at 1 MB/s. One whose container runs SSH_MINUTES with ssh
refused, or that shows no status for STATUS_MINUTES, is destroyed too, and
an offer costing more over --max-hours than the account's credit is not
rented. A watchdog started with
the instance stops it after --max-hours, which has no default either,
whatever else happens, keeping its
disk (--watchdog destroy destroys it instead: a stopped instance it
destroyed once held a checkpoint not yet pushed); an offer whose host's
listing ends before then, and an hour more, is passed over, as vast.ai
takes the instance back when the listing ends. The instance also stops
itself (self_stop.sh, with the key vast.ai gives it, CONTAINER_API_KEY):
--self-stop-minutes after the run writes DONE, or at --max-hours,
should this machine sleep or lose its connection. The arm's meshes that
fetch_so_arm.py fetched here go along with the code, so lab.yaml's setup
finds them up to date: hosts sharing an IP had used up GitHub's
anonymous API limit. `finish`
destroys it once the run has ended and its last checkpoint is on the Hub,
and leaves a failed run's instance up for a look, the watchdog still
bounding it. State and logs go to outputs/vast/.

    uv run python cloud/vast/vast.py offers --gpus <GPU> ...
    uv run python cloud/vast/vast.py launch --gpus <GPU> ... --max-hours <H> \
        --commit <sha> --env KEY=VALUE ... [--yes]
    uv run python cloud/vast/vast.py follow [--fetch DIR] [--early-stop MIN MOST] [--keep]
    uv run python cloud/vast/vast.py finish --repo <hub model repo>
    uv run python cloud/vast/vast.py status | logs [N] | destroy
    uv run python cloud/vast/vast.py exec '<command>' < input
    uv run python cloud/vast/vast.py attach-key <public key file>
    uv run python cloud/vast/vast.py --state A copy <dir> --to B <dest dir>

launch --follow stays until the run ends, on either kind of host: it polls
over ssh, so a dropped connection only pauses it, copies --fetch home and
destroys the instance. A failed run's instance stays up for a look, and one
whose results did not all come home is left for the watchdog.

--state NAME keeps an instance's state in outputs/vast/NAME.json, so
several can run at once; instance.json by default.

launch without --yes only prints the offer it would rent and writes the
scripts it would run to outputs/vast/preview_*, secrets left out.
"""

import argparse
import difflib
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
import hub_repos

API = "https://console.vast.ai/api/v0"
REPO = Path(__file__).resolve().parents[2]
SOURCES = {"HF_TOKEN": "HF_TOKEN_JOBS"}
"""The shell or .env name each secret is read from where it differs: the
host gets the organization's token for HF_TOKEN (cloud/jobs/hub_repos.py)."""
TASK = REPO / "cloud/jobs/train_pi05.yaml"
OUT = REPO / "outputs/vast"
STATE = OUT / "instance.json"
"""Reset by --state."""
API_KEY = Path.home() / ".config/vastai/vast_api_key"
SSH_KEY = Path(os.environ.get("VAST_SSH_KEY", Path.home() / ".ssh/id_ed25519"))
IMAGE = "vastai/base-image:cuda-12.8.1-auto"
DISK_GB = 220
"""pi0.5's base checkpoint, the dataset, the environment and two
checkpoints of 42 GB each."""
GPU_NAMES = (
    "A10",
    "A40",
    "L40",
    "L40S",
    "Q RTX 8000",
    "Titan RTX",
    "RTX 3090",
    "RTX 3090 Ti",
    "RTX 4090",
    "RTX 5090",
    "RTX A5000",
    "RTX A6000",
    "RTX 4500Ada",
    "RTX 5000Ada",
    "RTX 5880Ada",
    "RTX 6000Ada",
    "RTX PRO 4000",
    "RTX PRO 4500",
    "RTX PRO 5000",
    "RTX PRO 6000 Max-Q",
    "RTX PRO 6000 S",
    "RTX PRO 6000 WS",
)
"""The GPUs --gpus takes, as vast.ai's offers named them on 2026-11-01:
those with the RT cores RTX rendering needs and 24 GB or more, as 3
recording workers of 16 envs took 22.6 GB
(experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md). pi0.5's training
takes an RTX PRO 6000's 96 GB: in float32 with fused AdamW it peaks at 72 GB
at batch 16 (scripts/train_lerobot.sh); with split front_cam's three
images, batch 12 takes 91.7 GB."""
MAX_DPH = 2.1
MIN_DRIVER = (580, 65)
BOOT_MINUTES = 30
SSH_MINUTES = 5
"""A new instance whose container has run this long with ssh refused is
destroyed: on 2026-10-23 the hosts that answered did within a minute of
running, and three that had not after 5 minutes never did, in 12 to 20;
on 2026-10-30 two answered within 30 s and one had not in 8 minutes."""
RENT_TRIES = 4
"""How many machines' offers launch tries: vast.ai's listing keeps offers
already taken, and renting one is refused with no_such_ask; on 2026-10-30
the two cheapest were refused that way for half an hour."""
STATUS_MINUTES = 10
"""A new instance with no status at all this long is destroyed: hosts that
started showed loading or running within a minute; one showed nothing for
20 minutes and never started."""
API_TRIES = 6
"""Tries of an API call answered 429, each after its retry_after, or, but
for renting, answered 502, 503 or 504 or not at all."""
TRANSIENT = frozenset({502, 503, 504})
"""Gateway errors, which clear on their own as a 429 does."""
ERROR_MINUTES = 3
"""A new instance whose status message reports an error this long is
destroyed: one host repeated "docker_build() error writing dockerfile" for
16 minutes."""
MIN_DOWN_MBPS = 20.0
"""[MB/s] Setup fetches about 15 GB, Isaac Sim's and PyTorch's wheels and
pi0.5's checkpoint: some 13 minutes at this, where good hosts did 80 to 90."""
SPEED_URLS = (
    "https://huggingface.co/lerobot/pi05_base/resolve/main/model.safetensors",
    "https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl",
)
"""Large files where setup's downloads come from, the Hub and PyTorch's."""
UPSTREAM = REPO / "assets/robots/so_follower/upstream"
"""fetch_so_arm.py's destinations, not in git; each it filled holds
.source.json."""
LISTED_MARGIN_HOURS = 1.0
FOLLOW_POLL_SECONDS = 60
FETCH_TRIES = 6
PUSHED_SELF_STOP_MINUTES = 3
"""The grace of a followed run with nothing to fetch: its results are on the
Hub already. On 2026-10-30 a recording host stopped 45 minutes after its
end, about 40 of them billed idle."""


def api(method: str, path: str, body: dict | None = None, query: dict | None = None):
    url = f"{API}{path}"
    if query:
        url += "?" + urllib.parse.urlencode(
            {k: json.dumps(v) for k, v in query.items()}
        )
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Authorization": f"Bearer {API_KEY.read_text().strip()}",
            "Content-Type": "application/json",
        },
    )
    # Two launches polling at once ran past vast.ai's rate limit, and a
    # launch that exited on it left its new instance billing with nothing
    # watching it: wait out a 429 instead. A watchdog or finish that exited
    # on a passing gateway error or dropped connection would leave it so
    # too, so those are retried as well, but for renting: vast.ai may have
    # rented the offer before the reply was lost, and a second try would
    # rent another.
    retry_transient = not path.startswith("/asks/")
    for attempt in range(API_TRIES):
        last = attempt == API_TRIES - 1
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code == 429 and not last:
                try:
                    wait = float(json.loads(text).get("retry_after", 10))
                except ValueError:
                    wait = 10.0
                time.sleep(wait + attempt * 5)
                continue
            if e.code in TRANSIENT and retry_transient and not last:
                time.sleep(10 + attempt * 5)
                continue
            raise SystemExit(f"{method} {path}: {e.code} {text[:500]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if retry_transient and not last:
                time.sleep(10 + attempt * 5)
                continue
            raise SystemExit(f"{method} {path}: {e}") from e
    raise AssertionError("unreachable")


def rent(
    offers: list[dict], body: dict, credit: float, args: argparse.Namespace
) -> tuple[dict, dict]:
    """Rent the first of offers whose machine is not tried yet and whose
    --max-hours credit covers, and the reply with the offer rented: an offer
    taken already is refused with no_such_ask, and the next is tried, up to
    RENT_TRIES machines."""
    tried: set[int] = set()
    for offer in offers:
        cost = hourly(offer, args.disk) * args.max_hours
        if offer["machine_id"] in tried or cost > credit:
            continue
        tried.add(offer["machine_id"])
        if len(tried) > 1:
            print("offer:", describe(offer, args.disk))
        try:
            return api("PUT", f"/asks/{offer['id']}/", body), offer
        except SystemExit as e:
            if "no_such_ask" not in str(e) or len(tried) >= RENT_TRIES:
                raise
            print(f"offer {offer['id']} is taken; trying the next machine's")
    sys.exit("no offer left to rent within the credit")


def driver_floor(task_path: Path, given: str | None) -> tuple[int, int]:
    """The oldest driver to rent: given, else the task's MIN_DRIVER env, else
    MIN_DRIVER."""
    task = yaml.safe_load(task_path.read_text())
    version = given or (task.get("envs") or {}).get("MIN_DRIVER")
    if not version:
        return MIN_DRIVER
    major, minor = str(version).split(".")[:2]
    return int(major), int(minor)


RAM_GB = 64
"""The host memory to rent but for a recording's (ram_floor)."""
RECORD_RAM_GB = {
    "reach": 9,
    "tray": 12,
    "rack": 10,
    "stand": 20,
    "stand_rack": 26,
}
"""The host memory each worker of a recording takes [GB], over about 24 GB
that do not grow with them: peaks of 3 workers of 16 envs on ovphysx were
49 GB (reach), 56 (tray), 79 (stand) and 100 (stand_rack), 1 worker's 32
(tray) and 49 (stand_rack); 4 rack workers' 50
(experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)."""


def ram_floor(task_path: Path, overrides: dict[str, str]) -> int:
    """The host memory to rent for the task with overrides [GB]: RAM_GB, or
    for a recording what its workers take, a fifth more for headroom."""
    task = yaml.safe_load(task_path.read_text())
    if hub_repos.job_of(task) != "record":
        return RAM_GB
    from mahjong_lab.scripts.record_args import parse_args

    envs = {k: "" if v is None else str(v) for k, v in (task.get("envs") or {}).items()}
    envs.update(overrides)
    argv = shlex.split(envs.get("RECORD_ARGS", ""))
    argv += ["--episodes", "1", "--physics", envs.get("PHYSICS") or "isaacsim_physx"]
    args = parse_args(argv)
    need = 1.2 * (24 + RECORD_RAM_GB[args.task] * args.workers)
    return max(RAM_GB, math.ceil(need))


def driver_ok(version: str | None, floor: tuple[int, int] = MIN_DRIVER) -> bool:
    try:
        major, minor = (int(x) for x in (version or "0.0").split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= floor


def gpu_name(name: str) -> str:
    """--gpus' type: name, if GPU_NAMES holds it."""
    if name in GPU_NAMES:
        return name
    close = difflib.get_close_matches(name, GPU_NAMES, n=3, cutoff=0.5)
    hint = f"; did you mean {' or '.join(map(repr, close))}?" if close else ""
    raise argparse.ArgumentTypeError(
        f"{name!r} is not a GPU vast.py rents{hint}\nGPU_NAMES: {', '.join(GPU_NAMES)}"
    )


def offers(
    gpus: list[str],
    community: bool = False,
    max_dph: float = MAX_DPH,
    disk: int = DISK_GB,
    ram_gb: int = RAM_GB,
    cpus: int = 8,
    driver: tuple[int, int] = MIN_DRIVER,
    min_listed_hours: float = 0,
) -> list[dict]:
    """The offers that pass the filters, cheapest first; with
    min_listed_hours, only those whose host's listing lasts that long."""
    q = {
        "gpu_name": {"in": gpus},
        "num_gpus": {"eq": 1},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "reliability2": {"gte": 0.98},
        "disk_space": {"gte": disk},
        "cpu_ram": {"gte": ram_gb * 1024},
        "cpu_cores_effective": {"gte": cpus},
        # Community hosts rarely have a gigabit; 400 Mb/s pulls pi0.5's
        # 17 GB in about 6 minutes.
        "inet_down": {"gte": 400 if community else 1000},
        "dph_total": {"lte": max_dph},
        "order": [["dph_total", "asc"]],
        "type": "on-demand",
        "limit": 40,
    }
    if not community:
        q.update(datacenter={"eq": True}, verified={"eq": True})
    found = api("GET", "/bundles/", query={"q": q}).get("offers", [])
    until = time.time() + min_listed_hours * 3600
    return [
        o
        for o in found
        if driver_ok(o.get("driver_version"), driver)
        and (not min_listed_hours or (o.get("end_date") or 0) >= until)
    ]


def hourly(o: dict, disk: int = DISK_GB) -> float:
    """The offer's price an hour [$], its disk's included."""
    return o["dph_total"] + disk * o.get("storage_cost", 0) / 730


def describe(o: dict, disk: int = DISK_GB) -> str:
    storage_h = disk * o.get("storage_cost", 0) / 730
    return (
        f"{o['id']} machine {o.get('machine_id')} {o['gpu_name']} ${o['dph_total']:.3f}/h + disk ${storage_h:.3f}/h, "
        f"driver {o.get('driver_version')}, rel {o.get('reliability2', 0):.3f}, "
        f"up ${o.get('inet_up_cost', 0):.4f}/GB down ${o.get('inet_down_cost', 0):.4f}/GB, "
        f"{o.get('cpu_cores_effective')} cpu, {o.get('cpu_ram', 0) / 1024:.0f} GB, "
        f"{o.get('geolocation')}, listed "
        f"{((o.get('end_date') or 0) - time.time()) / 3600:.0f} h more"
    )


def commit_to_run(given: str | None) -> str:
    """The full SHA of the commit to run: given's, or, if none is, HEAD's,
    which a working tree with uncommitted changes, untracked files among
    them, refuses, as they would not go up with it."""
    if given is None:
        dirty = subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain", "--", "."],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            sys.exit(f"uncommitted changes in {REPO}: commit them, or name --commit")
        given = "HEAD"
    return full_sha(given)


def full_sha(commit: str) -> str:
    """commit, a SHA, its prefix, a branch or a tag, as its full SHA."""
    out = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", f"{commit}^{{commit}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if out.returncode:
        sys.exit(f"not a commit: {commit}")
    return out.stdout.strip()


def at_commit(path: Path | None, commit: str) -> Path | None:
    """path as commit has it, written under OUT, for the task's envs, setup
    and run to be those of the code they run; path itself if commit does not
    hold it, e.g. a task outside the repository."""
    if path is None:
        return None
    try:
        rel = path.resolve().relative_to(REPO)
    except ValueError:
        return path
    shown = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{commit}:./{rel}"],
        check=False,
        capture_output=True,
    )
    if shown.returncode:
        return path
    out = OUT / "at_commit" / commit / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(shown.stdout)
    return out


def code_archive(commit: str) -> bytes:
    """A tar of commit's files, each submodule's at the commit it pins
    taken from the submodule's checkout here: git archive leaves a
    submodule's directory empty, and a commit from before 2026-10-23 depends
    on third_party/lerobot-policy-robomimic as an editable path, so uv sync
    would fail on the instance. Later commits pin no submodule."""
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", commit],
        check=True,
        capture_output=True,
    ).stdout
    tree = subprocess.run(
        ["git", "-C", str(REPO), "ls-tree", "-r", commit],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    pinned = [
        (path, sha)
        for _, kind, sha, path in (line.split(None, 3) for line in tree.splitlines())
        if kind == "commit"
    ]
    if not pinned:
        return archive
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as dst:
        parts = [archive]
        for path, sha in pinned:
            sub = subprocess.run(
                ["git", "-C", str(REPO / path), "archive", "--format=tar",
                 f"--prefix={path}/", sha],
                check=False,
                capture_output=True,
            )  # fmt: skip
            if sub.returncode:
                sys.exit(
                    f"{path} at {sha[:7]} is not checked out here: "
                    "git submodule update --init"
                )
            parts.append(sub.stdout)
        for part in parts:
            with tarfile.open(fileobj=io.BytesIO(part)) as src:
                for member in src:
                    dst.addfile(
                        member, src.extractfile(member) if member.isfile() else None
                    )
    print("with submodules:", " ".join(f"{p}@{s[:7]}" for p, s in pinned))
    return out.getvalue()


def with_upstream(archive: bytes) -> bytes:
    """archive, a tar of the code, with the directories fetch_so_arm.py
    filled under UPSTREAM added at their paths in the repository."""
    dirs = sorted(stamp.parent for stamp in UPSTREAM.glob("*/.source.json"))
    if not dirs:
        return archive

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if Path(info.name).name.startswith("._") or info.name.endswith(".DS_Store"):
            return None
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    out = io.BytesIO()
    with (
        tarfile.open(fileobj=io.BytesIO(archive)) as src,
        tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as dst,
    ):
        for member in src:
            dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        for d in dirs:
            dst.add(d, arcname=str(d.relative_to(REPO)), filter=keep)
    print("with the arm's fetched meshes:", " ".join(d.name for d in dirs))
    return out.getvalue()


def from_netrc(machine: str) -> str | None:
    netrc = Path.home() / ".netrc"
    if not netrc.exists():
        return None
    words = netrc.read_text().split()
    for i, word in enumerate(words[:-1]):
        if word == "machine" and words[i + 1] == machine:
            rest = words[i + 2 :]
            if "password" in rest[:-1]:
                return rest[rest.index("password") + 1]
            return None
    return None


def secrets(names: dict[str, str | None]) -> dict[str, str]:
    """Each of names from the shell, else the repository's .env, else, for
    WANDB_API_KEY, ~/.netrc, else the value the task gives it."""
    dotenv = {}
    env_file = REPO / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                dotenv[k.strip()] = v.strip().strip("'\"")
    out = {}
    for name, given in names.items():
        value = os.environ.get(name) or dotenv.get(name)
        if not value and name == "WANDB_API_KEY":
            value = from_netrc("api.wandb.ai")
        value = value or given
        if not value:
            sys.exit(f"the task needs {name}: export it or add it to .env")
        out[name] = value
    return out


SELF_STOP = r"""#!/bin/bash
# Stop this instance from inside, keeping its disk, whatever becomes of the
# machine that launched it: GRACE seconds after DONE, or at CAP (epoch
# seconds). vast.ai gives each instance a key of its own, CONTAINER_API_KEY,
# with CONTAINER_ID, in PID 1's environment, which a shell over ssh lacks.
# Without them it says so and leaves the stop to that machine's watchdog.
# Usage: self_stop.sh GRACE CAP [dry]
GRACE=$1 CAP=$2 DRY=${3:-}
ENVIRON=${ENVIRON:-/proc/1/environ}
DONE=${DONE:-$HOME/DONE}
key() { tr "\0" "\n" < "$ENVIRON" | sed -n "s/^$1=//p"; }
K=$(key CONTAINER_API_KEY)
ID=$(key CONTAINER_ID)
URL="https://console.vast.ai/api/v0/instances/$ID/"
say() { echo "$(date -u +%H:%M:%S) $*"; }
if [ -z "$K" ] || [ -z "$ID" ]; then
  say "no CONTAINER_API_KEY or CONTAINER_ID: the launching machine's watchdog stops it"
  exit 1
fi
say "watching $ID: stop ${GRACE}s after DONE or at $CAP"
if [ -n "$DRY" ]; then echo "PUT $URL"; exit 0; fi
echo $$ > "$(dirname "$DONE")/self_stop.pid"
done_at=""
while true; do
  now=$(date +%s)
  [ -z "$done_at" ] && [ -f "$DONE" ] && done_at=$now && say "DONE seen"
  if { [ -n "$done_at" ] && [ $((now - done_at)) -ge "$GRACE" ]; } || [ "$now" -ge "$CAP" ]; then
    say "stopping"
    reply=$(curl -s -m 30 -X PUT "$URL" -H "Authorization: Bearer $K" \
      -H "Content-Type: application/json" -d '{"state": "stopped"}')
    echo "$reply"
    case "$reply" in *'"success": true'* | *'"success":true'*) exit 0 ;; esac
  fi
  sleep 60
done
"""
SELF_STOP_GRACE_MINUTES = 15
"""How long after DONE the instance stops itself by default: time for the
launching machine to bring an evaluation's results home (about 320 MB) and
destroy it. A job that pushes all it makes needs less (PUSHED_SELF_STOP_MINUTES); 45
minutes billed a recording host idle for 40 on 2026-10-30."""


def self_stop_command(grace_s: float, cap: float) -> str:
    """Replace any self-stop already watching, then start one."""
    return (
        "kill $(cat ~/self_stop.pid 2>/dev/null) 2>/dev/null; "
        f"setsid nohup bash ~/self_stop.sh {int(grace_s)} {int(cap)} "
        "> ~/self_stop.log 2>&1 < /dev/null &"
    )


MAIN_SH = """#!/bin/bash
# setup, then run, as SkyPilot runs them: each in its own bash, from
# ~/sky_workdir, with the task's envs and secrets.
source ~/env.sh
source ~/secrets.sh
command -v sudo >/dev/null || { printf '#!/bin/sh\\nexec "$@"\\n' > /usr/local/bin/sudo; chmod +x /usr/local/bin/sudo; }
command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl; }
cd ~/sky_workdir
echo "[vast] setup $(date -u +%H:%M:%S)"
bash ~/setup.sh
rc=$?
if [ "$rc" = 0 ]; then
  echo "[vast] run $(date -u +%H:%M:%S)"
  bash ~/run.sh
  rc=$?
fi
echo "[vast] done with $rc $(date -u +%H:%M:%S)"
echo "$rc" > ~/DONE
"""


def scripts(
    task_path: Path,
    overrides: dict[str, str],
    left_out: tuple[str, ...] = (),
    run: Path | None = None,
    commit: str | None = None,
    image: str | None = None,
) -> dict[str, str]:
    """The files the instance runs: env.sh, secrets.sh, setup.sh, run.sh,
    main.sh; overrides set the task's envs, as sky launch --env does, and,
    with run, which replaces the task's run, envs of run's own too. The
    secrets in left_out, and the registry's, are not written. commit, the code's, goes to
    GIT_COMMIT whatever overrides say, as the host has no .git to ask, and
    image, the one the task runs on, to IMAGE, which a container cannot
    tell itself."""
    task = yaml.safe_load(task_path.read_text())
    envs = {k: "" if v is None else str(v) for k, v in (task.get("envs") or {}).items()}
    unknown = set(overrides) - set(envs)
    if unknown and run is None:
        sys.exit(f"not envs of {task_path.name}: {sorted(unknown)}")
    envs.update(overrides)
    if commit:
        envs["GIT_COMMIT"] = commit
    if image:
        envs["IMAGE"] = image
    declared = task.get("secrets") or {}
    unknown = set(left_out) - set(declared)
    if unknown:
        sys.exit(f"not secrets of {task_path.name}: {sorted(unknown)}")
    wanted = {k: v for k, v in declared.items() if k not in left_out}
    extra = {k: v for k, v in SOURCES.items() if k in wanted}
    found = secrets({k: v for k, v in wanted.items() if k not in extra})
    for name, source in extra.items():
        found[name] = secrets({source: None})[source]
    return {
        "env.sh": "".join(f"export {k}={shlex.quote(v)}\n" for k, v in envs.items()),
        "secrets.sh": "".join(
            f"export {k}={shlex.quote(v)}\n" for k, v in found.items()
        ),
        "setup.sh": task["setup"],
        "run.sh": run.read_text() if run else task["run"],
        "main.sh": MAIN_SH,
    }


def image(task_path: Path) -> str:
    """The image the task runs on: the public one its resources name, else
    IMAGE."""
    task = yaml.safe_load(task_path.read_text())
    name = (task.get("resources") or {}).get("image_id") or ""
    if not name:
        return IMAGE
    if not name.startswith("docker:"):
        sys.exit(f"{task_path.name}: image_id {name} is not docker:")
    return name.removeprefix("docker:")


def save(state: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2))


def load() -> dict:
    return json.loads(STATE.read_text())


def instance(iid: int) -> dict:
    """The instance's fields from the account's list, empty once it is gone."""
    for item in api("GET", "/instances/").get("instances", []):
        if item.get("id") == iid:
            return item
    return {}


def ssh_args(state: dict, command: str) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes",
        "-p", str(state["ssh_port"]),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=15",
        f"root@{state['ssh_host']}", command,
    ]  # fmt: skip


def ssh(state: dict, command: str, data: bytes | None = None, check: bool = True):
    args = ssh_args(state, command)
    return subprocess.run(args, input=data, check=check, capture_output=True)


def destroy(state: dict) -> None:
    print(time.strftime("%H:%M:%S"), api("DELETE", f"/instances/{state['id']}/"))


def stop(state: dict) -> None:
    """Stop the instance: the GPU is released and billing drops to its disk,
    which keeps whatever the run left there."""
    print(
        time.strftime("%H:%M:%S"),
        api("PUT", f"/instances/{state['id']}/", {"state": "stopped"}),
    )


def watchdog(iid: int, hours: float, action: str) -> list[str]:
    """The command of the watchdog started with an instance: action, stop
    or destroy, once hours have passed."""
    return [
        sys.executable,
        __file__,
        action,
        "--id",
        str(iid),
        "--after",
        str(hours * 3600),
    ]


def hub_has_weights(repo: str, revision: str) -> bool:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    # Any other error, such as a refused token, is not "no weights yet".
    try:
        return "model.safetensors" in HfApi().list_repo_files(repo, revision=revision)
    except (RepositoryNotFoundError, RevisionNotFoundError):
        return False


def attach(state: dict, key: Path) -> None:
    reply = api(
        "POST", f"/instances/{state['id']}/ssh/", {"ssh_key": key.read_text().strip()}
    )
    print(reply.get("msg"))


def download_mbps(state: dict, seconds: int = 8) -> float | None:
    """The slowest of the instance's downloads of SPEED_URLS, each for up
    to seconds [MB/s]; None without curl there."""
    script = (
        "command -v curl >/dev/null || exit 3; for u in "
        + " ".join(shlex.quote(u) for u in SPEED_URLS)
        + f'; do curl -sL -o /dev/null --max-time {seconds} -w "%{{speed_download}}\\n" "$u"; done'
    )
    r = ssh(state, script, check=False)
    speeds = [float(x) for x in r.stdout.decode().split()]
    if r.returncode == 3 or not speeds:
        return None
    return min(speeds) / 1e6


def cpu_quota(state: dict) -> tuple[int, float | None] | None:
    """The cores the instance's container sees, and the cores its cgroup's
    quota allows, None without a quota; None if they cannot be read."""
    script = (
        "nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null || "
        "echo $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) "
        "$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
    )
    words = ssh(state, script, check=False).stdout.decode().split()
    try:
        seen, quota, period = int(words[0]), words[1], int(words[2])
        return seen, None if quota in ("max", "-1") else int(quota) / period
    except (IndexError, ValueError):
        return None


def bring_up(
    state: dict,
    files: dict[str, str],
    archive: bytes,
    hold: bool = False,
    resume: bool = False,
    min_down_mbps: float = MIN_DOWN_MBPS,
    max_hours: float | None = None,
    self_stop_minutes: float = SELF_STOP_GRACE_MINUTES,
) -> None:
    """Attach SSH_KEY, wait for ssh, upload the code and scripts and, unless
    hold, start main.sh in the background. A new instance gets BOOT_MINUTES
    from its creation and is destroyed if ssh never answers, or if its
    downloads are slower than min_down_mbps: it holds nothing. One resumed
    gets BOOT_MINUTES from now and is never destroyed here, as it may hold
    what a run made."""
    deadline = (time.time() if resume else state["created"]) + BOOT_MINUTES * 60
    running_since = error_since = None
    # A fixed beat, whatever the requests and ssh tries in between take.
    beat = time.monotonic()
    while time.time() < deadline:
        info = instance(state["id"])
        status = info.get("actual_status")
        if info and not state.get("key_attached"):
            attach(state, SSH_KEY.with_suffix(".pub"))
            state["key_attached"] = True
            save(state)
        if status == "running" and info.get("ssh_host"):
            state.update(ssh_host=info["ssh_host"], ssh_port=info["ssh_port"])
            save(state)
            if ssh(state, "true", check=False).returncode == 0:
                break
            running_since = running_since or time.time()
        if "error" in (info.get("status_msg") or "").lower():
            error_since = error_since or time.time()
        else:
            error_since = None
        if not resume:
            if error_since and time.time() - error_since > ERROR_MINUTES * 60:
                destroy(state)
                sys.exit(f"an error status for {ERROR_MINUTES} minutes; destroyed")
            if running_since and time.time() - running_since > SSH_MINUTES * 60:
                destroy(state)
                sys.exit(f"ssh refused {SSH_MINUTES} minutes after running; destroyed")
            if (
                not status
                and not info.get("status_msg")
                and time.time() - state["created"] > STATUS_MINUTES * 60
            ):
                destroy(state)
                sys.exit(f"no status after {STATUS_MINUTES} minutes; destroyed")
        print(
            f"{time.strftime('%H:%M:%S')} {status} {(info.get('status_msg') or '')[:300]}"
        )
        beat += 20
        time.sleep(max(0.0, beat - time.monotonic()))
    else:
        if resume:
            sys.exit(f"no ssh after {BOOT_MINUTES} minutes; instance left as it is")
        destroy(state)
        sys.exit(f"no ssh after {BOOT_MINUTES} minutes; destroyed")
    print(
        f"{time.strftime('%H:%M:%S')} ssh up: {state['ssh_host']}:{state['ssh_port']}"
    )
    if not resume and min_down_mbps > 0:
        mbps = download_mbps(state)
        if mbps is None:
            print("no curl on the instance; downloads not timed")
        elif mbps < min_down_mbps:
            destroy(state)
            sys.exit(f"downloads at {mbps:.1f} MB/s, under {min_down_mbps}; destroyed")
        else:
            print(f"{time.strftime('%H:%M:%S')} downloads at {mbps:.1f} MB/s")
    cores = cpu_quota(state)
    if cores is None:
        print("cores: not read")
    else:
        seen, quota = cores
        print(
            f"cores: {seen} seen, "
            + ("no quota" if quota is None else f"quota {quota:.1f}")
        )
        if quota is not None and quota < seen / 2:
            # OpenMP sizes its pools by the cores seen, and the idle threads
            # spin through the quota: on 2026-10-23 a recording ran a quarter
            # as fast.
            print("cores: the quota is under the cores seen; set OMP_NUM_THREADS")
    ssh(state, "mkdir -p ~/sky_workdir && tar -x -C ~/sky_workdir", data=archive)
    for name, text in files.items():
        ssh(state, f"cat > ~/{name} && chmod 600 ~/{name}", data=text.encode())
    if max_hours is not None:
        # A DONE left by an earlier run would stop this one; a resumed run
        # is a new one, its cap counting from now.
        ssh(state, "rm -f ~/DONE && cat > ~/self_stop.sh", data=SELF_STOP.encode())
        cap = (time.time() if resume else state["created"]) + max_hours * 3600
        ssh(state, self_stop_command(self_stop_minutes * 60, cap))
        print(
            time.strftime("%H:%M:%S"),
            f"self-stop: {self_stop_minutes:g} min after DONE or at "
            + time.strftime("%H:%M", time.localtime(cap)),
        )
    if hold:
        print(f"{time.strftime('%H:%M:%S')} uploaded; held: launch --resume starts it")
        return
    # A dropped connection here once cost a host that had passed every check:
    # retry, but only once main.sh is seen not running, or it would run twice.
    start = "rm -f ~/DONE; setsid nohup bash ~/main.sh > ~/train.log 2>&1 < /dev/null &"
    for attempt in range(3):
        if ssh(state, start, check=False).returncode == 0:
            break
        time.sleep(10)
        if ssh(state, "pgrep -f 'bash .*main[.]sh'", check=False).returncode == 0:
            break
    else:
        sys.exit("main.sh did not start")
    print(f"{time.strftime('%H:%M:%S')} started; logs: vast.py logs")


def default_fetch(job: str, name: str | None) -> str:
    """What a followed job brings home; nothing for one that pushes it all."""
    if job in ("eval", "dagger", "lab"):
        return f"outputs/eval/{name}" if name else ""
    if job == "accept":
        return "outputs/accept"
    if job == "test":
        return f"outputs/test/{name or 'test'}"
    return ""


def launch(args) -> None:
    if args.follow and args.hold:
        sys.exit("--follow waits for a run that --hold does not start")
    job = args.task.stem
    commit = commit_to_run(args.commit)
    args.task = at_commit(args.task, commit)
    args.run = at_commit(args.run, commit)
    name = image(args.task)
    overrides = dict(e.split("=", 1) for e in args.env)
    overrides.update(hub_repos.prepare(args.task, overrides, dry=not args.yes))
    files = scripts(
        args.task,
        overrides,
        tuple(args.no_secret),
        args.run,
        commit=commit,
        image=name,
    )
    archive = with_upstream(code_archive(commit))
    fetch = args.fetch
    if fetch is None:
        fetch = default_fetch(job, overrides.get("NAME")) if args.follow else ""
    self_stop_minutes = args.self_stop_minutes
    if self_stop_minutes is None:
        pushed = args.follow and not fetch and not args.keep
        self_stop_minutes = (
            PUSHED_SELF_STOP_MINUTES if pushed else SELF_STOP_GRACE_MINUTES
        )
    if args.resume:
        state = load()
        if "hourly_usd" in state:
            files["env.sh"] += f"export HOURLY_USD={state['hourly_usd']}\n"
        print(f"resuming instance {state['id']} with {commit}")
        bring_up(
            state,
            files,
            archive,
            args.hold,
            resume=True,
            max_hours=args.max_hours,
            self_stop_minutes=self_stop_minutes,
        )
        if args.follow:
            follow(fetch, args.early_stop, args.keep)
        return
    found = offers(
        args.gpus,
        args.community,
        args.max_dph,
        args.disk,
        args.ram or ram_floor(args.task, overrides),
        args.cpus,
        driver_floor(args.task, args.min_driver),
        args.max_hours + LISTED_MARGIN_HOURS,
    )
    if not found:
        sys.exit("no offer passes the filters")
    # A machine's offer is looked up here, just before renting: some hosts
    # renumber their offers every few seconds, faster than the code above
    # packs, so an id read before it is often gone by now.
    if args.machine:
        chosen = next((o for o in found if o["machine_id"] == args.machine), None)
    elif args.offer:
        chosen = next((o for o in found if o["id"] == args.offer), None)
    else:
        chosen = found[0]
    if chosen is None:
        sys.exit(
            f"{f'machine {args.machine}' if args.machine else f'offer {args.offer}'}"
            " is gone or fails the filters; offers now:\n"
            + "\n".join(describe(o, args.disk) for o in found)
        )
    print("offer:", describe(chosen, args.disk))
    # vast.ai stops an account's instances when its credit runs out, a run
    # cut short with whatever it had not pushed.
    credit = api("GET", "/users/current/").get("credit", 0)
    need = hourly(chosen, args.disk) * args.max_hours
    print(f"credit ${credit:.2f}; --max-hours {args.max_hours} takes up to ${need:.2f}")
    if credit < need and args.yes:
        sys.exit("credit short of --max-hours: add credit or lower --max-hours")
    if not args.yes:
        OUT.mkdir(parents=True, exist_ok=True)
        for file, text in files.items():
            if file != "secrets.sh":
                (OUT / f"preview_{file}").write_text(text)
        print(f"dry run: scripts in {OUT}/preview_*; pass --yes to rent it")
        return
    body = {
        "client_id": "me",
        "image": name,
        "disk": args.disk,
        "runtype": "ssh",
        # Graphics and display libraries as well as CUDA, for RTX rendering.
        "env": {"NVIDIA_DRIVER_CAPABILITIES": "all"},
    }
    # --machine or --offer names the one to rent; otherwise, an offer taken
    # already gives way to the next machine's.
    others = [] if args.machine or args.offer else found
    label = args.label or job
    made, offer = rent([chosen, *others], {**body, "label": label}, credit, args)
    if not made.get("success"):
        sys.exit(f"create failed: {made}")
    # What the host costs, for a recording's stretches (recording_meta).
    price = round(hourly(offer, args.disk), 3)
    files["env.sh"] += f"export HOURLY_USD={price}\n"
    state = {
        "id": made["new_contract"],
        "created": time.time(),
        "label": label,
        "hourly_usd": price,
        "fetch": fetch,
    }
    save(state)
    print(f"instance {state['id']} created")
    with open(OUT / "watchdog.log", "a") as log:
        subprocess.Popen(
            watchdog(state["id"], args.max_hours, args.watchdog),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    bring_up(
        state,
        files,
        archive,
        args.hold,
        min_down_mbps=args.min_down_mbps,
        max_hours=args.max_hours,
        self_stop_minutes=self_stop_minutes,
    )
    if args.follow:
        follow(fetch, args.early_stop, args.keep)


LISTING = "find . -type f -printf '%P %s\\n' | LC_ALL=C sort | md5sum"
"""A directory's files and sizes, hashed, run in it."""


def copy(src: dict, path: str, dst: dict, dest: str) -> None:
    """Copy the directory path on the instance src to dest on dst, from one
    to the other: the data crosses neither the Hub nor this machine, and
    src reaches dst with a key made for the copy, deleted after it. Exits
    unless both sides then list the same files and sizes."""
    with tempfile.TemporaryDirectory() as tmp:
        key = Path(tmp) / "relay"
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "vast-relay", "-f", str(key)],
            check=True,
        )  # fmt: skip
        attach(dst, key.with_suffix(".pub"))
        ssh(
            src,
            "umask 077 && mkdir -p ~/.ssh && cat > ~/.ssh/relay",
            data=key.read_bytes(),
        )
    to = (
        f"ssh -i ~/.ssh/relay -p {dst['ssh_port']} -o StrictHostKeyChecking=no "
        f"-o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 "
        f"root@{dst['ssh_host']}"
    )
    try:
        # The key takes a moment to reach the instance.
        for _ in range(12):
            if ssh(src, f"{to} true", check=False).returncode == 0:
                break
            time.sleep(10)
        else:
            sys.exit("the source cannot reach the destination with the key")
        start = time.time()
        q, d = shlex.quote(path), shlex.quote(dest)
        r = ssh(
            src,
            f"tar -C {q} -cf - . | {to} 'mkdir -p {d} && tar -xf - -C {d}'",
            check=False,
        )
        print(
            f"copied in {time.time() - start:.0f} s, exit {r.returncode}",
            r.stderr.decode()[-500:],
        )
    finally:
        ssh(src, "rm -f ~/.ssh/relay", check=False)
    here = ssh(src, f"cd {q} && {LISTING}", check=False).stdout.decode().strip()
    there = ssh(dst, f"cd {d} && {LISTING}", check=False).stdout.decode().strip()
    files = ssh(dst, f"cd {d} && find . -type f | wc -l && du -sh .", check=False)
    print("files, size there:", " ".join(files.stdout.decode().split()))
    if r.returncode or not here or here != there:
        sys.exit(f"the copy differs: {here} here, {there} there")
    print("listings match")


def say(line: str) -> None:
    print(time.strftime("%H:%M:%S"), line, flush=True)


def episode_tally(log: str) -> tuple[int, int]:
    """The episodes ended and those that succeeded, by serve.py's lines."""
    rows = [json.loads(row) for row in re.findall(r"\[serve\] (\{.*\})", log)]
    return len(rows), sum(row.get("outcome") == "success" for row in rows)


def fetch_home(state: dict, path: str, keep: bool, tries: int = FETCH_TRIES) -> bool:
    """Copy the host's path, under ~/sky_workdir, to the same path here,
    retrying until the file counts match; with keep, only the logs, not
    lerobot/ or videos/, for what is to run there next."""
    parent, leaf = Path(path).parent, Path(path).name
    skipped = ("lerobot", "videos") if keep else ()
    excluded = "".join(f" -not -path '{leaf}/{d}/*'" for d in skipped)
    listing = f"cd ~/sky_workdir/{parent} && find {leaf} -type f{excluded}"
    (REPO / parent).mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        there = ssh(state, f"{listing} | wc -l", check=False).stdout.strip()
        with subprocess.Popen(
            ssh_args(state, f"{listing} | tar -cf - -T -"), stdout=subprocess.PIPE
        ) as send:
            untar = subprocess.run(
                ["tar", "-xf", "-", "-C", str(REPO / parent)],
                stdin=send.stdout,
                check=False,
            )
        here = sum(
            f.is_file()
            and not f.is_symlink()
            and f.relative_to(REPO / path).parts[0] not in skipped
            for f in (REPO / path).rglob("*")
        )
        if there and untar.returncode == 0 and here == int(there):
            return True
        if attempt < tries:
            say(f"copy failed (try {attempt}); again in {FOLLOW_POLL_SECONDS} s")
            time.sleep(FOLLOW_POLL_SECONDS)
    return False


def follow(fetch: str, early_stop: list[int] | None, keep: bool) -> None:
    """Stay with the run until it ends: report its progress, stop an
    evaluation once at least early_stop[0] episodes ended with at most
    early_stop[1] successes, bring fetch home and destroy the instance,
    unless keep. The run writes ~/DONE on the host, so a dropped connection
    here loses nothing. Exits 1 if the run or the copy failed, leaving the
    instance up."""
    state = load()
    log = OUT / f"{STATE.stem}.log"
    say(f"following {state['ssh_host']}:{state['ssh_port']}")
    last, stopped_early = None, False
    while True:
        lines = ssh(state, r'grep -a "^\[[a-z_]*\]" ~/train.log', check=False)
        if lines.returncode == 255:
            status = instance(state["id"]).get("actual_status")
            if status != "running":
                sys.exit(f"instance {status or 'gone'} before the run ended")
            say("no answer over ssh; the run goes on there")
        else:
            log.write_bytes(lines.stdout)
            ended, wins = episode_tally(lines.stdout.decode(errors="replace"))
            if (ended, wins) != last and ended:
                say(f"{ended} ended, {wins} successes")
            last = ended, wins
            rc = ssh(state, "cat ~/DONE 2>/dev/null", check=False).stdout.decode()
            rc = rc.strip()
            if rc:
                break
            give_up = early_stop and ended >= early_stop[0] and wins <= early_stop[1]
            if give_up and not stopped_early:
                say(f"{wins} successes after {ended} episodes: stopping")
                ssh(state, "pkill -f mahjong_lab.scripts.serve", check=False)
                stopped_early = True
        time.sleep(FOLLOW_POLL_SECONDS)
    say(f"run ended with {rc}")
    tail = ssh(state, "tail -c 300000 ~/train.log", check=False).stdout
    (OUT / f"{STATE.stem}.train_tail.log").write_bytes(tail)
    failed = rc != "0" and not stopped_early
    # A failed run may have left little: one try, for what there is.
    home = not fetch or fetch_home(state, fetch, keep, 1 if failed else FETCH_TRIES)
    if failed:
        sys.exit(
            f"run failed, left up for a look: {OUT}/{STATE.stem}.train_tail.log;"
            f" then vast.py --state {STATE.stem} destroy"
        )
    if not home:
        sys.exit("results not all home; instance left for the watchdog")
    info = REPO / fetch / "eval_info.json" if fetch else None
    if info and info.is_file():
        overall = json.loads(info.read_text())["overall"]
        say(f"success {overall['pc_success']} % of {overall['n_episodes']}")
    elif fetch:
        say(f"{fetch} is home")
    if keep:
        say(f"instance kept: vast.py --state {STATE.stem} status | destroy")
        return
    destroy(state)


def finish(repo: str) -> None:
    """Wait for main.sh to end; destroy the instance once repo's main holds
    the weights, and leave a failed run's instance up for a look. Stop
    waiting once the instance is gone or no longer running, e.g. stopped by
    its watchdog."""
    state = load()
    while True:
        r = ssh(state, "cat ~/DONE 2>/dev/null", check=False)
        rc = r.stdout.decode().strip()
        if r.returncode == 0 and rc:
            break
        status = instance(state["id"]).get("actual_status")
        if status != "running":
            print(time.strftime("%H:%M:%S"), f"instance {status or 'gone'}")
            return
        time.sleep(60)
    print(time.strftime("%H:%M:%S"), f"run ended with {rc}")
    (OUT / "train_tail.log").write_bytes(
        ssh(state, "tail -c 5000 ~/train.log", check=False).stdout
    )
    if rc != "0":
        print("left up for a look; the watchdog still bounds it")
        return
    for _ in range(10):
        if hub_has_weights(repo, "main"):
            print(time.strftime("%H:%M:%S"), f"{repo} main has the weights")
            destroy(state)
            return
        time.sleep(30)
    print(f"{repo} main has no weights after 5 minutes; left up for a look")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a training task on vast.ai.")
    parser.add_argument("--state", default="instance", help="outputs/vast/STATE.json")
    sub = parser.add_subparsers(dest="cmd", required=True)
    gpus = {
        "nargs": "+",
        "type": gpu_name,
        "required": True,
        "metavar": "GPU",
        "help": f"one or more of: {', '.join(GPU_NAMES)}",
    }

    def add_follow_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--fetch", help="a directory under the repository to bring home")
        p.add_argument(
            "--early-stop",
            nargs=2,
            type=int,
            metavar=("MIN", "MOST"),
            help="stop an evaluation once MIN episodes ended with at most MOST successes",
        )
        p.add_argument(
            "--keep",
            action="store_true",
            help="keep the instance at the end, bringing home only the logs",
        )

    p = sub.add_parser("offers")
    p.add_argument("--gpus", **gpus)
    p.add_argument("--community", action="store_true")
    p.add_argument("--max-dph", type=float, default=MAX_DPH)
    p.add_argument("--disk", type=int, default=DISK_GB)
    p = sub.add_parser("launch")
    p.add_argument("--gpus", **gpus)
    p.add_argument("--community", action="store_true")
    p.add_argument("--max-dph", type=float, default=MAX_DPH)
    p.add_argument("--disk", type=int, default=DISK_GB)
    p.add_argument("--ram", type=int, help="GB; default: ram_floor's")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument(
        "--min-driver", help="default: the task's MIN_DRIVER env, else 580.65"
    )
    p.add_argument("--no-secret", action="append", default=[], metavar="NAME")
    p.add_argument("--run", type=Path, help="a script to run in place of the task's")
    p.add_argument("--hold", action="store_true", help="upload, start nothing")
    p.add_argument(
        "--commit",
        help="the code to run: a SHA, branch or tag; HEAD, if the working tree is clean, by default",
    )
    p.add_argument("--task", type=Path, default=TASK)
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--offer", type=int)
    p.add_argument("--machine", type=int, help="rent this machine's offer")
    p.add_argument("--label", help="the name in vast.ai's console; default: the task's")
    p.add_argument(
        "--max-hours",
        type=float,
        required=True,
        help="the watchdog stops the instance this long after it is rented",
    )
    p.add_argument(
        "--self-stop-minutes",
        type=float,
        help="the instance stops itself this long after the run ends; default:"
        f" {SELF_STOP_GRACE_MINUTES}, or {PUSHED_SELF_STOP_MINUTES} if followed"
        " with nothing to fetch",
    )
    p.add_argument(
        "--min-down-mbps",
        type=float,
        default=MIN_DOWN_MBPS,
        help="destroy a new instance whose downloads are slower [MB/s]; 0: no test",
    )
    p.add_argument(
        "--watchdog",
        choices=("stop", "destroy"),
        default="stop",
        help="what the watchdog does after --max-hours: stop keeps the disk",
    )
    p.add_argument("--yes", action="store_true")
    p.add_argument("--resume", action="store_true", help="the instance already rented")
    p.add_argument(
        "--follow",
        action="store_true",
        help="stay until the run ends, bring its results home, destroy the instance",
    )
    add_follow_options(p)
    add_follow_options(sub.add_parser("follow", help="follow a run already going"))
    p = sub.add_parser("finish")
    p.add_argument("--repo", required=True)
    sub.add_parser("status")
    p = sub.add_parser("logs")
    p.add_argument("lines", nargs="?", type=int, default=30)
    for name in ("destroy", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--after", type=float, default=0, metavar="SECONDS")
        p.add_argument(
            "--id", type=int, help="the instance; the last launched by default"
        )
    sub.add_parser("exec").add_argument("command")
    sub.add_parser("attach-key").add_argument("key", type=Path)
    p = sub.add_parser("copy", help="a directory from this instance to another's")
    p.add_argument("path")
    p.add_argument("--to", required=True, metavar="STATE")
    p.add_argument("dest")
    args = parser.parse_args()
    global STATE
    STATE = OUT / f"{args.state}.json"
    if args.cmd == "offers":
        for o in offers(args.gpus, args.community, args.max_dph, args.disk):
            print(describe(o, args.disk))
    elif args.cmd == "launch":
        launch(args)
    elif args.cmd == "follow":
        fetch = load().get("fetch", "") if args.fetch is None else args.fetch
        follow(fetch, args.early_stop, args.keep)
    elif args.cmd == "finish":
        finish(args.repo)
    elif args.cmd == "status":
        state = load()
        info = instance(state["id"])
        hours = (time.time() - state["created"]) / 3600
        print(state["id"], info.get("actual_status"), f"up {hours:.2f} h")
        if state.get("ssh_host"):
            tail = "cat ~/DONE 2>/dev/null; tail -c 400 ~/train.log | tr '\\r' '\\n' | tail -3"
            print(ssh(state, tail, check=False).stdout.decode(errors="replace"))
    elif args.cmd == "logs":
        tail = f"tail -c 200000 ~/train.log | tr '\\r' '\\n' | grep -v '^\\s*$' | tail -n {args.lines}"
        print(ssh(load(), tail, check=False).stdout.decode(errors="replace"))
    elif args.cmd in ("destroy", "stop"):
        if args.after:
            time.sleep(args.after)
            print(time.strftime("%H:%M:%S"), f"watchdog: time is up; {args.cmd}")
        state = {"id": args.id} if args.id else load()
        if args.after and not instance(state["id"]):
            print(f"{state['id']} already gone")
            return
        (destroy if args.cmd == "destroy" else stop)(state)
    elif args.cmd == "exec":
        r = ssh(load(), args.command, data=sys.stdin.buffer.read(), check=False)
        sys.stdout.buffer.write(r.stdout)
        sys.stderr.buffer.write(r.stderr)
        sys.exit(r.returncode)
    elif args.cmd == "attach-key":
        attach(load(), args.key)
    elif args.cmd == "copy":
        copy(
            load(),
            args.path,
            json.loads((OUT / f"{args.to}.json").read_text()),
            args.dest,
        )


if __name__ == "__main__":
    main()
