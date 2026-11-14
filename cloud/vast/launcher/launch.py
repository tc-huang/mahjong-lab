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

"""launch: the steps of running a task on an instance, in order."""

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from launcher import api, follow, host, offers, package, store

LISTED_MARGIN_HOURS = 1.0
"""How much longer than --max-hours a host's listing must last: vast.ai takes
the instance back when the listing ends."""
ENTRY = Path(__file__).resolve().parents[1] / "vast.py"
MIN_RAM = "MIN_RAM_GB"
"""What a preflight prints for the host memory its task takes [GB]."""
NUM_GPUS = "NUM_GPUS"
"""The env a task launches that many processes from, one a GPU."""
RAM_GB_PER_GPU = 24
"""Host memory a training process takes [GB]: a frozen pi0.5 on one RTX 5090
peaked at 18.8 GB, a PRO 6000 Max-Q run at 21.7 GB (2026-11-11)."""


def watchdog(instance_id: int, hours: float, action: str) -> list[str]:
    """The command of the process that outlives launch to stop or destroy the
    instance once hours have passed."""
    return [
        sys.executable,
        str(ENTRY),
        action,
        "--id",
        str(instance_id),
        "--after",
        str(hours * 3600),
    ]


def preflight(task: dict, overrides: dict[str, str], dry: bool) -> dict[str, str]:
    """Run the task's preflight here, before anything is rented, with its envs;
    the KEY=VALUE lines it prints. It says the rest on stderr, and a failure
    ends the launch."""
    command = task.get("preflight")
    if not command:
        return {}
    env = os.environ | package.task_envs(task, overrides)
    env["PREFLIGHT_DRY"] = "1" if dry else ""
    done = subprocess.run(
        [sys.executable, *shlex.split(command)],
        cwd=store.REPO,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=False,
    )
    if done.returncode:
        sys.exit(f"preflight failed, nothing rented: {command}")
    found = (
        re.fullmatch(r"([A-Z_][A-Z0-9_]*)=(.*)", x) for x in done.stdout.splitlines()
    )
    return {m[1]: m[2] for m in found if m}


def _choose(found: list[dict], machine: int | None, disk: int) -> dict:
    """The offer to rent: the machine's, looked up just before renting as some
    hosts renumber their offers every few seconds, else the cheapest."""
    if not found:
        sys.exit("no offer passes the filters")
    if machine is None:
        return found[0]
    for offer in found:
        if offer["machine_id"] == machine:
            return offer
    listed = "\n".join(offers.describe(o, disk) for o in found)
    sys.exit(f"machine {machine} is gone or fails the filters; offers now:\n{listed}")


def _rent_instance(
    args: argparse.Namespace,
    envs: dict[str, str],
    ram_gb: int,
    job: str,
    results: dict,
) -> dict | None:
    """The state of a newly rented instance, its watchdog started; None for a
    dry run, which rents nothing and bills nothing."""
    found = offers.search(
        args.gpus,
        args.community,
        args.max_dph,
        args.disk,
        ram_gb,
        args.cpus,
        offers.driver_floor(envs),
        args.max_hours + LISTED_MARGIN_HOURS,
        args.cpu_exclude,
        args.max_traffic,
        args.min_inet_mbps,
        args.num_gpus,
    )
    chosen = _choose(found, args.machine, args.disk)
    print("offer:", offers.describe(chosen, args.disk))
    # vast.ai stops an account's instances when its credit runs out, a run
    # cut short with whatever it had not pushed.
    credit = api.call("GET", "/users/current/").get("credit", 0)
    need = offers.hourly(chosen, args.disk) * args.max_hours
    print(f"credit ${credit:.2f}; --max-hours {args.max_hours} takes up to ${need:.2f}")
    if not args.yes:
        return None
    if credit < need:
        sys.exit("credit short of --max-hours: add credit or lower --max-hours")
    body = {
        "client_id": "me",
        "image": package.IMAGE,
        "disk": args.disk,
        "runtype": "ssh",
        "label": job,
        # Graphics and display libraries as well as CUDA, for RTX rendering.
        "env": {"NVIDIA_DRIVER_CAPABILITIES": "all"},
    }
    # A named machine is the one to rent; otherwise, an offer taken already
    # gives way to the next machine's.
    candidates = [chosen] if args.machine else [chosen, *found]
    made, offer = offers.rent(candidates, body, credit, args.disk, args.max_hours)
    if not made.get("success"):
        sys.exit(f"create failed: {made}")
    state = {
        "name": args.state,
        "id": made["new_contract"],
        "created": time.time(),
        "label": job,
        # What the host costs, for a recording's stretches (recording_meta).
        "hourly_usd": round(offers.hourly(offer, args.disk), 3),
        **results,
    }
    store.save(state)
    print(f"instance {state['id']} created")
    with open(store.OUT / "watchdog.log", "a") as log:
        subprocess.Popen(
            watchdog(state["id"], args.max_hours, args.watchdog),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return state


def _write_preview(files: dict[str, str]) -> None:
    store.OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if name != "secrets.sh":
            (store.OUT / f"preview_{name}").write_text(text)
    print(f"dry run: scripts in {store.OUT}/preview_*; pass --yes to rent it")


def launch(args: argparse.Namespace) -> None:
    job = args.task.stem
    commit = package.commit_to_run(args.commit)
    task = package.task_at(args.task, commit)
    overrides = dict(pair.split("=", 1) for pair in args.env)
    if args.num_gpus > 1:
        if NUM_GPUS not in (task.get("envs") or {}):
            sys.exit(f"--num-gpus {args.num_gpus}: the task has no {NUM_GPUS} env")
        if overrides.setdefault(NUM_GPUS, str(args.num_gpus)) != str(args.num_gpus):
            sys.exit(f"--num-gpus {args.num_gpus} and --env {NUM_GPUS} differ")
    # lerobot-train's arguments after --, as TRAIN_ARGS.
    given = args.train_args[1:] if args.train_args[:1] == ["--"] else args.train_args
    if given:
        if "TRAIN_ARGS" in overrides:
            sys.exit(
                "give lerobot-train's arguments after --, or as TRAIN_ARGS, not both"
            )
        overrides["TRAIN_ARGS"] = " ".join(given)
    # Destroying the host at the end would take with it what has nowhere to go.
    envs = package.task_envs(task, overrides)
    missing = follow.results_of(task, envs, args.fetch)["missing"]
    if args.follow and missing:
        sys.exit(
            f"a followed run's results have nowhere to go without {', '.join(missing)}"
        )
    updates = preflight(task, overrides, dry=not args.yes)
    ram_gb = args.ram or max(
        offers.RAM_GB,
        int(updates.pop(MIN_RAM, 0)),
        RAM_GB_PER_GPU * args.num_gpus,
    )
    overrides.update(updates)
    envs = package.task_envs(task, overrides)
    results = follow.results_of(task, envs, args.fetch)
    files = package.scripts(task, overrides, tuple(args.no_secret), commit)
    archive = package.code_archive(commit)
    token = package.github_token()
    github = None
    if token and package.on_github(commit, token):
        github = (package.tarball_url(commit), token)
    else:
        print(
            f"the host gets the code by upload: no {package.GITHUB_TOKEN}, or unpushed"
        )

    pushed = args.follow and not results["fetch"]
    self_stop_minutes = (
        follow.PUSHED_SELF_STOP_MINUTES if pushed else host.SELF_STOP_GRACE_MINUTES
    )

    if args.reuse_host:
        state = store.load(args.state) | results
        store.save(state)
        print(f"running on instance {state['id']} again, with {commit}")
    else:
        state = _rent_instance(args, envs, ram_gb, job, results)
        if state is None:
            _write_preview(files)
            return
    if "hourly_usd" in state:
        files["env.sh"] += f"export HOURLY_USD={state['hourly_usd']}\n"
    host.bring_up(
        state,
        files,
        archive,
        reuse=args.reuse_host,
        min_down_mbps=args.min_down_mbps,
        max_hours=args.max_hours,
        self_stop_minutes=self_stop_minutes,
        github=github,
        meshes=package.meshes_archive(),
    )
    if args.follow:
        follow.follow(state, args.fetch)
