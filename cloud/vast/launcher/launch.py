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
import subprocess
import sys
import time
from pathlib import Path

import hub_repos

from launcher import api, follow, host, offers, package, store, train_args

LISTED_MARGIN_HOURS = 1.0
"""How much longer than --max-hours a host's listing must last: vast.ai takes
the instance back when the listing ends."""
ENTRY = Path(__file__).resolve().parents[1] / "vast.py"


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
    task: dict,
    overrides: dict[str, str],
    job: str,
    fetch: str,
) -> dict | None:
    """The state of a newly rented instance, its watchdog started; None for a
    dry run, which rents nothing and bills nothing."""
    found = offers.search(
        args.gpus,
        args.community,
        args.max_dph,
        args.disk,
        args.ram or offers.ram_floor(task, overrides),
        args.cpus,
        offers.driver_floor(task, args.min_driver),
        args.max_hours + LISTED_MARGIN_HOURS,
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
    label = args.label or job
    body = {
        "client_id": "me",
        "image": package.IMAGE,
        "disk": args.disk,
        "runtype": "ssh",
        "label": label,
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
        "label": label,
        # What the host costs, for a recording's stretches (recording_meta).
        "hourly_usd": round(offers.hourly(offer, args.disk), 3),
        "fetch": fetch,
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
    # lerobot-train's arguments after --, as TRAIN_ARGS.
    given = args.train_args[1:] if args.train_args[:1] == ["--"] else args.train_args
    if given:
        if "TRAIN_ARGS" in overrides:
            sys.exit("give lerobot-train's arguments after --, or as TRAIN_ARGS, not both")
        overrides["TRAIN_ARGS"] = " ".join(given)
    if shown := train_args.describe(task, overrides):
        print(shown)
    # A training keeps its weights on the Hub, which is where --follow checks
    # for them before it destroys the host; with no HUB_REPO they would go
    # with it.
    weights_repo = None
    if args.follow and hub_repos.job_of(task) == "train":
        weights_repo = hub_repos.task_envs(task, overrides).get("HUB_REPO")
        if not weights_repo:
            sys.exit("a followed training keeps its weights on the Hub: set HUB_REPO")
    overrides.update(hub_repos.prepare(task, overrides, dry=not args.yes))
    files = package.scripts(task, overrides, tuple(args.no_secret), commit)
    archive = package.code_archive(commit)

    fetch = args.fetch
    if fetch is None:
        fetch = follow.default_fetch(job, overrides.get("NAME")) if args.follow else ""
    self_stop_minutes = args.self_stop_minutes
    if self_stop_minutes is None:
        pushed = args.follow and not fetch and not args.keep
        self_stop_minutes = (
            follow.PUSHED_SELF_STOP_MINUTES if pushed else host.SELF_STOP_GRACE_MINUTES
        )

    if args.resume:
        state = store.load(args.state)
        print(f"resuming instance {state['id']} with {commit}")
    else:
        state = _rent_instance(args, task, overrides, job, fetch)
        if state is None:
            _write_preview(files)
            return
    if "hourly_usd" in state:
        files["env.sh"] += f"export HOURLY_USD={state['hourly_usd']}\n"
    host.bring_up(
        state,
        files,
        archive,
        resume=args.resume,
        min_down_mbps=args.min_down_mbps,
        max_hours=args.max_hours,
        self_stop_minutes=self_stop_minutes,
    )
    if weights_repo:
        follow.finish(state, weights_repo)
    elif args.follow:
        follow.follow(state, fetch, args.early_stop, args.keep)
