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

"""Run a job of cloud/jobs on a vast.ai GPU, through vast.ai's REST API: the
command line. The guide is cloud/README.md; launcher/ holds the work."""

import argparse
import sys
import time
from pathlib import Path

from launcher import api, follow, host, offers, store
from launcher.launch import launch

TASK = store.REPO / "cloud/jobs/train_pi05.yaml"


def _add_offer_filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--gpus",
        nargs="+",
        type=offers.gpu_name,
        required=True,
        metavar="GPU",
        help=f"one or more of: {', '.join(offers.GPU_NAMES)}",
    )
    parser.add_argument(
        "--community",
        action="store_true",
        help="hosts run by individuals, who can read what the instance holds",
    )
    parser.add_argument("--max-dph", type=float, default=offers.MAX_DPH)
    parser.add_argument("--disk", type=int, default=offers.DISK_GB)


def _add_follow_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fetch", help="a directory under the repository to bring home")
    parser.add_argument(
        "--early-stop",
        nargs=2,
        type=int,
        metavar=("MIN", "MOST"),
        help="stop an evaluation once MIN episodes ended with at most MOST successes",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="keep the instance at the end, bringing home only the logs",
    )


def _add_launch(parser: argparse.ArgumentParser) -> None:
    _add_offer_filters(parser)
    parser.add_argument(
        "--max-hours",
        type=float,
        required=True,
        help="the instance is stopped this long after it is rented",
    )
    parser.add_argument("--task", type=Path, default=TASK)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--commit",
        help="the code to run: a SHA, branch or tag; HEAD, if the working tree is clean, by default",
    )
    parser.add_argument("--yes", action="store_true", help="rent; else only preview")
    parser.add_argument("--machine", type=int, help="rent this machine's offer")
    parser.add_argument(
        "--resume", action="store_true", help="run on the instance already rented"
    )
    parser.add_argument("--ram", type=int, help="GB; default: ram_floor's")
    parser.add_argument("--cpus", type=int, default=8)
    parser.add_argument(
        "--min-driver", help="default: the task's MIN_DRIVER env, else 580.65"
    )
    parser.add_argument("--no-secret", action="append", default=[], metavar="NAME")
    parser.add_argument(
        "--label", help="the name in vast.ai's console; default: the task's"
    )
    parser.add_argument(
        "--self-stop-minutes",
        type=float,
        help="the instance stops itself this long after the run ends; default:"
        f" {host.SELF_STOP_GRACE_MINUTES}, or {follow.PUSHED_SELF_STOP_MINUTES}"
        " if followed with nothing to fetch",
    )
    parser.add_argument(
        "--min-down-mbps",
        type=float,
        default=host.MIN_DOWN_MBPS,
        help="destroy a new instance whose downloads are slower [MB/s]; 0: no test",
    )
    parser.add_argument(
        "--watchdog",
        choices=("stop", "destroy"),
        default="stop",
        help="what happens after --max-hours: stop keeps the disk",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="stay until the run ends, bring its results home, destroy the instance",
    )
    _add_follow_options(parser)
    parser.add_argument(
        "train_args",
        nargs=argparse.REMAINDER,
        metavar="-- LEROBOT_TRAIN_ARGS",
        help="a training's lerobot-train arguments, e.g. -- --steps=30000",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a cloud/jobs task on vast.ai.")
    parser.add_argument(
        "--state",
        default="instance",
        help="the instance's name here: outputs/vast/STATE.json",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    _add_offer_filters(commands.add_parser("offers", help="list what could be rented"))
    _add_launch(commands.add_parser("launch", help="rent an instance and run a task"))
    _add_follow_options(commands.add_parser("follow", help="stay with a run going"))
    commands.add_parser("finish", help="end a training run").add_argument(
        "--repo", required=True
    )
    commands.add_parser("status")
    commands.add_parser("logs").add_argument("lines", nargs="?", type=int, default=30)
    for name in ("destroy", "stop"):
        command = commands.add_parser(name)
        # The watchdog's: it waits, then acts on the id it was started with.
        command.add_argument("--after", type=float, default=0, metavar="SECONDS")
        command.add_argument("--id", type=int, help="default: --state's instance")
    commands.add_parser("exec").add_argument("remote_command")
    return parser


def _status(state: dict) -> None:
    info = api.instance(state["id"])
    hours = (time.time() - state["created"]) / 3600
    print(state["id"], info.get("actual_status"), f"up {hours:.2f} h")
    if state.get("ssh_host"):
        tail = "cat ~/DONE 2>/dev/null; tail -c 400 ~/train.log | tr '\\r' '\\n' | tail -3"
        print(host.ssh(state, tail, check=False).stdout.decode(errors="replace"))


def _logs(state: dict, lines: int) -> None:
    tail = (
        "tail -c 200000 ~/train.log | tr '\\r' '\\n' | grep -v '^\\s*$' "
        f"| tail -n {lines}"
    )
    print(host.ssh(state, tail, check=False).stdout.decode(errors="replace"))


def _end_instance(args: argparse.Namespace) -> None:
    if args.after:
        time.sleep(args.after)
        print(time.strftime("%H:%M:%S"), f"watchdog: time is up; {args.command}")
    instance_id = args.id or store.load(args.state)["id"]
    if args.after and not api.instance(instance_id):
        print(f"{instance_id} already gone")
        return
    (api.destroy if args.command == "destroy" else api.stop)(instance_id)


def _exec(state: dict, command: str) -> None:
    reply = host.ssh(state, command, data=sys.stdin.buffer.read(), check=False)
    sys.stdout.buffer.write(reply.stdout)
    sys.stderr.buffer.write(reply.stderr)
    sys.exit(reply.returncode)


def main() -> None:
    args = _parser().parse_args()
    if args.command == "offers":
        found = offers.search(args.gpus, args.community, args.max_dph, args.disk)
        for offer in found:
            print(offers.describe(offer, args.disk))
    elif args.command == "launch":
        launch(args)
    elif args.command in ("destroy", "stop"):
        _end_instance(args)
    else:
        state = store.load(args.state)
        if args.command == "follow":
            fetch = state.get("fetch", "") if args.fetch is None else args.fetch
            follow.follow(state, fetch, args.early_stop, args.keep)
        elif args.command == "finish":
            follow.finish(state, args.repo)
        elif args.command == "status":
            _status(state)
        elif args.command == "logs":
            _logs(state, args.lines)
        elif args.command == "exec":
            _exec(state, args.remote_command)


if __name__ == "__main__":
    main()
