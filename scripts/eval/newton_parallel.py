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

# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Evaluate a policy on Newton CPU in parallel shards, one environment each.

On the CPU image (docker/) a step's time goes almost all
to Newton's renderer drawing the cameras, about 330 ms an environment, and
Warp runs those kernels on one thread: a container given 1 CPU steps as fast
as one given 10. So more environments in one server only make each step
longer; more servers make the run shorter. This starts --shards containers
of mahjong_lab.scripts.serve, one environment each, and a lerobot-eval on the
host against each, then merges their episodes.jsonl.

    uv run scripts/eval/newton_parallel.py --shards 4 --n-episodes 16 \\
        --policy <pretrained_model> -- --task tray --faces twos

Arguments after -- go to serve.py as they are; --eval-arg one more argument
to every lerobot-eval, e.g. --eval-arg=--policy.n_action_steps=10.

Shard i serves at --seed + i, with --face-offset i: with --stratify, serve's
default, its targets are the task's i % F-th face, of its F, so with a
multiple of F shards every face is a target alike. Each episode's row says
its seed in "episode", as serve writes it, and its shard in "shard".

Each shard writes to <output>/shard<i>/: serve's episodes.jsonl and
serve.log, and lerobot-eval's output in policy/ with its client.log. The
output is under outputs/, which the containers mount writable. Shard i's
Warp kernels persist in the Docker volume mahjong-newton-cache-<i>, so only
a shard's first run compiles them; a volume per shard keeps the shards from
compiling into one cache at once.

Every shard's lerobot-eval loads its own copy of the policy on the host,
so memory bounds --shards as well as Docker's CPUs: pi0.5 takes about 14 GB
a copy in float32. As serve.py says, Newton's physics and renderer differ
from the PhysX and RTX the datasets were recorded on, so this checks a
policy's plumbing and behaviour, not its success rate.
"""

import argparse
import collections
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
OUTPUTS = PROJECT / "outputs"
SERVE_PORT = 8765
EVAL_SEED = 1_000_000


def split(n_episodes: int, shards: int) -> list[int]:
    """Each shard's share of n_episodes, the first ones one more."""
    base, extra = divmod(n_episodes, shards)
    return [base + (i < extra) for i in range(shards)]


def merge(shard_logs: list[Path], merged: Path) -> collections.Counter:
    """Writes every shard's episodes.jsonl rows to merged, each with its
    shard; returns how many episodes ended in each outcome."""
    outcomes: collections.Counter = collections.Counter()
    with merged.open("w") as out:
        for shard, log in enumerate(shard_logs):
            if not log.exists():
                continue
            for line in log.read_text().splitlines():
                if not line.strip():
                    continue
                row = {"shard": shard, **json.loads(line)}
                outcomes[row["outcome"]] += 1
                out.write(json.dumps(row) + "\n")
    return outcomes


def serve_command(args, shard: int, n_episodes: int, out: Path, name: str) -> list[str]:
    """docker run of serve.py for one shard, its port published on the
    host's loopback."""
    return [
        "docker", "run", "--rm", "--name", name,
        "-p", f"127.0.0.1:{args.port + shard}:{SERVE_PORT}",
        "-v", f"{PROJECT}:/workspace:ro",
        "-v", f"{OUTPUTS}:/workspace/outputs",
        "-v", f"mahjong-newton-cache-{shard}:/root/.cache",
        *(["--cpus", str(args.cpus)] if args.cpus else []),
        args.image,
        "python", "-m", "mahjong_lab.scripts.serve",
        "--num-envs", "1",
        "--n-episodes", str(n_episodes),
        "--physics", "newton_mjwarp", "--device", "cpu",
        "--host", "0.0.0.0", "--port", str(SERVE_PORT),
        "--seed", str(args.seed + shard),
        "--face-offset", str(shard),
        "--eval-output-dir", f"/workspace/{out.relative_to(PROJECT)}",
        *args.serve_args,
    ]  # fmt: skip


def eval_command(args, shard: int, n_episodes: int, out: Path) -> list[str]:
    """lerobot-eval of the policy against one shard, in the project's uv
    environment, as serve.py starts it."""
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    return [
        uv, "run", "--frozen", "--no-dev", "lerobot-eval",
        f"--policy.path={args.policy}",
        f"--policy.device={args.policy_device}",
        "--env.discover_packages_path=mahjong_lab.lerobot_plugin",
        "--env.type=mahjong",
        f"--env.url=ws://127.0.0.1:{args.port + shard}",
        # A shard's first run compiles Warp's kernels for minutes.
        "--env.connect_timeout_s=1800",
        "--env.report_every=300",
        "--eval.batch_size=1",
        f"--eval.n_episodes={n_episodes}",
        f"--output_dir={out / 'policy'}",
        *args.eval_arg,
    ]  # fmt: skip


def docker_cpus() -> int | None:
    """The CPUs Docker's VM has, or None if docker does not say."""
    result = subprocess.run(
        ["docker", "info", "--format", "{{.NCPU}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return int(result.stdout) if result.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policy",
        required=True,
        metavar="CHECKPOINT",
        help="a directory or a Hub repo",
    )
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--port", type=int, default=SERVE_PORT, help="shard 0's")
    parser.add_argument("--image", default="mahjong-newton-cpu")
    parser.add_argument(
        "--cpus", type=float, default=None, help="each container's docker --cpus"
    )
    parser.add_argument("--policy-device", default="mps")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--eval-arg", action="append", default=[], help="one more lerobot-eval argument"
    )
    parser.add_argument("serve_args", nargs="*", help="serve.py's, after --")
    args = parser.parse_args()

    if not 1 <= args.shards <= args.n_episodes:
        parser.error("--shards must be from 1 to --n-episodes")
    for flag in ("--num-envs", "--seed", "--face-offset", "--host", "--port"):
        if any(a.split("=")[0] == flag for a in args.serve_args):
            parser.error(f"{flag} is set per shard; drop it from serve's arguments")
    if Path(args.policy).exists():
        args.policy = str(Path(args.policy).resolve())
    if args.output_dir is None:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        args.output_dir = OUTPUTS / "eval" / f"newton_parallel_{stamp}"
    output = args.output_dir.resolve()
    if not output.is_relative_to(OUTPUTS):
        parser.error(
            f"--output-dir must be under {OUTPUTS}, which the containers mount"
        )
    if (cpus := docker_cpus()) is not None and args.shards > cpus:
        print(f"[parallel] {args.shards} shards on Docker's {cpus} CPUs share them")

    shares = split(args.n_episodes, args.shards)
    stamp = time.strftime("%H%M%S")
    names = [f"mahjong-shard{i}-{stamp}" for i in range(args.shards)]
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"))
    servers: list[subprocess.Popen] = []
    clients: list[subprocess.Popen] = []
    logs = []
    start = time.monotonic()
    try:
        for shard, (n, name) in enumerate(zip(shares, names, strict=True)):
            out = output / f"shard{shard}"
            out.mkdir(parents=True, exist_ok=True)
            serve_log = (out / "serve.log").open("w")
            client_log = (out / "client.log").open("w")
            logs += [serve_log, client_log]
            print(f"[parallel] shard {shard}: {n} episodes, port {args.port + shard}")
            servers.append(
                subprocess.Popen(
                    serve_command(args, shard, n, out, name),
                    stdout=serve_log,
                    stderr=subprocess.STDOUT,
                )
            )
            clients.append(
                subprocess.Popen(
                    eval_command(args, shard, n, out),
                    cwd=PROJECT,
                    env=env,
                    stdout=client_log,
                    stderr=subprocess.STDOUT,
                )
            )
        codes = [client.wait() for client in clients]
        # serve.py ends once its client disconnects.
        for server in servers:
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                pass
    except KeyboardInterrupt:
        print("[parallel] interrupted; stopping the shards")
        codes = [1]
    finally:
        for client in clients:
            if client.poll() is None:
                client.terminate()
        subprocess.run(["docker", "rm", "-f", *names], capture_output=True, check=False)
        for log in logs:
            log.close()

    minutes = (time.monotonic() - start) / 60
    shard_logs = [output / f"shard{i}" / "episodes.jsonl" for i in range(args.shards)]
    outcomes = merge(shard_logs, output / "episodes.jsonl")
    total = sum(outcomes.values())
    print(f"[parallel] {total} of {args.n_episodes} episodes in {minutes:.1f} min")
    for how, count in outcomes.most_common():
        print(f"[parallel]   {how}: {count}")
    print(f"[parallel] {output / 'episodes.jsonl'}")
    for shard, code in enumerate(codes):
        if code:
            log = output / f"shard{shard}" / "client.log"
            print(f"[parallel] shard {shard}'s lerobot-eval exited with {code}: {log}")
    return 0 if total == args.n_episodes and not any(codes) else 1


if __name__ == "__main__":
    sys.exit(main())
