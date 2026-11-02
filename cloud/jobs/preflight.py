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

"""What a job checks on this machine before a host is rented, so that a wrong
name or a token that cannot write stops here rather than on a billing host.
vast.py launch runs it as the task's preflight, with the task's envs and the
launch's over them, in the repository's environment:

    python cloud/jobs/preflight.py {record|train|eval|dagger}

It tells the reader on stderr and prints KEY=VALUE lines for the launch: envs
to set and MIN_RAM_GB, the host memory the job takes. PREFLIGHT_DRY=1, a dry
run, opens no repo. A non-zero exit ends the launch.
"""

import math
import os
import sys

import hub_repos
import train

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


def tell(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def record_ram_gb(task: str, workers: int) -> int:
    """The host memory a recording takes, a fifth more for headroom [GB]."""
    return math.ceil(1.2 * (24 + RECORD_RAM_GB[task] * workers))


def _need(envs: dict[str, str], *names: str) -> None:
    missing = [name for name in names if not envs.get(name)]
    if missing:
        sys.exit(f"set {', '.join(missing)}")


def check(job: str, envs: dict[str, str]) -> dict[str, str]:
    """Check job with envs, and tell what it will do; what the launch is to
    know of it, other than the repos."""
    if job == "record":
        args = hub_repos.record_args(envs)
        ram = record_ram_gb(args.task, args.workers)
        tell(
            f"recording {args.task}: {args.workers} worker(s) of {args.envs}"
            f" environments, chunks of {args.chunk}, about {ram} GB of host memory"
        )
        return {"MIN_RAM_GB": str(ram)}
    if job == "train":
        train.checks(envs)
        job = f"{envs['POLICY']}_YYYYMMDD_HHMMSS"
        shown = train.train_environment(envs, "~", job) | {
            "TRAIN_UNAME": "Linux",
            "OUTPUT_DIR": f"~/workdir/outputs/lerobot/{job}",
        }
        if envs.get("RESUME") == "1":
            shown["RESUME_FROM"] = "~/resume/checkpoints/NEWEST/train_config.json"
        tell(train.printed_command(envs, shown))
    elif job in ("eval", "dagger"):
        _need(envs, "REPO", "NAME")
    return {}


def main() -> None:
    job = sys.argv[1]
    envs = dict(os.environ)
    found = check(job, envs)
    if job == "train":
        envs["RESUME_REPO"] = train.resume_repo(envs)
    found |= hub_repos.prepare(job, envs, dry=envs.get("PREFLIGHT_DRY") == "1")
    for key, value in found.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
