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

"""Staying with a run until it ends, on either kind of host. The run writes
~/DONE on the host and goes on by itself, so whatever happens here costs it
nothing."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

from launcher import api, host, store

POLL_SECONDS = 60
FETCH_TRIES = 6
PUSHED_SELF_STOP_MINUTES = 3
"""The self-stop's grace for a followed run with nothing to fetch: its results
are on the Hub already. On 2026-10-30 a recording host stopped 45 minutes
after its end, about 40 of them billed idle."""
KEEP_SKIPS = ("lerobot", "videos")
"""What --keep leaves on the host, for what is to run there next."""


def say(line: str) -> None:
    print(time.strftime("%H:%M:%S"), line, flush=True)


def default_fetch(job: str, name: str | None) -> str:
    """What a followed job brings home; nothing for one that pushes it all."""
    if job in ("eval", "dagger", "lab"):
        return f"outputs/eval/{name}" if name else ""
    if job == "accept":
        return "outputs/accept"
    if job == "test":
        return f"outputs/test/{name or 'test'}"
    return ""


def episode_tally(log: str) -> tuple[int, int]:
    """The episodes ended and those that succeeded, by serve.py's lines."""
    rows = [json.loads(row) for row in re.findall(r"\[serve\] (\{.*\})", log)]
    return len(rows), sum(row.get("outcome") == "success" for row in rows)


def fetch_home(state: dict, path: str, keep: bool, tries: int = FETCH_TRIES) -> bool:
    """Copy the host's path, under ~/sky_workdir, to the same path here,
    retrying until the file counts match."""
    parent, leaf = Path(path).parent, Path(path).name
    skipped = KEEP_SKIPS if keep else ()
    excluded = "".join(f" -not -path '{leaf}/{d}/*'" for d in skipped)
    listing = f"cd ~/sky_workdir/{parent} && find {leaf} -type f{excluded}"
    here = store.REPO / path
    (store.REPO / parent).mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        there = host.ssh(state, f"{listing} | wc -l", check=False).stdout.strip()
        # Piped, not read into memory: a recorded run's results can be large.
        with subprocess.Popen(
            host.ssh_args(state, f"{listing} | tar -cf - -T -"), stdout=subprocess.PIPE
        ) as send:
            untar = subprocess.run(
                ["tar", "-xf", "-", "-C", str(store.REPO / parent)],
                stdin=send.stdout,
                check=False,
            )
        count = sum(
            f.is_file()
            and not f.is_symlink()
            and f.relative_to(here).parts[0] not in skipped
            for f in here.rglob("*")
        )
        if there and untar.returncode == 0 and count == int(there):
            return True
        if attempt < tries:
            say(f"copy failed (try {attempt}); again in {POLL_SECONDS} s")
            time.sleep(POLL_SECONDS)
    return False


def _wait_for_run(state: dict, early_stop: list[int] | None = None) -> tuple[str, bool]:
    """Poll until ~/DONE appears; the run's exit code, and whether early_stop
    ended it. ssh's 255 is no answer, which alone means nothing: the run goes
    on there unless the instance is no longer running."""
    log = store.OUT / f"{state['name']}.log"
    last, stopped_early = None, False
    while True:
        lines = host.ssh(state, r'grep -a "^\[[a-z_]*\]" ~/train.log', check=False)
        if lines.returncode == 255:
            status = api.instance(state["id"]).get("actual_status")
            if status != "running":
                sys.exit(f"instance {status or 'gone'} before the run ended")
            say("no answer over ssh; the run goes on there")
        else:
            log.write_bytes(lines.stdout)
            ended, wins = episode_tally(lines.stdout.decode(errors="replace"))
            if ended and (ended, wins) != last:
                say(f"{ended} ended, {wins} successes")
            last = ended, wins
            done = host.ssh(state, "cat ~/DONE 2>/dev/null", check=False)
            code = done.stdout.decode().strip()
            if code:
                return code, stopped_early
            give_up = early_stop and ended >= early_stop[0] and wins <= early_stop[1]
            if give_up and not stopped_early:
                say(f"{wins} successes after {ended} episodes: stopping")
                host.ssh(state, "pkill -f mahjong_lab.scripts.serve", check=False)
                stopped_early = True
        time.sleep(POLL_SECONDS)


def _save_tail(state: dict) -> Path:
    """Keep the end of the run's log here; where it is."""
    path = store.OUT / f"{state['name']}.train_tail.log"
    path.write_bytes(host.ssh(state, "tail -c 300000 ~/train.log", check=False).stdout)
    return path


def follow(
    state: dict, fetch: str, early_stop: list[int] | None = None, keep: bool = False
) -> None:
    """Report the run's progress until it ends, bring fetch home and destroy
    the instance, unless keep. Exits 1 if the run or the copy failed, leaving
    the instance up: a failed run's for a look, and results not all home for
    another try. Its self-stop and watchdog still stop it, keeping its disk."""
    name = state["name"]
    say(f"following {state['ssh_host']}:{state['ssh_port']}")
    code, stopped_early = _wait_for_run(state, early_stop)
    say(f"run ended with {code}")
    tail_path = _save_tail(state)
    # An early stop kills the evaluation, so its code is not a failure's.
    failed = code != "0" and not stopped_early
    # A failed run may have left little: one try, for what there is.
    tries = 1 if failed else FETCH_TRIES
    home = not fetch or fetch_home(state, fetch, keep, tries)
    if failed:
        sys.exit(
            f"run failed, left up for a look: {tail_path};"
            f" then vast.py --state {name} destroy"
        )
    if not home:
        sys.exit(
            f"results not all home; instance left up: vast.py --state {name} follow,"
            " or destroy"
        )
    info = store.REPO / fetch / "eval_info.json" if fetch else None
    if info and info.is_file():
        overall = json.loads(info.read_text())["overall"]
        say(f"success {overall['pc_success']} % of {overall['n_episodes']}")
    elif fetch:
        say(f"{fetch} is home")
    if keep:
        say(f"instance kept: vast.py --state {name} status | destroy")
        return
    api.destroy(state["id"])


def _hub_has_weights(repo: str, revision: str) -> bool:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    # Any other error, such as a refused token, is not "no weights yet".
    try:
        return "model.safetensors" in HfApi().list_repo_files(repo, revision=revision)
    except (RepositoryNotFoundError, RevisionNotFoundError):
        return False


def finish(state: dict, repo: str) -> None:
    """Wait for a training run to end; destroy the instance once repo's main
    holds the weights, which follow cannot tell, and leave a failed run's up
    for a look. Stop waiting once the instance is gone or no longer running,
    e.g. stopped by its watchdog."""
    try:
        code, _ = _wait_for_run(state)
    except SystemExit as gone:
        say(str(gone))
        return
    say(f"run ended with {code}")
    _save_tail(state)
    if code != "0":
        say("left up for a look; the watchdog still bounds it")
        return
    for _ in range(10):
        if _hub_has_weights(repo, "main"):
            say(f"{repo} main has the weights")
            api.destroy(state["id"])
            return
        time.sleep(30)
    say(f"{repo} main has no weights after 5 minutes; left up for a look")
