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

"""Staying with a run until it ends, and checking its results, on either kind
of host. The run writes ~/DONE on the host and goes on by itself, so whatever
happens here costs it nothing.

A task's results say where a run's results end up, which is what follow holds
it to before it destroys the instance; $NAME takes the env's value:

    results:
      fetch: outputs/eval/$NAME      # brought home, under the repository
      hub:                           # a file on the Hub's main
        repo: $HUB_REPO
        type: model
        file: model.safetensors
      optional: true                 # an empty env means no results
"""

import re
import subprocess
import sys
import time
from pathlib import Path

from launcher import api, host, package, store

POLL_SECONDS = 60
FETCH_TRIES = 6
HUB_TRIES = 10
HUB_POLL_SECONDS = 30
PROGRESS = "[progress] "
"""A line a job prints that follow repeats here."""
PUSHED_SELF_STOP_MINUTES = 3
"""The self-stop's grace for a followed run with nothing to fetch: its results
are on the Hub already. On 2026-10-30 a recording host stopped 45 minutes
after its end, about 40 of them billed idle."""


def say(line: str) -> None:
    print(time.strftime("%H:%M:%S"), line, flush=True)


def results_of(task: dict, envs: dict[str, str], fetch: str | None = None) -> dict:
    """What the task with envs declares of a run's results: fetch, hub, and
    missing, the envs they need and lack. --fetch, if given, is the choice of
    what to bring home, with nothing missing then."""
    declared = task.get("results") or {}
    # The yaml of a commit before tasks declared them, which a followed run
    # would otherwise destroy its host with nothing brought home.
    missing: list[str] = [] if declared else ["a results field"]

    def expand(text: str) -> str:
        def value(match: re.Match) -> str:
            if not envs.get(match[1]):
                missing.append(match[1])
            return envs.get(match[1], "")

        return re.sub(r"\$([A-Z_][A-Z0-9_]*)", value, text)

    found = expand(declared.get("fetch", ""))
    hub = {k: expand(v) for k, v in (declared.get("hub") or {}).items()} or None
    if missing and (declared.get("optional") or fetch is not None):
        found, hub, missing = "", None, []
    return {"fetch": found if fetch is None else fetch, "hub": hub, "missing": missing}


def fetch_home(state: dict, path: str, tries: int = FETCH_TRIES) -> bool:
    """Copy the host's path, under ~/workdir, to the same path here, retrying
    until every file there is here; files here from earlier runs do not count."""
    parent, leaf = Path(path).parent, Path(path).name
    listing = f"cd ~/workdir/{parent} && find {leaf} -type f"
    (store.REPO / parent).mkdir(parents=True, exist_ok=True)
    for attempt in range(1, tries + 1):
        there = host.ssh(state, listing, check=False)
        # Piped, not read into memory: a recorded run's results can be large.
        with subprocess.Popen(
            host.ssh_args(state, f"{listing} | tar -cf - -T -"), stdout=subprocess.PIPE
        ) as send:
            untar = subprocess.run(
                ["tar", "-xf", "-", "-C", str(store.REPO / parent)],
                stdin=send.stdout,
                check=False,
            )
        files = there.stdout.decode(errors="replace").splitlines()
        home = all((store.REPO / parent / name).is_file() for name in files)
        if there.returncode == 0 and untar.returncode == 0 and home:
            return True
        if attempt < tries:
            say(f"copy failed (try {attempt}); again in {POLL_SECONDS} s")
            time.sleep(POLL_SECONDS)
    return False


def _wait_for_run(state: dict) -> str:
    """Poll until ~/DONE appears; the run's exit code. ssh's 255 is no answer,
    which alone means nothing: the run goes on there unless the instance is no
    longer running."""
    log = store.OUT / f"{state['name']}.log"
    shown = 0
    while True:
        lines = host.ssh(state, r'grep -a "^\[[a-z_]*\]" ~/train.log', check=False)
        if lines.returncode == 255:
            status = api.instance(state["id"]).get("actual_status")
            if status != "running":
                sys.exit(f"instance {status or 'gone'} before the run ended")
            say("no answer over ssh; the run goes on there")
        else:
            log.write_bytes(lines.stdout)
            tagged = lines.stdout.decode(errors="replace").splitlines()
            for line in tagged[shown:]:
                if line.startswith(PROGRESS):
                    say(line.removeprefix(PROGRESS))
            shown = len(tagged)
            code = host.ssh(state, "cat ~/DONE 2>/dev/null", check=False).stdout
            if code := code.decode().strip():
                return code
        time.sleep(POLL_SECONDS)


def _save_tail(state: dict) -> Path:
    """Keep the end of the run's log here; where it is."""
    path = store.OUT / f"{state['name']}.train_tail.log"
    path.write_bytes(host.ssh(state, "tail -c 300000 ~/train.log", check=False).stdout)
    return path


def _hub_holds(hub: dict) -> bool:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    api_ = HfApi(token=package.hub_token())
    # Any other error, such as a refused token, is not "not there yet".
    try:
        files = api_.list_repo_files(
            hub["repo"], repo_type=hub["type"], revision="main"
        )
    except (RepositoryNotFoundError, RevisionNotFoundError):
        return False
    return hub["file"] in files


def _hub_has_results(hub: dict) -> bool:
    """Whether hub's file comes up on the Hub, given a few minutes."""
    for attempt in range(HUB_TRIES):
        if _hub_holds(hub):
            return True
        if attempt < HUB_TRIES - 1:
            time.sleep(HUB_POLL_SECONDS)
    return False


def follow(state: dict, fetch: str | None = None) -> None:
    """Report the run's progress until it ends, then destroy the instance once
    its results are where its task says: fetch, if given, or the state's, home,
    and the state's hub on the Hub. Exits 1 if it ended otherwise, or if the
    instance stopped first, leaving the instance as it is: a failed run's for a
    look, and results not all there for another try. Its self-stop and watchdog
    still stop it, keeping its disk."""
    name = state["name"]
    if fetch is None and state.get("missing"):
        sys.exit(
            f"{name}'s results need {', '.join(state['missing'])}, which it was"
            " launched without: name what to bring home with --fetch"
        )
    wanted = state.get("fetch", "") if fetch is None else fetch
    say(f"following {state['ssh_host']}:{state['ssh_port']}")
    code = _wait_for_run(state)
    say(f"run ended with {code}")
    tail_path = _save_tail(state)
    failed = code != "0"
    # A failed run may have left little: one try, for what there is.
    home = not wanted or fetch_home(state, wanted, 1 if failed else FETCH_TRIES)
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
    if wanted:
        say(f"{wanted} is home")
    hub = state.get("hub")
    if hub:
        if not _hub_has_results(hub):
            sys.exit(
                f"{hub['repo']} has no {hub['file']} on main; instance left up:"
                f" vast.py --state {name} destroy"
            )
        say(f"{hub['repo']} holds {hub['file']}")
    api.destroy(state["id"])
