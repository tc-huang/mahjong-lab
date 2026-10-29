"""outputs/eval/<name>/run.json, what an evaluation or a DAgger
collection ran: the code's commit, the model, the seed its episodes drew
from and the whole command, for the run to be told apart from a
recording's seeds and run again. Standard library only: the jobs import it
from Isaac Lab's environment.
"""

import json
import time
from pathlib import Path


def write_run(out: Path, commit: str, repo: str, revision: str, cmd: list[str]) -> None:
    """Write out/run.json of the run of cmd, python -m <module> and its
    arguments, with repo's checkpoint at revision."""
    out.mkdir(parents=True, exist_ok=True)
    args = cmd[3:]
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args[:-1] else None
    run = {
        "commit": commit,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo": repo,
        "revision": revision,
        "seed": seed,
        "module": cmd[2],
        "args": args,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
