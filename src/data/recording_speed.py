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

"""Compare how fast and how cheaply recordings ran, GPU against GPU and
--envs against --envs, from each dataset's meta/recording.json: its
stretches' timing, GPU, CPU quota and price (mahjong_lab.recording_meta).
Only recordings of the same work compare, so the rows are grouped by
record.py's arguments but those that only say how it ran (HOW). Run in the
repository's uv environment, on local datasets or every dataset of a Hub
owner, read with HF_TOKEN_JOBS (cloud/jobs/hub_repos.py):

    uv run python src/data/recording_speed.py dataset/<name> ...
    uv run python src/data/recording_speed.py --owner tc-huang-mahjong
"""

import argparse
import json
import sys
from pathlib import Path

from data.recording_card import gpu_text, number, speed

HOW = frozenset({"envs", "chunk", "seed", "device"})
"""record.py's arguments that change how a recording runs, not what it
records."""


def rows(name: str, recording: dict) -> list[dict]:
    """A row for each stretch of the dataset name that has its timing."""
    args = recording["identity"]["args"]
    work = tuple(sorted((k, v) for k, v in args.items() if k not in HOW))
    out = []
    for stretch in recording["stretches"]:
        if (fast := speed(stretch)) is None:
            continue
        env = stretch.get("environment") or {}
        out.append(
            {
                "work": work,
                "dataset": name,
                "gpu": gpu_text(env.get("gpu")),
                "cpu_quota": env.get("cpu_quota"),
                "envs": args.get("envs"),
                **fast,
            }
        )
    return out


def hub_recordings(owner: str) -> dict[str, dict]:
    """Every dataset of owner's meta/recording.json, by the dataset's name."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cloud/jobs"))
    from hub_repos import token
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    api = HfApi(token=token())
    out = {}
    for info in api.list_datasets(author=owner):
        try:
            path = hf_hub_download(
                info.id, "meta/recording.json", repo_type="dataset", token=api.token
            )
        except EntryNotFoundError:
            continue
        out[info.id.split("/")[-1]] = json.loads(Path(path).read_text())
    return out


def table(found: list[dict]) -> str:
    """found as Markdown, a table for each work, cheapest first."""
    lines = []
    works = sorted({r["work"] for r in found})
    for work in works:
        mine = [r for r in found if r["work"] == work]
        mine.sort(key=lambda r: (r["usd_per_1000"] is None, r["usd_per_1000"] or 0.0))
        lines += [
            "",
            "### " + ", ".join(f"{k}={v}" for k, v in work if v not in (None, False)),
            "",
            (
                "| Dataset | GPU | CPU quota | Envs | Workers | Episodes | Build [s]"
                " | Episodes/h recording | Episodes/h wall | $ per 1000 |"
            ),
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            *(
                f"| {r['dataset']} | {r['gpu']} | {number(r['cpu_quota'], 1)}"
                f" | {r['envs']} | {r['workers']} | {r['episodes']}"
                f" | {number(r['build_s'])}"
                f" | {number(r['recording_per_hour'])}"
                f" | {number(r['wall_per_hour'])} | {number(r['usd_per_1000'], 2)} |"
                for r in mine
            ),
        ]
    return "\n".join(lines).lstrip("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare recordings' speed and cost by GPU and --envs."
    )
    parser.add_argument("datasets", nargs="*", type=Path)
    parser.add_argument("--owner", help="every dataset of this Hub owner")
    args = parser.parse_args()
    recordings = {
        d.name: json.loads((d / "meta/recording.json").read_text())
        for d in args.datasets
        if (d / "meta/recording.json").exists()
    }
    if args.owner:
        recordings |= hub_recordings(args.owner)
    found = [r for name, rec in recordings.items() for r in rows(name, rec)]
    print(table(found) if found else "no recording with its timing")


if __name__ == "__main__":
    main()
