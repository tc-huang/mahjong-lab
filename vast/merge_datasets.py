"""Merge LeRobot datasets on the host into ~/datasets/OUT for the training
task, which trains on a dataset already there instead of downloading one:
the recording, downloaded from its public Hub repo at REVISION unless it
is in ~/datasets already, then each dataset after it in order, a directory
on the host. A directory named twice is taken twice, its episodes weighed
double in training's sampling. Checks the merged dataset's episode and
frame counts against the sum of its parts.
Usage: merge_datasets.py OUT REPO REVISION [DIR ...]"""

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from lerobot.datasets.aggregate import aggregate_datasets

out_name, repo, revision, *extra = sys.argv[1:]
home = Path.home() / "datasets"
base = home / repo.split("/")[1]
if not (base / "meta/info.json").exists():
    snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=base)
roots = [base, *(Path(d).expanduser().resolve() for d in extra)]
info = [json.loads((r / "meta/info.json").read_text()) for r in roots]
for r, i in zip(roots, info, strict=True):
    print(
        f"{r}: {i['total_episodes']} episodes, {i['total_frames']} frames", flush=True
    )
out = home / out_name
aggregate_datasets(
    [f"local/part{k}" for k in range(len(roots))],
    f"local/{out_name}",
    roots=roots,
    aggr_root=out,
)
merged = json.loads((out / "meta/info.json").read_text())
episodes = sum(i["total_episodes"] for i in info)
frames = sum(i["total_frames"] for i in info)
print(
    f"{out}: {merged['total_episodes']} episodes, {merged['total_frames']} frames",
    flush=True,
)
if (merged["total_episodes"], merged["total_frames"]) != (episodes, frames):
    sys.exit(f"expected {episodes} episodes and {frames} frames")
