"""Shared paths, dataset loading and the table-to-front_cam homography."""

import functools
import glob
import gzip
import json
import os
import pathlib

import numpy as np
import pandas as pd

BENCH_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parents[3]
MAHJONG_ASSETS = REPO_ROOT / "assets" / "objects" / "mahjong"

DATASET_REPO = "tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5"
DATASET_REVISION = "29ba55cd1c174e7422bef6a7533a5771e6fdad00"

MANIFEST = json.loads((MAHJONG_ASSETS / "manifest.json").read_text())
TILES = MANIFEST["tiles"]
FACE_IDS = [t["id"] for t in TILES]
LABEL = {t["id"]: t["label"] for t in TILES}

# Hand-labelled top-face centres (pixel u, v) in episode 50 frame 0, for
# scene.tile_pose rows 0..6. Max reprojection residual of the fit is 3.7 px.
_EP50_UV = np.array(
    [
        [508, 172],
        [217, 212],
        [536, 278],
        [377, 162],
        [105, 255],
        [213, 293],
        [167, 125],
    ],
    float,
)


def dataset_dir(override=None):
    """Returns the local snapshot of the scene dataset, downloading if needed.

    Only meta/, data/ and the front_cam videos (about 1.2 GB) are fetched.
    """
    if override:
        return override
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        allow_patterns=["meta/*", "data/*", "videos/observation.images.front_cam/*"],
    )


def _fit_homography(xy, uv):
    rows = []
    for (x, y), (u, v) in zip(xy, uv):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(rows))
    return vt[-1].reshape(3, 3)


def project(h, xy):
    """Maps table (x, y) to front_cam pixels (u, v) with homography h."""
    p = np.c_[xy, np.ones(len(xy))] @ h.T
    return p[:, :2] / p[:, 2:]


def episodes(ds):
    files = glob.glob(f"{ds}/meta/episodes/chunk-000/*.parquet")
    return (
        pd.concat(pd.read_parquet(f) for f in files)
        .sort_values("episode_index")
        .set_index("episode_index")
    )


@functools.cache
def first_rows(ds):
    """Returns {episode: {pose, face, task}} from frame 0 of every episode."""
    out = {}
    cols = [
        "episode_index",
        "frame_index",
        "scene.tile_pose",
        "scene.tile_face",
        "task_index",
    ]
    for f in sorted(glob.glob(f"{ds}/data/chunk-000/*.parquet")):
        d = pd.read_parquet(f, columns=cols)
        for _, r in d[d.frame_index == 0].iterrows():
            out[int(r.episode_index)] = {
                "pose": np.stack(r["scene.tile_pose"]),
                "face": [int(x) for x in r["scene.tile_face"]],
                "task": int(r.task_index),
            }
    return out


def homography(ds):
    r = first_rows(ds)[50]
    return _fit_homography(r["pose"][:, :2], _EP50_UV)


def reprojection_residuals(ds):
    r = first_rows(ds)[50]
    return np.linalg.norm(project(homography(ds), r["pose"][:, :2]) - _EP50_UV, axis=1)


def read_jsonl(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def default_work_dir():
    return os.environ.get("VLM_BENCH_WORK", str(REPO_ROOT / "outputs" / "vlm_omlx"))
