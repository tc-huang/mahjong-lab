"""Builds the benchmark items (items.jsonl plus img/) with ground truth.

Usage:
    python build_items.py --out-dir outputs/vlm_omlx [--dataset-dir DIR]

Image paths in items.jsonl are relative to --out-dir. The item list depends
only on random.Random(0), the dataset snapshot and the tile manifest, so the
same inputs give a byte-identical items.jsonl.
"""

import argparse
import json
import os
import random
import subprocess
from collections import Counter

import common
import numpy as np
from common import FACE_IDS, LABEL, TILES
from PIL import Image

VOCAB = "\n".join(f"- {t['id']} ({t['label']})" for t in TILES)
VOCAB_PROMPT = f"Allowed tile ids (id followed by its Chinese name):\n{VOCAB}\n"

TASK_TARGET = {
    "Red Dragon": "dragon_red",
    "Green Dragon": "dragon_green",
    "White Dragon": "dragon_white",
    "East Wind": "wind_east",
    "Two Dots": "dots_2",
    "Two Bamboo": "bamboo_2",
    "Two Characters": "characters_2",
}

RULE = (
    "Rules: Taiwanese 16-tile mahjong. A winning hand has 17 tiles forming 5 melds plus 1 pair. "
    "A meld is a pung (three identical tiles) or a chow (three consecutive numbers in the same suit: 萬, 筒 or 索; "
    "honour tiles 東南西北中發白 cannot form chows). Ignore flowers, kongs and special hands. Each tile exists 4 times.\n"
)

CROP_HALF = 48
CROP_MIN_NEIGHBOUR_PX = 85
CROP_PER_FACE = 8
CROP_EPISODES = 150
ORDER_MIN_GAP_PX = 30
SCENE_ITEMS = 40


def is_win(c):
    """Returns True if 34-bin tile counts c form 5 melds plus 1 pair."""
    c = list(c)
    if sum(c) % 3 != 2:
        return False

    def melds(c):
        i = next((j for j in range(34) if c[j]), None)
        if i is None:
            return True
        if c[i] >= 3:
            c[i] -= 3
            if melds(c):
                c[i] += 3
                return True
            c[i] += 3
        if i < 27 and i % 9 <= 6 and c[i + 1] and c[i + 2]:
            c[i] -= 1
            c[i + 1] -= 1
            c[i + 2] -= 1
            ok = melds(c)
            c[i] += 1
            c[i + 1] += 1
            c[i + 2] += 1
            if ok:
                return True
        return False

    for p in range(34):
        if c[p] >= 2:
            c[p] -= 2
            if melds(c):
                c[p] += 2
                return True
            c[p] += 2
    return False


def random_win(rng):
    """Draws a random standard winning hand with fewer than 6 pairs."""
    while True:
        c = [0] * 34
        for _ in range(5):
            if rng.random() < 0.6:
                s = rng.randrange(3)
                n = rng.randrange(7)
                b = s * 9 + n
                for j in range(3):
                    c[b + j] += 1
            else:
                k = rng.randrange(34)
                c[k] += 3
        c[rng.randrange(34)] += 2
        if max(c) <= 4 and sum(1 for x in c if x >= 2) < 6:
            return c


def fmt(c):
    return " ".join(LABEL[FACE_IDS[i]] for i in range(34) for _ in range(c[i]))


def build(out_dir, ds):
    img_dir = os.path.join(out_dir, "img")
    os.makedirs(img_dir, exist_ok=True)
    rng = random.Random(0)
    items = []

    def rel(path):
        return os.path.relpath(path, out_dir)

    # A: clean face textures, full size and shrunk to 24 px wide then upscaled.
    for t in TILES:
        im = Image.open(common.MAHJONG_ASSETS / t["texture"]).convert("RGB")
        for size in ("full", "small"):
            path = f"{img_dir}/face_{t['id']}_{size}.png"
            if size == "full":
                im.save(path)
            else:
                w, h = im.size
                sw = 24
                sh = round(h * sw / w)
                im.resize((sw, sh), Image.BILINEAR).resize(
                    (sw * 8, sh * 8), Image.BICUBIC
                ).save(path)
            items.append(
                {
                    "id": f"A_{size}_{t['id']}",
                    "task": f"face_{size}",
                    "image": rel(path),
                    "answer": t["id"],
                    "prompt": f"This is the face of one mahjong tile. Which tile is it?\n{VOCAB_PROMPT}"
                    'Reply with JSON only: {"tile": "<id>"}',
                }
            )

    eps = common.episodes(ds)
    rows = common.first_rows(ds)
    homog = common.homography(ds)

    def frame(e):
        path = f"{img_dir}/scene_ep{e:04d}.png"
        if not os.path.exists(path):
            m = eps.loc[e]
            fi = int(m["videos/observation.images.front_cam/file_index"])
            ts = float(m["videos/observation.images.front_cam/from_timestamp"])
            video = (
                f"{ds}/videos/observation.images.front_cam/chunk-000/file-{fi:03d}.mp4"
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    f"{ts + 0.001:.3f}",
                    "-i",
                    video,
                    "-frames:v",
                    "1",
                    path,
                ],
                check=True,
            )
        return path

    all_eps = sorted(rows)
    rng.shuffle(all_eps)

    # B: crops of single tiles from scene frames, isolated from neighbours.
    per_face = Counter()
    for e in all_eps[:CROP_EPISODES]:
        r = rows[e]
        uv = common.project(homog, r["pose"][:, :2])
        for i, f in enumerate(r["face"]):
            d = np.linalg.norm(uv - uv[i], axis=1)
            d[i] = 1e9
            fid = FACE_IDS[f]
            if d.min() < CROP_MIN_NEIGHBOUR_PX or per_face[fid] >= CROP_PER_FACE:
                continue
            u, v = uv[i]
            if not (
                CROP_HALF <= u <= 640 - CROP_HALF and CROP_HALF <= v <= 480 - CROP_HALF
            ):
                continue
            per_face[fid] += 1
            path = f"{img_dir}/crop_ep{e:04d}_{i}.png"
            box = (
                int(u) - CROP_HALF,
                int(v) - CROP_HALF,
                int(u) + CROP_HALF,
                int(v) + CROP_HALF,
            )
            Image.open(frame(e)).convert("RGB").crop(box).resize(
                (288, 288), Image.BICUBIC
            ).save(path)
            items.append(
                {
                    "id": f"B_ep{e}_{i}",
                    "task": "scene_crop",
                    "image": rel(path),
                    "answer": fid,
                    "prompt": "This is a cropped photo of one mahjong tile lying on a table; it may be rotated. "
                    f"Which tile is it?\n{VOCAB_PROMPT}"
                    'Reply with JSON only: {"tile": "<id>"}',
                }
            )

    # C: full scene, list tiles left to right; D: point at the instructed tile.
    used = 0
    for e in all_eps[CROP_EPISODES:]:
        r = rows[e]
        uv = common.project(homog, r["pose"][:, :2])
        order = np.argsort(uv[:, 0])
        if np.diff(uv[order, 0]).min() < ORDER_MIN_GAP_PX:
            continue
        path = frame(e)
        answer = [FACE_IDS[r["face"][i]] for i in order]
        items.append(
            {
                "id": f"C_ep{e}",
                "task": "scene_order",
                "image": rel(path),
                "answer": answer,
                "prompt": "The image shows a robot workspace with exactly 7 mahjong tiles on a black mat. "
                "Identify every tile and list them from left to right by the horizontal position of each "
                f"tile's centre in the image.\n{VOCAB_PROMPT}"
                'Reply with JSON only: {"tiles": ["<id>", ...]}',
            }
        )
        task = eps.loc[e, "tasks"][0]
        tgt = TASK_TARGET[task.split("Pick up the ")[1].split(" tile")[0]]
        ti = [FACE_IDS[f] for f in r["face"]].index(tgt)
        items.append(
            {
                "id": f"D_ep{e}",
                "task": "scene_point",
                "image": rel(path),
                "answer": [float(uv[ti, 0]), float(uv[ti, 1])],
                "target": tgt,
                "all_uv": uv.tolist(),
                "all_faces": [FACE_IDS[f] for f in r["face"]],
                "prompt": f'The image shows 7 mahjong tiles on a black mat. The robot\'s instruction is: "{task}" '
                f"({LABEL[tgt]}). Point to the centre of that tile. Give coordinates normalised to 0-1000 "
                "for both x (left to right) and y (top to bottom).\n"
                'Reply with JSON only: {"point": [x, y]}',
            }
        )
        used += 1
        if used >= SCENE_ITEMS:
            break

    # F: is a 17-tile hand winning? 20 winning, 20 one-tile swaps that are not.
    n_win = n_lose = 0
    while n_win + n_lose < 40:
        c = random_win(rng)
        if n_win < 20 and rng.random() < 0.5:
            lab = True
            n_win += 1
        elif n_lose < 20:
            out = rng.choice([i for i in range(34) if c[i]])
            inn = rng.randrange(34)
            c2 = c[:]
            c2[out] -= 1
            c2[inn] += 1
            if inn == out or max(c2) > 4 or is_win(c2):
                continue
            c = c2
            lab = False
            n_lose += 1
        else:
            continue
        items.append(
            {
                "id": f"F_{n_win + n_lose}",
                "task": "hand_win",
                "answer": lab,
                "prompt": f"{RULE}Hand (17 tiles): {fmt(c)}\nIs this a winning hand?\n"
                'Reply with JSON only: {"win": true} or {"win": false}',
            }
        )

    # G: list every tile completing a 16-tile tenpai hand (4-copy limit).
    for n in range(1, 31):
        c = random_win(rng)
        c[rng.choice([i for i in range(34) if c[i]])] -= 1
        waits = [
            FACE_IDS[i]
            for i in range(34)
            if c[i] < 4 and is_win([x + (j == i) for j, x in enumerate(c)])
        ]
        items.append(
            {
                "id": f"G_{n}",
                "task": "hand_wait",
                "answer": waits,
                "prompt": f"{RULE}Hand (16 tiles): {fmt(c)}\nThis hand is one tile from winning. "
                f"List every tile that would complete it.\n{VOCAB_PROMPT}"
                'Reply with JSON only: {"waits": ["<id>", ...]}',
            }
        )

    with open(os.path.join(out_dir, "items.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    print(Counter(it["task"] for it in items))
    print("crop faces", per_face)
    print(
        "wait sizes",
        Counter(len(it["answer"]) for it in items if it["task"] == "hand_wait"),
    )
    print(
        "homography residuals px",
        np.round(common.reprojection_residuals(ds), 2).tolist(),
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out-dir", default=common.default_work_dir())
    ap.add_argument(
        "--dataset-dir",
        help="local dataset snapshot; default downloads the pinned revision",
    )
    args = ap.parse_args()
    build(args.out_dir, common.dataset_dir(args.dataset_dir))


if __name__ == "__main__":
    main()
