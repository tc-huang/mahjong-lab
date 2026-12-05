"""Draws the record's figures into figures/ as WebP.

Usage:
    python make_figures.py --work-dir outputs/vlm_omlx [--dataset-dir DIR]

Needs the images from build_items.py in --work-dir. The homography check
extracts frame 0 of episodes 50, 123 and 777 from the dataset with ffmpeg.
Face images derive from the CC BY-SA 4.0 tile artwork, see
assets/objects/mahjong/ARTWORK_NOTICE.md.
"""

import argparse
import os
import subprocess

import common
import numpy as np
import score
from common import FACE_IDS
from PIL import Image, ImageDraw, ImageFont

FIG_DIR = common.BENCH_DIR / "figures"
SURFACE = (252, 252, 251)
INK = (11, 11, 11)
INK_2 = (82, 81, 78)
GRID = (226, 225, 220)
SERIES = {"no_think": (42, 120, 214), "think": (235, 104, 52)}
GOOD = (40, 220, 90)
BAD = (255, 70, 70)
TASKS = [
    "face_full",
    "face_small",
    "scene_crop",
    "scene_point",
    "scene_order",
    "hand_win",
    "hand_wait",
]


def font(size):
    return ImageFont.load_default(size=size)


def save(im, name, width=None):
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    path = FIG_DIR / name
    im.save(path, "WEBP", quality=82, method=6)
    print(path.relative_to(common.REPO_ROOT), im.size, os.path.getsize(path), "bytes")


def label(d, xy, text, fill, size=14, anchor="la"):
    d.text(
        xy,
        text,
        fill=fill,
        font=font(size),
        anchor=anchor,
        stroke_width=3,
        stroke_fill=(0, 0, 0),
    )


def cross(d, u, v, color, r=8, w=3):
    d.line((u - r, v - r, u + r, v + r), fill=color, width=w)
    d.line((u - r, v + r, u + r, v - r), fill=color, width=w)


def extract_frame0(ds, e, out):
    eps = common.episodes(ds)
    m = eps.loc[e]
    fi = int(m["videos/observation.images.front_cam/file_index"])
    ts = float(m["videos/observation.images.front_cam/from_timestamp"])
    video = f"{ds}/videos/observation.images.front_cam/chunk-000/file-{fi:03d}.mp4"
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
            out,
        ],
        check=True,
    )
    return Image.open(out).convert("RGB")


def fig_homography(ds, work_dir):
    homog = common.homography(ds)
    rows = common.first_rows(ds)
    panels = []
    for e in (50, 123, 777):
        im = extract_frame0(ds, e, os.path.join(work_dir, f"homography_ep{e:04d}.png"))
        d = ImageDraw.Draw(im)
        r = rows[e]
        uv = common.project(homog, r["pose"][:, :2])
        if e == 50:
            for u, v in common._EP50_UV:
                d.ellipse((u - 7, v - 7, u + 7, v + 7), outline=GOOD, width=3)
        for (u, v), f in zip(uv, r["face"]):
            cross(d, u, v, BAD)
            label(d, (u + 10, v - 22), FACE_IDS[f], (255, 255, 255), 13)
        title = (
            "ep 50: hand-labelled (green) vs fitted (red)"
            if e == 50
            else f"ep {e}: projected centres"
        )
        label(d, (8, 8), title, (255, 255, 255), 16)
        panels.append(im)
    out = Image.new("RGB", (640 * 3 + 16, 480), SURFACE)
    for i, p in enumerate(panels):
        out.paste(p, (i * 648, 0))
    save(out, "homography_check.webp", width=1440)


def fig_montage(work_dir, items):
    cell, pad, head = 132, 6, 18
    crops = {}
    for it in items.values():
        if it["task"] == "scene_crop" and it["answer"] not in crops:
            crops[it["answer"]] = it["image"]
    crop_faces = sorted(crops)
    faces = [
        "bamboo_3",
        "dots_3",
        "bamboo_9",
        "flower_orchid",
        "flower_chrysanthemum",
        "season_spring",
        "season_summer",
    ]
    rows = [
        ("scene_crop (96 px crop, x3)", [(f, crops[f]) for f in crop_faces]),
        ("face_full (512 px texture)", [(f, f"img/face_{f}_full.png") for f in faces]),
        (
            "face_small (24 px wide, x8)",
            [(f, f"img/face_{f}_small.png") for f in faces],
        ),
    ]
    w = pad + 7 * (cell + pad)
    h = sum(head + cell + 16 + pad for _ in rows) + 22
    out = Image.new("RGB", (w, h), SURFACE)
    d = ImageDraw.Draw(out)
    y = pad
    for title, cells in rows:
        d.text((pad, y), title, fill=INK, font=font(14))
        y += head
        for i, (fid, path) in enumerate(cells):
            im = Image.open(os.path.join(work_dir, path)).convert("RGB")
            im.thumbnail((cell, cell), Image.LANCZOS)
            x = pad + i * (cell + pad)
            out.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
            d.text(
                (x + cell // 2, y + cell + 2),
                fid,
                fill=INK_2,
                font=font(11),
                anchor="ma",
            )
        y += cell + 16 + pad
    d.text(
        (pad, y),
        "Tile artwork: Cangjie6, CC BY-SA 4.0, adapted (ARTWORK_NOTICE.md)",
        fill=INK_2,
        font=font(11),
    )
    save(out, "inputs_montage.webp")


def fig_scene_order(work_dir, items, results, item_id, mode):
    it = items[item_id]
    pred = (score.parse(results[mode][item_id]["content"]) or {}).get("tiles") or []
    im = Image.open(os.path.join(work_dir, it["image"])).convert("RGB")
    d = ImageDraw.Draw(im)
    uv = np.array(items["D" + item_id[1:]]["all_uv"])
    order = np.argsort(uv[:, 0])
    for k, i in enumerate(order):
        u, v = uv[i]
        gt = it["answer"][k]
        p = pred[k] if k < len(pred) else "-"
        cross(d, u, v, GOOD if p == gt else BAD, r=6)
        label(d, (u, v - 34), f"{k + 1}. {gt}", (255, 255, 255), 13, anchor="ma")
        if p != gt:
            label(d, (u, v + 12), f"pred {p}", BAD, 13, anchor="ma")
    label(
        d,
        (8, 8),
        f"{item_id} ({mode}): ground truth left to right, wrong predictions in red",
        (255, 255, 255),
        15,
    )
    save(im, f"scene_order_{item_id}_{mode}.webp")


def fig_scene_point(work_dir, items, results, item_id):
    it = items[item_id]
    im = Image.open(os.path.join(work_dir, it["image"])).convert("RGB")
    d = ImageDraw.Draw(im)
    u, v = it["answer"]
    r = score.POINT_HIT_PX
    d.ellipse((u - r, v - r, u + r, v + r), outline=GOOD, width=2)
    d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=GOOD)
    for (uu, vv), f in zip(it["all_uv"], it["all_faces"]):
        label(d, (uu, vv + 26), f, (255, 255, 255), 12, anchor="ma")
    y = 30
    for mode in ("no_think", "think"):
        p = score.parse(results[mode][item_id]["content"])
        pu, pv = score.point_px(p)
        cross(d, pu, pv, SERIES[mode], r=9, w=4)
        err = float(np.hypot(pu - u, pv - v))
        label(
            d,
            (8, y),
            f"x {mode}: ({pu:.0f}, {pv:.0f}) px, {err:.0f} px from target",
            SERIES[mode],
            14,
        )
        y += 20
    label(
        d,
        (8, 8),
        f"{item_id}: target {it['target']} (green, {r} px hit radius)",
        (255, 255, 255),
        15,
    )
    save(im, f"scene_point_{item_id}.webp")


def fig_bars(items, results):
    acc = {m: score.score(items, list(results[m].values()))[0] for m in results}
    w, h = 980, 420
    left, right, top, bottom = 60, 20, 60, 70
    out = Image.new("RGB", (w, h), SURFACE)
    d = ImageDraw.Draw(out)
    d.text(
        (left, 14),
        "Accuracy by task, Qwen4-35B-A3B-oQ6e-mtp on oMLX",
        fill=INK,
        font=font(17),
    )
    lx = left
    for m in ("no_think", "think"):
        d.rounded_rectangle((lx, 40, lx + 12, 52), 2, fill=SERIES[m])
        d.text((lx + 18, 39), m, fill=INK_2, font=font(13))
        lx += 110
    ph = h - top - bottom
    for t in range(0, 101, 25):
        y = top + ph - ph * t / 100
        d.line((left, y, w - right, y), fill=GRID, width=1)
        d.text((left - 8, y), f"{t}%", fill=INK_2, font=font(12), anchor="rm")
    group = (w - left - right) / len(TASKS)
    bw = 34
    for gi, task in enumerate(TASKS):
        cx = left + group * (gi + 0.5)
        for k, m in enumerate(("no_think", "think")):
            vals = acc[m][task]
            a = sum(vals) / len(vals)
            x0 = cx - bw - 1 + k * (bw + 2)
            y0 = top + ph - ph * a
            d.rounded_rectangle((x0, y0, x0 + bw, top + ph), 4, fill=SERIES[m])
            d.rectangle((x0, top + ph - 4, x0 + bw, top + ph), fill=SERIES[m])
            d.text(
                (x0 + bw / 2, y0 - 4),
                f"{100 * a:.0f}",
                fill=INK,
                font=font(12),
                anchor="md",
            )
        n = len(acc["no_think"][task])
        d.text((cx, top + ph + 8), task, fill=INK, font=font(13), anchor="ma")
        d.text((cx, top + ph + 26), f"n={n}", fill=INK_2, font=font(12), anchor="ma")
    d.line((left, top + ph, w - right, top + ph), fill=INK_2, width=1)
    save(out, "accuracy_by_task.webp")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--work-dir", default=common.default_work_dir())
    ap.add_argument("--dataset-dir")
    args = ap.parse_args()
    FIG_DIR.mkdir(exist_ok=True)
    here = common.BENCH_DIR
    items = {it["id"]: it for it in common.read_jsonl(here / "items.jsonl")}
    results = {
        m: {r["id"]: r for r in common.read_jsonl(here / f)}
        for m, f in (
            ("no_think", "results_no_think.jsonl"),
            ("think", "results_think.jsonl.gz"),
        )
    }
    fig_homography(common.dataset_dir(args.dataset_dir), args.work_dir)
    fig_montage(args.work_dir, items)
    fig_scene_order(args.work_dir, items, results, "C_ep57", "think")
    fig_scene_point(args.work_dir, items, results, "D_ep11")
    fig_bars(items, results)


if __name__ == "__main__":
    main()
