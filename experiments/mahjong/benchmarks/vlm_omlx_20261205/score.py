"""Parses model answers and prints per-task metrics.

Usage:
    python score.py                       # the committed results in this dir
    python score.py --items ITEMS results_no_think.jsonl results_think.jsonl.gz
"""

import argparse
import json
import os
import re
from collections import Counter, defaultdict

import common
import numpy as np

POINT_HIT_PX = 35
FRAME_W, FRAME_H = 640, 480


def parse(s):
    """Returns the last JSON object in a reply, or None."""
    if not s:
        return None
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    for c in reversed(re.findall(r"\{.*\}", s, flags=re.DOTALL)):
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            pass
    return None


def kendall(a, b):
    pos = {x: i for i, x in enumerate(b)}
    s = [pos[x] for x in a if x in pos]
    n = len(s)
    c = sum(1 if s[i] < s[j] else -1 for i in range(n) for j in range(i + 1, n))
    return c / (n * (n - 1) / 2) if n > 1 else 0


def point_px(p):
    """Converts a {"point": [x, y]} answer in 0-1000 units to front_cam pixels."""
    pt = (p or {}).get("point")
    return float(pt[0]) / 1000 * FRAME_W, float(pt[1]) / 1000 * FRAME_H


def score(items, res):
    """Returns (per-item correctness by task, extra metrics, confusions, tokens, parse fails)."""
    agg = defaultdict(list)
    conf = defaultdict(Counter)
    extra = defaultdict(list)
    toks = defaultdict(list)
    fails = defaultdict(int)
    for r in res:
        it = items[r["id"]]
        t = it["task"]
        p = parse(r["content"])
        toks[t].append((r.get("usage") or {}).get("completion_tokens", 0))
        if p is None:
            fails[t] += 1
        if t.startswith("face") or t == "scene_crop":
            pred = (p or {}).get("tile")
            agg[t].append(pred == it["answer"])
            conf[t][(it["answer"], pred)] += 1
        elif t == "scene_order":
            pred = (p or {}).get("tiles") or []
            agg[t].append(pred == it["answer"])
            set_ok = sorted(pred) == sorted(it["answer"])
            extra[t + "_setok"].append(set_ok)
            extra[t + "_faces_found"].append(len(set(pred) & set(it["answer"])) / 7)
            extra[t + "_kendall"].append(
                kendall(pred, it["answer"]) if set_ok else np.nan
            )
        elif t == "scene_point":
            try:
                u, v = point_px(p)
                d = np.linalg.norm(np.array(it["all_uv"]) - [u, v], axis=1)
                hit = int(np.argmin(d))
                agg[t].append(
                    it["all_faces"][hit] == it["target"] and d[hit] < POINT_HIT_PX
                )
                extra[t + "_err_px"].append(
                    float(np.linalg.norm(np.array(it["answer"]) - [u, v]))
                )
                extra[t + "_nearest_is_target"].append(
                    it["all_faces"][hit] == it["target"]
                )
            except (TypeError, IndexError, KeyError, ValueError):
                agg[t].append(False)
        elif t == "hand_win":
            pred = (p or {}).get("win")
            agg[t].append(pred == it["answer"])
            conf[t][(it["answer"], pred)] += 1
        elif t == "hand_wait":
            pred = set((p or {}).get("waits") or [])
            gt = set(it["answer"])
            agg[t].append(pred == gt)
            tp = len(pred & gt)
            extra[t + "_f1"].append(2 * tp / (len(pred) + len(gt)) if pred or gt else 1)
    return agg, extra, conf, toks, fails


def report(name, items, res):
    agg, extra, conf, toks, fails = score(items, res)
    print(f"== {name} ({len(res)} answers)")
    for t in agg:
        print(
            f"{t:14s} acc {np.mean(agg[t]):.3f} ({sum(agg[t])}/{len(agg[t])})  "
            f"mean out tokens {np.mean(toks[t]):.0f}  parse fails {fails[t]}"
        )
    for k, v in extra.items():
        print(
            f"   {k}: {np.nanmean(v):.3f}"
            + (f" (median {np.nanmedian(v):.1f})" if "px" in k else "")
        )
    for t in conf:
        if t in ("scene_crop", "face_small", "face_full"):
            wrong = Counter({k: v for k, v in conf[t].items() if k[0] != k[1]})
            print(f"   {t} top confusions: {wrong.most_common(8)}")
        else:
            print(f"   {t} confusion (gt,pred): {dict(conf[t])}")


def main():
    here = common.BENCH_DIR
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--items", default=str(here / "items.jsonl"))
    ap.add_argument(
        "results",
        nargs="*",
        default=[
            str(here / "results_no_think.jsonl"),
            str(here / "results_think.jsonl.gz"),
        ],
    )
    args = ap.parse_args()
    items = {it["id"]: it for it in common.read_jsonl(args.items)}
    for path in args.results:
        name = os.path.basename(path).removeprefix("results_").split(".")[0]
        report(name, items, common.read_jsonl(path))


if __name__ == "__main__":
    main()
