# VLM mahjong bench on oMLX (2026-12-05)

Code, ground truth and raw answers for
[the record](../../v1_vlm_omlx_qwen4_mahjong_zh_hant.md) (Traditional
Chinese): a local VLM, `Qwen4-35B-A3B-oQ6e-mtp` served by oMLX 0.8.5, on
mahjong tile recognition (texture faces and Isaac Sim front_cam frames) and
synthetic Taiwanese 16-tile hand questions. 290 items in 7 tasks, each run
with thinking off (`no_think`) and on (`think`).

| File                          | Contents                                                                                                 |
| ----------------------------- | -------------------------------------------------------------------------------------------------------- |
| `common.py`                   | paths, the pinned dataset revision, frame-0 ground truth, the table-to-pixel homography                  |
| `build_items.py`              | builds `items.jsonl` and `img/` (seed `random.Random(0)`)                                                |
| `run.py`                      | queries an OpenAI-compatible `/v1/chat/completions`; resumable                                           |
| `score.py`                    | parses the JSON answers and prints the metrics                                                           |
| `make_figures.py`             | draws `figures/*.webp`                                                                                   |
| `items.jsonl`                 | the 290 items with prompts and ground truth; image paths are relative to the work dir                    |
| `img_sha256.txt`              | SHA-256 of the 190 images `build_items.py` writes, to check a rebuild                                    |
| `results_no_think.jsonl`      | raw answers, thinking off                                                                                |
| `results_think.jsonl.gz`      | raw answers incl. reasoning, thinking on (gzip: 1.1 MB raw, above the repo's 1 MiB per-file limit)       |
| `results_think_aborted.jsonl` | the 6 requests oMLX's memory guard aborted in the first think run; they were rerun and are not in scores |
| `figures/`                    | the record's figures; face images derive from the CC BY-SA 4.0 tile artwork                              |

The images (about 200 PNG images) are not committed; `build_items.py` rebuilds
them byte for byte.

## Reproduce

From the repository root, in the existing uv environment (numpy, pandas,
Pillow, huggingface_hub) with `ffmpeg` on `PATH`:

```sh
BENCH=$PWD/experiments/mahjong/benchmarks/vlm_omlx_20261205
WORK=outputs/vlm_omlx  # not tracked by git

# 1. Rebuild items and images. Without --dataset-dir this downloads meta/,
#    data/ and the front_cam videos (about 1.2 GB) of the pinned revision.
uv run --no-sync python $BENCH/build_items.py --out-dir $WORK
cmp $WORK/items.jsonl $BENCH/items.jsonl && echo items identical
(cd $WORK/img && shasum -a 256 -c --quiet $BENCH/img_sha256.txt) && echo images identical

# 2. Score the committed answers (no server needed).
uv run --no-sync python $BENCH/score.py

# 3. Query a server. The key comes from $OMLX_API_KEY, else
#    auth.api_key in ~/.omlx/settings.json; it is never printed or saved.
uv run --no-sync python $BENCH/run.py --mode no_think --work-dir $WORK
uv run --no-sync python $BENCH/run.py --mode think --work-dir $WORK
uv run --no-sync python $BENCH/score.py --items $BENCH/items.jsonl \
  $WORK/results_no_think.jsonl $WORK/results_think.jsonl

# A few items only, e.g. as a smoke test:
uv run --no-sync python $BENCH/run.py --mode no_think --work-dir $WORK \
  --out $WORK/smoke.jsonl --ids A_full_characters_1,B_ep439_0,C_ep87,D_ep87,F_1

# 4. Figures (needs $WORK/img from step 1).
uv run --no-sync python $BENCH/make_figures.py --work-dir $WORK
```

`run.py` options: `--model` (default `Qwen4-35B-A3B-oQ6e-mtp`), `--base-url`
(default `http://127.0.0.1:8000/v1`), `--concurrency` (default 2, matching the
server's `max_concurrent_requests`), `--ids`, `--out`. Requests use
`temperature` 0, `max_tokens` 1024 (no_think) or 16000 (think), and
`chat_template_kwargs.enable_thinking`. A record with a non-null `error`
is a failed request: delete its line and rerun to retry it.

`common.py` keeps `REPO_ROOT` relative to this directory, so the tile
manifest and textures come from the checkout. Run on main at `8c8142b`.
