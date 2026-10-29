# Analysis

English | [繁體中文](README_zh_hant.md)

Offline analysis of trained policies and of their evaluations. None of it
runs a simulator: each script reads what an evaluation, a dataset or a
checkpoint already holds.

## Running

From `mahjong/`, in the repository's uv environment:

```sh
uv run python -m analysis.<name> ...
```

The editable install puts `src/` on the import path, so `analysis` imports as
a package. Each script's module docstring says what it measures, how to read
its numbers and how to run it; `--help` lists its options.

## Scripts

| Script                                           | What it asks                                                                                                                                     | Reads                                        | Tasks                                                                          | Writes                                          |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------- |
| [`reach_eval_summary.py`](reach_eval_summary.py) | how a reach evaluation's episodes ended, where its time-outs ended, whether the policy went for the target                                       | `episodes.jsonl`                             | Reach                                                                          | stdout                                          |
| [`analyze_tray.py`](analyze_tray.py)             | how far a tray evaluation's episodes got with the target; with `--faces`, also by how far out the target lay                                     | `episodes.jsonl`                             | Tray                                                                           | stdout                                          |
| [`instruction_probe.py`](instruction_probe.py)   | whether a language-conditioned policy reads its instruction, against swapping the instruction or the camera frames                               | checkpoints, a local dataset                 | any dataset with several instructions                                          | stdout, `--out` JSON                            |
| [`grasp_probe.py`](grasp_probe.py)               | how closely a policy replays its training data open loop, by phase around the grasp; with `--ablate`, whether it goes by sight or by its state   | a checkpoint, a dataset, local or on the Hub | any with a grasp, found from the recorded gripper action                       | stdout, `--out` `rows.jsonl` and `summary.json` |
| [`hold_probe.py`](hold_probe.py)                 | whether a policy holds still where its demonstrations do, open loop                                                                              | a checkpoint, a dataset                      | Reach: the hold over the last 30 frames and its threshold are the reach tasks' | stdout                                          |
| [`face_probe.py`](face_probe.py)                 | whether pi0.5's vision encoder tells the 42 faces apart in `front_cam`; `--finetune` trains the encoder, `--cnn` a small CNN on the tiles' crops | `front_cam.npz`, a pi0.5 checkpoint          | none: the faces as `front_cam` shows them                                      | `--out` JSON                                    |

Stand and Rack have no evaluation analysis here yet; `instruction_probe`,
`grasp_probe` and `face_probe` take their datasets as they do the others'.
`mahjong_lab.scripts.eval_routes` splits a StandRack evaluation's outcomes
by route; it needs Newton, so it lives in the package.

## Where the inputs come from

| Input            | From                                                                                                                            |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `episodes.jsonl` | `mahjong_lab.scripts.serve`, in `outputs/eval/<run>/`; see [Evaluation in simulation](../../README.md#evaluation-in-simulation) |
| checkpoints      | lerobot-train's `outputs/lerobot/<run>/checkpoints/<step>/pretrained_model`, or a Hub repo where the script takes one           |
| datasets         | a directory under `dataset/`, or a Hub repo where the script takes one                                                          |
| `front_cam.npz`  | [`mahjong_lab.scripts.capture_faces`](../mahjong_lab/scripts/capture_faces.py), which runs in Isaac Lab's environment           |

## Tests

The scripts' pure functions are tested in `tests/`; `hold_probe` and
`face_probe` have no tests.

```sh
uv run pytest tests/test_reach_eval_summary.py tests/test_analyze_tray.py \
  tests/test_instruction_probe.py tests/test_grasp_probe.py
```
