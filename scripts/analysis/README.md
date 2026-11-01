# Analysis

English | [繁體中文](README_zh_hant.md)

Offline analysis of trained policies, of their evaluations and of the
engines' renders. None of it runs a simulator: each script reads what an
evaluation, a dataset, a checkpoint or a capture already holds.

## Running

From the repository root, in its uv environment:

```sh
uv run python scripts/analysis/<name>.py ...
```

The scripts sit in one folder and import each other by module name
(`grasp_probe` imports `instruction_probe`); the editable install gives them
`mahjong_lab`. Each script's module docstring says what it measures, how to read
its numbers and how to run it; `--help` lists its options.

## Scripts

| Script                                           | What it asks                                                                                                                                     | Reads                                        | Tasks                                                    | Writes                                          |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------- |
| [`reach_eval_summary.py`](reach_eval_summary.py) | how a reach evaluation's episodes ended, where its time-outs ended, whether the policy went for the target                                       | `episodes.jsonl`                             | Reach                                                    | stdout                                          |
| [`analyze_tray.py`](analyze_tray.py)             | how far a tray evaluation's episodes got with the target; with `--faces`, also by how far out the target lay                                     | `episodes.jsonl`                             | Tray                                                     | stdout                                          |
| [`instruction_probe.py`](instruction_probe.py)   | whether a language-conditioned policy reads its instruction, against swapping the instruction or the camera frames                               | checkpoints, a local dataset                 | any dataset with several instructions                    | stdout, `--out` JSON                            |
| [`grasp_probe.py`](grasp_probe.py)               | how closely a policy replays its training data open loop, by phase around the grasp; with `--ablate`, whether it goes by sight or by its state   | a checkpoint, a dataset, local or on the Hub | any with a grasp, found from the recorded gripper action | stdout, `--out` `rows.jsonl` and `summary.json` |
| [`face_probe.py`](face_probe.py)                 | whether pi0.5's vision encoder tells the 42 faces apart in `front_cam`; `--finetune` trains the encoder, `--cnn` a small CNN on the tiles' crops | `front_cam.npz`, a pi0.5 checkpoint          | none: the faces as `front_cam` shows them                | `--out` JSON                                    |
| [`compare_renders.py`](compare_renders.py)       | how two engines' captures of the same scenes differ: the pixels per camera, and where the joints and the tiles came to rest                      | two scene `.npz` files                       | none: the engines' renders, no policy                    | stdout, `--out` `summary.json` and PNG images   |

Stand and Rack have no evaluation analysis here yet; `instruction_probe`,
`grasp_probe` and `face_probe` take their datasets as they do the others'.
`mahjong_lab.scripts.eval_routes` splits a StandRack evaluation's outcomes
by route; it needs Newton, so it lives in the package.

## Commands

**`reach_eval_summary`**: summarize a Reach evaluation; takes several files.

```sh
uv run python scripts/analysis/reach_eval_summary.py outputs/eval/<run>/episodes.jsonl
```

**`analyze_tray`**: sort a Tray evaluation's episodes; takes several files.

```sh
uv run python scripts/analysis/analyze_tray.py outputs/eval/<run>/episodes.jsonl --faces twos
```

`--faces` names the face set the episodes were laid out with; leave it out to skip sorting by distance.

**`instruction_probe`**: check a language-conditioned policy; takes several checkpoints.

```sh
uv run python scripts/analysis/instruction_probe.py \
  outputs/lerobot/<run>/checkpoints/<step>/pretrained_model \
  --dataset dataset/<dataset> --out outputs/offline/<run>/instruction.json
```

The dataset must be local. If its camera names differ from the policy's, add `--rename_map '{"observation.images.<dataset camera>": "observation.images.<policy camera>"}'`.

**`grasp_probe`**: replay the training data open loop; local paths work for both the checkpoint and the dataset.

```sh
uv run python scripts/analysis/grasp_probe.py <owner>/<model> --revision step-030000 \
  --dataset <owner>/<dataset> --ablate --out outputs/offline/<run>
```

Leave out `--revision` for a local checkpoint. For pi0.5, add `--dtype bfloat16`.

**`face_probe`**: probe the frozen encoder.

```sh
uv run python scripts/analysis/face_probe.py outputs/faces/front_cam.npz \
  --policy ~/pi05_base --out outputs/faces/probe.json
```

Add `--finetune` to train the encoder too, or replace `--policy` with `--cnn` to train a small CNN on the tiles' crops.

**`compare_renders`**: compare two captures of the same scenes.

```sh
uv run python scripts/analysis/compare_renders.py a.npz b.npz --out outputs/scenes/cmp
```

`a.npz` and `b.npz` are the captures listed under [Where the inputs come from](#where-the-inputs-come-from).

## Where the inputs come from

| Input            | From                                                                                                                                                                                                      |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `episodes.jsonl` | `mahjong_lab.scripts.serve`, in `outputs/eval/<run>/`; see [Evaluation in simulation](../../README.md#evaluation-in-simulation)                                                                           |
| checkpoints      | lerobot-train's `outputs/lerobot/<run>/checkpoints/<step>/pretrained_model`, or a Hub repo where the script takes one                                                                                     |
| datasets         | a directory under `dataset/`, or a Hub repo where the script takes one                                                                                                                                    |
| `front_cam.npz`  | [`mahjong_lab.scripts.capture_faces`](../mahjong_lab/scripts/capture_faces.py), which runs in Isaac Lab's environment                                                                                     |
| scene `.npz`     | [`mahjong_lab.scripts.capture_scene`](../mahjong_lab/scripts/capture_scene.py), [`rerender`](../mahjong_lab/scripts/rerender.py), or [`export_scene.py`](../data/export_scene.py) for a dataset's episode |

## Tests

The scripts' pure functions are tested in `tests/`; `face_probe` has no
tests.

```sh
uv run pytest tests/test_reach_eval_summary.py tests/test_analyze_tray.py \
  tests/test_instruction_probe.py tests/test_grasp_probe.py \
  tests/test_compare_renders.py
```
