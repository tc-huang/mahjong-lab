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

"""What a pi0.5 training's pushes carry: its Hub card and the notice the Gemma
Terms of Use (section 3.1) require of a distribution, pi05_base being a Gemma
model derivative."""

NOTICE = (
    "Gemma is provided under and subject to the Gemma Terms of Use found at"
    " ai.google.dev/gemma/terms\n"
)
# The dataset is taken to be one of this repository's, whose frames show the
# tile faces credited here. The credit goes by that rather than by the repo's
# name: CC BY-SA needs it on every card for those frames, and one too many
# costs nothing.
DATA_NOTE = """The training frames show mahjong tile faces adapted from
[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)
by Cangjie6, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
No endorsement by the source author is implied."""


def processor_note(env) -> str:
    """What the card says of the checkpoint's normalization and cameras."""
    note = "Its preprocessor does not crop the cameras."
    if env.get("GLOBAL_QUANTILES") == "1":
        note += (
            " State and actions are normalized by the quantiles of all the"
            " dataset's frames, not by those stored in its `meta/stats.json`."
        )
    if env.get("RELATIVE_ACTIONS") == "1":
        note += (
            " It predicts each arm joint's action relative to the state a chunk"
            " starts from, the gripper absolute, normalized by the stats of such"
            " chunks."
        )
    if env.get("SPLIT_FRONT_CAM") == "1":
        fitted = (
            "stretched halves" if env.get("SPLIT_STRETCH") == "1" else "square crops"
        )
        gripper = (
            ", and shrinks `observation.images.gripper_cam` with antialiasing"
            if env.get("SPLIT_FIT_GRIPPER") == "1"
            else ""
        )
        note += (
            " Its preprocessor shows `observation.images.front_cam` as two"
            " overlapping views, `front_cam` and `front_cam_right`, each 224 x"
            f" 224, {fitted}{gripper} (src/models/split_camera.py)."
        )
    if env.get("SUBTASKS") == "1":
        note += (
            " It trained on the dataset's subtask annotations, written by"
            " src/data/subtask_annotations.py: its actions follow a subtask"
            " prompt, which it can also predict from the task."
        )
    return note


def card(env, dataset: str, job: str, command: str) -> str:
    """The Hub card of a pi0.5 or FineART-VLA training job on dataset, the
    directory's name, run by command, every argument lerobot-train gets."""
    fineart = env.get("POLICY") == "fineart_vla"
    model = "FineART-VLA (pi0.5 with subtask prediction)" if fineart else "pi0.5"
    tags = "lerobot, pi05, fineart_vla" if fineart else "lerobot, pi05"
    base, revision = env["BASE_REPO"], env["BASE_REVISION"]
    repo, sha = env["DATASET_REPO"], env["GIT_COMMIT"]
    weights = "float32, with bf16 autocast" if env.get("AMP") else "float32"
    return f"""---
library_name: lerobot
license: gemma
pipeline_tag: robotics
base_model: {base}
datasets: [{repo}]
tags: [{tags}, mahjong, so101, simulation, isaac-lab]
---

# {model} fine-tuned on {dataset}

Fine-tuned from [{base}](https://huggingface.co/{base})
(revision `{revision}`) with LeRobot v0.7.0 on the LeRobot dataset
`{repo}` (run `{job}`, code at commit
[`{sha}`](https://github.com/tc-huang/mahjong-lab/tree/{sha})),
with these `lerobot-train` arguments, the presets of
`scripts/train/train_lerobot.sh` among them:

```
{command}
```

The weights and the optimizer state are {weights}.
{processor_note(env)}
`main` holds the last checkpoint; the branches `step-<step>` hold each
saved one.

{DATA_NOTE}

pi0.5 builds on PaliGemma: Gemma is provided under and subject to the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms), which include the
[Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
The weights here are modified from the base model's by fine-tuning.
"""
