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

"""Push a local LeRobot dataset of the mahjong scenes to the Hugging Face Hub.

The tiles' faces in the camera frames are adapted from Cangjie6's
Mahjong_eg_TW.jpg under CC BY-SA 4.0 (assets/objects/mahjong/ARTWORK_NOTICE.md),
so a dataset that shows them is shared under CC BY-SA 4.0, with the
attribution, license link and change notice on its card. A dataset that
mahjong_lab.scripts.record recorded has its recording on the card before
them, written from its meta/recording.json (recording_card.py).

The Hub token comes from HF_TOKEN or the local login; a fine-grained token
that can write only this dataset's repository keeps the exposure small.

    uv run python src/data/push_to_hub.py dataset/mahjong_v1_tray07_twos_physx_off5 \\
        tc-huang/mahjong_v1_tray07_twos_physx_off5 --private
"""

import argparse
from pathlib import Path

from lerobot.datasets import LeRobotDataset

from data.recording_card import REPO_URL, recording_card, run_card

LICENSE = "cc-by-sa-4.0"
TAGS = ["mahjong", "so101", "simulation", "isaac-lab"]
ATTRIBUTION = """\
The camera frames show mahjong tile faces adapted from
[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)
by Cangjie6, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Changes: each face was cropped, rectified and cleaned, modelled as recessed
geometry on a 29 x 22 mm tile, and rendered in a simulated scene. This
dataset is shared under CC BY-SA 4.0 as well. No endorsement by the source
author is implied."""


def card_description(root: Path, repo_id: str, target: int | None = None) -> str:
    """The card's description: the dataset's recording, of target episodes
    once done, or run, if it has one, then the attribution."""
    made = recording_card(root, repo_id, target) or run_card(root)
    return "\n\n".join(p for p in (made, ATTRIBUTION) if p)


def citation(repo_id: str) -> str:
    """The dataset's BibTeX entry: the Hub repo, by its owner."""
    owner, name = repo_id.split("/", 1)
    return (
        f"@misc{{{name},\n"
        f"  author = {{{owner}}},\n"
        f"  title = {{{name}}},\n"
        f"  howpublished = {{\\url{{https://huggingface.co/datasets/{repo_id}}}}},\n"
        f"  note = {{Recorded with {REPO_URL}}}\n"
        "}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push a local LeRobot dataset to the Hugging Face Hub."
    )
    parser.add_argument("root", type=Path, help="the dataset's directory")
    parser.add_argument("repo_id", help="e.g. tc-huang/mahjong_reach_random_1k")
    parser.add_argument("--private", action="store_true")
    parser.add_argument(
        "--target", type=int, help="the episodes the recording is to hold"
    )
    args = parser.parse_args()

    dataset = LeRobotDataset(args.repo_id, root=args.root)
    dataset.push_to_hub(
        tags=TAGS,
        license=LICENSE,
        private=args.private,
        dataset_description=card_description(args.root, args.repo_id, args.target),
        url=REPO_URL,
        paper="none; the experiments are recorded in the repository's `experiments/`",
        citation_bibtex=citation(args.repo_id),
    )
    print(f"pushed {args.root} to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
