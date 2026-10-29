"""Push a local LeRobot dataset of the mahjong scenes to the Hugging Face Hub.

The tiles' faces in the camera frames are adapted from Cangjie6's
Mahjong_eg_TW.jpg under CC BY-SA 4.0 (assets/objects/mahjong/ARTWORK_NOTICE.md),
so a dataset that shows them is shared under CC BY-SA 4.0, with the
attribution, license link and change notice on its card. A dataset that
mahjong_lab.scripts.record recorded has its recording on the card before
them, written from its meta/recording.json (recording_card.py).

The Hub token comes from HF_TOKEN or the local login. On a SkyPilot cluster,
put HF_TOKEN in .env, which lab.sh passes as a secret; a fine-grained token
that can write only this dataset's repository keeps the exposure small.

    uv run python src/data/push_to_hub.py dataset/mahjong_v1_tray07_twos_physx_off5 \\
        tc-huang/mahjong_v1_tray07_twos_physx_off5 --private
"""

import argparse
from pathlib import Path

from lerobot.datasets import LeRobotDataset

from data.recording_card import recording_card, run_card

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


def card_description(root: Path, repo_id: str) -> str:
    """The card's description: the dataset's recording or run, if it has
    one, then the attribution."""
    made = recording_card(root, repo_id) or run_card(root)
    return "\n\n".join(p for p in (made, ATTRIBUTION) if p)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Push a local LeRobot dataset to the Hugging Face Hub."
    )
    parser.add_argument("root", type=Path, help="the dataset's directory")
    parser.add_argument("repo_id", help="e.g. tc-huang/mahjong_reach_random_1k")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    dataset = LeRobotDataset(args.repo_id, root=args.root)
    dataset.push_to_hub(
        tags=TAGS,
        license=LICENSE,
        private=args.private,
        dataset_description=card_description(args.root, args.repo_id),
    )
    print(f"pushed {args.root} to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
