"""A recorded dataset's name, read off record.py's arguments, the same for
its directory under --root and its Hub repo:

    mahjong_v1_<task><NN>[_<faces>]_<physics>[_detour][_vary][_off<N>][_mirabilis-<quality>]

e.g. mahjong_v1_tray07_twos_physx_detour_vary_off5. The engine is always
named, the policy's options that set datasets apart most often only when
on, and mirabilis only when it renders in place of the engine's renderer.
The other arguments that change the episodes are left out to keep the
name short; meta/recording.json keeps them all (recording_meta), so a
dataset of the same name recorded otherwise is not added to. No Isaac Lab
import, so the tests run without it.
"""

import argparse

PREFIX = "mahjong_v1"
PHYSICS = {
    "isaacsim_physx": "physx",
    "newton_mjwarp": "newton",
    "ovphysx": "ovphysx",
}
"""runtime.PHYSICS's engines, as a name gives them."""


def dataset_name(args: argparse.Namespace) -> str:
    """The name of the dataset record.py's args record, once parse_args has
    set --num-tiles and --faces of a registered task."""
    parts = [PREFIX, f"{args.task}{args.num_tiles:02d}"]
    if args.faces is not None:
        parts.append(args.faces)
    parts.append(PHYSICS[args.physics])
    if args.detour:
        parts.append("detour")
    if args.vary:
        parts.append("vary")
    if args.start_offset_deg:
        parts.append(f"off{args.start_offset_deg:g}")
    if args.renderer == "mirabilis":
        parts.append(f"mirabilis-{args.mirabilis_quality}")
    return "_".join(parts)


def hub_name_mismatch(hub_dataset: str, name: str) -> str | None:
    """Why the Hub dataset repo hub_dataset, <owner>/<name>, cannot hold
    the dataset name, or None if it can."""
    repo = hub_dataset.rsplit("/", 1)[-1]
    if repo != name:
        owner = hub_dataset.rsplit("/", 1)[0] if "/" in hub_dataset else "<owner>"
        return f"HUB_DATASET {hub_dataset} is to be {owner}/{name}, the dataset's name"
    return None
