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

"""A recorded dataset's name, read off record.py's arguments, the same for
its directory under --root and its Hub repo:

    mahjong_v1_<task><NN>[_<faces>]_<physics>[_perturb][_detour][_vary]
        [_moves][_off<N>][_seed<N>][_mirabilis-<quality>]

e.g. mahjong_v1_tray07_twos_physx_vary_moves_off5. The engine is always
named; the policy's options that set datasets apart most often only when
on; moves when any of the tray task's scene moves is, its sizes left to
meta/recording.json; the first chunk's seed when not 0, as recordings run
side by side on several hosts draw from seeds of their own; and mirabilis
only when it renders in place of the engine's renderer. The other
arguments that change the episodes are left out to keep the name short;
meta/recording.json keeps them all (recording_meta), so a dataset of the
same name recorded otherwise is not added to. The episodes a recording
fails go to <name>_failed beside it (FAILED).

A dataset a model's runs make takes the model's repo name, e.g.
pi05_mahjong_v1_tray07_twos_physx_vary_off5: <model>_dagger for a DAgger
collection, <model>_eval for an evaluation's recorded episodes, with
_<revision> after it unless the revision is main, and _chunkexec<N>
unless the model executes the default N_ACTION_STEPS steps of each action
chunk it predicts (run_name). Their seeds go to run.json and the card,
not the name. No Isaac Lab import, so
the tests run without it.
"""

import argparse

PREFIX = "mahjong_v1"
PHYSICS = {
    "isaacsim_physx": "physx",
    "newton_mjwarp": "newton",
    "ovphysx": "ovphysx",
}
"""runtime.PHYSICS's engines, as a name gives them."""
MOVES = (
    "arm_shift_mm",
    "arm_turn_deg",
    "cam_shift_mm",
    "cam_turn_deg",
    "tray_shift_mm",
    "tray_turn_deg",
)
"""The tray task's scene moves, as variation_args names them."""
FAILED = "_failed"
"""What a recording's failed episodes' dataset adds to its name."""
RUNS = ("dagger", "eval")
N_ACTION_STEPS = "10"
"""The eval and dagger jobs' default N_ACTION_STEPS, which a run's name
leaves out."""


def dataset_name(args: argparse.Namespace) -> str:
    """The name of the dataset record.py's args record, once parse_args has
    set --num-tiles and --faces of a registered task."""
    parts = [PREFIX, f"{args.task}{args.num_tiles:02d}"]
    if args.faces is not None:
        parts.append(args.faces)
    parts.append(PHYSICS[args.physics])
    for option in ("perturb", "detour", "vary"):
        if getattr(args, option):
            parts.append(option)
    if any(getattr(args, move) for move in MOVES):
        parts.append("moves")
    if args.start_offset_deg:
        parts.append(f"off{args.start_offset_deg:g}")
    if args.seed:
        parts.append(f"seed{args.seed}")
    if args.renderer == "mirabilis":
        parts.append(f"mirabilis-{args.mirabilis_quality}")
    return "_".join(parts)


def run_name(
    model_repo: str, revision: str, kind: str, n_action_steps: str = N_ACTION_STEPS
) -> str:
    """The name of the dataset a kind run, one of RUNS, makes with
    model_repo's checkpoint at revision acting n_action_steps steps of
    each chunk."""
    if kind not in RUNS:
        raise ValueError(f"a run is one of {RUNS}, not {kind}")
    name = f"{model_repo.rsplit('/', 1)[-1]}_{kind}"
    if revision != "main":
        name += f"_{revision}"
    if n_action_steps != N_ACTION_STEPS:
        name += f"_chunkexec{n_action_steps}"
    return name


def hub_name_mismatch(hub_dataset: str, name: str) -> str | None:
    """Why the Hub dataset repo hub_dataset, <owner>/<name>, cannot hold
    the dataset name, or None if it can."""
    repo = hub_dataset.rsplit("/", 1)[-1]
    if repo != name:
        owner = hub_dataset.rsplit("/", 1)[0] if "/" in hub_dataset else "<owner>"
        return f"HUB_DATASET {hub_dataset} is to be {owner}/{name}, the dataset's name"
    return None
