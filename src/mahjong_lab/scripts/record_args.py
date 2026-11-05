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

"""record.py's command line, read and checked without Isaac Lab, for the
launchers to name the dataset a job records (dataset_names) before they
rent a host, and record.py to run it."""

import argparse
import json
import math
from pathlib import Path

from mahjong_lab.engines import KITLESS, MIRABILIS_QUALITIES, PHYSICS, SKIP_FRAMES
from mahjong_lab.scripts.variation_args import add_variation_args, variation
from mahjong_lab.tasks.common.spec import FACE_SETS
from mahjong_lab.tasks.rack.config.so101 import TASKS as RACK_TASKS
from mahjong_lab.tasks.stand.config.so101 import TASKS as STAND_TASKS
from mahjong_lab.tasks.tray.config.so101 import TASKS as TRAY_TASKS
from mahjong_lab.tasks.tray.variation import STILL

REPO = Path(__file__).resolve().parents[3]
"""The repository root, under which the chunks' files go by default."""
RACK_KINDS = {"stand_rack": "StandRack", "rack": "Rack"}
"""--task's rack tasks, and the kind each registers (tasks.rack.config)."""
REGISTERED: dict[str, tuple[tuple[int, str | None], ...]] = {
    "tray": TRAY_TASKS,
    "stand": STAND_TASKS,
    **{
        name: tuple((n, faces) for k, n, faces in RACK_TASKS if k == kind)
        for name, kind in RACK_KINDS.items()
    },
}
"""The registered tasks, (tiles, face set), of each --task but reach."""
CRASHED = 75
"""record.py's exit code when a worker died of a signal, as OVRTX's
segfaults in the NVIDIA driver's shader compiler killed 4 of 13 ovphysx
runs (2026-10-30): the same command resumes after the chunk cut short."""


CONVERSION_CRASHED = 76
"""record.py's exit code when a conversion died of a signal, as SVT-AV1
segfaulted converting a tray chunk 470 episodes in (2026-10-31): the
dataset it was appending to may be cut short, so a rerun starts from the
copy last checked and pushed."""


BUILD_FAILED = 77
"""A recording process's exit code when building its env raised, as
gymnasium found NaN in a camera's observation space, whose bounds are
built of inf alone, in 1 of 6 ovphysx env builds (2026-10-30): nothing
is recorded yet, so the same command resumes."""


def crashed(returncode: int) -> bool:
    """Whether a process exited so: killed by a signal, as Popen says it
    (negative) or as a crash reporter re-raising it leaves it (128 + the
    signal), or record.py saying a worker or a conversion was (CRASHED,
    CONVERSION_CRASHED), or that an env failed to build (BUILD_FAILED)."""
    return (
        returncode < 0
        or returncode > 128
        or returncode in (CRASHED, CONVERSION_CRASHED, BUILD_FAILED)
    )


def read_material_albedo_scales(path: str) -> dict[str, float]:
    """Read material gains from a JSON file before recording starts."""
    try:
        scales = json.loads(Path(path).read_text())
    except (OSError, UnicodeError, ValueError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if not isinstance(scales, dict) or any(
        isinstance(gain, bool)
        or not isinstance(gain, (int, float))
        or not math.isfinite(gain)
        or gain < 0
        for gain in scales.values()
    ):
        raise argparse.ArgumentTypeError(
            "expected a JSON object with finite nonnegative gains"
        )
    return {name: float(gain) for name, gain in scales.items()}


def build_parser(description: str | None = None) -> argparse.ArgumentParser:
    """record.py's flags; parse_args checks how they combine."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    dataset = parser.add_argument_group("the dataset")
    dataset.add_argument("--task", choices=("reach", *REGISTERED), default="reach")
    dataset.add_argument(
        "--faces",
        choices=FACE_SETS,
        default=None,
        help="lay out one tile of each face of this set, so red lays out 1 and"
        " twos 7; required by the reach task; for a task but reach, the set"
        " picks the task, the first registered's if none",
    )
    dataset.add_argument(
        "--episodes", type=int, required=True, help="successful episodes to hold"
    )
    dataset.add_argument(
        "--out",
        type=Path,
        default=REPO / "dataset/mahjong_v1_hdf5",
        help="the chunks' HDF5 files",
    )
    dataset.add_argument(
        "--root",
        type=Path,
        default=None,
        help="the LeRobot datasets; without it nothing is converted",
    )
    dataset.add_argument(
        "--vcodec",
        default=None,
        help="the videos' encoder, as LeRobot names it, e.g. h264_videotoolbox on a"
        " Mac; LeRobot's default, libsvtav1, if not given",
    )
    dataset.add_argument(
        "--skip-frames",
        type=int,
        default=None,
        help="frames dropped at each episode's start when converting, which the"
        " scripted policy spends holding the arm still, so the dataset's first"
        " frame shows the arm at its start with the last episode's tiles gone from"
        " RTX's antialiasing; 10 on isaacsim_physx and ovphysx, 0 on newton_mjwarp",
    )

    run = parser.add_argument_group("running")
    run.add_argument(
        "--chunk", type=int, default=100, help="successful episodes per chunk"
    )
    run.add_argument("--envs", type=int, default=4, help="envs simulated at once")
    run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes recording chunks at once, each with --envs envs and"
        " chunks in turn, the dataset's as one process's would be (record.py's"
        " Chunks). Needs --root",
    )
    # A worker's share of the chunks, index:successes, comma-separated, which
    # record.py gives each of --workers processes.
    run.add_argument("--worker-chunks", default=None, help=argparse.SUPPRESS)
    run.add_argument("--seed", type=int, default=0, help="the first chunk's seed")
    run.add_argument(
        "--physics",
        choices=PHYSICS,
        required=True,
        help="no default: on newton_mjwarp no tray episode succeeds",
    )
    run.add_argument("--device", default="cpu")
    run.add_argument("--renderer", choices=("engine", "mirabilis"), default="engine")
    run.add_argument(
        "--mirabilis-quality", choices=MIRABILIS_QUALITIES, default="newton"
    )
    run.add_argument(
        "--mirabilis-material-albedo-scales",
        type=read_material_albedo_scales,
        help="JSON file mapping USD material paths or names to linear albedo gains"
        " (mirabilis high/mac only)",
    )

    policy = parser.add_argument_group("the scripted policy")
    policy.add_argument(
        "--start-offset-deg",
        type=float,
        default=0.0,
        help="start each episode's arm off its rest pose by up to this much per joint",
    )
    policy.add_argument(
        "--perturb",
        action="store_true",
        help="push the arm off each hover and back, labeling the steps with the"
        " goals the demonstration intends (scripted.perturbation)",
    )
    policy.add_argument(
        "--detour",
        action="store_true",
        help="tray, stand and rack: approach the hovers off them at times and come back"
        " through them without a stop, each step labeled with the goal the"
        " servos were sent",
    )
    policy.add_argument(
        "--vary",
        action="store_true",
        help="tray, stand and rack: draw each pick's grasp, hover and descent speed; never"
        " stop between moves",
    )
    policy.add_argument(
        "--target-radius",
        type=float,
        default=None,
        help="tray, stand and rack: lay targets out to this far from the pan axis [m],"
        " short of where the arm grasps (grasp.json)",
    )
    add_variation_args(parser)
    return parser


def parse_args(
    argv: list[str] | None = None, description: str | None = None
) -> argparse.Namespace:
    """The command line, or argv, checked; args.num_tiles is that of --faces'
    set, for a task but reach that of the registered task it picks."""
    parser = build_parser(description)
    args = parser.parse_args(argv)
    # A --chunk of 0 divides by zero in chunks_left, and a negative one never
    # ends it; fail here instead, before Kit starts.
    for flag, value in (
        ("--episodes", args.episodes),
        ("--chunk", args.chunk),
        ("--envs", args.envs),
        ("--workers", args.workers),
    ):
        if value < 1:
            parser.error(f"{flag} takes 1 or more, not {value}")
    if args.workers > 1 and args.root is None:
        parser.error("--workers needs --root: record.py converts what they record")
    if args.task in REGISTERED:
        registered = REGISTERED[args.task]
        faces = args.faces or registered[0][1]
        # Each task registers one per face set.
        tiles = [n for n, f in registered if f == faces]
        if not tiles:
            parser.error(f"no {args.task} task lays out the {faces} set")
        args.num_tiles, args.faces = tiles[0], faces
        if args.task != "tray" and variation(args) != STILL:
            parser.error("the arm's, front_cam's and tray's moves are the tray task's")
        if args.task != "tray" and args.perturb:
            parser.error("--perturb is the reach and tray tasks'")
    elif args.faces is None:
        parser.error("the reach task needs --faces")
    elif args.target_radius is not None:
        parser.error("--target-radius is not the reach task's")
    elif args.detour or args.vary or variation(args) != STILL:
        parser.error(
            "--detour, --vary and the arm's, front_cam's and"
            " tray's moves are not the reach task's"
        )
    else:
        args.num_tiles = len(FACE_SETS[args.faces])
    if args.perturb and args.detour:
        parser.error("--perturb and --detour are either-or")
    if args.perturb and args.vary:
        parser.error("--perturb and --vary are either-or")
    if args.renderer == "mirabilis" and args.physics not in KITLESS:
        parser.error(f"--renderer mirabilis renders --physics {' or '.join(KITLESS)}")
    if args.mirabilis_material_albedo_scales is not None and (
        args.renderer != "mirabilis" or args.mirabilis_quality not in ("high", "mac")
    ):
        parser.error("material albedo calibration requires mirabilis high or mac")
    if args.skip_frames is None:
        args.skip_frames = SKIP_FRAMES[args.physics]
    elif args.skip_frames < 0:
        parser.error(f"--skip-frames takes 0 or more, not {args.skip_frames}")
    return args
