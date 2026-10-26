"""How far a tray task's scene moves per episode, and the flags that set it,
which record.py, run_tray.py, dagger.py and serve.py share: the arm's base
(TrayEnvCfg.arm_pose_range), front_cam (TrayEnvCfg.front_cam_jitter) and
the tray (TrayEnvCfg.tray_pose_range). TrayEnvCfg.apply_variation turns it
into the env's reset events."""

import argparse
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrayVariation:
    arm_shift_m: float = 0.0
    """Along each axis."""
    arm_turn_rad: float = 0.0
    """About the vertical."""
    cam_shift_m: float = 0.0
    """Along each axis."""
    cam_turn_rad: float = 0.0
    """About each of front_cam's axes."""
    tray_shift_m: float = 0.0
    """Along x and y."""
    tray_turn_rad: float = 0.0
    """About the vertical."""

    @property
    def moves_front_cam(self) -> bool:
        return bool(self.cam_shift_m or self.cam_turn_rad)


STILL = TrayVariation()
"""Nothing moves: the tray task's scene as layout.json lays it out."""


def add_variation_args(parser: argparse.ArgumentParser) -> None:
    """Add --arm-shift-mm, --arm-turn-deg, --cam-shift-mm, --cam-turn-deg,
    --tray-shift-mm and --tray-turn-deg, which variation reads."""
    group = parser.add_argument_group("the tray task's scene moves, per episode")
    for flag, what in (
        ("--arm-shift-mm", "move the arm's base up to this far along each axis"),
        ("--arm-turn-deg", "turn the arm's base up to this far about the vertical"),
        ("--cam-shift-mm", "move front_cam up to this far along each axis"),
        ("--cam-turn-deg", "turn front_cam up to this far about each of its axes"),
        ("--tray-shift-mm", "move the tray up to this far along x and y"),
        ("--tray-turn-deg", "turn the tray up to this far about the vertical"),
    ):
        group.add_argument(flag, type=float, default=0.0, help=what)


def variation(args: argparse.Namespace) -> TrayVariation:
    """The variation add_variation_args' flags set, in meters and radians."""
    return TrayVariation(
        arm_shift_m=args.arm_shift_mm / 1000,
        arm_turn_rad=math.radians(args.arm_turn_deg),
        cam_shift_m=args.cam_shift_mm / 1000,
        cam_turn_rad=math.radians(args.cam_turn_deg),
        tray_shift_m=args.tray_shift_mm / 1000,
        tray_turn_rad=math.radians(args.tray_turn_deg),
    )
