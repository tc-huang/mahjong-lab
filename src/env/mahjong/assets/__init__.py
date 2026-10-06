"""The v1 scene's assets, which scripts/mahjong/build_scene.py writes."""

from env.paths import ROOT

MAHJONG_ASSETS_DIR = ROOT / "assets/scenes/mahjong"

SO101_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
"""The arm's joints, in the order of its actions and observations."""
