"""The v1 scene's assets, which scripts/mahjong/build_scene.py writes.

scripts/real/rollout_sim_lens.py imports this in its own PEP 723
environment, so keep its imports to what that header installs.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
"""The project's root, mahjong/, which assets/ is in."""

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
SO101_REST_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -90.0,
    "elbow_flex": 90.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}
"""The owner's choice of the pose an episode starts from: the upper arm
leaning back, the forearm folded onto it at elbow_flex's limit, the wrist and
the jaws straight ahead."""
