"""The LeRobot dataset format the mahjong recordings take: the SO-101
follower's units and the dataset's features.

Joint positions follow the LeRobot SO-101 follower with use_degrees=True, the
default since LeRobot v0.5.0: the five arm joints in degrees and the gripper
on 0 to 100 across its joint range. The simulator's zero pose need not match
the real arm's calibrated zero, which is the middle of each joint's range.

isaaclab_to_lerobot.py writes datasets with these, and env.lerobot_plugin
converts between the server's radians and a policy's units with them.
scripts/real/rollout_sim_lens.py imports this in its own PEP 723
environment, so keep its imports to what that header installs.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOT_TYPE = "so101_follower"


def to_lerobot_units(q: np.ndarray, gripper_range: np.ndarray) -> np.ndarray:
    """Joint positions (..., 6) in radians to LeRobot SO-101 units."""
    out = np.degrees(q)
    low, high = gripper_range
    out[..., 5] = np.clip((q[..., 5] - low) / (high - low) * 100.0, 0.0, 100.0)
    return out.astype(np.float32)


def from_lerobot_units(values: np.ndarray, gripper_range: np.ndarray) -> np.ndarray:
    """Undo to_lerobot_units(), the gripper clipped to its range as there."""
    out = np.radians(values)
    low, high = gripper_range
    out[..., 5] = low + np.clip(values[..., 5], 0.0, 100.0) / 100.0 * (high - low)
    return out.astype(np.float32)


def lerobot_features(joint_names, image_shapes: dict[str, tuple]) -> dict:
    """The dataset's features: joint positions as state and action, and a
    video per camera of image_shapes, camera name to (height, width, 3)."""
    names = [f"{joint}.pos" for joint in joint_names]
    joints = {"dtype": "float32", "shape": (len(names),), "names": names}
    feats: dict[str, dict] = {"observation.state": joints, "action": dict(joints)}
    for camera, shape in image_shapes.items():
        feats[f"observation.images.{camera}"] = {
            "dtype": "video",
            "shape": tuple(shape),
            "names": ["height", "width", "channels"],
        }
    return feats
