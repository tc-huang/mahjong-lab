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

"""The v1 scene's assets, which scripts/mahjong/build_scene.py writes.

scripts/real/rollout_sim_lens.py imports this in its own PEP 723
environment, so keep its imports to what that header installs.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
"""The repository root, which assets/ is in."""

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
