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

"""The Isaac Lab config every mahjong task shares: the SO-101's actions, what
the policy sees, no rewards, the scene with its tiles, and the control and
physics rates."""

from dataclasses import MISSING
from typing import Protocol

from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.tasks.common.mdp.events import LAY_OUT, lay_out
from mahjong_lab.tasks.common.scene_cfg import (
    PHYSICS_HZ,
    MahjongSceneCfg,
    PhysicsCfg,
    tiles_cfg,
)
from mahjong_lab.tasks.common.spec import CONTROL_HZ


@configclass
class ActionsCfg:
    """Absolute joint position targets for the six joints, unscaled and with
    no default offset."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SO101_JOINTS),
        scale=1.0,
        use_default_offset=False,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=list(SO101_JOINTS), preserve_order=True
                )
            },
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class ImagesCfg(ObsGroup):
        """RGB as the cameras give it, as LeRobot records it."""

        front_cam = ObsTerm(
            func=mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("front_cam"), "normalize": False},
        )
        gripper_cam = ObsTerm(
            func=mdp.image_rgb,
            params={"sensor_cfg": SceneEntityCfg("gripper_cam"), "normalize": False},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()
    images: ImagesCfg = ImagesCfg()


@configclass
class RewardsCfg:
    """None: the tasks are for imitation learning."""


class EpisodeSpec(Protocol):
    """What the config reads of a task's spec."""

    @property
    def copies_per_face(self) -> int: ...
    @property
    def episode_length_s(self) -> float: ...


@configclass
class TaskEnvCfg(ManagerBasedRLEnvCfg):
    """Each task's config adds its events and terminations, and its
    __post_init__ passes its spec to apply_spec."""

    num_tiles: int = MISSING  # type: ignore[assignment]
    """Tiles on the pad; the rest of the task's spec keeps its defaults."""
    faces: str | None = None
    """A name in FACE_SETS to lay out one tile of each of its faces only;
    None lays out all 42."""
    start_offset_deg: float = 0.0
    """How far each joint may start from SO101_REST_DEG, drawn per episode
    (common.mdp's offset_start); 0 starts every episode at rest."""
    scene: MahjongSceneCfg = MahjongSceneCfg(num_envs=1)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    def apply_spec(self, spec: EpisodeSpec) -> None:
        """The tiles spec spawns, its time limit, and the rates."""
        term = getattr(self.events, LAY_OUT, None)
        assert term is not None and issubclass(term.func, lay_out), (
            f"events.{LAY_OUT} has to be a common.mdp lay_out: episode_term "
            "finds the episode there"
        )
        self.scene.tiles = tiles_cfg(spec.copies_per_face)
        self.episode_length_s = spec.episode_length_s
        self.decimation = PHYSICS_HZ // CONTROL_HZ
        self.sim.dt = 1 / PHYSICS_HZ
        self.sim.render_interval = self.decimation
        # RTX cameras otherwise keep the frame rendered before a reset, so an
        # episode's first observation shows the last episode or an empty pad;
        # 3 as Isaac Lab's visuomotor tasks, letting RTX's temporal
        # antialiasing settle. Newton's renderer needs none.
        self.num_rerenders_on_reset = 3
        self.sim.physics = PhysicsCfg()
