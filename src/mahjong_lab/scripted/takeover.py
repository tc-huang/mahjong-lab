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

"""The tray policy taking an episode over from a learned one, wherever that
left the arm (mahjong_lab.scripted.intervention): first up, the fingers leaning as they
do, until the grasp point, or the held tile, is as high as a hover,
then the tray policy's own pick, or place, planned from there. The plans
of TrayPolicy are left as they are; this only adds the rise and acts for
the environments taken over.

The rise keeps the fingers clear of the tiles the learned policy came down
near: a free move in joint space from low over the pad could sweep through
them. It holds the jaws as they are; the pick's approach opens them, the
place's transfer keeps them closed.

A varying policy's rise does not stop before the pick: the pick's approach
starts as the rise ends (Moves.blend). The place's rise still stops, and
the tile is lifted there.

Points are in the arm's frame, as the tray policy's.
"""

import numpy as np

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.grasp import GRIPPER_CLOSED, PICK_HOVER, PLACE_HOVER, TILTS
from mahjong_lab.scripted.moves import Moves
from mahjong_lab.scripted.trajectory import held_direction
from mahjong_lab.scripted.tray_policy import TrayPlan, TrayPolicy

RISE_SEED = 0
"""The IK's random starts for a rise that cannot keep its lean."""


class TakeoverPolicy(TrayPolicy):
    def __init__(
        self,
        layout: Layout,
        num_envs: int,
        coulomb: bool,
        detour: bool = False,
        vary: bool = False,
    ):
        """As TrayPolicy's, never pushing: a pushed step's label is not the
        goal sent."""
        super().__init__(
            layout, num_envs, coulomb, perturb=False, detour=detour, vary=vary
        )
        arm_z = layout.arm.pos[2]
        center_z = layout.pad.top_z + layout.tile_size[2] / 2 - arm_z
        self.pick_rise_z = center_z + PICK_HOVER
        """How high the grasp point rises: a hover's height over a tile
        lying flat, the fingers straight down."""
        self.place_rise_z = float(self.seated[2]) + PLACE_HOVER
        """How high the held tile's center rises: the place's hover's."""

    def rise(
        self,
        point: np.ndarray,
        start: np.ndarray,
        height: float,
        gripper: float,
    ) -> Moves | None:
        """From start, point, (3,) in the gripper's frame, up to height, the
        jaws at gripper; a still step if it is that high already; None if
        no way up holds. Straight up, the fingers leaning as at start with
        the jaws across as they are, as push_path keeps them (a five-joint
        arm cannot keep its whole rotation along most lines); else, as for
        a pose leaning inward, which push_path's leans do not, a free move
        to the nearest pose with the point right above, the least lean
        first, short enough to stay near the vertical."""
        origin, rotation = self.kinematics.gripper_pose(start[None].astype(np.float32))
        at = origin[0] + rotation.apply(point)[0]
        if at[2] >= height:
            still = start.copy()
            still[-1] = gripper
            return Moves(
                still[None], np.zeros((1, len(start))), np.zeros((1, len(start)))
            )
        matrix = rotation.as_matrix()[0]
        tilt = float(np.arccos(np.clip(matrix[2, 2], -1.0, 1.0)))
        across = np.array([matrix[0, 0], matrix[1, 0], 0.0])
        across /= max(float(np.linalg.norm(across)), 1e-9)
        up = np.array([0.0, 0.0, height - at[2]])
        path = self.push_path(point, start, at, tilt, across, up, 0.0)
        if path is not None:
            return self.straight(path, gripper)
        # The IK's random starts draw from a stream of their own, so the
        # episode's stream plans the rest as reset would from the risen pose.
        starts = np.random.default_rng(RISE_SEED)
        for lean in TILTS:
            for flip in (False, True):
                q, _ = self.poses(point, at + up, lean, across, flip, start, starts)
                if len(q):
                    nearest = q[
                        np.argmin(np.linalg.norm(q[:, :-1] - start[:-1], axis=1))
                    ]
                    return self.free(start, nearest.astype(np.float64), gripper)
        return None

    def take_over_pick(
        self,
        env_index: int,
        rng: np.random.Generator,
        start: np.ndarray,
        center: np.ndarray,
        tile_yaw: float,
    ) -> TrayPlan | None:
        """Plan, from the arm's joint positions start, the rise and then the
        pick of the tile at center, (3,), turned tile_yaw, as reset plans it
        from the risen pose; None if the rise, or the pick, cannot be
        planned."""
        up = self.rise(self.hold.point, start, self.pick_rise_z, float(start[-1]))
        if up is None:
            return None
        try:
            plan = self.reset(env_index, rng, up.q[-1].copy(), center, tile_yaw)
        except RuntimeError:
            self.plans[env_index] = None
            return None
        if self.vary:
            plan.pick = Moves.blend(Moves.join([("rise", up)]), plan.pick)
        else:
            plan.pick = Moves.join([("rise", up), (None, plan.pick)])
        plan.lifted = plan.pick.q[-1].copy()
        return plan

    def take_over_place(
        self,
        env_index: int,
        rng: np.random.Generator,
        start: np.ndarray,
        in_hand: np.ndarray,
        in_hand_yaw: float,
    ) -> TrayPlan | None:
        """Plan, from start, the arm holding its tile with the tile's center
        at in_hand, (3,) in the gripper's frame, turned in_hand_yaw, the
        rise of the tile and then the place, as place plans it; None if
        either cannot be planned."""
        up = self.rise(in_hand, start, self.place_rise_z, GRIPPER_CLOSED)
        if up is None:
            return None
        _, rotation = self.kinematics.gripper_pose(up.q[-1:].astype(np.float32))
        self.begin(
            env_index,
            TrayPlan(
                pick=up,
                grasp_rotation=rotation.as_quat()[0],
                grasp_tilt=0.0,
                lifted=up.q[-1].copy(),
                grasp_point=in_hand,
            ),
        )
        self.rngs[env_index] = rng
        self.push_rngs[env_index] = rng.spawn(1)[0] if self.detours else None
        try:
            return self.place(env_index, in_hand, in_hand_yaw)
        except RuntimeError:
            self.plans[env_index] = None
            return None

    def act_for(self, env_ids: list[int]) -> np.ndarray:
        """The servo goals, (len(env_ids), joints), of the environments
        env_ids for this control step, as select_action gives every
        environment's, each moving on a step; the others are left as they
        are."""
        planned = []
        for env in env_ids:
            plan = self.plans[env]
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            planned.append(plan.at(int(self.steps[env])))
        q, qd, qdd = (np.stack(part) for part in zip(*planned, strict=True))
        self.direction[env_ids] = held_direction(qd, self.direction[env_ids])
        self.steps[env_ids] += 1
        return self.feedforward(q, qd, qdd, direction=self.direction[env_ids])

    def release(self, env_index: int) -> None:
        """Forget env_index's plan, its episode over."""
        self.plans[env_index] = None
        self.rngs[env_index] = None
        self.push_rngs[env_index] = None
