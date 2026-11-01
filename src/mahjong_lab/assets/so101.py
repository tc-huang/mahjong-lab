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

"""The SO-101 as an Isaac Lab articulation: v1's wrapper of the arm's USD,
driven by PD drives that stand in for its servos.

The drives take the servo model the arm's USD carries (see layout.Servo):
its kp as stiffness, its armature, and its force range, the gripper's cut
to LeRobot's fraction; its joint damping (viscous friction and back-EMF)
once on every engine, as ServoDampingCfg has it. Its Coulomb friction has
no match on Isaac Sim's PhysX, which does not read it from the USD; nor do
the firmware's rate limit and command delay.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg
from isaaclab_tasks.utils import PresetCfg

from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from mahjong_lab.layout import read_layout

SERVO = read_layout().arm_servo


class ServoDampingCfg(PresetCfg):
    """The drives' damping per engine, so the joints have the servo's damping
    once. Newton reads it from the arm's USD as the joints' own, where the
    USD puts it as bam.to_mujoco does, so its drives add none; Isaac Sim's
    PhysX does not read it, so its drives carry it, the same with no target
    velocity. OvPhysX's runtime parses the joints' newton:damping and
    newton:friction, so it is taken to read them as Newton does; unmeasured
    until tests/test_mahjong_feedforward.py runs on it."""

    isaacsim_physx = SERVO.damping
    newton_mjwarp = 0.0
    ovphysx = newton_mjwarp
    default = isaacsim_physx


SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(read_layout().arm_usd),
        # Leaves out the arm's MuJoCo actuators, which the drives below
        # replace, and its fixed joint to the world, which fix_root_link does.
        variants={"simulator": "isaaclab"},
        fix_root_link=True,
        # The USD's joints have no UsdPhysics drives. v0 measured on PhysX
        # (archive/v0/src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md, 3.9): with
        # none the arm sagged up to 1.1 rad; a force drive held it within
        # 0.0007 rad of Newton, an acceleration drive about 20 times looser.
        joint_drive_props=sim_utils.UsdPhysicsDriveCfg(drive_type="force"),
        joint_drive_props_create_if_missing=True,
        # No self-collisions, as both NVIDIA's Sim-to-Real-SO-101-Workshop
        # (ce807d9, source/sim_to_real_so101/assets/so101.py) and Isaac Lab's
        # own SO101_CFG set for this arm.
        articulation_props=[
            PhysxArticulationCfg(enabled_self_collisions=False),
            NewtonArticulationCfg(self_collision_enabled=False),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={j: math.radians(SO101_REST_DEG[j]) for j in SO101_JOINTS}
    ),
    actuators={
        "servos": ImplicitActuatorCfg(
            joint_names_expr=list(SO101_JOINTS[:-1]),
            stiffness=SERVO.kp,
            damping=ServoDampingCfg(),
            armature=SERVO.armature,
            joint_effort_limit=SERVO.forcerange,
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=[SO101_JOINTS[-1]],
            stiffness=SERVO.kp,
            damping=ServoDampingCfg(),
            armature=SERVO.armature,
            joint_effort_limit=SERVO.forcerange * SERVO.gripper_torque_fraction,
        ),
    },
)
"""The arm at its rest pose; a scene places it with init_state.pos."""
