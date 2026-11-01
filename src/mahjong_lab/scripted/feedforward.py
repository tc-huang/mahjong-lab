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

"""Servo goals that land the arm where the scripted policy plans it.

The STS3215 is a proportional servo with no integral term: held still, it
stops short of its goal by the joint's load over kp, and moving, it falls
behind by the torque the move takes, its links' and rotor's inertia, the
damping and gravity, over kp (docs/scripted_policy.md, "Gravity sag"). The goals add
that torque back, MuJoCo's inverse dynamics of the planned move on a model
of the arm that Newton builds from the arm's USD, so they hold whatever
engine runs the scene.

The servo's Coulomb friction stops the arm short by up to its friction over
kp, in the direction it was moving; given the direction each joint last
moved, which the plan knows, the goals add that back too. Only where the
engine models it: Newton and OvPhysX read the friction from the arm's USD,
Isaac Sim's PhysX does not (bridge.coulomb). Contact loads are left out.
Adapted from v0's ServoFeedforward
(archive/v0/src/env/lightbox/newton/scene.py).
"""

import mujoco
import newton
import numpy as np

from mahjong_lab.assets import SO101_JOINTS
from mahjong_lab.scripted.kinematics import ArmKinematics


class ServoFeedforward:
    def __init__(self, kinematics: ArmKinematics, coulomb: bool = True):
        """coulomb: whether the engine running the scene has the servo's
        Coulomb friction."""
        model = newton.solvers.SolverMuJoCo(
            kinematics.model, use_mujoco_cpu=True
        ).mj_model
        names = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
            for j in range(model.njnt)
        ]
        joints = [
            next(j for j, n in enumerate(names) if n.endswith(f"_{name}"))
            for name in SO101_JOINTS
        ]
        actuators = [list(model.actuator_trnid[:, 0]).index(j) for j in joints]
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
        self.model = model
        self.data = mujoco.MjData(model)
        self.qpos = model.jnt_qposadr[joints]
        self.dof = model.jnt_dofadr[joints]
        self.kp = model.actuator_gainprm[actuators, 0].copy()
        self.friction = model.dof_frictionloss[self.dof] * coulomb

    def torques(
        self,
        q: np.ndarray,
        qd: np.ndarray | None = None,
        qdd: np.ndarray | None = None,
    ) -> np.ndarray:
        """The torques, (n, 6), that move the arm through q at qd and qdd,
        all (n, 6) in SO101_JOINTS' order, zero when not given: MuJoCo's
        inverse dynamics, the links' and rotors' inertia, gravity and the
        damping, without the joint limits and the friction, which are
        constraints."""
        qd = np.zeros_like(q) if qd is None else qd
        qdd = np.zeros_like(q) if qdd is None else qdd
        torques = np.zeros_like(q, dtype=float)
        for row, pose in enumerate(q):
            self.data.qpos[self.qpos] = pose
            self.data.qvel[self.dof] = qd[row]
            self.data.qacc[self.dof] = qdd[row]
            mujoco.mj_inverse(self.model, self.data)
            torques[row] = self.data.qfrc_inverse[self.dof]
        return torques

    def __call__(
        self,
        q: np.ndarray,
        qd: np.ndarray | None = None,
        qdd: np.ndarray | None = None,
        direction: np.ndarray | None = None,
    ) -> np.ndarray:
        """Goals, (n, 6), for the arm to be at q moving at qd and qdd, all
        (n, 6) in SO101_JOINTS' order, each joint having last moved in
        direction, -1, 0 or 1; qd, qdd and direction are zero when not
        given."""
        torque = self.torques(q, qd, qdd)
        if direction is not None:
            torque = torque + self.friction * direction
        return q + torque / self.kp
