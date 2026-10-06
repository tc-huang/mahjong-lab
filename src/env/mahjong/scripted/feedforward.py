"""Servo goals that land the arm where the scripted policy plans it.

The STS3215 is a proportional servo with no integral term: held still, it
stops short of its goal by the joint's load over kp, and it trails a moving
goal by the damping times the speed over kp (README_zh_hant.md, "重力下垂").
The goals add both back, computed on a MuJoCo model of the arm that Newton
builds from the arm's USD, so they hold whatever engine runs the scene.
Coulomb friction and contact loads are left out: their sign does not follow
from the plan. Adapted from v0's ServoFeedforward
(src/env/lightbox/newton/scene.py).
"""

import mujoco
import newton
import numpy as np

from env.mahjong.assets import SO101_JOINTS
from env.mahjong.scripted.kinematics import ArmKinematics


class ServoFeedforward:
    def __init__(self, kinematics: ArmKinematics):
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
        self.model = model
        self.data = mujoco.MjData(model)
        self.qpos = model.jnt_qposadr[joints]
        self.dof = model.jnt_dofadr[joints]
        self.kp = model.actuator_gainprm[actuators, 0].copy()
        self.damping = model.dof_damping[self.dof].copy()
        self._bias = np.zeros(model.nv)

    def gravity(self, q: np.ndarray) -> np.ndarray:
        """The torques, (n, 6), that hold the arm still at q, (n, 6) in
        SO101_JOINTS' order."""
        torques = np.zeros_like(q, dtype=float)
        for row, pose in enumerate(q):
            self.data.qpos[self.qpos] = pose
            self.data.qvel[:] = 0.0
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_rne(self.model, self.data, 0, self._bias)
            torques[row] = self._bias[self.dof]
        return torques

    def __call__(self, q: np.ndarray, qd: np.ndarray | None = None) -> np.ndarray:
        """Goals, (n, 6), for the arm to be at q moving at qd, both (n, 6) in
        SO101_JOINTS' order; qd is zero when not given."""
        torque = self.gravity(q)
        if qd is not None:
            torque = torque + self.damping * qd
        return q + torque / self.kp
