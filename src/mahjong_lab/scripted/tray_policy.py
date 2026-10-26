"""The scripted policy of the tray tasks, which demonstrates them, adapted
from v0's pick_place (archive/v0/src/env/lightbox/newton/pick_place.py) onto the reach
policy's tools.

An episode is planned twice. As it starts: from where the arm starts, a
free move to PICK_HOVER back along the fingers from the target with the
jaws opening, straight in along them to grasp it (scripted.grasp), the
jaws closing, and straight back out. Near the arm the fingers point
straight down; farther out, they lean outward by the least of
scripted.grasp's TILTS that grasps the tile. Once lifted, from where the
tile actually sits in the hand, as the jaws push it against the fixed one:
a free move to PLACE_HOVER above the pocket, the tile's long side along the
pocket's, straight down until it rests on the floor, the jaws opening, and
straight up again.

Each pose is chosen among the IK's solutions, the least lean first, and at
each lean the wrist camera, on the gripper's +y side, up, or facing away
from the pan axis when straight down (v0's policy found it hitting the
shoulder's housing over the tray otherwise), before the other way round;
only those that scripted.grasp.Clear passes and whose straight line holds
and passes too, the nearest in joint space first. Moves switch on time; free moves peak at
the reach policy's speed, straight ones near the tiles average
APPROACH_SPEED. The goals carry the servo feedforward. It runs on the arm's
own Newton and MuJoCo models. Points are in the arm's frame.

A policy made to perturb pushes the arm off its two hovers and back, as the
reach policy pushes its one (scripted.perturbation): over the tile before
the grasp, PICK_PUSHES, and over the pocket before the place,
PLACE_PUSHES. Each step is labeled with the goals the plan would have sent
unpushed: the hover, held for as long as the pushes take. A hover is a still
pose, so its label leads back from wherever a push takes the arm; the moves
between switch on time, and pushed off them, their next goal need not lead
back, so they are not pushed. The pushes draw from a stream of their own,
spawned from the episode's, so a seed plans the same moves either way.

pi0.5 trained on pushed demonstrations held over the tile in closed loop
(experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md): the hover, held
1 to 4 s for the pushes, taught it that the descent comes later, which it
cannot see; the labels froze at the hover while the arm moved out and back;
and every descent began from one exact pose, which it found by its joint
state. A policy made to detour instead goes, on PICK_DETOUR_P of its picks
and PLACE_DETOUR_P of its places, to a pose off the hover, drawn as a push
takes the arm there, and from it in one move back through the hover, never
stopping, and on down; the rest go to the hover as unperturbed. Nothing is
pushed: every step's label is the goal the servos were sent, no pose is
held for longer than the moves need, and from wherever a detour leaves the
arm around the hover, the way down depends on where the tile lies, which
only the cameras show. The detours draw from a stream of their own, as the
pushes do.

A varying policy draws, per pick, how far from the fixed jaw the tile lies
as the jaws open around it (scripted.grasp's TILE_OFF_FIXED_JAW_RANGE), how
high over the tile the descent starts (PICK_HOVER_RANGE) and how fast it
goes (APPROACH_SPEED_RANGE), and never stops between moves: each move
starts while the one before it ends (blend), and the closed jaws lift at
once. Pi0.5 replanning every 10 steps on the arm hovered and held still
where the demonstrations had stopped, the next move's start lying further
off than the steps it ran, every replan alike
(experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md).
The lift keeps PICK_HOVER, and the place its moves; the draws come from a
stream of their own, as the detours' do.

With the arm's base moved, as the tray env's domain randomization moves it,
set_frame gives each environment's base pose, and the pocket and the
scene's colliders are taken from there; with the tray moved, set_tray gives
its pose, and the place lowers the tile into the pocket where it stands,
its long side along the pocket's as the tray is turned from the base.

A policy made to start still holds the arm where the episode starts it for
start_still_steps before the first move: as many as the recording drops at
each episode's start (record.py's --skip-frames), for RTX's antialiasing to
let go of the last episode's tiles, so the dataset's first frame is the arm
at its start, clean, as an evaluation that lets the frames settle
(serve.py's --settle-steps) and the real arm show it, and the move starts
on the next.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from mahjong_lab.layout import Layout
from mahjong_lab.scripted.feedforward import ServoFeedforward
from mahjong_lab.scripted.grasp import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PICK_HOVER,
    PLACE_HOVER,
    TILE_OFF_FIXED_JAW_RANGE,
    TILTS,
    Clear,
    Grasp,
    grasp,
)
from mahjong_lab.scripted.kinematics import FLOAT_TOLERANCE, SEEDS, ArmKinematics
from mahjong_lab.scripted.perturbation import (
    Perturbation,
    PushRanges,
    draw_level_push,
    timeline,
)
from mahjong_lab.scripted.reach_policy import (
    JUMP_RAD,
    PUSH_DRAWS,
    ROLL,
    SPEED_FRACTION,
)
from mahjong_lab.scripted.trajectory import held_direction, min_jerk, steps_for
from mahjong_lab.tasks.common.spec import CONTROL_HZ

APPROACH_SPEED = 0.05
"""v0's [m/s]: the mean speed of a straight move near the tiles."""
CLOSE_S = 0.4
"""v0's: how long the jaws take to close on the tile."""
GRIP_S = 0.2
"""v0's: how long the closed jaws hold still before the lift."""
LIFTED_S = 0.3
"""How long the lifted tile is held still before the place is planned, as
v0's 0.2 s after the lift, rounded up for the tile to stop swinging."""
SETTLE_S = 0.2
"""v0's: how long the tile rests on the pocket's floor before the jaws open."""
RELEASE_S = 0.3
"""v0's: how long the jaws take to open."""
RELEASED_S = 0.3
"""v0's: how long the open jaws hold still before they leave."""
POCKET_RELEASE = 0.13
"""v0's [rad]: how far the jaws open in the pocket. 0.10 left the tile, turned
in the pocket's clearance, wedged between the fingertips, which carried it
out; 0.12 and 0.14 both let go; past about 0.15 the moving jaw would reach
the finger relief's back wall."""
RELEASE_GAP = -0.0015
"""v0's: how far below where the tile sits seated the place aims, so the
servos, which stop short of their goals by up to their friction over kp,
press it onto the floor."""
LINE_STEP = 0.001
"""As the reach policy's descent: the task's tolerances' resolution."""
DISTINCT_RAD = 0.01
"""How far apart two poses' joints have to be [rad] for both lines to be
tried: SEEDS starts land on a few configurations, each many times over, and
where one line fails its near copies fail too, each after solving its points
one by one."""
PICK_PUSHES = PushRanges(
    pushes=(1, 2),
    across_sigma_m=0.008,
    across_max_m=0.025,
    lift_m=(0.0, 0.010),
    roll_sigma_rad=math.radians(3),
    roll_max_rad=math.radians(10),
)
"""Pushes off the hover before the grasp, by how far learned policies
missed in closed loop: pi0.5 brought the grasp point within 15 to 20 mm of
the tile at the median, ACT's failed grasps 10 to 14 mm
(experiments/mahjong/v1_act_tray01_red_zh_hant.md); wrist_roll as the reach
policy's, the joint ACT erred on most."""
PLACE_PUSHES = PushRanges(
    pushes=(0, 1),
    across_sigma_m=0.004,
    across_max_m=0.010,
    lift_m=(0.0, 0.005),
    roll_sigma_rad=math.radians(3),
    roll_max_rad=math.radians(8),
)
"""Pushes off the hover over the pocket, which is 3 to 5 mm wider than the
tile on each side."""
PICK_DETOUR_P = 0.7
"""Of the picks, how many a detouring policy approaches off the hover, by
PICK_PUSHES; the rest go to the hover itself, so the direct way stays the
most common."""
PLACE_DETOUR_P = 0.5
"""Of the places, how many a detouring policy approaches off the hover over
the pocket, by PLACE_PUSHES."""
PICK_HOVER_RANGE = (0.025, 0.055)
"""Of a varying policy: how far back along the fingers from the grasp the
descent starts, drawn per pick, around PICK_HOVER."""
APPROACH_SPEED_RANGE = (0.035, 0.07)
"""Of a varying policy: the descent's mean speed [m/s], drawn per pick,
around APPROACH_SPEED."""
BLEND_FRACTION = 0.3
"""Of a varying policy: how much of the shorter of two moves the next one
starts before the first ends."""


@dataclass
class Moves:
    """Joint-space samples, one per control step, (steps, joints) each."""

    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    phases: tuple[tuple[str, int], ...] = ()
    """Each named part's name and the step it ends before."""

    @staticmethod
    def blend(
        first: "Moves", then: "Moves", fraction: float = BLEND_FRACTION
    ) -> "Moves":
        """first, then then started fraction of the shorter of the two
        before first ends: then's moves, from where it starts, which is
        where first ends, are added onto first's, so the arm does not stop
        between them (minimum-jerk moves superposed). first's last part
        ends where then starts; then's parts keep their lengths."""
        overlap = int(fraction * min(len(first.q), len(then.q)))
        start = len(first.q) - overlap
        n = start + len(then.q)
        q = np.concatenate([first.q, np.repeat(first.q[-1:], n - len(first.q), 0)])
        qd = np.concatenate([first.qd, np.zeros((n - len(first.q), first.q.shape[1]))])
        qdd = np.concatenate(
            [first.qdd, np.zeros((n - len(first.q), first.q.shape[1]))]
        )
        q[start:] += then.q - first.q[-1]
        qd[start:] += then.qd
        qdd[start:] += then.qdd
        phases = tuple((name, min(end, start)) for name, end in first.phases)
        phases += tuple((name, end + start) for name, end in then.phases)
        return Moves(q, qd, qdd, phases)

    @staticmethod
    def join(parts: Sequence[tuple[str | None, "Moves"]]) -> "Moves":
        """parts one after another, each named; a part named None keeps
        its own parts' names."""
        ends = np.cumsum([len(m.q) for _, m in parts])
        phases: list[tuple[str, int]] = []
        for (name, m), end in zip(parts, ends, strict=True):
            if name is None:
                phases += [(p, int(end - len(m.q) + e)) for p, e in m.phases]
            else:
                phases.append((name, int(end)))
        return Moves(
            q=np.concatenate([m.q for _, m in parts]),
            qd=np.concatenate([m.qd for _, m in parts]),
            qdd=np.concatenate([m.qdd for _, m in parts]),
            phases=tuple(phases),
        )


@dataclass
class TrayPlan:
    pick: Moves
    grasp_rotation: np.ndarray
    """(4,): the gripper's rotation at the grasp, (x, y, z, w)."""
    grasp_tilt: float
    """How far the fingers lean from straight down at the grasp [rad]."""
    lifted: np.ndarray
    """(joints,): where the pick leaves the arm, the tile in its hand."""
    place: Moves | None = None
    place_rotation: np.ndarray | None = None
    perturbations: list[Perturbation] = field(default_factory=list)
    """The pushes off the hovers, their starts counted from the pick's."""
    detours: dict[str, np.ndarray] = field(default_factory=dict)
    """Of the hovers detoured, "pick" and "place": (4,), how far off the
    hover the approach went, (3,) [m], and how far wrist_roll turned
    [rad]."""
    grasp_point: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """(3,): the tile's center in the gripper's frame, as the pick plans it."""
    hover: float = PICK_HOVER
    """How far back along the fingers from the grasp the descent starts."""
    approach_speed: float = APPROACH_SPEED
    """The descent's mean speed [m/s]."""

    def phase(self, step: int) -> str:
        """The name of the part of the plan step falls in."""
        moves = [self.pick] + ([self.place] if self.place is not None else [])
        for m in moves:
            for name, end in m.phases:
                if step < end:
                    return name
            step -= len(m.q)
        return "after"

    def at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the arm is to be at the end of step, how fast it moves and
        speeds up; still at the last pose planned after the moves."""
        moves = [self.pick] + ([self.place] if self.place is not None else [])
        for m in moves:
            if step < len(m.q):
                return m.q[step], m.qd[step], m.qdd[step]
            step -= len(m.q)
        last = moves[-1].q[-1]
        return last, np.zeros_like(last), np.zeros_like(last)

    def pushed_at(self, step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """As at, but where a push takes the arm while one is under way."""
        for p in self.perturbations:
            if p.start <= step < p.end:
                i = step - p.start
                return p.q[i], p.qd[i], p.qdd[i]
        return self.at(step)


def distinct(q: np.ndarray, index: np.ndarray) -> list[int]:
    """Of poses q, (n, joints), the index of each that is DISTINCT_RAD or
    more from every one before it, in order."""
    kept: list[int] = []
    for i in range(len(q)):
        if all(np.abs(q[i] - q[j]).max() >= DISTINCT_RAD for j in kept):
            kept.append(i)
    return [int(index[i]) for i in kept]


def hold(q: np.ndarray, seconds: float, gripper: float | None = None) -> Moves:
    """q held for seconds, the gripper moving to gripper on a minimum-jerk
    profile if given."""
    steps = max(1, round(seconds * CONTROL_HZ))
    path = np.repeat(q[None], 2, axis=0)
    if gripper is not None:
        path[1, -1] = gripper
    return Moves(*min_jerk(path, steps, CONTROL_HZ))


def push_path(
    kinematics: ArmKinematics,
    clear: Clear,
    point: np.ndarray,
    q: np.ndarray,
    at: np.ndarray,
    tilt: float,
    across: np.ndarray,
    offset: np.ndarray,
    roll: float,
) -> np.ndarray | None:
    """Poses, (points, joints), from q, which puts point at at, (3,), moving
    it straight by offset, (3,), every LINE_STEP, the fingers leaning tilt as
    at the hover, the jaws across across, (3,), and wrist_roll turning by
    roll on the way, the jaws as in q; None if a pose fails, leaves the
    limits, turns a joint more than JUMP_RAD from its neighbor, is not clear
    or puts any collider below the tip lower than q does. The lean, not the
    hover's whole rotation, is kept: a five-joint arm leans only in its own
    vertical plane, which turns as the point moves sideways. Shared with the
    stand policy, whose first pick detours as the tray policy's does."""
    k = kinematics
    n = max(2, math.ceil(round(np.linalg.norm(offset) / LINE_STEP, 6)) + 1)
    targets = at + np.linspace(0.0, 1.0, n)[:, None] * offset
    starts = np.tile(q, (n, 1)).astype(np.float32)
    path = None
    for flip in (False, True):
        solved, _, ok = k.solve_tilted(
            point, targets, np.full(n, tilt), np.tile(across, (n, 1)), starts, flip
        )
        solved = solved.astype(np.float64)
        steps = np.abs(np.diff(np.concatenate([q[None], solved]), axis=0))
        if ok.all() and steps[:, :-1].max() <= JUMP_RAD:
            path = solved
            break
    if path is None:
        return None
    path[0] = q
    path[:, -1] = q[-1]
    path[:, ROLL] += roll * np.linspace(0.0, 1.0, len(path))
    _, lowest = k.forward(np.concatenate([q[None], path]))
    within = np.all(
        (path >= k.lower - FLOAT_TOLERANCE) & (path <= k.upper + FLOAT_TOLERANCE)
    )
    if within and lowest[1:].min() >= lowest[0] - FLOAT_TOLERANCE:
        return path if clear(path).all() else None
    return None


def detour(
    kinematics: ArmKinematics,
    clear: Clear,
    rng: np.random.Generator,
    chance: float,
    ranges: PushRanges,
    point: np.ndarray,
    q: np.ndarray,
    at: np.ndarray,
    tilt: float,
    across: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """With probability chance, the poses, (points, joints), from the hover
    q, which puts point at at, (3,), out to where a push drawn by ranges
    takes it, the fingers leaning tilt with the jaws across across, and the
    push's offset and roll, (4,); None if not, or if no draw's line holds
    after PUSH_DRAWS."""
    if rng.random() >= chance:
        return None
    for _ in range(PUSH_DRAWS):
        push = draw_level_push(rng, ranges)
        path = push_path(
            kinematics, clear, point, q, at, tilt, across, push.offset, push.roll
        )
        if path is not None:
            return path, np.r_[push.offset, push.roll]
    return None


class TrayPolicy:
    def __init__(
        self,
        layout: Layout,
        num_envs: int,
        coulomb: bool,
        perturb: bool = False,
        detour: bool = False,
        vary: bool = False,
        start_still_steps: int = 0,
    ):
        """coulomb: whether the engine running the scene has the servo's
        Coulomb friction, as Newton has and PhysX has not. perturb: whether
        to push the arm off its hovers and back. detour: whether to approach
        the hovers off them at times and come back through them. vary:
        whether to draw each pick's grasp, hover and speed and blend the
        moves. start_still_steps: how long to hold the arm still where it
        starts before the first move."""
        if perturb and detour:
            raise ValueError("a policy either pushes or detours")
        if perturb and vary:
            raise ValueError("a pushing policy holds its hovers; it cannot vary")
        self.perturb = perturb
        self.detours = detour
        self.vary = vary
        self.start_still_steps = start_still_steps
        self.layout = layout
        self.kinematics = ArmKinematics(layout, batch=SEEDS)
        self.hold: Grasp = grasp(layout, self.kinematics)
        self.feedforward = ServoFeedforward(self.kinematics, coulomb)
        self.peak_speed = SPEED_FRACTION * layout.arm_servo.max_velocity
        tray = layout.tray
        self.seated_nominal = (
            np.array(tray.pose.pos)
            - np.array(layout.arm.pos)
            + [0.0, 0.0, tray.seated_tile_center_z + RELEASE_GAP]
        )
        self.seated = self.seated_nominal.copy()
        self.clear = Clear(layout, self.kinematics)
        self.frames: list[tuple[np.ndarray, np.ndarray]] = [
            (np.eye(3), np.zeros(3)) for _ in range(num_envs)
        ]
        """Each environment's arm base, turned about +z and shifted from
        where layout.json puts it (set_frame)."""
        self.trays: list[tuple[float, np.ndarray]] = [
            (0.0, np.zeros(3)) for _ in range(num_envs)
        ]
        """Each environment's tray, turned about +z [rad] and shifted from
        where layout.json puts it (set_tray)."""
        self.pocket_yaw = 0.0
        """The pocket's long axis, the tray's x, from the arm frame's x."""
        self.plans: list[TrayPlan | None] = [None] * num_envs
        self.rngs: list[np.random.Generator | None] = [None] * num_envs
        """Each environment's episode's stream, the place drawing after the
        pick."""
        self.push_rngs: list[np.random.Generator | None] = [None] * num_envs
        self.steps = np.zeros(num_envs, dtype=int)
        self.direction = np.zeros((num_envs, len(self.kinematics.lower)))
        self.pushed_direction = np.zeros_like(self.direction)

    def set_frame(self, env_index: int, turn: np.ndarray, shift: np.ndarray) -> None:
        """env_index's arm base turned by turn, (3, 3) about +z, and shifted
        by shift, (3,), from where layout.json puts it; plans made for it
        after this take the scene from there."""
        self.frames[env_index] = (turn, shift)

    def set_tray(self, env_index: int, yaw: float, shift: np.ndarray) -> None:
        """env_index's tray turned yaw [rad] about +z and shifted by shift,
        (3,), from where layout.json puts it; places planned for it after
        this lower the tile there."""
        self.trays[env_index] = (yaw, shift)

    def use_frame(self, env_index: int) -> None:
        """Take the pocket and the scene's colliders as env_index's arm base
        sees them."""
        turn, shift = self.frames[env_index]
        tray_yaw, tray_shift = self.trays[env_index]
        self.clear.set_frame(turn, shift)
        # The seated tile's center lies straight above the tray's underside
        # center, so the tray's turn leaves it where the shift puts it.
        self.seated = turn.T @ (self.seated_nominal + tray_shift - shift)
        self.pocket_yaw = tray_yaw - math.atan2(turn[1, 0], turn[0, 0])

    def poses(
        self,
        point: np.ndarray,
        target: np.ndarray,
        tilt: float,
        across: np.ndarray,
        flip: bool,
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Poses, (n, joints), putting point, in the gripper's frame, at
        target, (3,), turned as kinematics.tilted turns it for tilt, across,
        (3,), and flip, that Clear passes, and their rotations, (n, 4);
        solved from SEEDS starts, start first."""
        k = self.kinematics
        starts = k.random_starts(rng, SEEDS)
        starts[0, :-1] = start[:-1]
        q, rotations, ok = k.solve_tilted(
            point,
            np.tile(target, (SEEDS, 1)),
            np.full(SEEDS, tilt),
            np.tile(across, (SEEDS, 1)),
            starts,
            flip=flip,
        )
        ok &= self.clear(q)
        return q[ok], rotations[ok]

    def line(
        self,
        point: np.ndarray,
        q: np.ndarray,
        bottom: np.ndarray,
        offset: np.ndarray,
        rotation: np.ndarray,
    ) -> np.ndarray | None:
        """Poses, (points, joints), from q, which puts point at bottom, along
        the straight line to bottom + offset, (3,), every LINE_STEP, the
        gripper turned to rotation, (4,), all of them clear; None if a point
        fails. All at once from q, else, if a joint turns more than JUMP_RAD
        between neighbors, point by point."""
        k = self.kinematics
        n = max(2, math.ceil(round(np.linalg.norm(offset) / LINE_STEP, 6)) + 1)
        targets = bottom + np.linspace(0.0, 1.0, n)[:, None] * offset
        rotations = np.tile(rotation, (n, 1))
        if n <= SEEDS:
            path = k.solve_pose(
                point,
                np.concatenate([targets, np.repeat(targets[-1:], SEEDS - n, 0)]),
                np.tile(rotation, (SEEDS, 1)),
                np.tile(q, (SEEDS, 1)).astype(np.float32),
            )[:n]
            path[0] = q
            if (
                k.check_pose(point, targets, rotations, path).all()
                and np.abs(np.diff(path, axis=0)).max() <= JUMP_RAD
                and self.clear(path).all()
            ):
                return path
        path = np.zeros((n, len(q)), dtype=np.float32)
        path[0] = q
        for i in range(1, n):
            path[i] = k.solve_pose(
                point, targets[i : i + 1], rotations[i : i + 1], path[i - 1 : i]
            )[0]
            ok = k.check_pose(
                point, targets[i : i + 1], rotations[i : i + 1], path[i : i + 1]
            )[0] and bool(self.clear(path[i : i + 1])[0])
            if not ok:
                return None
        return path

    def choose(
        self,
        point: np.ndarray,
        bottom: np.ndarray,
        options: list[tuple[float, np.ndarray, bool, float]],
        start: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        """The lean, the gripper's rotation and the line, (points, joints),
        from bottom: the first of options, each a lean, the tile's x, (3,), a
        flip, and how far the line runs back along the fingers, with a pose
        whose line holds, the nearest in joint space first."""
        for tilt, across, flip, length in options:
            q, rotations = self.poses(point, bottom, tilt, across, flip, start, rng)
            order = np.argsort(np.linalg.norm(q[:, :-1] - start[:-1], axis=1))
            for i in distinct(q[order, :-1], order):
                fingers = -Rotation.from_quat(rotations[i]).apply([0.0, 0.0, 1.0])
                path = self.line(point, q[i], bottom, -length * fingers, rotations[i])
                if path is not None:
                    return tilt, rotations[i], path
        raise RuntimeError(f"no line backs out from {np.round(bottom, 4)}")

    def free(self, start: np.ndarray, goal: np.ndarray, gripper: float) -> Moves:
        """A straight move in joint space, the gripper turning to gripper on
        the same profile."""
        path = np.stack([start, goal])
        path[1, -1] = gripper
        return Moves(
            *min_jerk(path, steps_for(path, self.peak_speed, CONTROL_HZ), CONTROL_HZ)
        )

    def straight(
        self, path: np.ndarray, gripper: float, speed: float = APPROACH_SPEED
    ) -> Moves:
        """Along path, a straight line, its gripper held at gripper, no
        joint faster than the free moves and speed on average."""
        path = path.copy()
        path[:, -1] = gripper
        steps = max(
            steps_for(path, self.peak_speed, CONTROL_HZ),
            math.ceil(LINE_STEP * (len(path) - 1) / speed * CONTROL_HZ),
        )
        return Moves(*min_jerk(path, steps, CONTROL_HZ))

    def push_path(
        self,
        point: np.ndarray,
        q: np.ndarray,
        at: np.ndarray,
        tilt: float,
        across: np.ndarray,
        offset: np.ndarray,
        roll: float,
    ) -> np.ndarray | None:
        """The module's push_path on this policy's arm and colliders."""
        return push_path(
            self.kinematics, self.clear, point, q, at, tilt, across, offset, roll
        )

    def pushes(
        self,
        rng: np.random.Generator,
        ranges: PushRanges,
        point: np.ndarray,
        q: np.ndarray,
        at: np.ndarray,
        tilt: float,
        across: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The goals, (steps, joints) each, of pushes drawn by ranges off
        the hover q, which puts point at at, (3,), the fingers leaning tilt
        with the jaws across across; each push is drawn until its line
        holds, or left out after PUSH_DRAWS draws."""
        drawn, paths = [], []
        for _ in range(rng.integers(ranges.pushes[0], ranges.pushes[1] + 1)):
            for _ in range(PUSH_DRAWS):
                push = draw_level_push(rng, ranges)
                path = self.push_path(
                    point, q, at, tilt, across, push.offset, push.roll
                )
                if path is not None:
                    drawn.append(push)
                    paths.append(path)
                    break
        return timeline(drawn, paths, q, self.peak_speed, CONTROL_HZ)

    def detour(
        self,
        rng: np.random.Generator,
        chance: float,
        ranges: PushRanges,
        point: np.ndarray,
        q: np.ndarray,
        at: np.ndarray,
        tilt: float,
        across: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """The module's detour on this policy's arm and colliders."""
        return detour(
            self.kinematics, self.clear, rng, chance, ranges, point, q, at, tilt, across
        )

    def reset(
        self,
        env_index: int,
        rng: np.random.Generator,
        start: np.ndarray,
        center: np.ndarray,
        tile_yaw: float,
    ) -> TrayPlan:
        """Plan the pick of a tile whose center is at center, (3,), turned
        tile_yaw about +z, from the arm's joint positions start."""
        self.use_frame(env_index)
        across = np.array([math.cos(tile_yaw), math.sin(tile_yaw), 0.0])
        point, hover, speed = self.hold.point, PICK_HOVER, APPROACH_SPEED
        if self.vary:
            draws = rng.spawn(1)[0]
            off = draws.uniform(*TILE_OFF_FIXED_JAW_RANGE)
            point = grasp(self.layout, self.kinematics, off).point
            hover = draws.uniform(*PICK_HOVER_RANGE)
            speed = draws.uniform(*APPROACH_SPEED_RANGE)
        # The line runs back far enough for the lift, a whole number of
        # LINE_STEPs so the lift ends at PICK_HOVER; the descent takes the
        # part of it below the hover, which falls on a step.
        length = math.ceil(round(max(hover, PICK_HOVER) / LINE_STEP, 6)) * LINE_STEP
        tilt, rotation, up = self.choose(
            point,
            center,
            [(t, across, flip, length) for t in TILTS for flip in (False, True)],
            start,
            rng,
        )
        spacing = length / (len(up) - 1)
        up_to_hover = up[: round(hover / spacing) + 1]
        hover = (len(up_to_hover) - 1) * spacing
        up = up[: round(PICK_HOVER / spacing) + 1]
        down = up_to_hover[::-1].copy()
        down[:, -1] = GRIPPER_OPEN
        closed = down[-1].copy()
        closed[-1] = GRIPPER_CLOSED
        goal, descent = down[0], down
        detours: dict[str, np.ndarray] = {}
        if self.detours:
            detour_rng = rng.spawn(1)[0]
            self.push_rngs[env_index] = detour_rng
            fingers = -Rotation.from_quat(rotation).apply([0.0, 0.0, 1.0])
            out = self.detour(
                detour_rng,
                PICK_DETOUR_P,
                PICK_PUSHES,
                point,
                down[0],
                center - hover * fingers,
                tilt,
                across,
            )
            if out is not None:
                path, detours["pick"] = out
                # Back through the hover and on down in one move: the way
                # out reversed, then the descent.
                goal, descent = path[-1], np.concatenate([path[::-1], down[1:]])
        approach = self.free(start, goal, GRIPPER_OPEN)
        still: list[tuple[str, Moves]] = []
        if self.start_still_steps:
            still = [("start", hold(start, self.start_still_steps / CONTROL_HZ))]
        hovering: list[tuple[str, Moves]] = []
        perturbations = []
        if self.perturb:
            push_rng = rng.spawn(1)[0]
            self.push_rngs[env_index] = push_rng
            fingers = -Rotation.from_quat(rotation).apply([0.0, 0.0, 1.0])
            pushed = self.pushes(
                push_rng,
                PICK_PUSHES,
                self.hold.point,
                down[0],
                center - PICK_HOVER * fingers,
                tilt,
                across,
            )
            if len(pushed[0]):
                hovering = [("hover", hold(down[0], len(pushed[0]) / CONTROL_HZ))]
                perturbations.append(
                    Perturbation(self.start_still_steps + len(approach.q), *pushed)
                )
        descend = self.straight(descent, GRIPPER_OPEN, speed)
        if self.vary:
            pick = Moves.join(
                [
                    *still,
                    (
                        None,
                        Moves.blend(
                            Moves.join([("approach", approach)]),
                            Moves.join([("descend", descend)]),
                        ),
                    ),
                    ("close", hold(down[-1], CLOSE_S, GRIPPER_CLOSED)),
                    ("lift", self.straight(up, GRIPPER_CLOSED)),
                    ("lifted", hold(np.r_[up[-1, :-1], GRIPPER_CLOSED], LIFTED_S)),
                ]
            )
        else:
            pick = Moves.join(
                [
                    *still,
                    ("approach", approach),
                    *hovering,
                    ("descend", descend),
                    ("close", hold(down[-1], CLOSE_S, GRIPPER_CLOSED)),
                    ("grip", hold(closed, GRIP_S)),
                    ("lift", self.straight(up, GRIPPER_CLOSED)),
                    ("lifted", hold(np.r_[up[-1, :-1], GRIPPER_CLOSED], LIFTED_S)),
                ]
            )
        plan = TrayPlan(
            pick=pick,
            grasp_rotation=rotation,
            grasp_tilt=float(tilt),
            lifted=pick.q[-1].copy(),
            perturbations=perturbations,
            detours=detours,
            grasp_point=point,
            hover=hover,
            approach_speed=speed,
        )
        self.plans[env_index] = plan
        self.rngs[env_index] = rng
        self.steps[env_index] = 0
        self.direction[env_index] = 0
        self.pushed_direction[env_index] = 0
        return plan

    def lifted(self, env_index: int) -> bool:
        """Whether env_index has lifted its tile and waits for its place."""
        plan = self.plans[env_index]
        return (
            plan is not None
            and plan.place is None
            and self.steps[env_index] >= len(plan.pick.q)
        )

    def place(
        self, env_index: int, in_hand: np.ndarray, in_hand_yaw: float
    ) -> TrayPlan:
        """Plan the place of the tile env_index holds, its center at
        in_hand, (3,) in the gripper's frame, turned in_hand_yaw from the
        gripper's x about the gripper's z."""
        plan, rng = self.plans[env_index], self.rngs[env_index]
        assert plan is not None and rng is not None
        self.use_frame(env_index)
        # The tile's long side, its y, along the pocket's long axis, the
        # tray's x: the tile's x at a quarter turn, either way. Fingers down,
        # the gripper's z is up, so yaws add.
        yaw = self.pocket_yaw + math.pi / 2 - in_hand_yaw
        across = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        _, rotation, up = self.choose(
            in_hand,
            self.seated,
            [(0.0, across, flip, PLACE_HOVER) for flip in (False, True)],
            plan.lifted,
            rng,
        )
        down = up[::-1].copy()
        down[:, -1] = GRIPPER_CLOSED
        opened = down[-1].copy()
        opened[-1] = POCKET_RELEASE
        goal, lowering = down[0], down
        push_rng = self.push_rngs[env_index]
        if self.detours and push_rng is not None:
            out = self.detour(
                push_rng,
                PLACE_DETOUR_P,
                PLACE_PUSHES,
                in_hand,
                down[0],
                self.seated + PLACE_HOVER * np.array([0.0, 0.0, 1.0]),
                0.0,
                across,
            )
            if out is not None:
                path, plan.detours["place"] = out
                goal, lowering = path[-1], np.concatenate([path[::-1], down[1:]])
        transfer = self.free(plan.lifted, goal, GRIPPER_CLOSED)
        hovering: list[tuple[str | None, Moves]] = []
        if self.perturb and push_rng is not None:
            pushed = self.pushes(
                push_rng,
                PLACE_PUSHES,
                in_hand,
                down[0],
                self.seated + PLACE_HOVER * np.array([0.0, 0.0, 1.0]),
                0.0,
                across,
            )
            if len(pushed[0]):
                hovering = [("place_hover", hold(down[0], len(pushed[0]) / CONTROL_HZ))]
                start = len(plan.pick.q) + len(transfer.q)
                plan.perturbations.append(Perturbation(start, *pushed))
        lower = self.straight(lowering, GRIPPER_CLOSED)
        if self.vary:
            transfer = Moves.blend(
                Moves.join([("transfer", transfer)]), Moves.join([("lower", lower)])
            )
            moving: list[tuple[str | None, Moves]] = [(None, transfer)]
        else:
            moving = [("transfer", transfer), *hovering, ("lower", lower)]
        plan.place = Moves.join(
            [
                *moving,
                ("settle", hold(down[-1], SETTLE_S)),
                ("release", hold(down[-1], RELEASE_S, POCKET_RELEASE)),
                ("released", hold(opened, RELEASED_S)),
                ("retreat", self.straight(up, POCKET_RELEASE)),
            ]
        )
        plan.place_rotation = rotation
        return plan

    def select_action(self) -> np.ndarray:
        """Every environment's servo goals for this control step, (envs,
        joints): the demonstration's own, which label the step; an
        environment waiting for its place holds its lift. pushed gives what
        the servos are sent."""
        n, joints = self.direction.shape
        planned = np.zeros((3, n, joints))
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            planned[:, env] = plan.at(self.steps[env])
        self.direction = held_direction(planned[1], self.direction)
        self.steps += 1
        q, qd, qdd = planned
        return self.feedforward(q, qd, qdd, direction=self.direction)

    def pushed(self) -> np.ndarray:
        """The servo goals, (envs, joints), to send for the step
        select_action has just given: a push's while one is under way.
        When the policy perturbs, they follow the pushes' own direction of
        motion, so they may differ from the step's goals after a push and
        are to be asked for every step; else they are the step's goals."""
        n, joints = self.direction.shape
        taken = np.zeros((3, n, joints))
        for env, plan in enumerate(self.plans):
            if plan is None:
                raise RuntimeError(f"environment {env} has no plan")
            taken[:, env] = plan.pushed_at(self.steps[env] - 1)
        q, qd, qdd = taken
        if not self.perturb:
            return self.feedforward(q, qd, qdd, direction=self.direction)
        self.pushed_direction = held_direction(qd, self.pushed_direction)
        return self.feedforward(q, qd, qdd, direction=self.pushed_direction)
