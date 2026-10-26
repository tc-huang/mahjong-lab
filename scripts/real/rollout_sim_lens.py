# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "lerobot[dataset,feetech,pi]==0.6.1",
#     "pyarrow==25.0.1",
#     "usd-core==26.8",
# ]
# ///
"""Run lerobot-rollout with each camera's frames remapped into the simulated lens.

The policies are trained on frames from the simulator's cameras: pinholes
without distortion, their principal point at the image's centre. A real
webcam has both, so the same scene lands elsewhere in its frame; the wrist
webcam's principal point sits about 54 and 26 px off centre. This runs
lerobot-rollout as it is, with every argument it takes, but hands the robot's
observation to a processor that remaps each named camera's frame through its
intrinsics (scripts/real/calibrate_camera.py) into its simulated lens, as
scripts/real/compare_camera.py does, before the policy sees it or the dataset
records it.

Name each camera with --lens NAME=INTRINSICS, its key in --robot.cameras; add
,rotate180 when that camera's config turns its frames upside down (rotation:
180), as the intrinsics are measured on unrotated frames. --lens NAME=raw
passes that camera's frames on as the camera gives them, to try a policy on
the real lens; the remap leaves black where the real lens sees nothing of
the simulated lens's view (on the wrist webcam about 55 px on the left and
29 px at the bottom), which raw frames do not have. A camera without --lens,
or a --lens without a camera, stops the run, so no camera goes unremapped
unless it is named raw.

It also replaces how the rollout returns the arm to where it started, between
episodes and at the end. LeRobot ramps there over a fixed time, 1 s between
episodes, and stops; with --robot.max_relative_target each goal is cut short
of the present position, so the arm can end tens of degrees away and the next
episode starts from elsewhere. This ramps at RETURN_DEG_PER_S and then holds
the start until every joint is within RETURN_TOLERANCE or RETURN_TIMEOUT_S
passes.

With --sim-start, the arm starts every episode where the simulated ones do
(SO101_REST_DEG). A policy trained only on episodes starting there may read
its first frame by the state alone: pi0.5 with a pose a fraction of a degree
off ignored its cameras and instruction. So, before the first episode and in
place of the return above, the arm is brought to that pose and nudged, as
hold_pose.py does, until every joint reads a value pi0.5 tokenizes as the
pose's own (StartPose); and each episode's first frame then reports the pose
itself when the arm reads within --snap-within (0.5) of it (StartSnapStep).

Use --inference.type=sync with the policy's evaluation n_action_steps (10 for
the mahjong pi0.5 checkpoints), or --inference.type=rtc. As LeRobot ships
it, RTC skips as many actions at a chunk's start as the inference took
steps, assuming the arm ran the previous chunk meanwhile; at an episode's
first chunk it stood still, and the first inference on MPS takes about 16
steps, so the arm leapt to the chunk's 16th action. With rtc this patches
that and the rest of patch_rtc's list. RTC's prefix guidance pulls each new
chunk toward what is left of the last one, so a step the last chunk planned
some way ahead, such as the descent onto a tile that a sync replan every 10
steps keeps putting off, is not planned anew each time: set
--inference.rtc.execution_horizon past it (e.g. 30) and
--inference.queue_threshold to replan about every 10 steps (e.g. 40).

Usage:
    uv run scripts/real/rollout_sim_lens.py \\
        --lens front_cam=experiments/mahjong/results/camera_calib/side_cam/intrinsics.json \\
        --lens gripper_cam=experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json,rotate180 \\
        --inference.type=sync --policy.n_action_steps=10 \\
        --strategy.type=base --policy.path=<checkpoint> ... (lerobot-rollout's)
"""

import functools
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import cv2
import numpy as np
import torch
from calibrate_camera import HEIGHT, WIDTH
from compare_camera import KEYS, ROOT, lens_matrix, rotated_180
from huggingface_hub import snapshot_download
from lerobot.policies.rtc import ActionQueue, LatencyTracker
from lerobot.processor import RobotProcessorPipeline
from lerobot.processor.converters import (
    observation_to_transition,
    transition_to_observation,
)
from lerobot.processor.pipeline import ObservationProcessorStep
from lerobot.rollout.inference import rtc as rtc_inference
from lerobot.rollout.inference.rtc import RTCInferenceEngine
from lerobot.rollout.inference.sync import SyncInferenceEngine
from lerobot.rollout.strategies.core import RolloutStrategy
from lerobot.scripts import lerobot_rollout
from safetensors.numpy import load_file

sys.path.insert(0, str(ROOT / "src"))
from data.lerobot_format import to_lerobot_units
from mahjong_lab.assets import SO101_JOINTS, SO101_REST_DEG
from models import split_camera  # noqa: F401  (registers its step)

RETURN_DEG_PER_S = 30.0
"""Joint units per second: degrees, and the gripper's 0 to 100."""
RETURN_TOLERANCE = 2.0
RETURN_TIMEOUT_S = 6.0
GRIPPER = "gripper.pos"
RELEASE_GRIPPER = 27.0
"""How far the jaws open to let a tile go: as far as the tray policy opens
them before a grasp, about 27 on the gripper's 0 to 100."""
RELEASE_WAIT_S = 0.3
# hold_pose.py's settling: each step moves the goal by GAIN times the error,
# at most MAX_OFFSET from the target.
SETTLE_GAIN = 0.1
SETTLE_MAX_OFFSET = 5.0
SETTLE_TIMEOUT_S = 8.0
GRIPPER_RANGE_DEG = (-10.0, 100.0)
logger = logging.getLogger(__name__)


@dataclass
class Options:
    lenses: dict[str, tuple[Path, bool] | None] = field(default_factory=dict)
    """Each camera's intrinsics and rotate180, or None for raw."""
    sim_start: bool = False
    snap_within: float = 0.5


def parse_args(argv: list[str]) -> tuple[Options, list[str]]:
    """This script's own arguments, and the rest for lerobot-rollout."""
    options, rest = Options(), []
    args = iter(argv)
    for arg in args:
        name, _, value = arg.partition("=")
        if name == "--lens":
            value = value or next(args)
            camera, _, spec = value.partition("=")
            path, _, flag = spec.partition(",")
            if not camera or not path or flag not in ("", "rotate180"):
                raise SystemExit(
                    f"--lens {value}: want NAME=INTRINSICS[,rotate180] or NAME=raw"
                )
            if path == "raw" and flag:
                raise SystemExit(f"--lens {value}: raw frames are not remapped")
            options.lenses[camera] = (
                None if path == "raw" else (Path(path), flag == "rotate180")
            )
        elif name == "--sim-start":
            options.sim_start = True
        elif name == "--snap-within":
            options.snap_within = float(value or next(args))
        else:
            rest.append(arg)
    if not options.lenses:
        raise SystemExit(
            "name each camera with --lens NAME=INTRINSICS[,rotate180] or NAME=raw"
        )
    return options, rest


def rollout_arg(rest: list[str], name: str) -> str | None:
    """The value of lerobot-rollout's option name in rest, given as
    name=VALUE or name VALUE; None without it."""
    for i, arg in enumerate(rest):
        key, eq, value = arg.partition("=")
        if key == name:
            return value if eq else rest[i + 1]
    return None


def checkpoint_dir(rest: list[str]) -> Path:
    """The local directory of --policy.path, downloading a Hub id if needed."""
    value = rollout_arg(rest, "--policy.path")
    if value is None:
        raise SystemExit("--sim-start needs --policy.path")
    if Path(value).is_dir():
        return Path(value)
    return Path(snapshot_download(value))


def lens_maps(intrinsics: Path, camera: str, rotate180: bool):
    """cv2.remap's maps from the real lens to camera's simulated lens."""
    calib = json.loads(intrinsics.read_text())
    if calib["image_size"] != [WIDTH, HEIGHT]:
        raise SystemExit(f"{intrinsics} is for {calib['image_size']}")
    K_real, dist = np.array(calib["camera_matrix"]), np.array(calib["dist_coeffs"])
    if rotate180:
        K_real, dist = rotated_180(K_real, dist)
    if camera not in KEYS:
        raise SystemExit(f"no simulated lens for {camera}; have {', '.join(KEYS)}")
    K_sim = lens_matrix(camera)
    print(
        f"{camera}: principal point ({K_real[0, 2]:.0f}, {K_real[1, 2]:.0f}) px -> "
        f"({K_sim[0, 2]:.0f}, {K_sim[1, 2]:.0f}), fy {K_real[1, 1]:.0f} -> "
        f"{K_sim[1, 1]:.0f}, k1 {dist[0]:.3f} -> 0"
    )
    return cv2.initUndistortRectifyMap(
        K_real, dist, None, K_sim, (WIDTH, HEIGHT), cv2.CV_16SC2
    )


@dataclass
class SimLensProcessorStep(ObservationProcessorStep):
    """Remaps each camera in maps through its maps, passes a camera whose maps
    are None as read, and refuses frames of a camera not in maps, which would
    reach the policy unmapped."""

    maps: dict[str, tuple[np.ndarray, np.ndarray] | None] = field(default_factory=dict)

    def observation(self, observation):
        frames = {k for k, v in observation.items() if getattr(v, "ndim", 0) == 3}
        if frames != set(self.maps):
            raise ValueError(
                f"cameras {sorted(frames)} but --lens for {sorted(self.maps)}"
            )
        for name, maps in self.maps.items():
            if maps is None:
                continue
            map1, map2 = maps
            frame = observation[name]
            if frame.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError(f"{name} gives {frame.shape[1]} x {frame.shape[0]}")
            observation[name] = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
        return observation

    def transform_features(self, features):
        return features


def ramp(robot, target: dict, fps: int) -> None:
    """Goals from the present position to target at RETURN_DEG_PER_S."""
    observation = robot.get_observation()
    start = {k: observation[k] for k in target}
    span = max(abs(target[k] - start[k]) for k in target)
    steps = max(1, math.ceil(span / RETURN_DEG_PER_S * fps))
    for i in range(1, steps + 1):
        robot.send_action(
            {k: start[k] + (target[k] - start[k]) * i / steps for k in target}
        )
        time.sleep(1 / fps)


def let_go(robot, fps: int) -> None:
    """Open the jaws, the arm held where it is, and wait for whatever they
    held to drop, before the arm moves back. Ramping the jaws to the start's
    goal with a tile still between them squeezed it until the gripper's
    servo cut out with an overload error (2026-10-14)."""
    observation = robot.get_observation()
    if observation[GRIPPER] >= RELEASE_GRIPPER:
        return
    held = {k: v for k, v in observation.items() if k.endswith(".pos")}
    ramp(robot, {**held, GRIPPER: RELEASE_GRIPPER}, fps)
    time.sleep(RELEASE_WAIT_S)


def return_to_initial_position(hw, duration_s: float = 3.0, fps: int = 50) -> None:
    """In place of RolloutStrategy._return_to_initial_position: ramp to the
    start at RETURN_DEG_PER_S, whatever duration_s it is called with, then
    send the start until every joint is within RETURN_TOLERANCE of it."""
    robot, target = hw.robot_wrapper, hw.initial_position
    try:
        let_go(robot, fps)
        ramp(robot, target, fps)
        off, deadline = math.inf, time.monotonic() + RETURN_TIMEOUT_S
        while time.monotonic() < deadline:
            observation = robot.get_observation()
            off = max(abs(target[k] - observation[k]) for k in target)
            if off <= RETURN_TOLERANCE:
                return
            robot.send_action(dict(target))
            time.sleep(1 / fps)
        logger.warning("the arm stopped %.1f short of where it started", off)
    except (OSError, RuntimeError, KeyError) as e:
        logger.warning("Could not return to initial position: %s", e)


class StartPose:
    """The pose every simulated episode starts from, and how near the real
    arm must stand to it for pi0.5 to read the same state.

    pi0.5 writes the state into its prompt as tokens: its normalizer maps
    each joint through the training data's q01 and q99 to [-1, 1], and 256
    bins discretize that, bin 255 running on above 1 and anything below -1
    falling out to -1 (Pi05PrepareStateTokenizerProcessorStep). Every
    simulated episode starts at exactly SO101_REST_DEG, and a pose a bin away
    leaves the policy ignoring its cameras and instruction, so each joint
    has a window of values that tokenize like the start pose."""

    def __init__(self, checkpoint: Path):
        q = np.radians([SO101_REST_DEG[j] for j in SO101_JOINTS])
        units = to_lerobot_units(q, np.radians(GRIPPER_RANGE_DEG))
        self.pose = {f"{j}.pos": float(v) for j, v in zip(SO101_JOINTS, units)}
        (stats_file,) = checkpoint.glob(
            "policy_preprocessor_step_*_normalizer_processor.safetensors"
        )
        stats = load_file(stats_file)
        q01, q99 = stats["observation.state.q01"], stats["observation.state.q99"]
        edges = np.linspace(-1, 1, 257)
        self.windows, self.targets = {}, {}
        for i, (key, value) in enumerate(self.pose.items()):
            scale = (q99[i] - q01[i]) / 2
            normalized = (value - q01[i]) / scale - 1
            b = int(np.digitize(normalized, edges[:-1]) - 1)
            if b < 0:
                # Every value below q01 falls in the same bin, -1: a policy
                # whose training data dropped each episode's first frames,
                # where the arm stands at the start pose, has its start
                # below the range, as the tray detour checkpoints have
                # shoulder_lift; the window is all of it, the goal the pose.
                self.windows[key] = (-math.inf, float(q01[i]))
                self.targets[key] = value
                continue
            low = q01[i] + (edges[b] + 1) * scale
            high = q01[i] + (edges[b + 1] + 1) * scale if b < 255 else math.inf
            self.windows[key] = (float(low), float(high))
            # In the open top bin the pose itself, which lies in it: the
            # same token, and the arm where the simulated one starts.
            self.targets[key] = (low + high) / 2 if b < 255 else value
        for key, (low, high) in self.windows.items():
            print(f"start {key}: {self.pose[key]:.2f}, window {low:.3f} to {high:.3f}")

    def outside(self, observation: dict) -> dict[str, float]:
        return {
            k: observation[k]
            for k, (low, high) in self.windows.items()
            if not low <= observation[k] < high
        }

    def bring(self, robot, fps: int = 30) -> None:
        """Bring the arm to the start pose, nudging each goal by the error as
        hold_pose.py does, until every joint reads inside its window."""
        let_go(robot, fps)
        ramp(robot, self.targets, fps)
        goal, deadline = dict(self.targets), time.monotonic() + SETTLE_TIMEOUT_S
        while time.monotonic() < deadline:
            observation = robot.get_observation()
            if not self.outside(observation):
                logger.info("the arm stands at the start pose")
                return
            for k, target in self.targets.items():
                goal[k] = min(
                    max(
                        goal[k] + SETTLE_GAIN * (target - observation[k]),
                        target - SETTLE_MAX_OFFSET,
                    ),
                    target + SETTLE_MAX_OFFSET,
                )
            robot.send_action(goal)
            time.sleep(1 / fps)
        logger.warning(
            "joints outside the start pose's windows: %s",
            self.outside(robot.get_observation()),
        )

    def settle(self, hw, duration_s: float = 3.0, fps: int = 30) -> None:
        """bring, in place of RolloutStrategy._return_to_initial_position,
        whatever duration_s; a failure is logged, as LeRobot's is."""
        try:
            self.bring(hw.robot_wrapper, fps)
        except (OSError, RuntimeError, KeyError) as e:
            logger.warning("Could not bring the arm to the start pose: %s", e)


@dataclass
class StartSnapStep(ObservationProcessorStep):
    """With start, reports an episode's first frame (snap_next, set when the
    inference engine resets) at the start pose itself when every joint reads
    inside its token window or no further than within from the pose, the last
    fraction of a degree being what no settling can remove; the dataset
    records it so too. With hold_snap, under RTC, whose background thread
    may plan the first chunk from any frame before the arm moves, every
    frame snaps until the first chunk arrives (patch_rtc clears snap_next).
    Without start it passes every frame on as it is."""

    start: dict[str, float] | None = None
    windows: dict[str, tuple[float, float]] = field(default_factory=dict)
    within: float = 0.5
    snap_next: bool = False
    hold_snap: bool = False
    logged: bool = False

    def near(self, key: str, value: float) -> bool:
        low, high = self.windows.get(key, (math.inf, -math.inf))
        return abs(value - self.start[key]) <= self.within or low <= value < high

    def observation(self, observation):
        if not (self.snap_next and self.start):
            return observation
        if not self.hold_snap:
            self.snap_next = False
        off = {k: round(observation[k] - v, 2) for k, v in self.start.items()}
        snapped = all(self.near(k, observation[k]) for k in self.start)
        if snapped:
            observation.update(self.start)
        if not self.logged:
            self.logged = True
            if snapped:
                logger.info(
                    "first frame reported at the start pose (was off by %s)", off
                )
            else:
                logger.warning(
                    "first frame left as read, off the start pose by %s", off
                )
        return observation

    def transform_features(self, features):
        return features


def snapping_reset(reset, step: StartSnapStep):
    """An inference engine's reset that also marks the next frame as an
    episode's first."""

    @functools.wraps(reset)
    def wrapped(self, *args, **kwargs):
        reset(self, *args, **kwargs)
        step.snap_next = True
        step.logged = False

    return wrapped


def hold_last_action(prev_actions: torch.Tensor, target_steps: int) -> torch.Tensor:
    """Pad (holding the last action) or truncate an RTC prefix to target_steps.

    LeRobot 0.6.1 pads with zeros, which decode to the dataset's mean inside
    the guided region. This is huggingface/lerobot#4454's
    _normalize_prev_actions_length."""
    if prev_actions.ndim != 2:
        raise ValueError(
            f"Expected 2D [T, A] tensor, got shape={tuple(prev_actions.shape)}"
        )
    steps = prev_actions.shape[0]
    if steps >= target_steps:
        return prev_actions[:target_steps]
    if steps == 0:
        raise ValueError("Cannot pad an empty prefix: no last action to hold.")
    hold = prev_actions[-1:].expand(target_steps - steps, -1)
    return torch.cat([prev_actions, hold], dim=0)


def patch_rtc(step: StartSnapStep) -> None:
    """Fit LeRobot 0.6.1's RTC engine to episodes that start from rest.

    The first four follow fixes LeRobot made after 0.6.1, as its main
    branch has them; drop each once the pinned release has it.

    - A chunk drops no more of its actions than the arm ran while it was
      planned: none at an episode's first, when the arm stood still,
      rather than as many as the inference took control steps.
      huggingface/lerobot#4454, in _check_and_resolve_delays.
    - The first inference is left out of the latency the next delays are
      sized from: on MPS it is slow, and the tracker's running maximum
      would hold it for the rest of the run. #4454.
    - A prefix shorter than the execution horizon holds its last action
      instead of padding with zeros (hold_last_action); an empty one, from
      a drained queue, goes to the policy as no prefix. #4454.
    - The engine is never paused between episodes, so its thread may still
      be planning from the previous episode's last frame when the next one
      resets the queue: the reset forgets that frame, and a chunk planned
      before it is dropped. #4380's reset epoch, counted in the queue, as
      0.6.1's loop cannot be reached: a chunk is dated when its leftover
      is taken, a moment after its frame.
    - Frames snap to the start pose until the first chunk arrives
      (StartSnapStep.hold_snap)."""
    step.hold_snap = True
    add, reset = LatencyTracker.add, RTCInferenceEngine.reset

    def check_and_resolve_delays(self, real_delay, action_index_before_inference=None):
        delay = max(0, real_delay)
        if action_index_before_inference is None:
            return delay
        ran = max(0, self.last_index - action_index_before_inference)
        if ran != delay:
            logger.info(
                "Indexes diff is not equal to real delay. indexes_diff=%d, real_delay=%d",
                ran,
                delay,
            )
        return min(delay, ran)

    def add_after_first(self, latency):
        # Under torch.compile 0.6.1 already resets the tracker over its
        # warmup, so this leaves out one more, ordinary, inference.
        if not getattr(self, "first_left_out", False):
            self.first_left_out = True
            return
        add(self, latency)

    def planned_from(self):
        with self.lock:
            self.planned_generation = getattr(self, "generation", 0)
            if self.original_queue is None:
                return None
            left = self.original_queue[self.last_index :].clone()
        return left if len(left) else None

    def cleared(self):
        with self.lock:
            self.queue = None
            self.original_queue = None
            self.last_index = 0
            self.generation = getattr(self, "generation", 0) + 1

    def forget_frame(self):
        with self._obs_lock:
            reset(self)
            self._obs_holder["obs"] = None

    def merge(self, original, processed, real_delay, index_before=None):
        with self.lock:
            if getattr(self, "planned_generation", 0) != getattr(self, "generation", 0):
                logger.info("dropped a chunk planned before the episode reset")
                return
            first = self.queue is None
            delay = self._check_and_resolve_delays(real_delay, index_before)
            if self.cfg.enabled:
                self._replace_actions_queue(original, processed, delay)
            else:
                self._append_actions_queue(original, processed)
        if first:
            step.snap_next = False

    ActionQueue._check_and_resolve_delays = check_and_resolve_delays
    LatencyTracker.add = add_after_first
    rtc_inference._normalize_prev_actions_length = hold_last_action
    ActionQueue.get_left_over = planned_from
    ActionQueue.clear = cleared
    RTCInferenceEngine.reset = forget_frame
    ActionQueue.merge = merge


def patch_rollout_context(lens: SimLensProcessorStep, snap: StartSnapStep, start):
    """Hand lerobot-rollout the observation processor, which its command line
    cannot name, and with start bring the arm to it before the first
    episode, stopping the run if that fails."""
    processor = RobotProcessorPipeline(
        steps=[lens, snap],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )
    build = lerobot_rollout.build_rollout_context

    def build_rollout_context(cfg, shutdown_event, **kwargs):
        ctx = build(
            cfg, shutdown_event, robot_observation_processor=processor, **kwargs
        )
        if start:
            start.bring(ctx.hardware.robot_wrapper)
        return ctx

    lerobot_rollout.build_rollout_context = build_rollout_context


def main():
    options, rest = parse_args(sys.argv[1:])
    lens = SimLensProcessorStep(
        maps={
            camera: None if spec is None else lens_maps(spec[0], camera, spec[1])
            for camera, spec in options.lenses.items()
        }
    )
    for camera, spec in options.lenses.items():
        if spec is None:
            print(f"{camera}: raw, frames not remapped")
    snap = StartSnapStep(within=options.snap_within)
    start = StartPose(checkpoint_dir(rest)) if options.sim_start else None
    if start:
        snap.start, snap.windows = start.pose, start.windows

    if rollout_arg(rest, "--inference.type") == "rtc":
        patch_rtc(snap)
    if start:
        RolloutStrategy._return_to_initial_position = staticmethod(start.settle)
        for engine in (SyncInferenceEngine, RTCInferenceEngine):
            engine.reset = snapping_reset(engine.reset, snap)
    else:
        RolloutStrategy._return_to_initial_position = staticmethod(
            return_to_initial_position
        )
    patch_rollout_context(lens, snap, start)

    sys.argv = [sys.argv[0], *rest]
    lerobot_rollout.main()


if __name__ == "__main__":
    main()
