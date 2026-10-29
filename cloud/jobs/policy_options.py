"""What a recording's scripted policy does, read off record.py's arguments,
so that the accept job runs the policy as the record job is to, and the
record job finds the acceptance of that very policy. Standard library only:
the jobs import it from Isaac Lab's environment and the tests from the
repository's.

policy() keeps the arguments that change the episodes: the task, its faces
and tiles, the start offset, the policy's options, the targets' radius and
the scene's moves; the rest (how many episodes, where they go, the engine)
do not. acceptance() is the run_* tool's command that accepts that policy,
as cloud/vast/legacy/record_tray.sh's acceptance ran it. key() names it with the
engine and the code, for an acceptance record to match no other.
"""

import argparse
import hashlib
import json
import shlex
from pathlib import Path

MOVES = (
    "arm_shift_mm",
    "arm_turn_deg",
    "cam_shift_mm",
    "cam_turn_deg",
    "tray_shift_mm",
    "tray_turn_deg",
)
"""The tray task's scene moves, as record.py's flags name them."""
RACKS = ("rack", "stand_rack")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task", default="reach")
    parser.add_argument("--faces", default=None)
    parser.add_argument("--num-tiles", type=int, default=None)
    parser.add_argument("--start-offset-deg", type=float, default=0.0)
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument("--detour", action="store_true")
    parser.add_argument("--vary", action="store_true")
    parser.add_argument("--start-still", action="store_true")
    parser.add_argument("--skip-frames", type=int, default=0)
    parser.add_argument("--target-radius", type=float, default=None)
    for move in MOVES:
        parser.add_argument(f"--{move.replace('_', '-')}", type=float, default=0.0)
    return parser


def policy(record_args: str) -> dict:
    """The policy record.py's arguments, as one string, record with."""
    args, _ = _parser().parse_known_args(shlex.split(record_args))
    out = vars(args)
    # --skip-frames changes the episodes only as --start-still's hold.
    skip_frames, start_still = out.pop("skip_frames"), out.pop("start_still")
    out["start_still_steps"] = skip_frames if start_still else 0
    return out


def acceptance(p: dict, envs: int, episodes: int) -> list[str]:
    """The run_* tool's arguments, after python -m, that accept policy p:
    envs environments of episodes episodes each, the engine left to add."""
    task = p["task"]
    moves = [m for m in MOVES if p[m]]
    if moves and task != "tray":
        raise ValueError(f"the scene's moves are the tray task's, not {task}'s")
    if task == "reach":
        if p["detour"] or p["vary"] or p["start_still_steps"]:
            raise ValueError("--detour, --vary and --start-still are not reach's")
        cmd = ["mahjong_lab.scripts.run_reach", "--num-tiles", str(p["num_tiles"])]
    elif task in RACKS:
        cmd = ["mahjong_lab.scripts.run_rack", "--task", task]
    else:
        cmd = [f"mahjong_lab.scripts.run_{task}"]
    if p["faces"]:
        cmd += ["--faces", p["faces"]]
    cmd += ["--envs", str(envs), "--episodes", str(episodes)]
    cmd += ["--start-offset-deg", str(p["start_offset_deg"])]
    if p["perturb"]:
        if task not in ("reach", "tray"):
            raise ValueError(f"--perturb is the reach and tray tasks', not {task}'s")
        cmd.append("--perturb")
    cmd += [f"--{flag}" for flag in ("detour", "vary") if p[flag]]
    if p["target_radius"] is not None:
        cmd += ["--target-radius", str(p["target_radius"])]
    if p["start_still_steps"]:
        if task in RACKS:
            cmd.append("--start-still")
        else:
            cmd += ["--start-still-steps", str(p["start_still_steps"])]
    for move in moves:
        cmd += [f"--{move.replace('_', '-')}", str(p[move])]
    return cmd


def code_hash(root: Path) -> str:
    """The sha256 of every file of the mahjong_lab package under root, by
    path and content: it changes whenever the code the policy runs does,
    and needs no git, which a host given a git archive lacks."""
    digest = hashlib.sha256()
    package = root / "src/mahjong_lab"
    for path in sorted(package.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(package)).encode() + b"\0")
            digest.update(path.read_bytes())
    return digest.hexdigest()


def key(p: dict, physics: str, code: str) -> str:
    """The name of the acceptance of policy p on physics by code: 16 hex
    digits, after its task and faces for people."""
    blob = json.dumps({"policy": p, "physics": physics, "code": code}, sort_keys=True)
    return f"{p['task']}_{p['faces']}_{hashlib.sha256(blob.encode()).hexdigest()[:16]}"
