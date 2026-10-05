"""Success checks of the mahjong tasks, batched over the environments.

Each is the check of the Newton example the task comes from, on Isaac Lab's
poses: tile_seated() for the trays, tile_standing() for standing the tile up
and tiles_in_rack() for the rack, which also fails a tile left on the pad
that ends up in the rack; and reach_result() for the reach tasks, as
tile_reached(). The tolerances are the scene's own, from layout.json.
task_success() is the success termination and task_failed() the failure one,
which only the reach tasks take; check() also returns what the checks
measured, for a runner to print.

A tile still in the jaws counts as well, if it is where the check wants it.
Held, a tile stood up or set in the rack leans too far to pass; in a tray
pocket it can pass just before the jaws let go.

TODO: check against the Newton functions on the same poses once the arm's
parameters settle.
"""

import itertools

import torch

from .layout import Layout, read_layout

# The checks' own slack, as in the Newton functions.
TRAY_SLACK = 0.0005
RACK_DEPTH_SLACK = 0.0005
RACK_MIN_GAP = -0.001


def task_success(env, task: str) -> torch.Tensor:
    """Whether each environment's task is done, as a (num_envs,) bool."""
    return check(env, task)[0]


def task_failed(env, task: str) -> torch.Tensor:
    """Whether each environment's reach has settled over another tile, or
    moved one; never for the other tasks."""
    layout = read_layout(task)
    if layout.kind != "reach":
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return tile_reached(env, layout)[1]["failed"]


def check(env, task: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    layout = read_layout(task)
    if layout.kind == "tray":
        return tile_in_tray(env, layout)
    if layout.kind == "stand":
        return tile_standing(env, layout)
    if layout.kind == "reach":
        return tile_reached(env, layout)
    return tiles_in_rack(env, layout)


def _tensor(env, value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32, device=env.device)


def _torch(value) -> torch.Tensor:
    """Asset data is a ProxyArray in Isaac Lab 3.0."""
    return value.torch if hasattr(value, "torch") else value


def rotation(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """(n, 4) quaternions (x, y, z, w) as (n, 3, 3) rotation matrices."""
    x, y, z, w = quat_xyzw.unbind(-1)
    return torch.stack(
        [
            torch.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1
            ),
            torch.stack(
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1
            ),
            torch.stack(
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1
            ),
        ],
        -2,
    )


def pose(env, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A scene entity's position in its environment's frame (world minus the
    environment's origin), where the layout is, and its rotation matrix."""
    data = _torch(env.scene[name].data.root_pose_w)
    return data[:, :3] - env.scene.env_origins, rotation(data[:, 3:7])


def tile_in_tray(env, layout: Layout):
    """tile_seated(): every bottom corner of the tile inside the pocket's
    outline, its center at the seated height, and flat within max_tilt_deg."""
    spec = layout.task
    tray_pos, tray_rot = pose(env, "tray")
    tile_pos, tile_rot = pose(env, f"tile_{layout.order[0]}")
    to_tray = tray_rot.transpose(1, 2)
    center = (to_tray @ (tile_pos - tray_pos).unsqueeze(-1)).squeeze(-1)
    turn = to_tray @ tile_rot
    long, short, thick = spec["tile_size_m"]
    # The tile asset's x is its short side and y its long side.
    offsets = _tensor(
        env,
        [
            (sx * short / 2, sy * long / 2, -thick / 2)
            for sx in (-1, 1)
            for sy in (-1, 1)
        ],
    )
    corners = center.unsqueeze(1) + torch.einsum("nij,kj->nki", turn, offsets)
    pocket = spec["pocket"]
    if pocket["shape"] == "circle":
        radius = pocket["diameter_m"] / 2 + TRAY_SLACK
        inside = (corners[..., :2].norm(dim=-1) <= radius).all(-1)
    else:
        half = _tensor(env, pocket["size_m"]) / 2 + TRAY_SLACK
        inside = (corners[..., :2].abs() <= half).all(-1).all(-1)
    height_error = center[:, 2] - spec["seated_tile_center_z_m"]
    tilt = torch.rad2deg(torch.acos(turn[:, 2, 2].clamp(-1.0, 1.0)))
    ok = (
        inside
        & (height_error.abs() <= spec["seated_height_tolerance_m"])
        & (tilt <= spec["max_tilt_deg"])
    )
    return ok, {"inside": inside, "height_error_m": height_error, "tilt_deg": tilt}


def tile_standing(env, layout: Layout):
    """tile_standing(): the tile on its end at the target, glyph upright and
    facing the arm."""
    spec = layout.task
    pos, rot = pose(env, f"tile_{layout.order[0]}")
    # The tile's +y is the top of its glyph, its +z the glyph face's normal.
    tilt = torch.rad2deg(torch.acos(rot[:, 2, 1].clamp(-1.0, 1.0)))
    face = rot[:, :2, 2]
    to_arm = _tensor(env, layout.pan_axis_xy) - pos[:, :2]
    cross = face[:, 0] * to_arm[:, 1] - face[:, 1] * to_arm[:, 0]
    face_error = torch.rad2deg(torch.atan2(cross, (face * to_arm).sum(-1)))
    position_error = (pos[:, :2] - _tensor(env, spec["target_xy_m"])).norm(dim=-1)
    height_error = pos[:, 2] - spec["standing_tile_center_z_m"]
    ok = (
        (tilt <= spec["max_tilt_deg"])
        & (face_error.abs() <= spec["max_face_yaw_error_deg"])
        & (position_error <= spec["max_position_error_m"])
        & (height_error.abs() <= spec["height_tolerance_m"])
    )
    return ok, {
        "tilt_deg": tilt,
        "face_error_deg": face_error,
        "position_error_m": position_error,
        "height_error_m": height_error,
    }


def tiles_in_rack(env, layout: Layout):
    """tiles_in_rack(): the tiles of `order` resting in the groove, glyphs
    facing the arm, in a closed row against the stop from the arm's left; and
    no other tile in the groove."""
    spec, rack = layout.task, layout.rack
    assert rack is not None
    groove = rack.spec
    length, width, thickness = groove["tile_size_m"]
    rack_pos = _tensor(env, rack.pose.pos)
    to_rack = rotation(_tensor(env, rack.pose.rot).unsqueeze(0)).transpose(1, 2)
    origin = _tensor(env, groove["floor_origin_xz_m"])
    along = _tensor(env, groove["floor_along_xz"])
    normal = _tensor(env, groove["floor_normal_xz"])

    def local(name):
        pos, rot = pose(env, f"tile_{name}")
        center = (to_rack @ (pos - rack_pos).unsqueeze(-1)).squeeze(-1)
        return center, to_rack @ rot

    seated, ys = [], []
    details: dict[str, torch.Tensor] = {}
    for name in layout.order:
        center, rot = local(name)
        offset = center[:, [0, 2]] - origin
        u, v = offset @ along, offset @ normal
        up, face = rot[:, :, 1], rot[:, :, 2]
        lean = torch.rad2deg(torch.atan2(up[:, 0], up[:, 2])) - groove["lean_deg"]
        face_error = torch.rad2deg(torch.atan2(face[:, 1], -face[:, 0]))
        seated.append(
            (u >= thickness / 2 - RACK_DEPTH_SLACK)
            & (u <= groove["groove_width_m"] - thickness / 2 + RACK_DEPTH_SLACK)
            & ((v - length / 2).abs() <= spec["height_tolerance_m"])
            & (lean.abs() <= spec["max_lean_error_deg"])
            & (face_error.abs() <= spec["max_face_yaw_error_deg"])
        )
        ys.append(center[:, 1])
        details[f"{name}_lean_error_deg"] = lean
        details[f"{name}_face_error_deg"] = face_error
    # By the centers, as row_gaps() does.
    row = [groove["stop_face_y_m"] - ys[0] - width / 2]
    row += [a - b - width for a, b in itertools.pairwise(ys)]
    gaps = torch.stack(row, -1)
    ok = torch.stack(seated, -1).all(-1)
    ok &= ((gaps >= RACK_MIN_GAP) & (gaps <= spec["max_gap_m"])).all(-1)

    back = groove["floor_origin_xz_m"][0] + groove["groove_width_m"] * along[0]
    low, high = groove["groove_y_range_m"]
    strays = torch.zeros_like(ok)
    for name in layout.tiles:
        if name in layout.order:
            continue
        center, _ = local(name)
        x, y = center[:, 0], center[:, 1]
        strays |= (x >= origin[0]) & (x <= back) & (y >= low) & (y <= high)
    details |= {"gaps_m": gaps, "strays": strays}
    return ok & ~strays, details


def begin_reach(env, targets) -> None:
    """Start the reach episodes: each environment's target, an index into the
    layout's targets, and where its tiles lie now, once laid and settled, for
    tile_reached(). Until a runner calls this, the target is the first and no
    tile counts as moved."""
    env.reach_target = torch.as_tensor(targets, dtype=torch.long, device=env.device)
    layout = read_layout(env.cfg.task)
    env.reach_start = torch.stack(
        [pose(env, f"tile_{name}")[0] for name in layout.tiles], 1
    )


def end_reach(env) -> None:
    """Forget the last reach episode's tiles before laying out the next:
    measured against their start, tiles laid out anew count as moved, and
    tile_reached() ends the episode before begin_reach() records them."""
    env.reach_start = None


def tile_reached(env, layout: Layout):
    """reach_result(): the pointer, a point in the gripper's frame, within
    success_radius_m across and hover_band_m above the center of the tile
    nearest to it across, the target, with no tile moved more than
    max_tile_shift_m; and settled, no arm joint turning faster than
    max_joint_speed_rad_s. Settled over another tile, or with a tile moved,
    the reach has failed."""
    spec = layout.task
    robot = env.scene["robot"]
    (gripper,), _ = robot.find_bodies("gripper")
    data = _torch(robot.data.body_pose_w)[:, gripper]
    pointer = data[:, :3] - env.scene.env_origins
    pointer = pointer + rotation(data[:, 3:7]) @ _tensor(
        env, spec["pointer_in_gripper_m"]
    )
    names = list(layout.tiles)
    tiles = torch.stack([pose(env, f"tile_{name}")[0] for name in names], 1)
    rows = torch.arange(env.num_envs, device=env.device)
    across = (tiles[..., :2] - pointer[:, None, :2]).norm(dim=-1)
    nearest = across.argmin(-1)
    height = pointer[:, 2] - tiles[rows, nearest, 2]
    low, high = spec["hover_band_m"]
    over = (
        (across[rows, nearest] <= spec["success_radius_m"])
        & (height >= low)
        & (height <= high)
    )

    arm = [i for i, name in enumerate(robot.joint_names) if name != "gripper"]
    speed = _torch(robot.data.joint_vel)[:, arm].abs().amax(-1)
    settled = speed <= spec["max_joint_speed_rad_s"]

    chosen = getattr(env, "reach_target", None)
    if chosen is None:
        chosen = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    on_pad = torch.as_tensor(
        [names.index(name) for name in layout.targets], device=env.device
    )
    target = on_pad[chosen]
    start = getattr(env, "reach_start", None)
    shift = (
        torch.zeros(env.num_envs, device=env.device)
        if start is None
        else (tiles - start).norm(dim=-1).amax(-1)
    )
    shifted = shift > spec["max_tile_shift_m"]

    on_target = over & (nearest == target)
    ok = on_target & settled & ~shifted
    failed = (over & settled & ~on_target) | shifted
    return ok, {
        "target": target,
        "reached": torch.where(over, nearest, -1),
        "across_m": across[rows, target],
        "height_m": pointer[:, 2] - tiles[rows, target, 2],
        "joint_speed_rad_s": speed,
        "max_shift_m": shift,
        "failed": failed,
    }
