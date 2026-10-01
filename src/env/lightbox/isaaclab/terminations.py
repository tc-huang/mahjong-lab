"""Success checks of the mahjong tasks, batched over the environments.

Each is the check of the Newton example the task comes from, on Isaac Lab's
poses: tile_seated() for the trays, tile_standing() for standing the tile up
and tiles_in_rack() for the rack, which also fails a tile left on the pad
that ends up in the rack. The tolerances are the scene's own, from
layout.json. task_success() is the success termination; check() also returns
what the checks measured, for a runner to print.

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


def check(env, task: str) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    layout = read_layout(task)
    if layout.kind == "tray":
        return tile_in_tray(env, layout)
    if layout.kind == "stand":
        return tile_standing(env, layout)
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
