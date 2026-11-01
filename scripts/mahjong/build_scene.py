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

# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["usd-core==25.11"]
# ///
"""Build the v1 mahjong scene's assets into assets/scenes/mahjong.

- env.usda: the light box with its tube, the foam pad and
  front_cam; no arm, tiles, physics scene or room light, which Isaac Lab
  spawns or sets.
- so101.usda: the arm, without the jaws' provisional friction or upstream's
  frame-marker spheres.
- tiles/<face>.usda: one rigid tile per face of the set.
- tray.usda: v0's rectangular pocket tray, which only the tray task
  spawns, so the reach tasks' scene stays as it was.
- rack.usda: v0's rack with seven slots, off the pad's -y side, which only
  the rack tasks spawn.
- layout.json: where everything is, read by src/mahjong_lab. Isaac Lab
  builds its configs before it starts, so they cannot read the USD.

Usage:
    uv run assets/robots/so_follower/build_so_follower.py   # once, for the arm
    uv run scripts/mahjong/build_scene.py
"""

import json

from scene import arm, front_camera, light_box, pad, parking, rack, tiles, tray
from scene.usd import OUT_DIR, new_stage, save

ENV_ROOT = "Env"


def build_env(placements: dict) -> None:
    stage = new_stage(OUT_DIR / "env.usda", ENV_ROOT)
    light_box.add_light_box(stage, f"/{ENV_ROOT}/LightBox")
    pad.add_pad(stage, f"/{ENV_ROOT}/FoamPad", placements["pad_center"])
    front_camera.add_front_camera(
        stage, f"/{ENV_ROOT}/front_cam", placements["front_cam"]
    )
    save(stage)


def place(so101) -> dict:
    """Where the arm, the pad, front_cam, the tray and the rack go."""
    box_front_x = -light_box.DEPTH / 2
    arm_position = arm.arm_position(so101, box_front_x, light_box.TABLE_TOP)
    pan_axis = arm.pan_axis_xy(so101, arm_position)
    pad_center = pad.pad_center(pan_axis, light_box.TABLE_TOP)
    return {
        "box_front_x": box_front_x,
        "arm_position": arm_position,
        "arm_plate_front_x": arm_position[0] + arm.base_plate(so101).GetMax()[0],
        "pan_axis": pan_axis,
        "pad_center": pad_center,
        "front_cam": front_camera.pose(pan_axis, light_box.TABLE_TOP),
        "tray": tray.tray_position(pad_center, pad.SIZE, light_box.TABLE_TOP),
        "rack": rack.rack_position(pan_axis, light_box.TABLE_TOP),
    }


def layout(so101, placements: dict) -> dict:
    tile_size = tiles.tile_size()
    pad_center = placements["pad_center"]
    pad_x, pad_y, pad_z = pad.SIZE
    wrist = arm.wrist_camera(so101)
    width, height = front_camera.RESOLUTION
    return {
        "frame": "origin under the center of the box's base board; +z up; "
        "+x from the box's open front toward its back wall",
        "env_usd": "env.usda",
        "arm_usd": "so101.usda",
        "tile_usd": "tiles/{face}.usda",
        "table_top_z_m": light_box.TABLE_TOP,
        "arm": {"pos": list(placements["arm_position"]), "rot": [0.0, 0.0, 0.0, 1.0]},
        "arm_servo": arm.servo(so101),
        "fixed_jaw_tip_in_gripper_m": list(arm.fixed_jaw_tip(so101)),
        "pan_axis_xy_m": list(placements["pan_axis"]),
        "pad": {
            "center_xy_m": [pad_center[0], pad_center[1]],
            "size_xy_m": [pad_x, pad_y],
            "top_z_m": pad_center[2] + pad_z,
        },
        "tile_size_m": list(tile_size),
        "tray_zone": {
            "x_range_m": [placements["arm_plate_front_x"], pad_center[0] - pad_x / 2],
            "y_range_m": [pad_center[1] - pad_y / 2, pad_center[1] + pad_y / 2],
        },
        "tray": tray.layout(placements["tray"]),
        "rack": rack.layout(placements["rack"]),
        "parking_slots_m": [
            list(slot)
            for slot in parking.slots((0.0, 0.0), light_box.ROOF_TOP, tile_size[2])
        ],
        "cameras": {
            "resolution": [width, height],
            "clipping_range": list(front_camera.CLIPPING_RANGE),
            "front_cam": {
                "prim": f"{ENV_ROOT}/front_cam",
                "placement_in_box": front_camera.placement_in_box(
                    placements["front_cam"],
                    placements["box_front_x"],
                    light_box.LENGTH / 2 - light_box.BOARD,
                    light_box.TABLE_TOP,
                ),
                "stand": front_camera.stand(
                    placements["front_cam"], light_box.TABLE_TOP
                ),
            },
            "gripper_cam": {
                "parent_in_arm": wrist["prim"],
                "focal_length": wrist["focal_length"],
                "horizontal_aperture": wrist["horizontal_aperture"],
                "vertical_aperture": wrist["horizontal_aperture"] * height / width,
            },
        },
    }


def main() -> None:
    so101 = arm.open_arm()
    placements = place(so101)
    build_env(placements)
    unbound, markers = arm.write_wrapper(OUT_DIR / "so101.usda")
    faces = tiles.manifest_tiles()
    for f in faces:
        tiles.write_tile(OUT_DIR / "tiles" / f"{f['id']}.usda", f["id"])
    tray_unbound = tray.write_tray(OUT_DIR / "tray.usda")
    tray.write_kinematic_tray(OUT_DIR / "tray_kinematic.usda", OUT_DIR / "tray.usda")
    rack_unbound = rack.write_rack(OUT_DIR / "rack.usda")
    path = OUT_DIR / "layout.json"
    path.write_text(json.dumps(layout(so101, placements), indent=2) + "\n")
    print(
        f"Wrote {OUT_DIR}: env.usda, so101.usda ({len(unbound)} jaw colliders unbound, "
        f"{len(markers)} frame markers deactivated), {len(faces)} tiles, tray.usda "
        f"({tray_unbound} colliders unbound), tray_kinematic.usda, rack.usda "
        f"({rack_unbound} colliders unbound), layout.json"
    )


if __name__ == "__main__":
    main()
