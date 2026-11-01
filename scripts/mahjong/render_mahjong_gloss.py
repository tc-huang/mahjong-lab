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

"""Render a small CPU-only material check with movable studio reflections."""

import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_mahjong


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "assets/objects/mahjong",
    )
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    root = parser.parse_args(argv).output.resolve()
    bpy.ops.wm.open_mainfile(filepath=str(root / "red_zhong.blend"))
    visual = bpy.data.objects["Visual"]
    tiles = ("dragon_red", "dragon_green", "characters_5", "wind_east")
    for index, tile in enumerate(tiles):
        with bpy.data.libraries.load(
            str(root / "blender_tiles" / f"{tile}.blend"), link=True
        ) as (_, loaded):
            loaded.meshes = [f"{tile}_Recessed"]
        obj = bpy.data.objects.new(tile, loaded.meshes[0])
        bpy.context.collection.objects.link(obj)
        obj.location = ((index % 2 - 0.5) * 0.030, (0.5 - index // 2) * 0.037, 0)
    visual.hide_render = True
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.use_denoising = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = 960
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 94
    scene.view_settings.view_transform = "AgX"
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.8,
        0.8,
        0.8,
        1,
    )
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -0.0086))
    floor = bpy.context.object
    floor.data.materials.append(
        build_mahjong.material("StudioFloor", (0.12, 0.15, 0.14, 1))
    )
    for name, position, energy, size, width in (
        ("Strip", (-0.05, 0.085, 0.16), 0.018, 0.05, 0.003),
        ("Fill", (-0.10, -0.07, 0.16), 0.10, 0.08, 0.08),
    ):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = energy
        light.shape = "RECTANGLE"
        light.size, light.size_y = size, width
        obj = bpy.data.objects.new(name, light)
        bpy.context.collection.objects.link(obj)
        obj.location = position
        obj.rotation_euler = (-obj.location).to_track_quat("-Z", "Y").to_euler()
    camera = scene.camera
    camera.location = (0.060, -0.100, 0.145)
    camera.rotation_euler = (
        (Vector((0, 0, 0)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.ortho_scale = 0.115
    scene.render.filepath = str(root / "gloss_preview.jpg")
    bpy.ops.render.render(write_still=True)
    print(
        "PASS: CPU-rendered gloss preview; geometry and production Blender files unchanged"
    )


if __name__ == "__main__":
    main()
