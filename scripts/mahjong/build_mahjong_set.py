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

"""Build 42 per-face USDs and complete 144-tile / 42-face scenes in Blender."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import bpy
from mathutils import Vector
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_mahjong as tile_builder
from mahjong_config import GREEN_MM, HEIGHT_MM, WHITE_MM, WIDTH_MM
from mahjong_recess_mesh import export_tile, recessed_mesh


def compress_library(path):
    """Recompress generated Blender data to fit the repository file-size limit."""
    if path.stat().st_size <= 1024 * 1024:
        return
    executable = shutil.which("zstd")
    if executable is None:
        raise RuntimeError("zstd is needed to keep Blender libraries below 1 MiB")
    raw = subprocess.run(
        [executable, "-d", "-c", str(path)], check=True, capture_output=True
    ).stdout
    compressed = subprocess.run(
        [executable, "-19", "-T1", "-c"], input=raw, check=True, capture_output=True
    ).stdout
    assert len(compressed) <= 1024 * 1024, (path, len(compressed))
    path.write_bytes(compressed)


def scene_stage(path):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/MahjongSet")
    stage.SetDefaultPrim(root.GetPrim())
    return stage


def add_reference(stage, index, tile, position):
    prim = UsdGeom.Xform.Define(stage, f"/MahjongSet/Tile_{index:03d}_{tile['id']}")
    prim.GetPrim().GetReferences().AddReference(f"tiles/{tile['id']}.usda")
    prim.AddTranslateOp().Set(position)
    prim.GetPrim().SetCustomDataByKey("tileId", tile["id"])
    prim.GetPrim().SetCustomDataByKey("tileLabel", tile["label"])


def main():
    output, visual, _, args = tile_builder.main()
    shutil.copyfile(output / "red_zhong.usdc", output / "tile_base.usdc")
    manifest = json.loads((output / "manifest.json").read_text())
    tiles = manifest["tiles"]
    for folder in ("tiles", "recessed", "blender_tiles"):
        (output / folder).mkdir(exist_ok=True)
    meshes = {}
    for tile in tiles:
        tile_id = tile["id"]
        mesh = recessed_mesh(visual.data, tile_id, args.mesh_dir)
        image = bpy.data.images.load(str(output / tile["texture"]))
        image.pack()
        mesh.materials[2] = tile_builder.material(
            tile_id, tile_builder.WHITE, image, output / tile["roughness_texture"]
        )
        obj = bpy.data.objects.new(tile_id, mesh)
        export_tile(obj, tile_id, output / "recessed")
        library = output / "blender_tiles" / f"{tile_id}.blend"
        bpy.data.libraries.write(
            str(library), {mesh}, path_remap="RELATIVE", compress=True
        )
        compress_library(library)
        mesh_name = mesh.name
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
        with bpy.data.libraries.load(str(library), link=True) as (available, loaded):
            assert mesh_name in available.meshes
            loaded.meshes = [mesh_name]
        meshes[tile_id] = loaded.meshes[0]
        stage = Usd.Stage.CreateNew(str(output / "tiles" / f"{tile['id']}.usda"))
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        prim = stage.DefinePrim("/Mahjong", "Xform")
        prim.GetReferences().AddReference(f"../recessed/{tile_id}.usdc")
        stage.SetDefaultPrim(prim)
        prim.SetCustomDataByKey("tileId", tile["id"])
        prim.SetCustomDataByKey("tileLabel", tile["label"])
        stage.GetRootLayer().Save()
        tile["usd"] = f"tiles/{tile['id']}.usda"
        tile["blender_library"] = f"blender_tiles/{tile_id}.blend"
    for extension in ("usda", "usdc"):
        stage = Usd.Stage.CreateNew(str(output / f"red_zhong.{extension}"))
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        prim = stage.DefinePrim("/Mahjong", "Xform")
        prim.GetReferences().AddReference("recessed/dragon_red.usdc")
        stage.SetDefaultPrim(prim)
        stage.GetRootLayer().Save()
    visual.data = meshes["dragon_red"]
    for library in bpy.data.libraries:
        library.filepath = f"//blender_tiles/{Path(library.filepath).name}"
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
        for item in list(collection):
            if item.library is None and item.users == 0:
                collection.remove(item)
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "red_zhong.blend"), compress=True)
    compress_library(output / "red_zhong.blend")
    bpy.context.scene.render.filepath = str(output / "preview.png")
    bpy.ops.render.render(write_still=True)
    dx, dy = (WIDTH_MM + 6) / 1000, (HEIGHT_MM + 7) / 1000
    z = (WHITE_MM + GREEN_MM) / 2000
    full = scene_stage(output / "mahjong_144.usda")
    unique = scene_stage(output / "mahjong_42.usda")
    layout = []
    for tile in tiles:
        layout.extend([tile] * tile["count"])
    assert len(layout) == 144
    for index, tile in enumerate(layout):
        position = ((index % 18 - 8.5) * dx, (3.5 - index // 18) * dy, z)
        add_reference(full, index, tile, position)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, 9)
        if index >= 34:
            row, column = 4, index - 34
        position = ((column - 4) * dx, (2 - row) * dy, z)
        add_reference(unique, index, tile, position)
        obj = bpy.data.objects.new(tile["id"], meshes[tile["id"]])
        bpy.context.collection.objects.link(obj)
        obj.location = position
    full.GetRootLayer().Save()
    unique.GetRootLayer().Save()
    visual.hide_render = True
    visual.hide_set(True)
    scene = bpy.context.scene
    camera = scene.camera
    camera.location = (0.09, -0.22, 0.55)
    target = Vector((0, 0, z))
    camera.rotation_euler = (
        (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.ortho_scale = 0.34
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1200
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92
    scene.render.filepath = str(output / "preview_all.jpg")
    bpy.ops.wm.save_as_mainfile(
        filepath=str(output / "mahjong_42.blend"), compress=True
    )
    compress_library(output / "mahjong_42.blend")
    bpy.ops.render.render(write_still=True)
    manifest["scenes"] = {"full": "mahjong_144.usda", "catalog": "mahjong_42.usda"}
    manifest["back_srgb"] = tile_builder.BACK_SRGB
    manifest["style"] = (
        "Photo-extracted outlines; true recessed geometry with glossy ink"
    )
    manifest["recess_depth_mm"] = 0.25
    manifest["rounded_transition_width_mm"] = 0.10
    metadata_path = output / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["visual_vertices"] = len(visual.data.vertices)
    metadata["recess_depth_mm"] = 0.25
    metadata["rounded_transition_width_mm"] = 0.10
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    ascii_layers = [output / tile["usd"] for tile in tiles]
    ascii_layers.extend(
        output / name
        for name in ("red_zhong.usda", "mahjong_42.usda", "mahjong_144.usda")
    )
    for path in ascii_layers:
        path.write_text(path.read_text().rstrip() + "\n")
    print("Created 42 individual assets, 42-face catalog, and 144-body scene")


if __name__ == "__main__":
    main()
