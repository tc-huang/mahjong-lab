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

"""Build a rounded mahjong tile with Blender's bundled Python and OpenUSD.

Run with: blender --background --factory-startup --python scripts/mahjong/build_mahjong.py
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import bmesh
import bpy
from mahjong_config import (
    BACK,
    GREEN_MM,
    HEIGHT_MM,
    RECESS_CACHE,
    WHITE_MM,
    WIDTH_MM,
)
from mathutils import Vector
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def linear_color(hex_color):
    """Convert an sRGB swatch to linear shader inputs."""
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels
    ) + (1.0,)


WHITE = linear_color("#F3F3F1")
BACK_SRGB = BACK
GREEN = linear_color(BACK_SRGB)


def parse_args():
    """Parse arguments following Blender's argument separator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("assets/objects/mahjong"))
    parser.add_argument("--mesh-dir", type=Path, default=RECESS_CACHE)
    parser.add_argument("--radius-mm", type=float, default=1.0)
    parser.add_argument("--mass-g", type=float, default=20.0)
    parser.add_argument("--preview", action="store_true")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parser.parse_args(argv)
    values = vars(args)
    for name in ("radius_mm", "mass_g"):
        if not math.isfinite(values[name]) or values[name] <= 0:
            parser.error(f"{name} must be finite and positive")
    if args.radius_mm >= min(WIDTH_MM / 2, HEIGHT_MM / 2, WHITE_MM, GREEN_MM):
        parser.error("Radius must fit within both layers and half the face dimensions")
    return args


def make_texture(output):
    """Load the photograph-derived artwork and its roughness map."""
    source = output / "textures" / "dragon_red.png"
    if not source.is_file():
        raise FileNotFoundError(
            "Run scripts/mahjong/extract_mahjong_faces.py before building the tile"
        )
    destination = output / "textures" / "red_zhong.png"
    shutil.copyfile(source, destination)
    image = bpy.data.images.load(str(destination))
    image.name = "RedZhong"
    shutil.copyfile(
        output / "roughness/dragon_red.png", output / "roughness/red_zhong.png"
    )
    return image


def material(name, color, image=None, roughness_path=None):
    """Create nonmetallic plastic with independently glossy ink."""
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["IOR"].default_value = 1.5
    if image:
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        mat.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
        mat.node_tree.nodes.active = node
    if roughness_path:
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(roughness_path), check_existing=True)
        node.image.colorspace_settings.name = "Non-Color"
        node.image.pack()
        node.image.filepath = f"//roughness/{roughness_path.name}"
        mat.node_tree.links.new(node.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def rounded_mesh(name, dimensions, radius, segments, split_z=None):
    """Bevel a single watertight solid, optionally splitting its color boundary."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for vertex in bm.verts:
        vertex.co = Vector(a * b for a, b in zip(vertex.co, dimensions))
    bm.normal_update()
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=radius,
        segments=segments,
        profile=0.5,
        affect="EDGES",
    )
    if split_z is not None:
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            dist=1e-8,
            plane_co=(0, 0, split_z),
            plane_no=(0, 0, 1),
        )
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    assert all(edge.is_manifold for edge in bm.edges)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def usd_material(stage, name, color, texture=False):
    """Author a portable USD Preview Surface material."""
    path = f"/Mahjong/Looks/{name}"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color[:3])
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.34)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if texture:
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("textures/red_zhong.png")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
        roughness = UsdShade.Shader.Define(stage, path + "/Roughness")
        roughness.CreateIdAttr("UsdUVTexture")
        roughness.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            "roughness/red_zhong.png"
        )
        roughness.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        roughness.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        roughness.CreateOutput("r", Sdf.ValueTypeNames.Float)
        shader.GetInput("roughness").ConnectToSource(roughness.ConnectableAPI(), "r")
    return mat


def usd_mesh(stage, obj, path):
    """Copy explicit meter-scale mesh geometry without transform scaling."""
    source = obj.data
    mesh = UsdGeom.Mesh.Define(stage, path)
    points = [tuple(vertex.co) for vertex in source.vertices]
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(face.vertices) for face in source.polygons])
    mesh.CreateFaceVertexIndicesAttr(
        [i for face in source.polygons for i in face.vertices]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(Vt.Vec3fArray(points)))
    mesh.CreateNormalsAttr([tuple(n.vector) for n in source.corner_normals])
    mesh.SetNormalsInterpolation("faceVarying")
    if source.uv_layers.active:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set([tuple(item.uv) for item in source.uv_layers.active.data])
    return mesh


def export_usd(output, visual, collider, args):
    """Export appearance and a single dynamic convex collision body."""
    stage = Usd.Stage.CreateNew(str(output / "red_zhong.usda"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Mahjong")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(args.mass_g / 1000)
    materials = [
        usd_material(stage, "White", WHITE),
        usd_material(stage, "Green", GREEN),
        usd_material(stage, "Face", WHITE, texture=True),
    ]
    mesh = usd_mesh(stage, visual, "/Mahjong/Visual")
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)
    for index, mat in enumerate(materials):
        indices = [p.index for p in visual.data.polygons if p.material_index == index]
        subset = binding.CreateMaterialBindSubset(f"Material{index}", indices)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
    collision = usd_mesh(stage, collider, "/Mahjong/Collision")
    collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
    collision.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(collision.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(collision.GetPrim()).CreateApproximationAttr(
        "convexHull"
    )
    collision.GetPrim().CreateAttribute(
        "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
    ).Set(0.0002)
    collision.GetPrim().CreateAttribute(
        "physxCollision:restOffset", Sdf.ValueTypeNames.Float
    ).Set(0.0)
    collision.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
    physics = UsdShade.Material.Define(stage, "/Mahjong/Looks/Physics")
    api = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    api.CreateStaticFrictionAttr(0.5)
    api.CreateDynamicFrictionAttr(0.4)
    api.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(collision.GetPrim()).Bind(
        physics, materialPurpose="physics"
    )
    stage.GetRootLayer().Save()
    stage.GetRootLayer().Export(str(output / "red_zhong.usdc"))


def setup_preview(visual, args):
    """Set up a quick material-colored workbench preview."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 900
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.background_type = "WORLD"
    scene.world.color = (0.055, 0.055, 0.055)
    bpy.ops.object.camera_add(location=(0.055, -0.070, 0.075))
    camera = bpy.context.object
    camera.rotation_euler = (-camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(HEIGHT_MM, WIDTH_MM) / 1000 * 1.8
    camera.data.clip_start = 0.001
    scene.camera = camera
    bpy.context.view_layer.objects.active = visual
    bpy.ops.object.select_all(action="DESELECT")
    visual.select_set(True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.clip_start = 0.0001
                area.spaces.active.region_3d.view_distance = 0.07
                area.spaces.active.region_3d.view_rotation = (
                    camera.rotation_euler.to_quaternion()
                )
                area.spaces.active.shading.color_type = "TEXTURE"


def main():
    args = parse_args()
    output = args.output.resolve()
    (output / "textures").mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.length_unit = "MILLIMETERS"
    bpy.context.scene.unit_settings.scale_length = 1.0
    dimensions = (
        WIDTH_MM / 1000,
        HEIGHT_MM / 1000,
        (WHITE_MM + GREEN_MM) / 1000,
    )
    split_z = dimensions[2] / 2 - WHITE_MM / 1000
    image = make_texture(output)
    visual = rounded_mesh("Visual", dimensions, args.radius_mm / 1000, 8, split_z)
    for mat in (
        material("White", WHITE),
        material("Green", GREEN),
        material("Face", WHITE, image, output / "roughness/red_zhong.png"),
    ):
        visual.data.materials.append(mat)
    uv = visual.data.uv_layers.new(name="st")
    for face in visual.data.polygons:
        center_z = sum(visual.data.vertices[i].co.z for i in face.vertices) / len(
            face.vertices
        )
        face.material_index = 0 if center_z > split_z else 1
        if face.normal.z > 0.9999:
            face.material_index = 2
        face.use_smooth = True
        for loop_index in face.loop_indices:
            vertex = visual.data.vertices[visual.data.loops[loop_index].vertex_index]
            uv.data[loop_index].uv = (
                vertex.co.x / dimensions[0] + 0.5,
                vertex.co.y / dimensions[1] + 0.5,
            )
    visual.data.update()
    core = [d / 2 - args.radius_mm / 1000 for d in dimensions]
    normals = []
    for vertex in visual.data.vertices:
        nearest = Vector(
            max(-limit, min(limit, v)) for v, limit in zip(vertex.co, core)
        )
        normals.append(tuple((vertex.co - nearest).normalized()))
    visual.data.normals_split_custom_set_from_vertices(normals)
    collider = rounded_mesh("Collision", dimensions, args.radius_mm / 1000, 3)
    collider.hide_render = True
    collider.hide_set(True)
    export_usd(output, visual, collider, args)
    setup_preview(visual, args)
    for texture_image in bpy.data.images:
        if texture_image.source == "FILE":
            texture_image.pack()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "red_zhong.blend"), compress=True)
    if args.preview:
        bpy.context.scene.render.filepath = str(output / "preview.png")
        bpy.ops.render.render(write_still=True)
    metadata = {
        "dimensions_mm_xyz": [v * 1000 for v in dimensions],
        "white_mm": WHITE_MM,
        "green_mm": GREEN_MM,
        "radius_mm": args.radius_mm,
        "face_direction": "+Z",
        "origin": "geometric center",
        "mass_g": args.mass_g,
        "static_friction_provisional": 0.5,
        "dynamic_friction_provisional": 0.4,
        "visual_vertices": len(visual.data.vertices),
        "collision_vertices": len(collider.data.vertices),
        "back_srgb": BACK_SRGB,
        "face_srgb": "#F3F3F1",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    return output, visual, collider, args


if __name__ == "__main__":
    main()
