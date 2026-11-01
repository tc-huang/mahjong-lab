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

"""Join photo-derived recessed patches to tile bodies and author USD overrides.

Artwork-derived meshes use CC-BY-SA-4.0; see assets/objects/mahjong/ARTWORK_NOTICE.md.
"""

import bmesh
import bpy
import build_mahjong
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade


def recessed_mesh(source, tile_id, mesh_dir):
    patch = np.load(mesh_dir / f"{tile_id}.npz")
    fit = float(patch["artwork_scale"])
    vertices = [tuple(v.co) for v in source.vertices]
    normals = [tuple(v.normal) for v in source.vertices]
    for loop, normal in zip(source.loops, source.corner_normals):
        normals[loop.vertex_index] = tuple(normal.vector)
    top_faces = [
        face
        for face in source.polygons
        if all(abs(vertices[i][2] - 0.0085) < 1e-8 for i in face.vertices)
    ]
    assert len(top_faces) == 1 and len(top_faces[0].vertices) == 4
    border = list(top_faces[0].vertices)
    faces, materials = [], []
    for face in source.polygons:
        if face.index != top_faces[0].index:
            faces.append(tuple(face.vertices))
            materials.append(face.material_index)
    mapping = []
    for point, normal in zip(patch["points"], patch["normals"]):
        existing = next(
            (i for i in border if np.linalg.norm(point - vertices[i]) < 1e-8), None
        )
        if existing is None:
            existing = len(vertices)
            vertices.append(tuple(point))
            normals.append(tuple(normal))
        mapping.append(existing)
    for face in patch["faces"]:
        faces.append(tuple(mapping[i] for i in face))
        materials.append(2)
    mesh = bpy.data.meshes.new(f"{tile_id}_Recessed")
    mesh.from_pydata(vertices, [], faces)
    for material in source.materials:
        mesh.materials.append(material)
    uv = mesh.uv_layers.new(name="st")
    for face, material in zip(mesh.polygons, materials):
        face.material_index = material
        face.use_smooth = True
        for loop_index in face.loop_indices:
            point = mesh.vertices[mesh.loops[loop_index].vertex_index].co
            uv.data[loop_index].uv = (
                point.x / (0.022 * fit) + 0.5,
                point.y / (0.029 * fit) + 0.5,
            )
    mesh.update()
    mesh.normals_split_custom_set_from_vertices(normals)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    assert all(edge.is_manifold for edge in bm.edges)
    assert bm.calc_volume(signed=True) > 0
    bm.free()
    print(
        f"PASS: {tile_id} watertight body, {len(vertices)} vertices, physical recessed surface"
    )
    return mesh


def export_tile(obj, tile_id, output_dir):
    stage = Usd.Stage.CreateNew(str(output_dir / f"{tile_id}.usdc"))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = stage.DefinePrim("/Mahjong", "Xform")
    root.GetReferences().AddReference("../tile_base.usdc")
    stage.SetDefaultPrim(root)
    root.SetCustomDataByKey("recessDepthMeters", 0.00025)
    root.SetCustomDataByKey("collisionUsesOuterEnvelope", True)
    mesh = build_mahjong.usd_mesh(stage, obj, "/Mahjong/Visual")
    normals = [tuple(vertex.normal) for vertex in obj.data.vertices]
    for loop, normal in zip(obj.data.loops, obj.data.corner_normals):
        normals[loop.vertex_index] = tuple(normal.vector)
    mesh.CreateNormalsAttr(normals)
    mesh.SetNormalsInterpolation("vertex")
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    uv.SetInterpolation("vertex")
    coordinates = [(0.0, 0.0)] * len(obj.data.vertices)
    for loop in obj.data.loops:
        coordinates[loop.vertex_index] = tuple(
            obj.data.uv_layers.active.data[loop.index].uv
        )
    uv.Set(coordinates)
    for index in range(3):
        subset = UsdGeom.Subset.Define(stage, f"/Mahjong/Visual/Material{index}")
        subset.CreateIndicesAttr(
            [face.index for face in obj.data.polygons if face.material_index == index]
        )
        subset.CreateElementTypeAttr(UsdGeom.Tokens.face)
        subset.CreateFamilyNameAttr("materialBind")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).SetMaterialBindSubsetsFamilyType(
        UsdGeom.Tokens.partition
    )
    for node, folder in (("Texture", "textures"), ("Roughness", "roughness")):
        shader = stage.OverridePrim(f"/Mahjong/Looks/Face/{node}")
        shader.CreateAttribute("inputs:file", Sdf.ValueTypeNames.Asset).Set(
            f"../{folder}/{tile_id}.png"
        )
    stage.GetRootLayer().Save()
