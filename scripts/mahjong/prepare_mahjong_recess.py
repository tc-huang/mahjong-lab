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

"""Prepare true recessed surface meshes for mahjong artwork.

The artwork-derived meshes retain CC-BY-SA-4.0 attribution in ARTWORK_NOTICE.md.
Coordinates are processed in millimeters and exported in meters.
"""

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import shapely
from mahjong_config import RECESS_CACHE
from PIL import Image
from shapely.affinity import scale
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[2] / "assets/objects/mahjong"
DEPTH_MM = 0.25
RIM_WIDTH_MM = 0.10
TOP_MM = 8.5


def outline(path):
    mask = np.uint8(np.asarray(Image.open(path)) > 127) * 255
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    hierarchy = hierarchy[0]

    def ring(index):
        coordinates = contours[index][:, 0].astype(float)
        coordinates[:, 0] = ((coordinates[:, 0] + 0.5) / 512 - 0.5) * 22
        coordinates[:, 1] = (0.5 - (coordinates[:, 1] + 0.5) / 512) * 29
        return coordinates

    polygons = []
    for index, (_, _, child, parent) in enumerate(hierarchy):
        if parent != -1 or len(contours[index]) < 3:
            continue
        holes = []
        while child != -1:
            if len(contours[child]) >= 3:
                holes.append(ring(child))
            child = hierarchy[child][0]
        polygon = Polygon(ring(index), holes).simplify(0.025, preserve_topology=True)
        polygons.append(shapely.make_valid(polygon))
    geometry = shapely.union_all(polygons)
    assert geometry.is_valid and not geometry.is_empty
    xmin, ymin, xmax, ymax = geometry.bounds
    fit = min(1.0, 9.85 / max(abs(xmin), abs(xmax)), 13.35 / max(abs(ymin), abs(ymax)))
    geometry = scale(geometry, xfact=fit, yfact=fit, origin=(0, 0))
    assert box(-10, -13.5, 10, 13.5).contains(geometry)
    return geometry, fit


def surface(glyph):
    domain = box(-10, -13.5, 10, 13.5)
    layers = [
        glyph.buffer(-offset, quad_segs=3) for offset in np.linspace(0, RIM_WIDTH_MM, 5)
    ]
    regions = [domain.difference(glyph)]
    regions.extend(outer.difference(inner) for outer, inner in pairwise(layers))
    regions.append(layers[-1])
    vertices, faces, lookup = [], [], {}
    for region in regions:
        for triangle in shapely.constrained_delaunay_triangles(region).geoms:
            coordinates = list(shapely.orient_polygons(triangle).exterior.coords)[:-1]
            face = []
            for x, y in coordinates:
                key = (round(x, 8), round(y, 8))
                if key not in lookup:
                    lookup[key] = len(vertices)
                    vertices.append(key)
                face.append(lookup[key])
            faces.append(face)
    xy = np.asarray(vertices)
    points = shapely.points(xy)
    distance = shapely.distance(points, glyph.boundary)
    inside = shapely.contains_xy(glyph, xy[:, 0], xy[:, 1])
    t = np.clip(distance / RIM_WIDTH_MM, 0, 1) * inside
    z = TOP_MM - DEPTH_MM * (0.5 - 0.5 * np.cos(np.pi * t))
    normals = np.zeros((len(xy), 3))
    normals[:, 2] = 1
    epsilon = 0.0001
    slope = -DEPTH_MM * np.pi / (2 * RIM_WIDTH_MM) * np.sin(np.pi * t)
    for axis in (0, 1):
        offset = np.zeros(2)
        offset[axis] = epsilon
        gradient = (
            shapely.distance(shapely.points(xy + offset), glyph.boundary)
            - shapely.distance(shapely.points(xy - offset), glyph.boundary)
        ) / (2 * epsilon)
        normals[:, axis] = -slope * gradient
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    xyz = np.column_stack((xy, z)) / 1000
    faces = np.asarray(faces, dtype=np.int32)
    edges = Counter()
    for a, b, c in faces:
        edges[a, b] += 1
        edges[b, c] += 1
        edges[c, a] += 1
    boundary = [(a, b) for a, b in edges if (b, a) not in edges]
    assert len(boundary) == 4, (
        f"Unexpected holes or nonconforming edges: {len(boundary)}"
    )
    assert all(count == 1 for count in edges.values())
    assert np.isclose(xyz[:, 2].min(), 0.00825)
    assert np.isclose(xyz[:, 2].max(), 0.0085)
    assert np.isfinite(xyz).all() and np.isfinite(normals).all()
    assert np.all(
        np.cross(
            xyz[faces[:, 1]] - xyz[faces[:, 0]], xyz[faces[:, 2]] - xyz[faces[:, 0]]
        )[:, 2]
        > 0
    )
    return xyz, faces, normals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--mesh-dir", type=Path, default=RECESS_CACHE)
    args = parser.parse_args()
    output = args.output
    mesh_dir = args.mesh_dir
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tiles = [
        tile["id"]
        for tile in json.loads((output / "manifest.json").read_text())["tiles"]
    ]
    records = []
    for tile in tiles:
        glyph, fit = outline(output / "ink_masks" / f"{tile}.png")
        points, faces, normals = surface(glyph)
        np.savez_compressed(
            mesh_dir / f"{tile}.npz",
            points=points,
            faces=faces,
            normals=normals,
            artwork_scale=fit,
        )
        records.append(
            {
                "id": tile,
                "artwork_scale": fit,
                "surface_vertices": len(points),
                "surface_triangles": len(faces),
            }
        )
        print(
            f"PASS: {tile}, {len(points)} vertices, {len(faces)} triangles, actual recess {DEPTH_MM} mm"
        )
    (output / "recess_geometry.json").write_text(
        json.dumps(
            {
                "dimensions_mm_xyz": [22, 29, 17],
                "recess_depth_mm": DEPTH_MM,
                "rounded_transition_width_mm": RIM_WIDTH_MM,
                "collision": "unchanged convex outer envelope",
                "tiles": records,
                "artwork_source": "https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg",
                "artwork_author": "Cangjie6",
                "artwork_license": "CC-BY-SA-4.0",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
