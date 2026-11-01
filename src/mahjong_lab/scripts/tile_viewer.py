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

"""Preview the mahjong set's USD tiles with Newton CPU physics and the Viser
browser viewer: one tile, the 42 faces or the full set of 144, dropped onto
the ground and held still once they settle.

Runs in the mahjong-newton-cpu image, through scripts/mahjong/view_tiles.sh:

    scripts/mahjong/view_tiles.sh --layout catalog

--headless checks that every tile settles at its resting height instead.
Copied from v0's env.lightbox.newton.mahjong_viewer, unchanged but for this
docstring and where ROOT comes from.
"""

import argparse
import hashlib
import json
import time

import newton
import numpy as np
import warp as wp
from newton.viewer import ViewerViser
from PIL import Image
from trimesh.visual.material import PBRMaterial

from mahjong_lab.assets import ROOT


class MahjongViewer(ViewerViser):
    """Restore per-face roughness omitted by Newton's texture-only import path."""

    def __init__(self, assets, **kwargs):
        self._roughness_by_color = {}
        self.painted_mesh_count = 0
        manifest = json.loads((assets / "manifest.json").read_text())
        for tile in manifest["tiles"]:
            color = Image.open(assets / tile["texture"]).convert("RGB")
            roughness = Image.open(assets / tile["roughness_texture"]).convert("L")
            key = hashlib.sha256(color.tobytes()).digest()
            self._roughness_by_color[key] = Image.merge(
                "RGB",
                (
                    Image.new("L", roughness.size, 255),
                    roughness,
                    Image.new("L", roughness.size, 0),
                ),
            )
        super().__init__(**kwargs)

    def _build_trimesh_mesh(self, points, indices, uvs, texture):
        mesh = ViewerViser._build_trimesh_mesh(points, indices, uvs, texture)
        if mesh is not None:
            image = mesh.visual.material.image
            key = hashlib.sha256(image.convert("RGB").tobytes()).digest()
            roughness = self._roughness_by_color.get(key)
            self.painted_mesh_count += roughness is not None
            mesh.visual.material = PBRMaterial(
                baseColorTexture=image,
                baseColorFactor=(255, 255, 255, 255),
                metallicFactor=0.0,
                roughnessFactor=1.0 if roughness is not None else 0.34,
                metallicRoughnessTexture=roughness,
            )
        return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--layout", choices=("single", "catalog", "full"), default="full"
    )
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")
    assets = ROOT / "assets/objects/mahjong"
    asset = (
        assets
        / {
            "single": "red_zhong.usdc",
            "catalog": "mahjong_42.usda",
            "full": "mahjong_144.usda",
        }[args.layout]
    )
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.gap = 0.0002
    builder.add_ground_plane()
    builder.add_usd(
        str(asset),
        xform=wp.transform(
            wp.vec3(0, 0, 0.035 if args.layout == "single" else 0.0265),
            wp.quat_identity(),
        ),
        hide_collision_shapes=True,
    )
    model = builder.finalize(device="cpu")
    expected = {"single": 1, "catalog": 42, "full": 144}[args.layout]
    assert model.body_count == expected, (
        f"Expected {expected} tiles, got {model.body_count}"
    )
    solver = newton.solvers.SolverXPBD(model, iterations=10)
    pipeline = newton.CollisionPipeline(
        model, rigid_contact_max=max(128, expected * 16), broad_phase="sap"
    )
    contacts = pipeline.contacts()
    state, next_state = model.state(), model.state()
    control = model.control()
    viewer = None
    if not args.headless:
        viewer = MahjongViewer(
            assets,
            port=args.port,
            label=f"Taiwan Mahjong | {expected} tiles | Newton CPU",
        )
        viewer.set_model(model)
        assert viewer.painted_mesh_count > 0, (
            "No face roughness maps reached the viewer"
        )
        print(
            f"PBR: applied ink roughness to {viewer.painted_mesh_count} textured meshes",
            flush=True,
        )
        server = viewer._server
        server.scene.set_up_direction("+z")
        camera_position = {
            "single": (0.055, -0.070, 0.065),
            "catalog": (0, -0.20, 0.38),
            "full": (0, -0.37, 0.70),
        }[args.layout]
        server.initial_camera.position = camera_position
        server.initial_camera.look_at = (0.0, 0.0, 0.0085)
        server.initial_camera.fov = 0.75
        server.initial_camera.near = 0.0001
        server.initial_camera.far = 10.0
        server.scene.add_light_ambient("/ambient", intensity=0.15)
        server.scene.configure_environment_map(
            "studio", background=False, environment_intensity=0.18
        )
        server.gui.add_markdown(
            "## 台灣麻將\n"
            f"{expected} 張 · 29 × 22 × 17 mm\n\n"
            "白色 5 mm / 綠色 12 mm · 圓角 1 mm\n\n"
            "拖曳旋轉，滾輪縮放。字樣凹刻 0.25 mm，凹槽內保留字漆光澤。\n\n"
            "全花色採原照字形；字漆光澤會隨視角變化。\n\n"
            "先模擬落地 2 秒，再停格供檢視；啟動 15 分鐘後自動關閉。"
        )
        if args.layout != "single":
            manifest = json.loads((assets / "manifest.json").read_text())
            selection = server.gui.add_dropdown(
                "特寫", options=["整副"] + [tile["label"] for tile in manifest["tiles"]]
            )
            indices = {}
            offset = 0
            for tile in manifest["tiles"]:
                indices[tile["label"]] = offset
                offset += tile["count"] if args.layout == "full" else 1

            @selection.on_update
            def focus(_):
                if selection.value == "整副":
                    target = (0, 0, 0.0085)
                    position = camera_position
                else:
                    target = state.body_q.numpy()[indices[selection.value], :3]
                    position = target + np.array((0.038, -0.055, 0.055))
                for client in server.get_clients().values():
                    client.camera.position = position
                    client.camera.look_at = target
                    client.camera.near = 0.0001

    frame_dt = 1.0 / 60
    frame = 0
    start = time.monotonic()
    print(
        f"Newton CPU: bodies={model.body_count}, shapes={model.shape_count}", flush=True
    )
    try:
        while (args.headless and frame < 120) or (
            viewer and viewer.is_running() and time.monotonic() - start < args.duration
        ):
            tick = time.monotonic()
            if frame < 120:
                for _ in range(4):
                    state.clear_forces()
                    pipeline.collide(state, contacts)
                    solver.step(state, next_state, control, contacts, frame_dt / 4)
                    state, next_state = next_state, state
                frame += 1
                if frame in (1, 120):
                    print(
                        f"frame={frame}, first_pose={state.body_q.numpy()[0].tolist()}",
                        flush=True,
                    )
            if viewer:
                viewer.begin_frame(frame * frame_dt)
                viewer.log_state(state)
                viewer.end_frame()
                time.sleep(max(0.0, frame_dt - (time.monotonic() - tick)))
            if frame == 120:
                poses = state.body_q.numpy()
                assert np.isfinite(poses).all(), poses
                assert np.max(np.abs(poses[:, 2] - 0.0085)) < 0.001, (
                    f"Unexpected resting heights: {poses[:, 2]}"
                )
                if args.headless:
                    print(
                        f"PASS: all {expected} tiles settled at expected height; range={poses[:, 2].min():.6f}..{poses[:, 2].max():.6f} m",
                        flush=True,
                    )
    finally:
        if viewer:
            viewer.close()


if __name__ == "__main__":
    main()
