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

"""What serve.py --viz viser adds to Viser's view of an evaluation, for
people watching it: the task, preset views, the target tile marked, and the
cameras' frames as the policy gets them.

Everything here is Viser's scene and sidebar only, never the USD stage, so
no camera renders it and the policy's observations are unchanged. It shows
environment 0. Imports only numpy and math, so the uv environment can
import it; the Viser server comes from the Isaac Lab session.
"""

import math
import time

import numpy as np

CAMERAS = ("front_cam", "gripper_cam")
MARK_RGB = (255, 140, 0)
VIEWS = {
    "Arm's left": ((-0.04, 0.40, 0.34), (-0.11, -0.04, 0.06), 52.0),
    "Behind the arm": ((-0.50, 0.0, 0.56), (0.03, 0.0, 0.0), 45.0),
    "Over the pad": ((-0.12, 0.0, 0.55), (-0.05, 0.0, 0.0), 55.0),
    "Tray": ((-0.02, 0.30, 0.20), (-0.12, 0.10, 0.01), 45.0),
}
"""Eye, look-at point, in metres from environment 0's origin, and vertical
field of view in degrees. "Arm's left" is where the CPU image's Viser
starts (docker/sitecustomize.py); a front_cam button
takes the camera's own pose."""


def viser_server():
    """The session's Viser visualizer's server, None without one."""
    from isaaclab.sim import SimulationContext

    for visualizer in SimulationContext.instance().visualizers:
        if visualizer.cfg.visualizer_type == "viser":
            return visualizer._viewer._server
    return None


def _cone(radius: float, height: float, sides: int = 16):
    """A cone's vertices and faces, apex at the origin, opening up +z."""
    angles = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    rim = np.stack(
        [radius * np.cos(angles), radius * np.sin(angles), np.full(sides, height)], 1
    )
    vertices = np.vstack([[0, 0, 0], rim, [0, 0, height]]).astype(np.float32)
    i = np.arange(sides)
    sides_ = np.stack([np.zeros(sides), 1 + (i + 1) % sides, 1 + i], 1)
    cap = np.stack([np.full(sides, sides + 1), 1 + i, 1 + (i + 1) % sides], 1)
    return vertices, np.vstack([sides_, cap]).astype(np.uint32)


class ServeView:
    INTERVAL_S = 0.1
    """The least time between camera panel updates: each sends both frames
    as JPEG."""

    def __init__(self, server, env, tile_size: tuple[float, float, float]):
        self.server = server
        self.env = env
        self.origin = env.scene.env_origins[0].cpu().numpy()
        self.half_height = tile_size[2] / 2
        self.shown_at = 0.0

        with server.gui.add_folder("Task"):
            self.task = server.gui.add_markdown("Waiting for the first episode.")
        with server.gui.add_folder("Views"):
            for name, view in VIEWS.items():
                server.gui.add_button(name).on_click(
                    lambda event, view=view: self._look(event.client, *view)
                )
            server.gui.add_button("front_cam").on_click(
                lambda event: self._look(event.client, *self._front_cam())
            )
        camera = env.scene[CAMERAS[0]].cfg
        blank = np.zeros((camera.height // 2, camera.width // 2, 3), np.uint8)
        with server.gui.add_folder("Policy cameras"):
            self.images = {
                name: server.gui.add_image(blank, label=name, format="jpeg")
                for name in CAMERAS
            }

        # The target tile's outline and a cone pointing down at it.
        margin = 0.004
        self.outline = server.scene.add_box(
            "/target/outline",
            color=MARK_RGB,
            dimensions=(tile_size[0] + margin, tile_size[1] + margin, tile_size[2]),
            wireframe=True,
            cast_shadow=False,
            receive_shadow=False,
        )
        vertices, faces = _cone(0.007, 0.016)
        self.cone = server.scene.add_mesh_simple(
            "/target/cone",
            vertices,
            faces,
            color=MARK_RGB,
            side="double",
            cast_shadow=False,
            receive_shadow=False,
        )

    def _look(self, client, eye, lookat, fov_deg) -> None:
        client.camera.up_direction = (0.0, 0.0, 1.0)
        client.camera.fov = math.radians(fov_deg)
        client.camera.position = tuple(self.origin + eye)
        client.camera.look_at = tuple(self.origin + lookat)

    def _front_cam(self):
        """front_cam's eye, a point it looks at and its vertical field of
        view, relative to environment 0's origin."""
        from isaaclab.utils.math import quat_apply

        data = self.env.scene[CAMERAS[0]].data
        eye = data.pos_w[0]
        # OpenGL's convention: the camera looks down its -z.
        forward = quat_apply(data.quat_w_opengl[0], eye.new_tensor((0.0, 0.0, -1.0)))
        fy = float(data.intrinsic_matrices[0, 1, 1])
        height = data.image_shape[0]
        fov = math.degrees(2 * math.atan(height / 2 / fy))
        eye = eye.cpu().numpy() - self.origin
        return eye, eye + 0.3 * forward.cpu().numpy(), fov

    def show_task(self, instruction: str, target: str, batch: int) -> None:
        self.task.content = f"**{instruction}**\n\nTarget: `{target}` · batch {batch}"

    def show_outcome(self, outcome: str) -> None:
        self.task.content += f"\n\nEnded: **{outcome}**"

    def show(self, frames: dict[str, np.ndarray], tile_pos, tile_quat_xyzw) -> None:
        """Environment 0's frames and its target tile's pose, in the world."""
        if not self.server.get_clients():
            return
        pos = np.asarray(tile_pos, np.float64)
        x, y, z, w = (float(v) for v in tile_quat_xyzw)
        self.outline.position = tuple(pos)
        self.outline.wxyz = (w, x, y, z)
        self.cone.position = (pos[0], pos[1], pos[2] + self.half_height + 0.012)
        now = time.monotonic()
        if now - self.shown_at < self.INTERVAL_S:
            return
        self.shown_at = now
        for name, image in self.images.items():
            image.image = frames[name][0, ::2, ::2]
