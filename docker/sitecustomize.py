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

"""Makes Newton's Viser viewer show the mahjong scene as Isaac Sim lights it:
the tiles' faces as glossy as their material, colors in the right color
space, the stage's own lights, and the camera inside the light box.

The image puts this directory on PYTHONPATH, so Python imports this module at
startup; it patches ViewerViser when Newton loads it, so a run without Viser
pays nothing. VISER_EYE and VISER_LOOKAT, as "x,y,z" in metres in the scene
frame, move the camera, and VISER_FOV_DEG sets its vertical field of view.

Viser draws by rasterizing, Isaac Sim's RTX by tracing rays, so the lighting
here is the stage's, approximated where a rasterizer cannot follow:

- Each UsdLux RectLight becomes a rect area light of its size, pose, color
  temperature and luminance, scaled by EXPOSURE, which stands in for the
  camera's exposure: Viser's tone mapping takes scene values near 1.
- A rect area light casts no shadow in three.js, so SHADOW_SHARE of each
  light's on-axis intensity moves to a shadow-casting spot light at its
  center, aimed as it is.
- RTX lights the box's shadowed sides by bouncing the tube's light off its
  white walls (rtx.indirectDiffuse); an ambient light of FILL of the
  tube's direct illuminance on the floor stands in for that bounce.

Viser's own lights and environment map are turned off, and its background
is dark: Isaac Sim has no light but the stage's, and no dome light, so
nothing outside the box is lit. The camera looks from the arm's left, inside
the box.
"""

import importlib.abc
import importlib.util
import math
import os
import sys

_TARGET = "newton._src.viewer.viewer_viser"
_VISUALIZER = "isaaclab_visualizers.viser.viser_visualizer"

# EXPOSURE and FILL match front_cam's RTX frame of the first evaluation
# episode, Tray7TwosFaces at seed 1,000,000: the box floor and the tiles'
# sides come within 5 of 255, the tiles' faces about 20 darker.
EXPOSURE = 1.5e-3
SHADOW_SHARE = 0.25
FILL = 0.5
SPOT_ANGLE_RAD = math.radians(60)
TILE_ROUGHNESS = 0.16
"""The white face's, which reflects (assets/objects/mahjong/README.md): its
roughness texture, 0.34 in the ink, does not survive Newton's import."""


def _point(name: str, default: str) -> tuple[float, ...]:
    return tuple(float(v) for v in os.environ.get(name, default).split(","))


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _blackbody(kelvin: float) -> tuple[float, float, float]:
    """Linear sRGB of a black body, brightest channel 1, from Kim et al.'s
    fit of the Planckian locus (1667 K to 25000 K)."""
    t = kelvin
    x = -0.2661239e9 / t**3 - 0.2343589e6 / t**2 + 0.8776956e3 / t + 0.179910
    if t < 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif t < 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    big_x, big_z = x / y, (1 - x - y) / y
    rgb = (
        3.2404542 * big_x - 1.5371385 - 0.4985314 * big_z,
        -0.9692660 * big_x + 1.8760108 + 0.0415560 * big_z,
        0.0556434 * big_x - 0.2040259 + 1.0572252 * big_z,
    )
    peak = max(rgb)
    r, g, b = (max(c, 0.0) / peak for c in rgb)
    return r, g, b


def _rgb255(linear) -> tuple[int, int, int]:
    """Viser's light colors, which three.js reads as sRGB."""
    peak = max(max(linear), 1e-9)
    r, g, b = (round(255 * _linear_to_srgb(c / peak)) for c in linear)
    return r, g, b


def add_stage_lights(scene, exposure=EXPOSURE, shadow_share=SHADOW_SHARE, fill=FILL):
    """Add the current stage's RectLights to a Viser scene, as the module's
    docstring describes; returns how many."""
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Usd, UsdGeom, UsdLux

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    floor_lux = 0.0
    count = 0
    for prim in get_current_stage().Traverse():
        if not prim.IsA(UsdLux.RectLight):
            continue
        light = UsdLux.RectLight(prim)
        width = light.GetWidthAttr().Get()
        height = light.GetHeightAttr().Get()
        nits = light.GetIntensityAttr().Get() * 2 ** light.GetExposureAttr().Get()
        if light.GetNormalizeAttr().Get():
            nits /= width * height
        color = tuple(light.GetColorAttr().Get())
        if light.GetEnableColorTemperatureAttr().Get():
            temperature = _blackbody(light.GetColorTemperatureAttr().Get())
            color = tuple(c * t for c, t in zip(color, temperature))
        matrix = cache.GetLocalToWorldTransform(prim)
        position = tuple(matrix.ExtractTranslation())
        quat = matrix.ExtractRotationQuat()
        wxyz = (quat.GetReal(), *quat.GetImaginary())
        rgb = _rgb255(color)
        name = f"/stage_lights/{count}"
        # Both lights shine down their -Z, as a RectLight does.
        scene.add_light_rectarea(
            f"{name}/rect",
            color=rgb,
            intensity=(1 - shadow_share) * nits * exposure,
            width=width,
            height=height,
            position=position,
            wxyz=wxyz,
        )
        # A Lambertian rectangle's on-axis intensity, in candela.
        candela = nits * width * height
        scene.add_light_spot(
            f"{name}/shadow",
            color=rgb,
            intensity=shadow_share * candela * exposure,
            angle=SPOT_ANGLE_RAD,
            penumbra=1.0,
            cast_shadow=True,
            position=position,
            wxyz=wxyz,
        )
        floor_lux += candela / max(position[2], 0.1) ** 2
        count += 1
    if count:
        # three.js ambient light's intensity is the irradiance it adds, over
        # pi, as a Lambertian surface reflects it.
        scene.add_light_ambient(
            "/stage_lights/fill", intensity=fill * floor_lux * exposure / math.pi
        )
    return count


def _patch(module):
    import numpy as np
    import warp as wp
    from trimesh.visual.material import PBRMaterial

    cls = module.ViewerViser
    eye = _point("VISER_EYE", "-0.04,0.40,0.34")
    lookat = _point("VISER_LOOKAT", "-0.11,-0.04,0.06")
    fov = math.radians(float(os.environ.get("VISER_FOV_DEG", "52")))
    build_trimesh_mesh = cls._build_trimesh_mesh
    log_instances = cls.log_instances
    original_init = cls.__init__
    linearize = np.vectorize(_srgb_to_linear, otypes=[np.float32])

    def glazed_trimesh_mesh(points, indices, uvs, texture):
        # The scene's only textured meshes are the tiles' faces; Newton makes
        # every texture fully rough.
        mesh = build_trimesh_mesh(points, indices, uvs, texture)
        if mesh is not None:
            mesh.visual.material = PBRMaterial(
                baseColorTexture=mesh.visual.material.baseColorTexture,
                baseColorFactor=(255, 255, 255, 255),
                metallicFactor=0.0,
                roughnessFactor=TILE_ROUGHNESS,
            )
        return mesh

    def linear_log_instances(self, name, mesh, xforms, scales, colors, *args, **kwargs):
        # The shapes' colors are sRGB, as the USD materials' were authored,
        # and Viser hands instance colors to three.js as linear: the pad's
        # black foam showed mid grey.
        if colors is not None:
            colors = wp.array(
                linearize(colors.numpy()), dtype=wp.vec3, device=colors.device
            )
        return log_instances(self, name, mesh, xforms, scales, colors, *args, **kwargs)

    def setup_scene(self):
        scene = self._server.scene
        scene.configure_environment_map(hdri=None)
        scene.configure_default_lights(enabled=False)
        add_stage_lights(scene)
        self._server.gui.configure_theme(dark_mode=True)

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        # Isaac Lab's visualizer gives the first client its cfg's eye, (4, -4, 3)
        # unless a task sets one, outside the box; later clients get none.
        visualizer = sys.modules.get(_VISUALIZER)
        if visualizer is not None:
            visualizer.ViserVisualizer._resolve_initial_camera_pose = lambda _: (
                eye,
                lookat,
            )

        @self._server.on_client_connect
        def _(client):
            client.camera.up_direction = (0.0, 0.0, 1.0)
            client.camera.fov = fov
            client.camera.position = eye
            client.camera.look_at = lookat

    cls._build_trimesh_mesh = staticmethod(glazed_trimesh_mesh)
    cls.log_instances = linear_log_instances
    cls._setup_scene = setup_scene
    cls.__init__ = init


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            _patch(module)

        spec.loader.exec_module = exec_and_patch
        return spec


sys.meta_path.insert(0, _Finder())
