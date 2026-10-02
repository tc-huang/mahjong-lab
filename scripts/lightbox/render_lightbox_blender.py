"""Render color-true previews of assets/scenes/lightbox/preview.usda with Blender Cycles.

Blender imports the tube's UsdLux RectLight in physical units (1 nit per unit
intensity) and the room's DomeLight as the world strength. The view transform
is Standard, with no filmic curve, the camera is white-balanced to the tube,
and the exposure is metered on the tube's light at the box floor, so a card
there reads at about its own albedo. Layout, materials and lights come from
the scene USD; this script fills in what Blender's importer drops and sets up
the cameras. The tray close-up is rendered once per variant of /Scene/Tray,
the rack's close-ups from preview_rack.usda, a finished hand in the rack, and
the pad of scene_sequence.usda with its five tiles.

Run with: blender --background --factory-startup --python scripts/lightbox/render_lightbox_blender.py
"""

import math
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector
from pxr import Usd

ROOT = Path(__file__).resolve().parents[2]
# scene.usda plus a tile seated in the tray; see scripts/build_lightbox.py.
SCENE = ROOT / "assets/scenes/lightbox/preview.usda"
# Output name: (camera position, look-at point, focal length in mm).
# Keep in sync with VIEWS in src/env/lightbox/newton/scene.py.
VIEWS = {
    "preview.jpg": ((-2.3, -1.05, 1.45), (0.0, 0.0, 0.6), 30),
    "preview_box.jpg": ((-1.25, -0.55, 1.22), (0.0, 0.0, 0.8), 30),
    "preview_pad.jpg": ((-0.29, -0.22, 0.845), (0.019, 0.0, 0.615), 50),
    "preview_tray.jpg": ((-0.17, -0.24, 0.80), (-0.133, 0.0, 0.615), 50),
}
# Other tray variants: output name for the tray close-up.
TRAY_VARIANTS = {"round_5mm": "preview_tray_round.jpg"}
# scene_rack.usda with both tiles in the rack; see scripts/build_lightbox.py.
RACK_SCENE = ROOT / "assets/scenes/lightbox/preview_rack.usda"
RACK_VIEWS = {
    # From the arm's left: the stop, the glyphs and the low walls.
    "preview_rack.jpg": ((-0.20, 0.20, 0.76), (-0.105, 0.02, 0.622), 50),
    # Down the groove from its open right end: the profile and the lean.
    "preview_rack_end.jpg": ((-0.125, -0.23, 0.655), (-0.105, 0.03, 0.618), 60),
}
# The five tiles of scene_pick.usda and scene_sequence.usda on the pad, and
# the empty rack, framed as preview_pad.jpg.
SEQUENCE_SCENE = ROOT / "assets/scenes/lightbox/scene_sequence.usda"
SEQUENCE_VIEWS = {"preview_sequence.jpg": VIEWS["preview_pad.jpg"]}


def lux_per_nit(width, length, distance, n=400):
    """On-axis illuminance from a one-nit Lambertian rectangle facing the point."""
    total = 0.0
    dx, dy = width / (n // 10), length / n
    for i in range(n // 10):
        x = (i + 0.5) * dx - width / 2
        for j in range(n):
            y = (j + 0.5) * dy - length / 2
            total += distance**2 / (x * x + y * y + distance**2) ** 2
    return total * dx * dy


def render(usd_path, views):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    # The importer writes the dome's intensity into an existing world only.
    scene.world = bpy.data.worlds.new("Room")
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Strength"].default_value = 0.0

    bpy.ops.wm.usd_import(
        filepath=str(usd_path), import_lights=True, create_world_material=True
    )
    light = next(o for o in bpy.data.objects if o.type == "LIGHT")
    diffuser = bpy.data.objects["Diffuser"]
    # The RectLight does the lighting; the glowing diffuser is only what the
    # camera sees, so keep it from lighting the scene a second time.
    for attr in ("visible_diffuse", "visible_glossy", "visible_transmission"):
        setattr(diffuser, attr, False)
    # White-balance to the tube, as a camera would: Blender's 6500 K blackbody is
    # slightly magenta against the D65 white of sRGB.
    tint = light.data.temperature_color
    light.data.color = [1 / c for c in tint]
    # The importer sets the dome's strength but not its color temperature.
    room_nits = background.inputs["Strength"].default_value
    assert room_nits > 0, "the room DomeLight was not imported"
    # Keep the stage referenced; its prims expire when it is collected.
    stage = Usd.Stage.Open(str(SCENE))
    room_cct = (
        stage.GetPrimAtPath("/Scene/RoomLight")
        .GetAttribute("inputs:colorTemperature")
        .Get()
    )
    probe = bpy.data.lights.new("probe", "POINT")
    probe.temperature = room_cct
    room_tint = [r / t for r, t in zip(probe.temperature_color, tint, strict=True)]
    background.inputs["Color"].default_value = (*room_tint, 1.0)
    bpy.data.lights.remove(probe)
    base = bpy.data.objects["Base"]
    board = max((base.matrix_world @ v.co).z for v in base.data.vertices)
    gold = bpy.data.materials["upper_arm_so101_v1_material"].node_tree.nodes[
        "Principled BSDF"
    ]
    gold = tuple(round(c, 3) for c in gold.inputs["Base Color"].default_value[:3])

    # Meter on the tube's light at the box floor under it, where the arm works;
    # the box shades most of the room dome there.
    drop = light.matrix_world.translation.z - board
    width, length = light.data.size, light.data.size_y
    # Blender maps USD intensity to energy = pi * intensity; with normalize on,
    # that energy is spread over the light's area instead of one square meter.
    nits = light.data.energy / math.pi
    if light.data.normalize:
        nits /= width * length
    # USD emissiveColor is unitless; give the diffuser the tube's luminance.
    glow = diffuser.active_material.node_tree.nodes.get("Principled BSDF")
    glow.inputs["Emission Color"].default_value = (1, 1, 1, 1)
    glow.inputs["Emission Strength"].default_value = nits
    table_lux = nits * lux_per_nit(width, length, drop)
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    # A Lambertian card of albedo a under E lux has luminance a * E / pi nits.
    scene.view_settings.exposure = math.log2(math.pi / table_lux)

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = True
    scene.cycles.device = (
        "GPU" if any(d.type == "METAL" for d in prefs.devices) else "CPU"
    )
    scene.cycles.samples = 256
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 1600, 1000
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    for name, (position, look_at, lens) in views.items():
        camera.location = position
        camera.rotation_euler = (
            (Vector(look_at) - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        camera.data.lens = lens
        scene.render.filepath = str(SCENE.parent / name)
        bpy.ops.render.render(write_still=True)
    print(
        f"Rendered {', '.join(views)}: tube {nits:.0f} nits, "
        f"{light.data.temperature:.0f} K, table {table_lux:.0f} lux, "
        f"room {room_nits * math.pi:.0f} lux at {room_cct:.0f} K, "
        f"exposure {scene.view_settings.exposure:.2f} EV, arm gold (linear) {gold}, "
        f"device {scene.cycles.device}"
    )


def main():
    render(SCENE, VIEWS)
    render(RACK_SCENE, RACK_VIEWS)
    render(SEQUENCE_SCENE, SEQUENCE_VIEWS)
    with tempfile.TemporaryDirectory() as tmp:
        for variant, name in TRAY_VARIANTS.items():
            override = Path(tmp) / f"scene_{variant}.usda"
            # Reference the scene rather than sublayer it under an "over": the
            # importer drops every transform when the root prim is an over.
            override.write_text(
                "#usda 1.0\n"
                '(\n    defaultPrim = "Scene"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
                f'def Xform "Scene" (\n    prepend references = @{SCENE}@\n)\n{{\n'
                f'    over "Tray" (variants = {{ string tray = "{variant}" }})\n'
                "    {\n    }\n}\n"
            )
            render(override, {name: VIEWS["preview_tray.jpg"]})


if __name__ == "__main__":
    main()
