"""Simulate assets/scenes/lightbox/scene.usda with Newton's MuJoCo solver and show it in Viser.

The SO-101 holds its zero pose with the MuJoCo actuators from its USD, the
mahjong tile rests on the foam pad, and a static placement tray sits beside
the pad.
--headless checks that at rest, renders the scene's two cameras, then drops
the tile into each tray variant from on and off target and checks
tile_seated() against the expected outcome.
"""

import argparse
import json
import math
import struct
import time

import newton
import numpy as np
import trimesh
import warp as wp
from newton.usd import SchemaResolverMjc, SchemaResolverNewton
from pxr import Gf, Usd, UsdGeom, UsdLux
from trimesh.visual.material import PBRMaterial

from env.mahjong.viewer import MahjongViewer
from env.paths import ROOT

SCENE = ROOT / "assets/scenes/lightbox/scene.usda"
# SCENE plus a second tile seated in the tray, for the viewer only.
PREVIEW = ROOT / "assets/scenes/lightbox/preview.usda"
# Camera (position, look-at); keep in sync with scripts/render_lightbox_blender.py.
VIEWS = {
    "全景": ((-2.3, -1.05, 1.45), (0.0, 0.0, 0.6)),
    "燈箱": ((-1.25, -0.55, 1.22), (0.0, 0.0, 0.8)),
    "泡棉墊特寫": ((-0.29, -0.22, 0.845), (0.019, 0.0, 0.615)),
    "托盤特寫": ((-0.17, -0.24, 0.80), (-0.133, 0.0, 0.615)),
}
FRAME_DT = 1.0 / 60
SUBSTEPS = 4


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def glow_diffuser(model, server, stage):
    """Redraw the tube's diffuser as emissive; Newton drops emissive materials.

    Lit only by the downward RectAreaLight and a dim ambient, Newton's white
    diffuser would look grey. Hide it and add the same mesh as a glowing glTF.
    """
    path = "/Scene/LightBox/TubeLight/Diffuser"
    index = model.shape_label.index(f"{path}_visual")
    flags = model.shape_flags.numpy()
    flags[index] &= ~int(newton.ShapeFlags.VISIBLE)
    model.shape_flags.assign(flags)

    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
    to_world = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    points = [to_world.Transform(p) for p in mesh.GetPointsAttr().Get()]
    indices = mesh.GetFaceVertexIndicesAttr().Get()
    faces, start = [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        polygon = indices[start : start + count]
        faces += [(polygon[0], polygon[i], polygon[i + 1]) for i in range(1, count - 1)]
        start += count
    glow = trimesh.Trimesh(np.array(points), np.array(faces), process=False)
    glow.visual = trimesh.visual.TextureVisuals(
        material=PBRMaterial(
            baseColorFactor=(255, 255, 255, 255),
            emissiveFactor=(1.0, 1.0, 1.0),
            metallicFactor=0.0,
            roughnessFactor=1.0,
        )
    )
    server.scene.add_glb(
        "/tube_diffuser", with_emissive_strength(glow, 4.0), cast_shadow=False
    )


def with_emissive_strength(mesh, strength):
    """Export a GLB whose materials glow past glTF's emissiveFactor cap of 1.

    Viser's canvas applies ACES tone mapping, which maps an emission of 1 to
    light grey; KHR_materials_emissive_strength lets the tube read as white.
    """
    glb = mesh.export(file_type="glb")
    # GLB layout: 12-byte header, then a JSON chunk (length, type, data).
    json_length = struct.unpack_from("<I", glb, 12)[0]
    doc = json.loads(glb[20 : 20 + json_length])
    doc.setdefault("extensionsUsed", []).append("KHR_materials_emissive_strength")
    for material in doc["materials"]:
        material.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
            "emissiveStrength": strength
        }
    chunk = json.dumps(doc).encode()
    chunk += b" " * (-len(chunk) % 4)
    body = struct.pack("<I4s", len(chunk), b"JSON") + chunk + glb[20 + json_length :]
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def open_scene(tray_variant=None, path=SCENE):
    stage = Usd.Stage.Open(str(path))
    if tray_variant:
        stage.SetEditTarget(stage.GetSessionLayer())
        tray = stage.GetPrimAtPath("/Scene/Tray").GetVariantSet("tray")
        tray.SetVariantSelection(tray_variant)
    return stage


def rotation(quat_xyzw):
    x, y, z, w = quat_xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def yaw_quat(degrees):
    half = math.radians(degrees) / 2
    return (0.0, 0.0, math.sin(half), math.cos(half))


def prim_pose(stage, path):
    """World pose of a static prim as a Newton transform (p, q in xyzw)."""
    matrix = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )
    quat = matrix.ExtractRotationQuat()
    return np.array(
        [*matrix.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()]
    )


def tile_seated(tile_pose, tray_pose, spec):
    """Whether the tile sits flat in the tray's pocket, per its tile_tray customData.

    Poses are Newton transforms (px, py, pz, qx, qy, qz, qw). Seated means all
    four bottom corners inside the pocket outline, the tile center at the
    seated height, and the tile within max_tilt_deg of the tray's up axis.
    Returns (seated, details).
    """
    to_tray = rotation(tray_pose[3:]).T
    center = to_tray @ (np.asarray(tile_pose[:3]) - tray_pose[:3])
    turn = to_tray @ rotation(tile_pose[3:])
    long, short, thick = spec["tile_size_m"]
    # The tile asset's x is its short side and y its long side.
    corners = [
        center + turn @ (sx * short / 2, sy * long / 2, -thick / 2)
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]
    pocket, slack = spec["pocket"], 0.0005
    if pocket["shape"] == "circle":
        inside = all(
            math.hypot(*c[:2]) <= pocket["diameter_m"] / 2 + slack for c in corners
        )
    else:
        half = np.asarray(pocket["size_m"]) / 2 + slack
        inside = all(abs(c[0]) <= half[0] and abs(c[1]) <= half[1] for c in corners)
    height_error = center[2] - spec["seated_tile_center_z_m"]
    tilt = math.degrees(math.acos(np.clip(turn[2, 2], -1.0, 1.0)))
    seated = (
        inside
        and abs(height_error) <= spec["seated_height_tolerance_m"]
        and tilt <= spec["max_tilt_deg"]
    )
    return seated, {"inside": inside, "height_error_m": height_error, "tilt_deg": tilt}


class Cameras:
    """The scene's USD cameras, ray traced by Newton's SensorTiledCamera.

    A camera under a rigid body's prim, like the wrist camera, follows that
    body; any other stays where the stage puts it. Newton does not import
    UsdLux lights, so a downward light stands in for the tube.
    """

    def __init__(self, stage, sim):
        self.sim = sim
        prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
        self.names = [p.GetName() for p in prims]
        self.vertical_fovs = [
            2
            * math.atan(
                c.GetVerticalApertureAttr().Get() / 2 / c.GetFocalLengthAttr().Get()
            )
            for c in map(UsdGeom.Camera, prims)
        ]
        sizes = {tuple(p.GetCustomDataByKey("camera")["resolution"]) for p in prims}
        assert len(sizes) == 1, f"cameras differ in resolution: {sizes}"
        self.width, self.height = sizes.pop()
        labels = sim.model.body_label
        self._mounts = []
        for prim in prims:
            world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default()
            )
            parent = prim.GetParent()
            while parent and str(parent.GetPath()) not in labels:
                parent = parent.GetParent()
            if parent:
                body = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()
                )
                local = world * body.GetInverse()
                self._mounts.append((labels.index(str(parent.GetPath())), local))
            else:
                self._mounts.append((-1, world))
        self.sensor = newton.sensors.SensorTiledCamera(sim.model)
        config = self.sensor.default_render_config
        config.enable_textures = True
        config.enable_shadows = True
        self.sensor.utils.create_default_light(
            enable_shadows=True, direction=wp.vec3f(0.0, 0.0, -1.0)
        )
        self.rays = self.sensor.utils.compute_camera_rays_usd_pinhole(
            self.width, self.height, prims
        )
        utils, count = self.sensor.utils, len(prims)
        self.color = utils.create_color_image_output(self.width, self.height, count)
        self.depth = utils.create_depth_image_output(self.width, self.height, count)
        self.shape_index = utils.create_shape_index_image_output(
            self.width, self.height, count
        )

    def poses(self):
        """Camera-to-world transforms (px, py, pz, qx, qy, qz, qw)."""
        body_q = self.sim.state.body_q.numpy()
        poses = []
        for body, local in self._mounts:
            matrix = local
            if body >= 0:
                p, q = body_q[body][:3], body_q[body][3:]
                to_world = Gf.Matrix4d(1)
                to_world.SetRotateOnly(Gf.Quatd(float(q[3]), *map(float, q[:3])))
                to_world.SetTranslateOnly(Gf.Vec3d(*map(float, p)))
                matrix = local * to_world
            quat = matrix.ExtractRotationQuat()
            poses.append(
                [*matrix.ExtractTranslation(), *quat.GetImaginary(), quat.GetReal()]
            )
        return np.array(poses, dtype=np.float32)

    def render(self):
        """Per camera name: rgb (H, W, 3) uint8, depth (H, W) in meters, and
        shape_index (H, W), each pixel's Newton shape."""
        state = self.sim.state
        self.sim.model.bvh_refit_shapes(state)
        transforms = wp.array(self.poses()[:, None, :], dtype=wp.transformf)
        self.sensor.update(
            state,
            transforms,
            self.rays,
            color_image=self.color,
            depth_image=self.depth,
            shape_index_image=self.shape_index,
        )
        rgba = self.sensor.utils.to_rgba_from_color(self.color).numpy()
        depth, index = self.depth.numpy()[0], self.shape_index.numpy()[0]
        return {
            name: {"rgb": rgba[i, ..., :3], "depth": depth[i], "shape_index": index[i]}
            for i, name in enumerate(self.names)
        }


class CameraFeeds:
    """Color images of the scene cameras in the viewer's GUI, and their frustums.

    Ray tracing both cameras takes about 0.2 s on two CPU cores, so the feeds
    refresh every `period` seconds of simulated time.
    """

    def __init__(self, server, cameras, period=0.5):
        self.cameras = cameras
        self.period = period
        self._due = 0.0
        blank = np.zeros((cameras.height, cameras.width, 3), dtype=np.uint8)
        self.images = {
            name: server.gui.add_image(blank, label=name, format="jpeg")
            for name in cameras.names
        }
        self.frustums = {
            name: server.scene.add_camera_frustum(
                f"/cameras/{name}",
                fov=fov,
                aspect=cameras.width / cameras.height,
                scale=0.04,
                thickness=0.002,
                color=(230, 80, 40),
            )
            for name, fov in zip(cameras.names, cameras.vertical_fovs)
        }

    def update(self, sim_time):
        if sim_time < self._due:
            return
        self._due = sim_time + self.period
        frames = self.cameras.render()
        for name, pose in zip(self.cameras.names, self.cameras.poses()):
            self.images[name].image = frames[name]["rgb"]
            # USD cameras look down -z with +y up; viser's frustums use
            # OpenCV's +z forward, +y down: a half turn about x.
            x, y, z, w = pose[3:]
            frustum = self.frustums[name]
            frustum.position = pose[:3]
            frustum.wxyz = (-x, w, z, -y)


class Sim:
    """The scene in Newton, stepped by MuJoCo on the CPU."""

    def __init__(self, stage):
        builder = newton.ModelBuilder()
        # Needed for the MjcActuator prims; without them the arm has no drives.
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_ground_plane()
        builder.add_usd(
            stage, schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()]
        )
        # MuJoCo sites such as gripperframe are reference points, not objects;
        # keep them out of the viewer and the camera images. The camera's BVH
        # is built in finalize(), so this has to happen before it.
        site, visible = int(newton.ShapeFlags.SITE), int(newton.ShapeFlags.VISIBLE)
        builder.shape_flags = [
            flags & ~visible if flags & site else flags for flags in builder.shape_flags
        ]
        self.model = builder.finalize(device="cpu")
        self.state, self._next = self.model.state(), self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        self.solver = newton.solvers.SolverMuJoCo(self.model, use_mujoco_cpu=True)

    def reset(self):
        self.state.joint_q.assign(self.model.joint_q)
        self.state.joint_qd.zero_()
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)

    def body(self, label):
        return self.model.body_label.index(label)

    def pose(self, label):
        return self.state.body_q.numpy()[self.body(label)].astype(float)

    def step(self, frames=1):
        for _ in range(frames * SUBSTEPS):
            self.state.clear_forces()
            self.solver.step(
                self.state, self._next, self.control, None, FRAME_DT / SUBSTEPS
            )
            self.state, self._next = self._next, self.state

    def place(self, label, position, quat_xyzw):
        """Teleport a free body at rest."""
        joint = int(
            np.flatnonzero(self.model.joint_child.numpy() == self.body(label))[0]
        )
        q_start = self.model.joint_q_start.numpy()[joint]
        qd_start = self.model.joint_qd_start.numpy()[joint]
        q, qd = self.state.joint_q.numpy(), self.state.joint_qd.numpy()
        q[q_start : q_start + 7] = (*position, *quat_xyzw)
        qd[qd_start : qd_start + 6] = 0.0
        self.state.joint_q.assign(q)
        self.state.joint_qd.assign(qd)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)


def check_rest():
    stage = open_scene()
    sim = Sim(stage)
    arm = [i for i, label in enumerate(sim.model.body_label) if "/SO101/" in label]
    start = sim.state.body_q.numpy().copy()
    tile_rest_z = start[sim.body("/Scene/Mahjong"), 2]
    sim.step(120)
    q = sim.state.body_q.numpy()
    arm_drift = np.linalg.norm(q[arm, :3] - start[arm, :3], axis=1).max()
    tile_z = q[sim.body("/Scene/Mahjong"), 2]
    print(
        f"at rest after 2 s: {sim.solver.mj_model.nu} actuators, arm drift "
        f"{arm_drift * 1000:.2f} mm, "
        f"tile z {tile_z:.4f} m (placed {tile_rest_z:.4f})",
        flush=True,
    )
    assert sim.solver.mj_model.nu == 6, "SO-101 actuators were not imported"
    assert arm_drift < 0.002, "arm does not hold its pose"
    assert abs(tile_z - tile_rest_z) < 0.001, "tile is not resting on the pad"


def check_cameras():
    """Both cameras render, side_cam sees the tile and the tray, and the wrist
    camera sees both jaws."""
    stage = open_scene()
    sim = Sim(stage)
    cameras = Cameras(stage, sim)
    start = time.monotonic()
    frames = cameras.render()
    elapsed = time.monotonic() - start
    labels = np.array(sim.model.shape_label)

    def seen(name, prefix):
        index = np.unique(frames[name]["shape_index"])
        index = index[index < len(labels)]
        return sum(label.startswith(prefix) for label in labels[index])

    gripper = "/Scene/SO101/Geometry/base/shoulder/upper_arm/lower_arm/wrist/gripper"
    expected = {
        "side_cam": ("/Scene/Mahjong", "/Scene/Tray"),
        "gripper_cam": (f"{gripper}/wrist_roll", f"{gripper}/moving_jaw"),
    }
    print(
        f"cameras {cameras.names} at {cameras.width} x {cameras.height}, "
        f"rendered in {elapsed:.2f} s",
        flush=True,
    )
    for name, prefixes in expected.items():
        for prefix in prefixes:
            assert seen(name, prefix), f"{name} does not see {prefix}"


def check_placements():
    """Drop the tile 3 mm above each tray's rim, on and off target."""
    # (name, offset along the pocket and across it as fractions of the tray's
    # clearance, extra offset across in meters, yaw offset, expected by shape)
    cases = [
        ("centered", 0.0, 0.0, 0.0, 0.0, {"rectangle": True, "circle": True}),
        (
            "0.8 clearance along",
            0.8,
            0.0,
            0.0,
            0.0,
            {"rectangle": True, "circle": True},
        ),
        (
            "0.8 clearance across",
            0.0,
            0.8,
            0.0,
            0.0,
            {"rectangle": True, "circle": True},
        ),
        ("10 deg yaw", 0.0, 0.0, 0.0, 10.0, {"rectangle": True, "circle": True}),
        ("20 mm across", 0.0, 0.0, 0.020, 0.0, {"rectangle": False, "circle": False}),
        ("35 deg yaw", 0.0, 0.0, 0.0, 35.0, {"rectangle": False, "circle": True}),
        ("90 deg yaw", 0.0, 0.0, 0.0, 90.0, {"rectangle": False, "circle": True}),
    ]
    failures = []
    for variant in ("rect_5x3mm", "round_5mm"):
        stage = open_scene(variant)
        spec = stage.GetPrimAtPath("/Scene/Tray").GetCustomDataByKey("tile_tray")
        rim = spec["floor_m"] + spec["pocket_depth_m"]
        clearance = spec["pocket"]["clearance_m"]
        sim = Sim(stage)
        for name, along, across, extra, yaw, outcomes in cases:
            expected = outcomes[spec["pocket"]["shape"]]
            sim.reset()
            sim.step(30)
            tray = prim_pose(stage, "/Scene/Tray")
            to_world = rotation(tray[3:])
            thick = spec["tile_size_m"][2]
            offset = (along * clearance[0], across * clearance[1] + extra)
            drop = tray[:3] + to_world @ (*offset, rim + 0.003 + thick / 2)
            # The tile's long side (its y) along the pocket's long axis (tray x).
            tray_yaw = math.degrees(math.atan2(to_world[1, 0], to_world[0, 0]))
            sim.place("/Scene/Mahjong", drop, yaw_quat(tray_yaw - 90.0 + yaw))
            sim.step(90)
            seated, details = tile_seated(sim.pose("/Scene/Mahjong"), tray, spec)
            status = "ok" if seated == expected else "UNEXPECTED"
            print(
                f"{variant:10s} {name:20s} seated={seated!s:5s} expected={expected!s:5s} "
                f"inside={details['inside']!s:5s} height {details['height_error_m'] * 1000:+6.2f} mm "
                f"tilt {details['tilt_deg']:5.1f} deg  {status}",
                flush=True,
            )
            if seated != expected:
                failures.append(f"{variant} {name}")
        assert not failures, f"unexpected placement outcomes: {failures}"


def make_viewer(stage, sim, port, label, pad_note):
    """Viser viewer of the scene with the tube and room lights mirrored.

    pad_note is the GUI line describing what is on the pad.
    """
    table_top = stage.GetRootLayer().customLayerData["table_top_z_m"]
    tube = next(
        UsdLux.RectLight(p) for p in stage.Traverse() if p.IsA(UsdLux.RectLight)
    )
    tube_pos = (
        UsdGeom.Xformable(tube).ComputeLocalToWorldTransform(0).ExtractTranslation()
    )
    tube_spec = tube.GetPrim().GetCustomDataByKey("ulanzi_tube")
    tray = stage.GetPrimAtPath("/Scene/Tray")
    tray_variant = tray.GetVariantSet("tray").GetVariantSelection() if tray else None
    model = sim.model
    print(
        f"bodies={model.body_count}, joints={model.joint_count}, "
        f"shapes={model.shape_count}, actuators={sim.solver.mj_model.nu}, "
        f"tray={tray_variant}",
        flush=True,
    )

    # Newton stores display colors as sRGB, but viser hands them to THREE.Color as
    # linear values, which washes them out. Pre-linearize for the viewer only.
    model.shape_color.assign(srgb_to_linear(model.shape_color.numpy()))
    # Newton's textured meshes reach viser as fully metallic and render black;
    # this viewer makes them dielectric and restores the tiles' ink roughness.
    viewer = MahjongViewer(ROOT / "assets/objects/mahjong", port=port, label=label)
    glow_diffuser(model, viewer._server, stage)
    viewer.set_model(model)
    assert viewer.painted_mesh_count > 0, "tile face kept the metallic default"
    server = viewer._server
    server.scene.set_up_direction("+z")
    # Newton does not import UsdLux lights, so mirror the tube's RectLight and
    # the room's DomeLight. Meter like a camera: a white card on the base under
    # the tube reads about white, i.e. the tube's illuminance there maps to pi.
    width, length = tube.GetWidthAttr().Get(), tube.GetHeightAttr().Get()
    drop = tube_pos[2] - table_top
    tube_lux = tube.GetIntensityAttr().Get() * width * length / drop**2
    room = UsdLux.DomeLight(stage.GetPrimAtPath("/Scene/RoomLight"))
    room_lux = math.pi * room.GetIntensityAttr().Get()
    # Replaces ViewerViser's full-strength default ambient light.
    server.scene.add_light_ambient(
        "ambient_light", intensity=math.pi * room_lux / tube_lux
    )
    server.scene.add_light_rectarea(
        "/tube_light",
        intensity=math.pi * drop**2 / (width * length),
        width=width,
        height=length,
        position=tuple(tube_pos),
    )
    server.initial_camera.position, server.initial_camera.look_at = VIEWS["全景"]
    server.initial_camera.fov = 0.75
    server.initial_camera.near = 0.005
    view = server.gui.add_dropdown("視角", options=list(VIEWS))

    @view.on_update
    def _(_):
        for client in server.get_clients().values():
            client.camera.position, client.camera.look_at = VIEWS[view.value]

    server.gui.add_markdown(
        "## SO-101 燈箱\n"
        "外尺寸 90 × 55 × 61 cm，5 mm 白色 PP 板，正面開口，架在 60 cm 高的方塊上\n\n"
        f"燈管：{tube_spec['model']}，{tube_spec['length_m'] * 100:.0f} cm × "
        f"Ø{tube_spec['diameter_m'] * 100:.0f} cm，"
        f"{tube.GetColorTemperatureAttr().Get():.0f} K，單面朝下\n\n"
        f"室內天花板燈 {room_lux:.0f} lux、"
        f"{room.GetColorTemperatureAttr().Get():.0f} K（典型值，未量測）\n\n"
        f"{pad_note}\n\n"
        + (
            f"托盤：`{tray_variant}`，Bambu PLA Basic Black（`--tray` 可切換）\n\n"
            if tray
            else ""
        )
        + "手臂 3D 列印件：Bambu PLA Basic Gold (10401) `#E4BD68`\n\n"
        "瀏覽器畫面有 ACES tone mapping，顏色僅供參考；"
        "準色預覽見 `assets/scenes/lightbox/preview.jpg`。"
    )
    return viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--duration", type=float, default=900)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--tray", choices=("rect_5x3mm", "round_5mm"), default=None)
    args = parser.parse_args()
    wp.init()
    wp.set_device("cpu")

    if args.headless:
        check_rest()
        check_cameras()
        check_placements()
        print("PASS", flush=True)
        return

    stage = open_scene(args.tray, PREVIEW)
    sim = Sim(stage)
    viewer = make_viewer(
        stage,
        sim,
        args.port,
        "SO-101 light box | Newton CPU",
        "A4 黑色泡棉墊 2 mm，上面一顆紅中；托盤裡另一顆是坐好的示意",
    )
    feeds = CameraFeeds(viewer._server, Cameras(stage, sim))
    start = time.monotonic()
    frames = 0
    try:
        while viewer.is_running() and time.monotonic() - start < args.duration:
            tick = time.monotonic()
            sim.step()
            frames += 1
            feeds.update(frames * FRAME_DT)
            viewer.begin_frame(tick - start)
            viewer.log_state(sim.state)
            viewer.end_frame()
            time.sleep(max(0.0, FRAME_DT - (time.monotonic() - tick)))
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
