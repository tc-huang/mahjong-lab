"""The stand, the open-front light box on it, and the tube light inside.

Modeled on NVIDIA's Sim-to-Real-SO-101-Workshop scene. The frame has its
origin on the floor under the stand's center, +z up, +x from the open front
toward the back wall, and the box's long side along y.
"""

import itertools
import math

from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade

from .usd import add_box, define_material

LENGTH = 0.90
DEPTH = 0.55
HEIGHT = 0.61
BOARD = 0.005
STAND_HEIGHT = 0.60
TABLE_TOP = STAND_HEIGHT + BOARD
ROOF_TOP = STAND_HEIGHT + HEIGHT

# Rigid white polypropylene board. The color and satin roughness are estimates;
# 1.49 is the usual refractive index quoted for PP.
PP_SRGB = (0.94, 0.94, 0.93)
PP_ROUGHNESS = 0.4
PP_IOR = 1.49
STAND_SRGB = (0.45, 0.45, 0.45)
HOUSING_SRGB = (0.10, 0.10, 0.10)

# Ulanzi UA20 (L110): 3 ft, 20 W, 2820 lux at 0.5 m and 6500 K, 2700-6500 K,
# as given by the owner. The diameter is estimated from Ulanzi's product photo.
TUBE = {
    "model": "Ulanzi UA20 Portable Air Tube Light (L110)",
    "length_m": 0.90,
    "diameter_m": 0.09,
    "power_w": 20.0,
    "cri": 95,
    "cct_range_k": Gf.Vec2d(2700, 6500),
    "illuminance_lux_at_0_5m_6500k": 2820.0,
}
# The tube's coolest setting, the closest to sRGB's D65 white point.
TUBE_CCT = 6500.0
TUBE_SEGMENTS = 32


def add_stand(stage, path, looks):
    """The cube the box stands on, of the box's footprint; its material goes
    under looks."""
    grey = define_material(stage, f"{looks}/Stand", STAND_SRGB, 0.8)
    add_box(
        stage,
        path,
        (-DEPTH / 2, -LENGTH / 2, 0.0),
        (DEPTH / 2, LENGTH / 2, STAND_HEIGHT),
        grey,
        collide=True,
    )


def add_light_box(stage, path):
    """Five white boards, open at the front, and the tube along the middle of
    the top. Every board collides, the top too, so that tiles can be laid on
    it."""
    box = UsdGeom.Xform.Define(stage, path)
    box.AddTranslateOp().Set(Gf.Vec3d(0, 0, STAND_HEIGHT))
    pp = define_material(
        stage, f"{path}/Looks/WhitePP", PP_SRGB, PP_ROUGHNESS, ior=PP_IOR
    )
    dx, dy, t = DEPTH / 2, LENGTH / 2, BOARD
    boards = {
        "Base": ((-dx, -dy, 0), (dx, dy, t)),
        "Back": ((dx - t, -dy, t), (dx, dy, HEIGHT - t)),
        "Left": ((-dx, dy - t, t), (dx - t, dy, HEIGHT - t)),
        "Right": ((-dx, -dy, t), (dx - t, -dy + t, HEIGHT - t)),
        "Top": ((-dx, -dy, HEIGHT - t), (dx, dy, HEIGHT)),
    }
    for name, (lo, hi) in boards.items():
        add_box(stage, f"{path}/{name}", lo, hi, pp, collide=True)
    # The 90 cm tube spans the 89 cm between the side boards by squashing its
    # inflatable ends.
    add_tube_light(
        stage,
        f"{path}/TubeLight",
        (0.0, 0.0, HEIGHT - t - TUBE["diameter_m"] / 2),
        min(TUBE["length_m"], LENGTH - 2 * t),
    )


def add_tube_light(stage, path, center, length):
    """The tube: a black housing over a white diffuser, lit by a RectLight
    just under the diffuser, since a RectLight emits from one side only."""
    radius = TUBE["diameter_m"] / 2
    tube = UsdGeom.Xform.Define(stage, path)
    tube.AddTranslateOp().Set(Gf.Vec3d(*center))
    housing = define_material(stage, f"{path}/Looks/Housing", HOUSING_SRGB, 0.6)
    diffuser = define_material(
        stage, f"{path}/Looks/Diffuser", (1.0, 1.0, 1.0), 0.8, emissive=(1.0, 1.0, 1.0)
    )
    _add_half_tube(stage, f"{path}/Housing", radius, length, 0.0, housing)
    _add_half_tube(stage, f"{path}/Diffuser", radius, length, math.pi, diffuser)

    # A 90 cm emitter is no point source at 0.5 m: the rated lux sets the
    # luminance of the whole rectangle.
    nits = TUBE["illuminance_lux_at_0_5m_6500k"] / _lux_per_nit(
        TUBE["diameter_m"], TUBE["length_m"], 0.5
    )
    light = UsdLux.RectLight.Define(stage, f"{path}/RectLight")
    light.CreateWidthAttr(TUBE["diameter_m"])
    light.CreateHeightAttr(length)
    light.CreateIntensityAttr(round(nits))
    light.CreateExposureAttr(0.0)
    light.CreateNormalizeAttr(False)
    light.CreateEnableColorTemperatureAttr(True)
    light.CreateColorTemperatureAttr(TUBE_CCT)
    light.AddTranslateOp().Set(Gf.Vec3d(0, 0, -radius - 0.001))
    light.GetPrim().SetCustomDataByKey("ulanzi_tube", TUBE)


def _lux_per_nit(width, length, distance, n=400):
    """On-axis illuminance from a one-nit Lambertian rectangle facing the point."""
    total = 0.0
    dx, dy = width / (n // 10), length / n
    for i in range(n // 10):
        x = (i + 0.5) * dx - width / 2
        for j in range(n):
            y = (j + 0.5) * dy - length / 2
            total += distance**2 / (x * x + y * y + distance**2) ** 2
    return total * dx * dy


def _add_half_tube(stage, path, radius, length, start_angle, material):
    """Half of a y-axis cylinder spanning 180 degrees from start_angle, capped
    and convex, so the pair collides like the whole cylinder."""
    y0, y1 = -length / 2, length / 2
    angles = [
        start_angle + math.pi * i / TUBE_SEGMENTS for i in range(TUBE_SEGMENTS + 1)
    ]
    ring = [(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    points, normals, counts = [], [], []
    for (xa, za), (xb, zb) in itertools.pairwise(ring):
        quad = [(xa, y0, za), (xa, y1, za), (xb, y1, zb), (xb, y0, zb)]
        points += quad
        normals += [(p[0] / radius, 0.0, p[2] / radius) for p in quad]
        counts.append(4)
    for y, sign in ((y0, -1.0), (y1, 1.0)):
        for (xa, za), (xb, zb) in itertools.pairwise(ring):
            tri = [(0.0, y, 0.0), (xa, y, za), (xb, y, zb)]
            points += tri if sign < 0 else [tri[0], tri[2], tri[1]]
            normals += [(0.0, sign, 0.0)] * 3
            counts.append(3)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateNormalsAttr([Gf.Vec3f(*n) for n in normals])
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(list(range(len(points))))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateExtentAttr(UsdGeom.Mesh.ComputeExtent([Gf.Vec3f(*p) for p in points]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
        UsdPhysics.Tokens.convexHull
    )
