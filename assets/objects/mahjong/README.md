# Taiwanese mahjong, 144 tiles

English | [繁體中文](README_zh_hant.md)

For the final spec, design decisions and the limits of what was verified, see
the [final design record](DESIGN.md) (in Traditional Chinese).

The tiles are 29 tall × 22 wide × 17 thick mm, the size 29 the user chose. The
white face layer is 5 mm thick, the green back layer 12 mm, and the outer
edges have a 1 mm radius. Every glyph and pattern is a real recessed mesh, up
to 0.25 mm deep, with a 0.10 mm wide rounded transition at the groove's edge;
the tips of narrow strokes may be shallower. These recess parameters are design
values, not measurements of a real tile.

A full set is 144 tiles: 1 to 9 of characters (萬), dots (筒) and bamboo (索),
the four winds east, south, west and north, and the three dragons 中, 發 and
白, 34 kinds in all, four of each; plus one each of the flowers plum, orchid,
bamboo and chrysanthemum (梅蘭竹菊) and the seasons spring, summer, autumn and
winter (春夏秋冬). There are 42 tile faces that load on their own, and one
scene of all 144 rigid bodies laid out.

All 42 faces take their glyphs and patterns directly from the Cangjie6 photo
the user chose, with the background, specks and small reflection gaps cleaned
up and the face proportions corrected; no generic font stands in for them.
They include four-petal dots, white-holed jointed bamboo, the red bird on the
1 of bamboo, a black-framed white dragon and red-and-green flower tiles. The 5
of characters is written 伍萬, and the flowers are numbered 1 plum, 2 orchid,
3 chrysanthemum, 4 bamboo. The outlines keep the photo's character, and their
detail is still limited by the photo's resolution.

The white face has a roughness of about 0.16 and the ink about 0.34, both
non-metallic: on the owner's tiles the face is what reflects, while the ink in
the grooves has a sheen but keeps its color.
The color textures do not bake in the photo's fixed white highlights, and the
recesses come from real geometry, not from normal or bump maps faking depth.
The roughness values are visual design values, not measurements. USD uses a
raw single-channel roughness texture, Blender uses Non-Color, and Viser uses the
glTF green channel; each has a matching material. Patterns close to the edge
are scaled down uniformly so their grooves lie entirely on the flat face, and
the color and roughness UVs are scaled with them.

Sources: [OpenUSD material spec](https://openusd.org/dev/spec_usdpreviewsurface.html),
[glTF 2.0 spec](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html),
tier 1, official specifications; caveat: the same parameters are not
guaranteed to give the same gloss in every renderer.

The back is the user's chosen G color, sRGB `#6A8F50`, made by mixing 10 %
white into the sRGB channels of the previous `#59833C`. This is a digital color
adjustment, not a physical pigment recipe. The face is white `#F3F3F1`, and the
green ink stays `#354F30`. The USD and Blender shaders use the converted linear
RGB. These color codes are uncalibrated approximate design values, not an
industry standard. Every official color is defined in
`scripts/mahjong/mahjong_config.py`.

Source: [Wikipedia's mahjong tile size table](https://zh.wikipedia.org/zh-tw/麻雀牌),
tier 3, an encyclopedia summary; caveat: size numbers and dimensions vary by
manufacturer, and this asset is fixed at 29 × 22 × 17 mm.

Source: [Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg),
tier 1, the work and license notice of its author Cangjie6; caveat: it shows
only the set in the photo, not a single style for all Taiwanese mahjong. The
adapted faces follow CC BY-SA 4.0; see the
[artwork source and license notice](ARTWORK_NOTICE.md) (in Traditional
Chinese).

Source: [ETMall product photo](https://media.etmall.com.tw/nximg/00100005242/100005242942/100005242942-3_xxl.jpg?t=22284932449),
tier 2, a vendor image; caveat: the lighting and white balance are unknown, so
it does not give exact physical colors. The product photo is not
redistributed.

## Files

- `mahjong_144.usda`: all 144 tiles, each its own rigid body, in 18 columns × 8
  rows.
- `mahjong_42.usda`: a display scene with one tile of each of the 42 faces.
- `mahjong_42.blend`: the 42-face display model, linking the `blender_tiles/`
  mesh library by relative path.
- `tiles/*.usda`: the 42 tiles for use on their own, each referencing its
  recessed mesh.
- `recessed/*.usdc`, `blender_tiles/*.blend`: the 42 recessed geometries and
  materials, with the Blender textures embedded; each mesh can be loaded and
  edited separately.
- `tile_base.usdc`: the shared material and collision base the official USD
  references; do not delete it.
- `recess_geometry.json`: each tile's recess parameters, mesh statistics and
  pattern scaling.
- `source/`: the lossless pieces of the original reference photo and its
  source notice, for offline rebuilds.
- `test_fixtures/`: masks of the four approved glyphs, for regression tests.
- `build_environment.json`: the tool and package versions of the last
  successful rebuild.
- `manifest.json`: face IDs, Chinese names, counts, asset paths and texture
  SHA-256s.
- `preview_all.jpg`: a Blender overview of the 42 faces.
- `faces_extracted.jpg`: all 42 extracted faces, without display lighting.
- `gloss_preview.jpg`: four material close-ups rendered with Blender Cycles on
  the CPU, showing the gloss of the ink.
- `red_zhong.usdc`: a binary USD for Isaac Lab / Isaac Sim to load.
- `red_zhong.usda`: the same content as text USD, for inspection.
- `textures/*.png`: the 42 face textures, plus `red_zhong.png` for the old
  path. Keep the whole folder structure when moving the assets.
- `roughness/*.png`: the 42 ink roughness textures, plus `red_zhong.png` for
  the old path.
- `ink_masks/*.png`: ink masks, for rebuilding, material tuning and checks.
- `red_zhong.blend`: a Blender scene of the red dragon, linking
  `blender_tiles/dragon_red.blend`. Keep the whole asset directory when moving
  it.
- `preview.png`: a Blender Workbench look preview, not Isaac Sim's material
  rendering.
- `metadata.json`: dimensions, provisional physics parameters and mesh
  information.

## Frame and physics

USD is in meters, `metersPerUnit = 1`, with Z up. The model's origin is at its
geometric center: X is the 0.022 m width, Y the 0.029 m height and Z the
0.017 m thickness, with the face toward +Z and the top of the glyph toward +Y.
Lying flat on the z = 0 plane, its center is 0.0085 m up.

`/Mahjong` is a single dynamic rigid body. `Visual` is one continuous closed
recessed mesh, where the white and green layers differ only in material.
`Collision` is a separate 96-vertex rounded convex mesh set to `convexHull` and
not rendered. The low-poly collision surface slightly approximates the visible
one and has no groove detail, so it cannot model contact from a tiny probe
reaching into a groove.

The mass is 20 g, weighed on a real tile. Static friction 0.5, dynamic
friction 0.4 and restitution 0 are provisional, not measured, and v1's
scene does not use them; see [Friction in the simulators](#friction-in-the-simulators). The simulator
computes the center of mass and inertia from the collision shape and total
mass, which amounts to assuming uniform density. The PhysX contact offset is
0.2 mm and the rest offset 0; grasping and stacking still need to be verified in
the target simulator.

## Friction in the simulators

Of two touching shapes, Newton's MuJoCo solver takes the friction of the one
with the higher MuJoCo `priority`, or the larger of the two at equal
priority; PhysX averages the two materials unless a material asks for
another combine mode. The assets carry these:

| Shape                          | Static / dynamic | Set by                                                                                                                                                                                                                           |
| ------------------------------ | ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| a tile                         | 0.5 / 0.4        | this set, provisional                                                                                                                                                                                                            |
| the jaws and the wrist mount   | 0.25 / 0.2       | `JAW_FRICTION` in `assets/robots/so_follower/build_so_follower.py`, published dry PLA friction; see [Jaw friction](../../robots/so_follower/docs/physical_model.md#jaw-friction)                                                 |
| the trays and the rack         | 0.25 / 0.2       | `PLA_FRICTION` in `scripts/lightbox/build_trays.py`, which `bind_pla_physics` binds with MuJoCo `priority` 1 and PhysX's `min` combine mode, as the jaws have them; without these the tile's own friction, the larger, would win |
| the foam pad and the light box | none             | the simulator's default                                                                                                                                                                                                          |

v1's scene drops all of them: `scripts/mahjong/scene/` writes the arm, the
tiles and the tray without their materials, since none was measured, so
every contact there takes the simulator's default, 0.5 in PhysX and μ = 1.0
in Newton's MuJoCo-Warp (`src/mahjong_lab/docs/design.md`, "Friction of
tiles and jaws"). The two disagree and neither has a basis. The pad is the
contact to measure first, with pair B of the tilt test in
[experiments/todo/friction](../../../experiments/todo/friction/README.md), which needs
no printed props.

## Loading in Isaac Lab

In an Isaac Lab program that has started Isaac Sim:

```python
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

tile_cfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Mahjong",
    spawn=sim_utils.UsdFileCfg(usd_path="/absolute/path/to/assets/objects/mahjong/red_zhong.usdc"),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0085)),
)
```

Add `tile_cfg` to your scene configuration. The asset already has its rigid
body, collision and material, so it needs no extra box collider or millimeter
scaling.

Change `usd_path` to a path such as `tiles/characters_1.usda` to switch faces.
`mahjong_144.usda` is a scene of many rigid bodies and cannot be used as a
single `RigidObject`; reference it into the USD stage and manage the tiles with
the scene configuration or a rigid object collection.

Source: [Isaac Lab 2.2 rigid object tutorial](https://isaac-sim.github.io/IsaacLab/v2.2.0/source/tutorials/01_assets/run_rigid_object.html),
tier 1, official docs; caveat: not verified at runtime in Isaac Sim locally.

## Docker Newton CPU preview

Reuses the project's `mahjong-newton-cpu` image (`docker/Dockerfile`):

```sh
scripts/mahjong/view_tiles.sh
```

Open <http://localhost:8080>. The close-up control on the right picks any face;
drag to rotate and scroll to zoom. Newton XPBD simulates the tiles dropping for
2 s on the CPU and then freezes, so you can look closely. The service stops by
itself 15 minutes after it starts. It is limited to 2 CPUs / 4 GB RAM and
mounts the project read-only. To stop it early, run
`docker stop mahjong-tile-view`.

The viewer, `src/mahjong_lab/scripts/tile_viewer.py`, also offers
`--layout single|catalog|full` and `--headless`. It runs Newton directly in the image, needs no Isaac Sim Kit, and
is not Isaac Lab task training. The Viser texture materials are explicitly set
to non-metallic with a white multiplier, and each tile's roughness texture is
matched by a hash of its color texture's pixels, filling in the roughness that
Newton's texture import path does not pass through yet. It uses Viser's
existing studio environment for reflections; rotate the view to see the gloss.

All 144 rigid bodies were verified to land in the existing Docker environment,
with centers about 0.008472 m up, about 0.03 mm from the expected 0.0085 m. This
environment uses Python 3.12.14 with its own packages, so the simulation
results apply only to this Newton image. Grasping and stacking have not been
verified.

## Rebuilding and checking

Use an existing isolated Python 3.13 environment, with the package versions
recorded in `scripts/mahjong/requirements-mahjong.txt`, plus an existing Blender 5.2.0,
a Python with OpenUSD's `pxr`, and zstd 1.5.7. The entry point does not
download assets, install packages, start Docker services or change the system.
The last rebuild used Python 3.13.13 from `main/.venv`, from before the root
project moved to Python 3.12, and Blender's bundled Python.

Run the entry point below from the repository root. The output defaults to
`assets/objects/mahjong`, where it rebuilds the generated files of the same name; pass
`--output /absolute/path/to/empty-output` to verify in a separate empty
directory without touching the official assets. A full run takes about 2 to 5
minutes, with Blender limited to 2 CPUs. Confirm through the environment's
Confirmation Gate before running it.

```sh
python scripts/mahjong/rebuild_mahjong.py \
  --blender /opt/homebrew/bin/blender \
  --usd-python /Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13
```

The tool paths above are from this macOS environment; on other systems, pass
the paths of the matching installed executables. A rebuild is not guaranteed
to be bit-identical in its Blender and USD binaries, since their internal
identifiers may change; the goal is the same texture content, geometry,
colors, dimensions, collision and tile count.

The entry point runs, in order:

1. `extract_mahjong_faces.py`: joins the original photo's pieces in `source/`,
   verifies the SHA-256, and rebuilds the 42 textures and masks.
2. `prepare_mahjong_recess.py`: builds the recessed meshes with OpenCV and
   Shapely in a temporary directory for this run.
3. `build_mahjong_set.py`: writes the full set's USD, the Blender mesh library
   with relative paths, and the display scenes. The shared logic is in
   `build_mahjong.py`, `mahjong_recess_mesh.py` and `mahjong_config.py`.
4. `render_mahjong_gloss.py`: renders the ink gloss close-ups with 2 CPUs and
   24 samples.
5. The four `check_mahjong*.py`: check the textures, glyphs, USD, materials,
   recesses, collision and the 144-tile layout, then record the environment
   versions on success.

When the entry point finishes it cleans up the temporary recess meshes of the
run, so 10 MB of intermediate data does not stay in the official assets. Run
on its own, `prepare_mahjong_recess.py` caches them in the ignored
`build/mahjong/recess_meshes` by default. The larger Blender libraries are
compressed losslessly with zstd to stay within the repository's 1 MiB per-file
limit. `preview.png` and `preview_all.jpg` are Workbench images; for material
gloss, see `gloss_preview.jpg`.

The whole recess pipeline is fixed at this 29 × 22 × 17 mm size. To change the
size, change the recess domain, UVs and checks together with the constants in
`scripts/mahjong/mahjong_config.py`; those alone are not enough.

`check_mahjong.py`, `check_mahjong_set.py` and `check_mahjong_recess.py` need a
Python with `pxr`. `check_mahjong_textures.py` uses Pillow and NumPy and keeps
the IoU test against the four approved outlines. All four checks take
`--output` to point at the asset directory under test.

`check_mahjong_rebuild.py` is not part of the entry point. After a rebuild into
a separate directory, it compares that build with another one, usually the
official assets, independent of USD's internal identifiers: per face, the
texture, roughness and ink mask bytes, and the visual and collision meshes'
points, faces, normals, UVs and material partitions. The back color is left
out on purpose, since `check_mahjong_set.py` checks it. It also needs a Python
with `pxr`:

```sh
/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13 \
  scripts/mahjong/check_mahjong_rebuild.py \
  --reference assets/objects/mahjong --rebuilt /absolute/path/to/empty-output
```

### Offline rebuild source: `source/`

`Mahjong_eg_TW.jpg.part-a`, `part-b` and `part-c` are consecutive pieces of
one original JPEG, not re-encoded or otherwise changed. The split keeps each
file under the repository's 1 MiB limit. `scripts/mahjong/extract_mahjong_faces.py`
joins a, b and c in memory and checks the full SHA-256 before using them, so
it needs no network and no file in `/private/tmp`.

Original: 2811 × 2109 pixels, SHA-256
`135ffd0c91bb5ccae3ad12da583d361854c8fd1e68827d72d1337b5302d2ffd8`.

By Cangjie6, 2020-12-20,
[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg),
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
pieces keep the original content; for the glyph extraction, color and recess
changes made in the models, see the
[artwork notice](ARTWORK_NOTICE.md) (in Traditional Chinese).

### Regression fixtures: `test_fixtures/`

The four grayscale PNG files keep the alpha masks of the originally approved
prototypes of 中 (red dragon), 發 (green dragon), 伍萬 (5 of characters) and
東 (east wind). No outline was redrawn. The test scales them to 512 × 512 and
checks that each has an IoU above 0.95 with the rebuilt glyph. The older
color images and comparison images can be cleaned up; these four masks are
still inputs the check needs.

Artwork adapted from Cangjie6's Mahjong_eg_TW.jpg, 2020-12-20, CC BY-SA 4.0.
The adaptation covers perspective correction, outline extraction and removal
of small specks; here only the alpha channel is kept, for the test. For the
full source, license link and notices, see
[ARTWORK_NOTICE.md](ARTWORK_NOTICE.md) (in Traditional Chinese).

## Removed prototypes

The retired color comparisons, early font prototypes, two recess prototypes,
old fonts and the programs only they used are not part of the official rebuild.
Before they were removed, the original photo, the approved outlines, the
official modeling logic and the licenses were kept, and a rebuild into an empty
directory verified the result. The remaining `blender_tiles/`, `recessed/`,
`tiles/`, `tile_base.usdc` and textures are dependencies the finished assets
reference, not caches to delete at will.

The tile body's base geometry and the non-artistic program logic follow the
repository's Apache-2.0. The original photo and the artistic content of the
derived recessed glyph meshes, textures, test masks and previews are
distributed under CC BY-SA 4.0; see `ARTWORK_NOTICE.md`. The retired fonts and
their OFL notices were moved into a backup together, and the official pipeline
no longer depends on any font. The license at the repository root is
unchanged.
