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

"""Extract all 42 reference faces and author flat, glossy-paint texture maps.

Artwork: Cangjie6, Mahjong_eg_TW.jpg, CC-BY-SA-4.0. See ARTWORK_NOTICE.md.
Requires Pillow, NumPy and SciPy in an existing isolated Python environment.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from mahjong_config import (
    APPROVED_QUADS,
    BACK,
    BLACK,
    FACE,
    GREEN,
    RED,
    ROOT,
    tile_definitions,
)
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

SIZE = (660, 870)
# On the owner's tiles the white face is what reflects; the ink in the
# grooves has a sheen but keeps its color. Estimates, not measurements.
INK_ROUGHNESS = 0.34
FACE_ROUGHNESS = 0.16
SOURCE_URL = "https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg"
SOURCE_SHA256 = "135ffd0c91bb5ccae3ad12da583d361854c8fd1e68827d72d1337b5302d2ffd8"


def source_cell(tile):
    suit = tile["suit"]
    if suit in ("dots", "bamboo", "characters"):
        return {"dots": 0, "bamboo": 1, "characters": 2}[suit], tile["number"] - 1
    if suit == "wind":
        return 3, ("wind_east", "wind_south", "wind_west", "wind_north").index(
            tile["id"]
        )
    if suit == "dragon":
        return 3, 4 + ("dragon_red", "dragon_green", "dragon_white").index(tile["id"])
    return 4, tile["number"] - 1 + (4 if suit == "flower" else 0)


def face_quad(tile):
    if tile["id"] in APPROVED_QUADS:
        return APPROVED_QUADS[tile["id"]]
    row, col = source_cell(tile)
    xs = (0, 203, 405, 607, 809, 1013, 1215, 1418, 1620, 1824)
    ys = (0, 274, 548, 822, 1096, 1368)
    left, right = xs[col] + 7, xs[col + 1] - 7
    top, bottom = ys[row] + 6, ys[row + 1] - 7
    return ((left, top), (left, bottom), (right, bottom), (right, top))


def cleanup(mask, island_area=16, hole_area=90):
    labels, _ = ndimage.label(mask)
    areas = np.bincount(labels.ravel())
    keep = areas > island_area
    keep[0] = False
    mask = keep[labels]
    holes, _ = ndimage.label(~mask)
    areas = np.bincount(holes.ravel())
    fill = areas <= hole_area
    fill[0] = False
    fill[
        np.unique(np.concatenate((holes[0], holes[-1], holes[:, 0], holes[:, -1])))
    ] = False
    return mask | fill[holes]


def extract(rectified):
    rgb = np.asarray(rectified, dtype=np.int16)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    red_mask = (red - green > 25) & (red - blue > 15) & (green < 185)
    green_mask = (green - red > 4) & (green - blue > 5) & (rgb.max(axis=2) < 190)
    dark = rgb.max(axis=2) < 170
    foreground = dark | red_mask | green_mask
    foreground[:26] = foreground[-26:] = False
    foreground[:, :26] = foreground[:, -26:] = False
    foreground = cleanup(foreground)
    mask = Image.fromarray(foreground.astype(np.uint8) * 255)
    mask = mask.filter(ImageFilter.MedianFilter(3)).filter(
        ImageFilter.GaussianBlur(0.65)
    )
    alpha = np.asarray(mask, dtype=np.float32) / 255
    color_labels = np.zeros(foreground.shape, dtype=np.uint8)
    color_labels[green_mask] = 1
    color_labels[red_mask] = 2
    components, count = ndimage.label(foreground)
    for component in range(1, count + 1):
        region = components == component
        red_share = red_mask[region].mean()
        green_share = green_mask[region].mean()
        if red_share > 0.15 and green_share > 0.15:
            continue
        color_labels[region] = 2 if red_share > 0.15 else 1 if green_share > 0.15 else 0
    # Classify reflected pinholes by their nearest painted pixel, not white RGB.
    seeds = dark | red_mask | green_mask
    nearest = ndimage.distance_transform_edt(
        ~seeds, return_distances=False, return_indices=True
    )
    color_labels = color_labels[tuple(nearest)]
    swatches = np.array(
        [ImageColor.getrgb(c) for c in (BLACK, GREEN, RED)], dtype=np.float32
    )
    paint = swatches[color_labels]
    base = np.array(ImageColor.getrgb(FACE), dtype=np.float32)
    albedo = alpha[..., None] * paint + (1 - alpha[..., None]) * base
    albedo = Image.fromarray(np.uint8(np.clip(albedo, 0, 255))).resize(
        (512, 512), Image.Resampling.LANCZOS
    )
    mask = mask.resize((512, 512), Image.Resampling.LANCZOS)
    coverage = np.asarray(mask, dtype=np.float32) / 255
    roughness = Image.fromarray(
        np.uint8(
            np.round(255 * (FACE_ROUGHNESS * (1 - coverage) + INK_ROUGHNESS * coverage))
        )
    )
    assert 0.015 < coverage.mean() < 0.55
    assert np.asarray(mask)[0].max() == 0 and np.asarray(mask)[-1].max() == 0
    return albedo, roughness, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        nargs="?",
        help="Defaults to bundled, hash-verified source chunks",
    )
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    source_bytes = (
        args.source.read_bytes()
        if args.source
        else b"".join(
            (ROOT / "source" / f"Mahjong_eg_TW.jpg.part-{part}").read_bytes()
            for part in "abc"
        )
    )
    source = Image.open(io.BytesIO(source_bytes)).convert("RGB")
    assert source.size == (2811, 2109), "Use the original Wikimedia photograph"
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    assert source_hash == SOURCE_SHA256, "Unexpected source image content"
    output = args.output
    for name in ("textures", "roughness", "ink_masks"):
        (output / name).mkdir(parents=True, exist_ok=True)
    tiles = tile_definitions()
    board = Image.new("RGB", (1510, 1255), "#E5E7E6")
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default(size=18)
    draw.text(
        (25, 15),
        "TAIWAN MAHJONG / 42 PHOTO-EXTRACTED FACES / 29 x 22 mm",
        fill=BLACK,
        font=font,
    )
    for tile in tiles:
        quad = face_quad(tile)
        coords = tuple(
            v * source.size[i % 2] / (1824 if i % 2 == 0 else 1368)
            for i, v in enumerate(v for point in quad for v in point)
        )
        rectified = source.transform(
            SIZE, Image.Transform.QUAD, coords, Image.Resampling.BICUBIC
        )
        albedo, roughness, mask = extract(rectified)
        for field, folder, image in (
            ("texture", "textures", albedo),
            ("roughness_texture", "roughness", roughness),
            ("ink_mask", "ink_masks", mask),
        ):
            relative = f"{folder}/{tile['id']}.png"
            image.save(output / relative)
            tile[field] = relative
            tile["sha256" if field == "texture" else field + "_sha256"] = (
                hashlib.sha256((output / relative).read_bytes()).hexdigest()
            )
        tile["source_quad"] = quad
        row, col = source_cell(tile)
        x, y = 25 + 165 * col, 65 + 232 * row
        board.paste(albedo.resize((143, 189), Image.Resampling.LANCZOS), (x, y))
        draw.text(
            (x, y + 193),
            tile["id"].replace("characters", "wan").replace("chrysanthemum", "mum"),
            fill=BLACK,
            font=ImageFont.load_default(size=13),
        )
    draw.text(
        (25, 1230),
        "Source: Cangjie6 / Mahjong_eg_TW.jpg / CC BY-SA 4.0. Reflections are rendered, not baked into color.",
        fill=BLACK,
        font=font,
    )
    board.save(output / "faces_extracted.jpg", quality=94)
    manifest = {
        "unique_faces": 42,
        "tile_count": 144,
        "back_srgb": BACK,
        "face_srgb": FACE,
        "style": "Photo-extracted outlines and colors; no font substitution; flat glossy ink",
        "artwork_source": SOURCE_URL,
        "artwork_source_sha256": source_hash,
        "artwork_author": "Cangjie6",
        "artwork_license": "CC-BY-SA-4.0",
        "artwork_notice": "ARTWORK_NOTICE.md",
        "physical_face_mm": [22, 29],
        "material": {
            "ink_roughness": INK_ROUGHNESS,
            "face_roughness": FACE_ROUGHNESS,
            "metallic": 0,
            "normal_or_displacement_maps": False,
        },
        "tiles": tiles,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        f"PASS: 42 extracted faces, 42 roughness maps, 42 ink masks; source={source_hash}"
    )


if __name__ == "__main__":
    main()
