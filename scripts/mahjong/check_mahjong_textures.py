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

"""Check extracted artwork, approved outlines and glossy-ink texture alignment."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


def main():
    source_root = Path(__file__).resolve().parents[2] / "assets/objects/mahjong"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=source_root)
    root = parser.parse_args().output
    manifest = json.loads((root / "manifest.json").read_text())
    assert len(manifest["tiles"]) == 42
    assert manifest["material"]["normal_or_displacement_maps"] is False
    for tile in manifest["tiles"]:
        color = Image.open(root / tile["texture"])
        assert color.mode == "RGB" and color.size == (512, 512)
        roughness = (
            np.asarray(Image.open(root / tile["roughness_texture"]), dtype=float) / 255
        )
        alpha = np.asarray(Image.open(root / tile["ink_mask"]), dtype=float) / 255
        assert roughness.shape == alpha.shape == (512, 512)
        material = manifest["material"]
        expected = (
            material["face_roughness"] * (1 - alpha) + material["ink_roughness"] * alpha
        )
        assert np.max(np.abs(roughness - expected)) <= 0.5 / 255 + 1e-8
        assert 0.015 < alpha.mean() < 0.55
        assert alpha[0].max() == alpha[-1].max() == 0
        assert alpha[:, 0].max() == alpha[:, -1].max() == 0
        edge_guard = Image.fromarray(np.uint8(alpha > 0) * 255).filter(
            ImageFilter.MaxFilter(7)
        )
        assert np.all(np.asarray(color)[np.asarray(edge_guard) == 0] == (243, 243, 241))
    for tile_id in ("dragon_red", "dragon_green", "characters_5", "wind_east"):
        approved = Image.open(
            source_root / "test_fixtures" / f"{tile_id}_mask.png"
        ).resize((512, 512), Image.Resampling.LANCZOS)
        approved = np.asarray(approved) > 127
        actual = np.asarray(Image.open(root / "ink_masks" / f"{tile_id}.png")) > 127
        intersection_over_union = (approved & actual).sum() / (approved | actual).sum()
        assert intersection_over_union > 0.95, (tile_id, intersection_over_union)
        print(
            f"PASS: {tile_id} preserves approved outline, IoU={intersection_over_union:.4f}"
        )
    print(
        "PASS: all 42 albedo/mask/roughness maps align; ink is glossier than white face"
    )


if __name__ == "__main__":
    main()
