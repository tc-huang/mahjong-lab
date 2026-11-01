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

import numpy as np

from models.policy_view import RESOLUTIONS, policy_input

FRAME = np.full((480, 640, 3), 200, np.uint8)


def test_pi0_pads_above_and_below():
    out = policy_input(FRAME, "pi0")

    assert RESOLUTIONS["pi0"] == (224, 224)
    assert out.shape == (224, 224, 3)
    # 640 x 480 resizes to 224 x 168; 56 rows of padding, split evenly.
    assert not out[:28].any() and not out[-28:].any()
    assert (out[28:-28] == 200).all()


def test_smolvla_pads_on_top():
    out = policy_input(FRAME, "smolvla")

    assert out.shape == (512, 512, 3)
    assert not out[:128].any()
    assert (out[128:] == 200).all()


def test_no_antialiasing():
    # Bilinear without antialiasing reads each output pixel from the two
    # source columns around (i + 0.5) * 640 / 224 - 0.5, so a one-pixel line
    # at least a pixel from all of them vanishes; an area filter would keep
    # it as a faint line.
    samples = (np.arange(224) + 0.5) * 640 / 224 - 0.5
    column = next(c for c in range(640) if np.abs(samples - c).min() >= 1.0)
    frame = FRAME.copy()
    frame[:, column] = 0

    out = policy_input(frame, "pi0")

    assert out[28:-28].min() == 200
