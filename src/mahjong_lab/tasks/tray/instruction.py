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

"""The tray task's instruction, naming the target tile."""

from mahjong_lab.faces import face


def instruction(face_id: str) -> str:
    """E.g. "Pick up the Two Dots tile and place it in the tray.": one
    sentence that varies only in the face's name, as the owner worded it."""
    return f"Pick up the {face(face_id).name} tile and place it in the tray."
