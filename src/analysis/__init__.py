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

"""Offline analysis of trained policies, of their evaluations and of the
engines' renders: whether a policy reads its instruction (instruction_probe),
how closely it replays its training data by phase (grasp_probe), whether
pi0.5's vision encoder tells the faces apart (face_probe), a reach
evaluation's summary (reach_eval_summary), how far a tray evaluation's
episodes got (analyze_tray), and how two engines' captures of the same scenes
differ (compare_renders). Each runs as python -m analysis.<name>."""
