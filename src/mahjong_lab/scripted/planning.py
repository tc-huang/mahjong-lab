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

"""What the scripted policies share as they plan: how finely a line is
solved, how fast their moves go, how far a joint may turn between
neighboring points of a line solved in one batch, how often a push is
drawn, and each episode's own random stream."""

import math

import numpy as np

from mahjong_lab.assets import SO101_JOINTS

LINE_STEP = 0.001
"""How far apart the IK points of a straight line are: the tasks'
tolerances' resolution, as check_reach's grid."""
SPEED_FRACTION = 0.5
"""Of the servos' top speed, at which the fastest joint of a move peaks."""
JUMP_RAD = math.radians(2)
"""Most a joint may turn between neighboring points of a descent solved in
one batch, as MoveIt's Cartesian paths bound theirs: about five times the
largest turn of descents solved point by point, 0.38 deg, and far short of
a change of configuration, tens of degrees."""
POLICY_STREAM = 1
"""The spawn key of the policy's stream within an episode's SeedSequence."""
PUSH_DRAWS = 16
"""Draws of a push before it is left out, each failing when its line leaves
the arm's reach or limits or puts anything below the hover."""
ROLL = SO101_JOINTS.index("wrist_roll")


def policy_rng(seed: int, env_index: int, episode_index: int) -> np.random.Generator:
    """The policy's own stream for an episode, apart from the layout's."""
    sequence = np.random.SeedSequence(
        [seed, env_index, episode_index], spawn_key=(POLICY_STREAM,)
    )
    return np.random.default_rng(sequence)
