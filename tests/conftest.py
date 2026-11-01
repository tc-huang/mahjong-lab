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

"""Options for the tests that run the mahjong scene in Isaac Lab."""

from contextlib import ExitStack

import pytest

_kit = ExitStack()


def pytest_addoption(parser):
    parser.addoption(
        "--physics",
        default="newton_mjwarp",
        help="isaacsim_physx needs Isaac Sim; newton_mjwarp and ovphysx run kit-less",
    )
    parser.addoption("--device", default="cpu", help="e.g. cuda:0")
    parser.addoption(
        "--mirabilis",
        default=None,
        help="a quality the session's cameras render in with mirabilis instead"
        " of the engine's renderer, on an engine without Kit",
    )
    parser.addoption(
        "--run-sim",
        action="store_true",
        help="also run the tests marked sim, 5 s or more each on the CPU image",
    )


def pytest_configure(config):
    """Kit, for isaacsim_physx, starts before the tests are collected: its
    USD extensions fail to load once anything, newton among them, has
    imported pxr. It starts once, as it cannot start twice in a process.
    ovphysx starts OVRTX here instead, for its cameras, or with --mirabilis
    nothing of its own."""
    physics = config.getoption("--physics")
    if physics != "newton_mjwarp":
        from mahjong_lab.runtime import session

        _kit.enter_context(
            session(
                physics,
                config.getoption("--device"),
                mirabilis=config.getoption("--mirabilis"),
            )
        )


def pytest_unconfigure(config):
    _kit.close()


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-sim"):
        return
    skip = pytest.mark.skip(
        reason="steps a simulation for 5 s or more; --run-sim runs it"
    )
    for item in items:
        if item.get_closest_marker("sim"):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def physics(request) -> str:
    return request.config.getoption("--physics")


@pytest.fixture(scope="session")
def device(request) -> str:
    return request.config.getoption("--device")


@pytest.fixture(scope="session")
def mirabilis(request) -> str | None:
    """--mirabilis: the quality the tests' cameras render in with mirabilis,
    or None for the engine's renderer."""
    return request.config.getoption("--mirabilis")
