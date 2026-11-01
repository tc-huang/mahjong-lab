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

import contextlib
import socket
import threading
from typing import ClassVar

import gymnasium as gym
import numpy as np
import pytest
from websockets.exceptions import ConnectionClosedError

from mahjong_lab.remote import client, protocol
from mahjong_lab.remote.client import RemoteEnvError, RemoteVectorEnv
from mahjong_lab.remote.server import EnvServer

NUM_ENVS = 2


class Toy(gym.Env):
    """Moves a point by the action; succeeds on its third step."""

    metadata: ClassVar[dict] = {"render_fps": 30}
    task_description = "Move the point."
    _max_episode_steps = 5

    def __init__(self):
        self.observation_space = gym.spaces.Dict(
            {
                "agent_pos": gym.spaces.Box(-10, 10, (2,), np.float32),
                "pixels": gym.spaces.Dict(
                    {"cam": gym.spaces.Box(0, 255, (4, 6, 3), np.uint8)}
                ),
            }
        )
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)

    def _obs(self):
        frame = np.full((4, 6, 3), self.t, np.uint8)
        return {"agent_pos": self.pos.copy(), "pixels": {"cam": frame}}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = self.np_random.uniform(-1, 1, 2).astype(np.float32)
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.pos += action
        self.t += 1
        success = self.t >= 3
        return self._obs(), 1.0, success, False, {"is_success": success}

    def render(self):
        return self._obs()["pixels"]["cam"]


def make_vector_env():
    return gym.vector.SyncVectorEnv([Toy] * NUM_ENVS)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(server: EnvServer) -> tuple[int, threading.Thread]:
    """Serve one session in a thread; returns the port and the thread."""
    port, ready = free_port(), threading.Event()
    thread = threading.Thread(
        target=server.serve,
        args=("127.0.0.1", port),
        kwargs={"once": True, "ready": ready},
        daemon=True,
    )
    thread.start()
    ready.wait(10)
    return port, thread


@pytest.fixture
def remote():
    server = EnvServer(
        make_vector_env(),
        calls=("render", "task_description"),
        attrs=("task_description",),
        extra={"task": "Toy-v0"},
    )
    port, thread = start(server)
    env = RemoteVectorEnv(f"ws://127.0.0.1:{port}", connect_timeout=10, timeout=10)
    yield env
    env.close()
    thread.join(10)
    assert not thread.is_alive()


def assert_tree_equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            assert_tree_equal(a[key], b[key])
        else:
            np.testing.assert_array_equal(a[key], b[key])
            assert np.asarray(a[key]).dtype == np.asarray(b[key]).dtype


def test_encode_decode_round_trip():
    tensors = {
        "a": np.arange(6, dtype=np.float32).reshape(2, 3),
        "flags": np.array([True, False]),
        "frame": np.zeros((2, 4, 6, 3), np.uint8),
        "scalar": np.asarray(np.float32(1.5)),
    }
    header, out = protocol.decode(protocol.encode({"type": "x", "n": [1, 2]}, tensors))
    assert header == {"type": "x", "n": [1, 2]}
    assert_tree_equal(out, tensors)
    assert protocol.decode(protocol.encode({"type": "y"})) == ({"type": "y"}, {})


def test_split_join_round_trip():
    tree = {
        "pixels": {"side": np.ones((2, 2, 3), np.uint8)},
        "agent_pos": np.zeros(3, np.float32),
        "done": np.bool_(True),
        "label": "x",
    }
    rest, tensors = protocol.split(tree, "obs")
    assert rest == {"pixels": {}, "label": "x"}
    assert set(tensors) == {"obs/pixels/side", "obs/agent_pos", "obs/done"}
    assert_tree_equal(protocol.join(rest, tensors, "obs"), tree)


def test_space_round_trip():
    space = gym.spaces.Dict(
        {
            "q": gym.spaces.Box(-np.inf, np.inf, (6,), np.float32),
            "bounded": gym.spaces.Box(
                np.array([-1, 0], np.float32), np.array([1, 2], np.float32)
            ),
            "image": gym.spaces.Box(0, 255, (4, 6, 3), np.uint8),
            "choice": gym.spaces.Discrete(3, start=1),
        }
    )
    assert protocol.space_from_json(protocol.space_to_json(space)) == space


def test_remote_matches_local(remote):
    local = make_vector_env()
    assert remote.num_envs == NUM_ENVS
    assert remote.single_observation_space == local.single_observation_space
    assert remote.action_space == local.action_space
    assert remote.metadata["render_fps"] == 30
    assert remote.description["task"] == "Toy-v0"

    seeds = [3, 4]
    obs_l, _ = local.reset(seed=seeds)
    obs_r, _ = remote.reset(seed=seeds, options={"lerobot_new_rollout": True})
    assert_tree_equal(obs_r, obs_l)
    for _ in range(3):
        action = local.action_space.sample()
        out_l = local.step(action)
        out_r = remote.step(action)
        assert_tree_equal(out_r[0], out_l[0])
        for got, want in zip(out_r[1:4], out_l[1:4], strict=True):
            np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(out_r[4]["is_success"], out_l[4]["is_success"])
    assert out_r[2].all()


def test_call_and_get_attr(remote):
    remote.reset(seed=0)
    assert remote.call("task_description") == ("Move the point.",) * NUM_ENVS
    assert remote.get_attr("task_description") == ("Move the point.",) * NUM_ENVS
    frames = remote.render()
    assert len(frames) == NUM_ENVS and frames[0].shape == (4, 6, 3)


def test_only_allowed_names(remote):
    with pytest.raises(AttributeError, match="does not allow"):
        remote.call("close")
    with pytest.raises(AttributeError, match="does not allow"):
        remote.get_attr("np_random")


def test_server_errors_reach_the_client(remote):
    remote.reset(seed=0)
    with pytest.raises((RemoteEnvError, ValueError), match="On the server"):
        remote.step(np.zeros((NUM_ENVS, 5), np.float32))
    # The session survives a failed request.
    assert remote.call("task_description")[0] == "Move the point."


def test_another_protocol_closes_the_connection():
    port, thread = start(EnvServer(make_vector_env(), extra={"protocol": 0}))
    with pytest.raises(RemoteEnvError, match="protocol 0"):
        RemoteVectorEnv(f"ws://127.0.0.1:{port}", connect_timeout=10, timeout=10)
    # The server ends its one session only once the client has disconnected.
    thread.join(10)
    assert not thread.is_alive()


def test_report_every_prints_the_stages(remote, capsys):
    remote.report_every = 2
    remote.reset(seed=0)
    for _ in range(2):
        remote.step(np.zeros((NUM_ENVS, 2), np.float32))
        remote.render()
    line = capsys.readouterr().out.strip()
    assert line.startswith("[remote env client] per step over 2: ")
    for stage in ("encode", "round trip", "decode", "other requests", "caller"):
        assert f"{stage} " in line
    assert remote.timed_steps == 0


def test_report_leaves_out_the_time_between_episodes(remote, capsys, monkeypatch):
    clock = iter(float(t) for t in range(1000))
    monkeypatch.setattr(
        "mahjong_lab.remote.client.time.perf_counter", lambda: next(clock)
    )
    remote.report_every = 2
    remote.reset(seed=0)
    remote.step(np.zeros((NUM_ENVS, 2), np.float32))
    remote.reset(seed=1)
    remote.step(np.zeros((NUM_ENVS, 2), np.float32))
    line = capsys.readouterr().out
    assert "caller 0 ms" in line


def test_connect_retries_a_handshake_closed_early(monkeypatch):
    """Docker's published port closes a connection while nothing in the
    container listens yet."""
    attempts = []

    def connect(url, **kwargs):
        attempts.append(url)
        if len(attempts) == 1:
            raise ConnectionClosedError(None, None)
        return contextlib.nullcontext("connection")

    monkeypatch.setattr(client, "connect", connect)
    monkeypatch.setattr(client.time, "sleep", lambda seconds: None)
    with contextlib.ExitStack() as stack:
        assert client._connect("ws://server", 10.0, stack) == "connection"
    assert attempts == ["ws://server", "ws://server"]
