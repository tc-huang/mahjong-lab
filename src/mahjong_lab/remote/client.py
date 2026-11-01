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

"""A gymnasium VectorEnv whose environments run in an EnvServer.

It forwards reset(), step(), call(), get_attr() and close() to the server,
which may run in another Python environment or container, and takes its
spaces and metadata from the server's describe reply, kept as `description`.
"""

import contextlib
import itertools
import time

import gymnasium as gym
import numpy as np
from gymnasium.vector.utils import batch_space
from websockets.exceptions import ConnectionClosed, InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from mahjong_lab.remote import protocol

# Raised again as themselves; LeRobot falls back on them. Any other error the
# server forwards comes as RemoteEnvError.
_ERRORS: dict[str, type[Exception]] = {
    "AttributeError": AttributeError,
    "NotImplementedError": NotImplementedError,
    "ValueError": ValueError,
}


# Where a step's time goes on the client, as report_every prints it: encoding
# the action, the step's round trip (the server's step, both sides' transfer
# and its encoding of the reply), decoding the reply, other requests such as
# render, and the caller between steps, e.g. LeRobot's processing and policy.
_STAGES = ("encode", "round trip", "decode", "other requests", "caller")


class RemoteEnvError(RuntimeError):
    """The server failed a request; the message ends with its traceback."""


def _connect(url: str, timeout: float, stack: contextlib.ExitStack) -> ClientConnection:
    """Connect to url, retrying until timeout seconds have passed, as the
    server listens only once its simulator is up; stack closes it. Docker's
    published port accepts a connection and closes it while nothing in the
    container listens, so a handshake closed early is retried too."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return stack.enter_context(
                connect(url, max_size=None, compression=None, open_timeout=10)
            )
        except (OSError, InvalidHandshake, ConnectionClosed, TimeoutError):
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


class RemoteVectorEnv(gym.vector.VectorEnv):
    def __init__(
        self,
        url: str,
        *,
        connect_timeout: float = 600.0,
        timeout: float = 300.0,
        report_every: int = 0,
    ):
        """timeout: how long to wait for each reply, e.g. one step.
        report_every: print where the time per step went every that many
        steps; 0 never does."""
        self.timeout = timeout
        self.report_every = report_every
        self.timing = dict.fromkeys(_STAGES, 0.0)
        self.timed_steps = 0
        self._stepped_at: float | None = None
        self._seq = itertools.count()
        self._stack = contextlib.ExitStack()
        self._connection: ClientConnection | None = _connect(
            url, connect_timeout, self._stack
        )
        try:
            header, _ = self._request({"type": "describe"})
            if header["protocol"] != protocol.PROTOCOL_VERSION:
                raise RemoteEnvError(
                    f"the server speaks protocol {header['protocol']}, "
                    f"this client {protocol.PROTOCOL_VERSION}"
                )
            self.description = header
            self.num_envs = header["num_envs"]
            self.metadata = header["metadata"]
            self.render_mode = self.metadata.get("render_mode")
            self.single_observation_space = protocol.space_from_json(
                header["observation_space"]
            )
            self.single_action_space = protocol.space_from_json(header["action_space"])
        except BaseException:
            self._stack.close()
            raise
        self.observation_space = batch_space(
            self.single_observation_space, self.num_envs
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def _request(self, header: dict, tensors: dict | None = None) -> tuple[dict, dict]:
        if self._connection is None:
            raise RemoteEnvError("the environment is closed")
        seq = next(self._seq)
        start = time.perf_counter()
        message = protocol.encode({**header, "seq": seq}, tensors)
        encoded = time.perf_counter()
        self._connection.send(message)
        blob = self._connection.recv(timeout=self.timeout)
        received = time.perf_counter()
        if isinstance(blob, str):
            raise RemoteEnvError(f"a text message from the server: {blob[:200]}")
        reply, arrays = protocol.decode(blob)
        decoded = time.perf_counter()
        if header["type"] == "step":
            self.timing["encode"] += encoded - start
            self.timing["round trip"] += received - encoded
            self.timing["decode"] += decoded - received
        elif self._stepped_at is not None:
            # Made by the caller between steps, so part of its time.
            self.timing["other requests"] += decoded - start
        if reply.get("type") == "error":
            error = _ERRORS.get(reply["error"], RemoteEnvError)
            raise error(f"{reply['message']}\n\nOn the server:\n{reply['traceback']}")
        if reply.get("seq") != seq:
            raise RemoteEnvError(f"reply {reply.get('seq')} to request {seq}")
        return reply, arrays

    def _transition(self, reply, arrays):
        return protocol.join(reply["obs"], arrays, "obs"), protocol.join(
            reply["info"], arrays, "info"
        )

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            seed = (
                int(seed)
                if isinstance(seed, (int, np.integer))
                else [int(s) for s in seed]
            )
        # The caller's time between episodes, e.g. writing videos, and the
        # reset itself are no step's.
        self._stepped_at = None
        reply, arrays = self._request(
            {"type": "reset", "seed": seed, "options": options}
        )
        return self._transition(reply, arrays)

    def step(self, actions):
        start = time.perf_counter()
        if self._stepped_at is not None:
            self.timing["caller"] += start - self._stepped_at
        action = np.asarray(actions, dtype=self.single_action_space.dtype)
        reply, arrays = self._request({"type": "step"}, {"action": action})
        obs, info = self._transition(reply, arrays)
        self._stepped_at = time.perf_counter()
        self._report()
        return obs, arrays["reward"], arrays["terminated"], arrays["truncated"], info

    def _report(self) -> None:
        self.timed_steps += 1
        if not self.report_every or self.timed_steps < self.report_every:
            return
        # The caller's time includes the other requests it made.
        self.timing["caller"] -= self.timing["other requests"]
        stages = ", ".join(
            f"{name} {1000 * total / self.timed_steps:.0f} ms"
            for name, total in self.timing.items()
        )
        print(f"[remote env client] per step over {self.timed_steps}: {stages}")
        self.timing = dict.fromkeys(_STAGES, 0.0)
        self.timed_steps = 0

    def call(self, name: str, *args, **kwargs) -> tuple:
        reply, arrays = self._request(
            {"type": "call", "name": name, "args": list(args), "kwargs": kwargs}
        )
        return protocol.unpack_values(reply["values"], arrays)

    def get_attr(self, name: str) -> tuple:
        reply, arrays = self._request({"type": "get_attr", "name": name})
        return protocol.unpack_values(reply["values"], arrays)

    def render(self):
        return self.call("render")

    def close_extras(self, **kwargs) -> None:
        if self._connection is None:
            return
        try:
            self._request({"type": "close"})
        finally:
            self._stack.close()
            self._connection = None
