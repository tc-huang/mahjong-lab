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
from websockets.exceptions import InvalidHandshake
from websockets.sync.client import ClientConnection, connect

from env.remote import protocol

_ERRORS: dict[str, type[Exception]] = {
    "AttributeError": AttributeError,
    "NotImplementedError": NotImplementedError,
    "ValueError": ValueError,
}


class RemoteEnvError(RuntimeError):
    """The server failed a request; the message ends with its traceback."""


def _connect(url: str, timeout: float, stack: contextlib.ExitStack) -> ClientConnection:
    """Connect to url, retrying until timeout seconds have passed, as the
    server listens only once its simulator is up; stack closes it."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            return stack.enter_context(
                connect(url, max_size=None, compression=None, open_timeout=10)
            )
        except (OSError, InvalidHandshake, TimeoutError):
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


class RemoteVectorEnv(gym.vector.VectorEnv):
    def __init__(
        self, url: str, *, connect_timeout: float = 600.0, timeout: float = 300.0
    ):
        """timeout: how long to wait for each reply, e.g. one step."""
        self.timeout = timeout
        self._seq = itertools.count()
        self._stack = contextlib.ExitStack()
        self._connection: ClientConnection | None = _connect(
            url, connect_timeout, self._stack
        )
        try:
            header, _ = self._request({"type": "describe"})
        except BaseException:
            self._stack.close()
            raise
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
        self.observation_space = batch_space(
            self.single_observation_space, self.num_envs
        )
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def _request(self, header: dict, tensors: dict | None = None) -> tuple[dict, dict]:
        if self._connection is None:
            raise RemoteEnvError("the environment is closed")
        seq = next(self._seq)
        self._connection.send(protocol.encode({**header, "seq": seq}, tensors))
        blob = self._connection.recv(timeout=self.timeout)
        if isinstance(blob, str):
            raise RemoteEnvError(f"a text message from the server: {blob[:200]}")
        reply, arrays = protocol.decode(blob)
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
        reply, arrays = self._request(
            {"type": "reset", "seed": seed, "options": options}
        )
        return self._transition(reply, arrays)

    def step(self, actions):
        action = np.asarray(actions, dtype=self.single_action_space.dtype)
        reply, arrays = self._request({"type": "step"}, {"action": action})
        obs, info = self._transition(reply, arrays)
        return obs, arrays["reward"], arrays["terminated"], arrays["truncated"], info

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
