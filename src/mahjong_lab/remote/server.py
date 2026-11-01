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

"""Serve a vector environment over WebSocket, to one client at a time.

The environment is stepped on the thread that calls EnvServer.serve(), which
Isaac Lab requires to be the main one; the connections' threads only hand
messages over. A client's close, or its disconnecting, ends its session but
keeps the environment, so the next client needs no new simulator; serve()
returns on Ctrl+C, or after the first session with once=True.

Only the environment's spaces, reset, step and the call() and get_attr()
names it is given are reachable, never arbitrary attributes.
"""

import json
import queue
import threading
import traceback
from collections.abc import Collection

import numpy as np
from websockets.sync.server import ServerConnection, serve

from mahjong_lab.remote import protocol


class EnvServer:
    def __init__(
        self,
        env,
        *,
        calls: Collection[str] = (),
        attrs: Collection[str] = (),
        extra: dict | None = None,
    ):
        """env: a gymnasium VectorEnv, or anything with its reset(), step(),
        call(), get_attr(), close(), num_envs, single_*_space and metadata.
        calls, attrs: the names a client may call() or get_attr().
        extra: JSON added to the describe reply, e.g. the task's id."""
        self.env = env
        self.calls = frozenset(calls)
        self.attrs = frozenset(attrs)
        self.extra = extra or {}

    def handle(self, header: dict, tensors: dict) -> tuple[dict, dict]:
        """One request's reply, as (header, tensors)."""
        kind = header["type"]
        if kind == "describe":
            return {
                "protocol": protocol.PROTOCOL_VERSION,
                "num_envs": self.env.num_envs,
                "observation_space": protocol.space_to_json(
                    self.env.single_observation_space
                ),
                "action_space": protocol.space_to_json(self.env.single_action_space),
                # Gymnasium's metadata holds enums, e.g. the autoreset mode.
                "metadata": json.loads(json.dumps(self.env.metadata, default=str)),
                "calls": sorted(self.calls),
                "attrs": sorted(self.attrs),
                **self.extra,
            }, {}
        if kind == "reset":
            obs, info = self.env.reset(
                seed=header.get("seed"), options=header.get("options")
            )
            return self._transition({}, obs, info)
        if kind == "step":
            obs, reward, terminated, truncated, info = self.env.step(tensors["action"])
            arrays = {
                "reward": np.asarray(reward, np.float32),
                "terminated": np.asarray(terminated, bool),
                "truncated": np.asarray(truncated, bool),
            }
            return self._transition(arrays, obs, info)
        if kind in ("call", "get_attr"):
            name = header["name"]
            allowed = self.calls if kind == "call" else self.attrs
            if name not in allowed:
                raise AttributeError(f"the server does not allow {kind} {name!r}")
            if kind == "call":
                values = self.env.call(
                    name, *header.get("args", []), **header.get("kwargs", {})
                )
            else:
                values = self.env.get_attr(name)
            packed, arrays = protocol.pack_values(tuple(values))
            return {"values": packed}, arrays
        if kind == "close":
            return {"type": "closed"}, {}
        raise ValueError(f"unknown request type {kind!r}")

    def _transition(self, arrays, obs, info):
        obs_json, obs_tensors = protocol.split(obs, "obs")
        info_json, info_tensors = protocol.split(info, "info")
        return {"obs": obs_json, "info": info_json}, arrays | obs_tensors | info_tensors

    def reply(self, blob: bytes) -> bytes:
        """handle() on an encoded request; errors become an error reply."""
        header: dict = {}
        try:
            header, tensors = protocol.decode(blob)
            reply, arrays = self.handle(header, tensors)
            return protocol.encode({"seq": header.get("seq"), **reply}, arrays)
        # Any failure goes back to the client, which raises it there.
        except Exception as error:  # noqa: BLE001
            return protocol.encode(
                {
                    "seq": header.get("seq"),
                    "type": "error",
                    "error": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                }
            )

    def serve(self, host: str, port: int, *, once: bool = False, ready=None) -> None:
        """Listen at host:port and answer clients, one at a time. ready, if
        given, is set once listening."""
        requests: queue.Queue = queue.Queue()
        busy = threading.Lock()

        def connection_handler(connection: ServerConnection) -> None:
            if not busy.acquire(blocking=False):
                connection.close(code=1013, reason="the server already has a client")
                return
            try:
                for message in connection:
                    if isinstance(message, str):
                        message = message.encode()
                    answer: queue.Queue = queue.Queue(maxsize=1)
                    requests.put((message, answer))
                    connection.send(answer.get())
                    # Requests are small: only a step's carries an array.
                    if protocol.decode(message)[0].get("type") == "close":
                        break
            finally:
                requests.put(None)
                busy.release()

        # 7 MB a step for 4 environments' two 640 x 480 cameras: no size
        # limit, and no deflate, which would cost more CPU than it saves.
        with serve(
            connection_handler, host, port, max_size=None, compression=None
        ) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            print(f"[remote env] listening on ws://{host}:{port}", flush=True)
            if ready is not None:
                ready.set()
            while True:
                try:
                    item = requests.get(timeout=1.0)
                except queue.Empty:
                    continue
                if item is None:
                    print("[remote env] client disconnected", flush=True)
                    if once:
                        return
                    continue
                message, answer = item
                answer.put(self.reply(message))
