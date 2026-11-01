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

"""The wire format between an environment server and its client.

Each message is one safetensors blob: its tensors are the message's arrays,
and its metadata holds everything else as JSON under "header". Nothing is
pickled, so the two sides may run different Python and package versions. Only
numpy, safetensors and gymnasium are needed, so both sides can import this.

Nested dicts of arrays, such as observations and infos, travel as tensors
keyed by their path ("obs/pixels/front_cam"), the rest of the dict as JSON.
"""

import json
import struct
from typing import Any

import gymnasium as gym
import numpy as np
from safetensors.numpy import load, save

PROTOCOL_VERSION = 1
SEPARATOR = "/"


def encode(header: dict, tensors: dict[str, np.ndarray] | None = None) -> bytes:
    arrays = {
        key: np.ascontiguousarray(value) for key, value in (tensors or {}).items()
    }
    return save(arrays, metadata={"header": json.dumps(header)})


def decode(blob: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """The header and tensors of a message from encode()."""
    (size,) = struct.unpack("<Q", blob[:8])
    metadata = json.loads(blob[8 : 8 + size]).get("__metadata__", {})
    return json.loads(metadata["header"]), load(blob)


def split(tree: dict, prefix: str) -> tuple[dict, dict[str, np.ndarray]]:
    """Split a nested dict into its JSON part and its arrays, keyed by path
    under prefix. Numpy scalars count as arrays."""
    rest: dict = {}
    tensors: dict[str, np.ndarray] = {}
    for key, value in tree.items():
        path = f"{prefix}{SEPARATOR}{key}"
        if isinstance(value, dict):
            sub_rest, sub_tensors = split(value, path)
            tensors |= sub_tensors
            rest[key] = sub_rest
        elif isinstance(value, (np.ndarray, np.generic)):
            tensors[path] = np.asarray(value)
        else:
            rest[key] = value
    return rest, tensors


def join(rest: dict, tensors: dict[str, np.ndarray], prefix: str) -> dict:
    """Undo split()."""
    tree = json.loads(json.dumps(rest))
    start = prefix + SEPARATOR
    for path, value in tensors.items():
        if not path.startswith(start):
            continue
        *parents, leaf = path.removeprefix(start).split(SEPARATOR)
        node = tree
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
    return tree


def pack_values(values: tuple) -> tuple[Any, dict[str, np.ndarray]]:
    """Per-environment results of VectorEnv.call() or get_attr(): arrays of
    one shape stacked into a tensor, anything else as JSON."""
    if values and all(isinstance(v, np.ndarray) for v in values):
        return {"stacked": "values"}, {"values": np.stack(values)}
    return list(values), {}


def unpack_values(packed: Any, tensors: dict[str, np.ndarray]) -> tuple:
    if isinstance(packed, dict) and "stacked" in packed:
        return tuple(tensors[packed["stacked"]])
    return tuple(packed)


def space_to_json(space: gym.Space) -> dict:
    """The gymnasium spaces the environments here use, as JSON. A Box's bounds
    are a number when all of them are equal."""
    if isinstance(space, gym.spaces.Dict):
        return {
            "type": "Dict",
            "spaces": {k: space_to_json(v) for k, v in space.spaces.items()},
        }
    if isinstance(space, gym.spaces.Box):
        bounds = {}
        for name in ("low", "high"):
            value = getattr(space, name)
            uniform = value.size and np.all(value == value.flat[0])
            bounds[name] = value.flat[0].item() if uniform else value.tolist()
        return {
            "type": "Box",
            "shape": list(space.shape),
            "dtype": str(space.dtype),
            **bounds,
        }
    if isinstance(space, gym.spaces.Discrete):
        return {"type": "Discrete", "n": int(space.n), "start": int(space.start)}
    raise TypeError(f"no JSON form for {type(space).__name__}")


def space_from_json(spec: dict) -> gym.Space:
    if spec["type"] == "Dict":
        return gym.spaces.Dict(
            {k: space_from_json(v) for k, v in spec["spaces"].items()}
        )
    if spec["type"] == "Box":
        dtype = np.dtype(spec["dtype"])
        shape = tuple(spec["shape"])
        low = np.broadcast_to(np.asarray(spec["low"], dtype), shape)
        high = np.broadcast_to(np.asarray(spec["high"], dtype), shape)
        return gym.spaces.Box(low=low, high=high, shape=shape, dtype=dtype)
    if spec["type"] == "Discrete":
        return gym.spaces.Discrete(spec["n"], start=spec["start"])
    raise TypeError(f"unknown space type {spec['type']!r}")
