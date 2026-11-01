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

"""Serve a LeRobot policy over openpi's websocket protocol.

VLABench's evaluation client, examples/vlabench/eval.py in the authors' openpi
fork, talks to an openpi policy server. This serves a LeRobot checkpoint the
same way, so the authors' Evaluator, on its fixed track episodes, scores the
checkpoint as it scores theirs.

Each request is an observation as eval.py sends it:

    observation/image, observation/second_image, observation/wrist_image:
        uint8, height x width x 3
    observation/state: 7 floats
    prompt: str

and gets back {"actions": float64, chunk x 7}: the checkpoint's action chunk
after its postprocessor, so absolute when it trained on relative actions.
eval.py executes the first replan_steps of each chunk.

The wire format is openpi_client.msgpack_numpy's: msgpack, with each numpy
array as a map of __ndarray__, data, dtype and shape. Like openpi's server,
it sends the client a metadata map when it connects, answers GET /healthz, and
sends an error's traceback as a text frame before closing.

Run with msgpack and, for a checkpoint with this repository's processor steps
(models.openpi_processors), src/ on the import path:

    PYTHONPATH=src uv run --no-dev --with msgpack python -m vlabench.openpi_server \\
        --policy tc-huang/pi05_vlabench_mahjong --port 8000
"""

import argparse
import asyncio
import http
import logging
import time
import traceback
from typing import Any

import msgpack
import numpy as np
import torch
import websockets.asyncio.server as ws_server
import websockets.frames
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

CAMERAS = {
    "observation/image": "observation.images.image",
    "observation/second_image": "observation.images.second_image",
    "observation/wrist_image": "observation.images.wrist_image",
}

logger = logging.getLogger(__name__)


def pack_array(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_array(obj: dict) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
        )
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def packb(obj: Any) -> bytes:
    return msgpack.packb(obj, default=pack_array)


def unpackb(data: bytes) -> Any:
    return msgpack.unpackb(data, object_hook=unpack_array)


class Policy:
    """A LeRobot checkpoint with its own pre- and postprocessor."""

    def __init__(self, path: str, revision: str | None, device: str) -> None:
        config = PreTrainedConfig.from_pretrained(path, revision=revision)
        config.device = device
        # Compiling takes minutes and serves a single sample at a time.
        if hasattr(config, "compile_model"):
            config.compile_model = False
        self.policy = get_policy_class(config.type).from_pretrained(
            path, config=config, revision=revision
        )
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=path,
            pretrained_revision=revision,
            preprocessor_overrides={"device_processor": {"device": device}},
        )

    def infer(self, obs: dict) -> dict:
        batch: dict[str, Any] = {
            key: torch.from_numpy(np.ascontiguousarray(obs[source]))
            .permute(2, 0, 1)
            .float()
            .div(255)[None]
            for source, key in CAMERAS.items()
        }
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        batch["observation.state"] = torch.from_numpy(state)[None]
        batch["task"] = [str(obs["prompt"])]
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocessor(batch))
            actions = self.postprocessor(chunk)
        return {"actions": actions[0].cpu().numpy().astype(np.float64)}


def health_check(
    connection: ws_server.ServerConnection, request: ws_server.Request
) -> ws_server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


async def serve(policy: Policy, host: str, port: int, metadata: dict) -> None:
    async def handler(websocket: ws_server.ServerConnection) -> None:
        logger.info("Connection from %s opened", websocket.remote_address)
        await websocket.send(packb(metadata))
        while True:
            try:
                message = await websocket.recv()
                if isinstance(message, str):
                    raise TypeError("Expected a msgpack frame, got text")
                obs = unpackb(message)
                start = time.monotonic()
                result = policy.infer(obs)
                result["server_timing"] = {
                    "infer_ms": (time.monotonic() - start) * 1000
                }
                await websocket.send(packb(result))
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    async with ws_server.serve(
        handler,
        host,
        port,
        compression=None,
        max_size=None,
        process_request=health_check,
    ) as server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--policy", required=True, help="checkpoint directory or Hub repo"
    )
    parser.add_argument("--revision", default=None, help="Hub revision of --policy")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    policy = Policy(args.policy, args.revision, args.device)
    metadata = {"policy": args.policy, "revision": args.revision or "main"}
    logger.info("Serving %s on %s:%d", args.policy, args.host, args.port)
    asyncio.run(serve(policy, args.host, args.port, metadata))


if __name__ == "__main__":
    main()
