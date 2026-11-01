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

# /// script
# requires-python = ">=3.13"
# dependencies = ["pillow==12.0.0"]
# ///
"""Convert a recorded clip into a looping animated WebP for a README.

A lossy WebP keeps the renders' colors without a GIF's 256-color palette and
dithering, at a fraction of the size: RackTwo's 52 s Isaac Lab clip at 560 px,
10 fps and 10x is about 250 KB, against 1.8 MB as a GIF from to_gif.sh.
ffmpeg decodes and scales the clip; Pillow encodes, as Homebrew's ffmpeg has
no libwebp.

Usage:
    uv run scripts/media/to_webp.py INPUT OUTPUT.webp [--start S] [--duration S] \\
        [--width PX] [--fps N] [--speed X] [--quality Q] [--crop W:H:X:Y]

--speed plays the clip that many times faster; --start and --duration are of
the clip, before the speed-up. --crop is an ffmpeg crop spec, applied before
scaling, e.g. 1280:720:0:0 for the top-left 1280 x 720 of the frame.
"""

import argparse
import subprocess
from pathlib import Path

from PIL import Image


def clip_size(path: Path) -> tuple[int, int]:
    """The (width, height) of the clip's video stream."""
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    width, height = (int(v) for v in out.strip().split(","))
    return width, height


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a clip into a looping animated WebP."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--width", type=int, default=560)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--quality", type=int, default=70)
    parser.add_argument("--crop", default=None)
    args = parser.parse_args()

    if args.crop:
        src_width, src_height = (int(v) for v in args.crop.split(":")[:2])
    else:
        src_width, src_height = clip_size(args.input)
    # Even dimensions, as ffmpeg's scale=-2 rounds them.
    height = round(src_height * args.width / src_width / 2) * 2
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", str(args.start)]
    if args.duration is not None:
        cmd += ["-t", str(args.duration)]
    cmd += [
        "-i",
        str(args.input),
        "-vf",
        (
            (f"crop={args.crop}," if args.crop else "")
            + f"setpts=PTS/{args.speed},fps={args.fps},"
            f"scale={args.width}:{height}:flags=lanczos"
        ),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    size = args.width * height * 3
    frames = [
        Image.frombytes("RGB", (args.width, height), raw[i : i + size])
        for i in range(0, len(raw), size)
    ]
    frames[0].save(
        args.output,
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / args.fps),
        loop=0,
        quality=args.quality,
        method=6,
    )
    print(
        f"{args.output}: {len(frames)} frames, {args.output.stat().st_size // 1024} KB"
    )


if __name__ == "__main__":
    main()
