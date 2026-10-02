"""Render a replay bundle from scripts/replay/build_replay_stage.py with Isaac Sim RTX.

Runs inside the Isaac Sim container, from the bundle's root:

    /isaac-sim/python.sh render_replay_isaac_sim.py --out out --video
    /isaac-sim/python.sh render_replay_isaac_sim.py --out out --mode pathtraced --stills 0,-1

The replay stage's bodies are animated by time samples, so each frame only
sets the timeline's time and captures every camera under /World/Cameras with
Replicator; nothing is simulated. --video writes one H.264 MP4 per camera and
a 2 x 2 grid of the close_* cameras; --stills saves the given frames as PNG
(negative counts from the end).
"""

import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--stage", type=Path, default=Path("replay/replay.usdc"))
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--mode", choices=("realtime", "pathtraced"), default="realtime")
# RTX Real-Time 2.0 in Isaac Sim 5 and later.
parser.add_argument("--realtime-mode", default="RealTimePathTracing")
parser.add_argument("--video", action="store_true")
parser.add_argument("--stills", default="")
parser.add_argument("--step", type=int, default=1)
parser.add_argument("--max-frames", type=int, default=0)
parser.add_argument("--close-size", default="1280x720")
parser.add_argument("--wide-size", default="1920x1080")
# Renderer passes per captured frame: accumulation in real-time mode, and
# path-traced samples per pass times this in path-traced mode.
parser.add_argument("--rt-subframes", type=int, default=4)
parser.add_argument("--spp", type=int, default=32)
parser.add_argument("--no-auto-exposure", action="store_true")
# RTX does not white-balance to the tube, so the room dome's 4000 K reads
# orange; render it neutral white instead.
parser.add_argument("--neutral-room", action="store_true")
# Extra Kit arguments, e.g. --kit-arg=--/rtx/verifyDriverVersion/enabled=false.
parser.add_argument("--kit-arg", action="append", default=[])
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "extra_args": args.kit_arg})

import carb.settings
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from PIL import Image


def size(text):
    width, height = map(int, text.split("x"))
    return width, height


def open_stage(path):
    context = omni.usd.get_context()
    context.open_stage(str(path.resolve()))
    for _ in range(20):
        app.update()
    while context.get_stage_loading_status()[2] > 0:
        app.update()
    return context.get_stage()


def configure(settings):
    if args.mode == "realtime":
        settings.set("/rtx/rendermode", args.realtime_mode)
    else:
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", args.spp)
        settings.set("/rtx/pathtracing/totalSpp", args.spp * args.rt_subframes)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    settings.set("/rtx/post/histogram/enabled", not args.no_auto_exposure)
    print(
        f"rendermode={settings.get('/rtx/rendermode')} "
        f"auto_exposure={settings.get('/rtx/post/histogram/enabled')}",
        flush=True,
    )


class Encoder:
    """Raw RGB frames piped to ffmpeg, encoded as H.264."""

    def __init__(self, path, width, height, fps):
        import imageio_ffmpeg

        # fmt: off
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
        ]
        # fmt: on
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)

    def write(self, rgb):
        self.process.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.process.stdin.close()
        assert self.process.wait() == 0, "ffmpeg failed"


def main():
    stage = open_stage(args.stage)
    if args.neutral_room:
        for prim in stage.Traverse():
            if prim.GetTypeName() == "DomeLight":
                prim.GetAttribute("inputs:enableColorTemperature").Set(False)
    configure(carb.settings.get_settings())
    fps = stage.GetTimeCodesPerSecond()
    last = int(stage.GetEndTimeCode())
    cameras = sorted(
        str(prim.GetPath())
        for prim in stage.GetPrimAtPath("/World/Cameras").GetChildren()
    )
    annotators = {}
    for path in cameras:
        name = path.rsplit("/", 1)[-1]
        resolution = size(args.wide_size if name == "wide" else args.close_size)
        product = rep.create.render_product(path, resolution)
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach([product])
        annotators[name] = annotator
    rep.orchestrator.set_capture_on_play(False)
    timeline = omni.timeline.get_timeline_interface()
    args.out.mkdir(parents=True, exist_ok=True)

    def capture(frame):
        timeline.set_current_time(frame / fps)
        rep.orchestrator.step(
            rt_subframes=args.rt_subframes, delta_time=0.0, pause_timeline=True
        )
        return {name: a.get_data()[..., :3] for name, a in annotators.items()}

    # Warm up: the first frames compile shaders and load textures.
    for _ in range(3):
        capture(0)

    stills = [int(f) for f in args.stills.split(",") if f]
    for frame in stills:
        frame = frame if frame >= 0 else last + 1 + frame
        start = time.monotonic()
        for name, rgb in capture(frame).items():
            Image.fromarray(rgb).save(args.out / f"{args.mode}_{name}_{frame:04d}.png")
        print(f"still {frame}: {time.monotonic() - start:.1f} s", flush=True)

    if args.video:
        frames = list(range(0, last + 1, args.step))
        if args.max_frames:
            frames = frames[: args.max_frames]
        rate = fps / args.step
        close = [n for n in annotators if n.startswith("close_")]
        encoders = {
            name: Encoder(
                args.out / f"{args.mode}_{name}.mp4",
                *size(args.wide_size if name == "wide" else args.close_size),
                rate,
            )
            for name in annotators
        }
        grid = None
        if len(close) == 4:
            width, height = size(args.close_size)
            grid = Encoder(
                args.out / f"{args.mode}_grid.mp4", 2 * width, 2 * height, rate
            )
        start = time.monotonic()
        for i, frame in enumerate(frames):
            images = capture(frame)
            for name, rgb in images.items():
                encoders[name].write(rgb)
            if grid:
                rows = [np.hstack([images[close[0]], images[close[1]]])]
                rows.append(np.hstack([images[close[2]], images[close[3]]]))
                grid.write(np.vstack(rows))
            if i % 100 == 0:
                elapsed = time.monotonic() - start
                print(f"frame {frame}/{last}: {elapsed:.0f} s elapsed", flush=True)
        for encoder in [*encoders.values(), *([grid] if grid else [])]:
            encoder.close()
        print(
            f"video: {len(frames)} frames in {time.monotonic() - start:.0f} s",
            flush=True,
        )


try:
    main()
except BaseException:
    # app.close() ends the process, so report the failure before it does.
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    app.close()
    raise
app.close()
