"""Records a web viewer page with headless Chromium into a .webm file.

Usage: python record_page.py URL OUT_DIR WARMUP_SECONDS RECORD_SECONDS

Environment variables:
  REC_WIDTH, REC_HEIGHT: viewport and video size, 1280x720 by default.
  REC_CLICKS: "x,y;x,y" points clicked after the warm-up, e.g. to dismiss
    overlays before the part of the video that gets kept.
"""

import asyncio
import os
import sys
import time

from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright

WIDTH = int(os.environ.get("REC_WIDTH", "1280"))
HEIGHT = int(os.environ.get("REC_HEIGHT", "720"))


async def main(url: str, out_dir: str, warmup: float, seconds: float) -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            args=[
                "--ignore-gpu-blocklist",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
            ]
        )
        context = await browser.new_context(
            viewport={"width": WIDTH, "height": HEIGHT},
            # The container locale (en-US@posix) is not a valid BCP 47 tag and
            # crashes the viewer's Intl calls.
            locale="en-US",
            record_video_dir=out_dir,
            record_video_size={"width": WIDTH, "height": HEIGHT},
        )
        page = await context.new_page()
        start = time.monotonic()
        await page.goto(url)
        await page.wait_for_timeout(warmup * 1000)
        for point in filter(None, os.environ.get("REC_CLICKS", "").split(";")):
            x, y = (float(v) for v in point.split(","))
            await page.mouse.click(x, y)
            await page.wait_for_timeout(500)
        await page.mouse.move(WIDTH - 1, HEIGHT - 1)
        # The warm-up is part of the video; print its offset so ffmpeg can trim it.
        print(f"TRIM_START={time.monotonic() - start:.2f}", flush=True)
        try:
            await page.screenshot(path=f"{out_dir}/still.png", timeout=10_000)
        except PlaywrightTimeoutError:
            print("screenshot skipped: page too busy", flush=True)
        await page.wait_for_timeout(seconds * 1000)
        await context.close()
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])))
