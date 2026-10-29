"""A policy checkpoint from the Hub for the eval and dagger jobs, which run
in Isaac Lab's environment: downloaded with the repository's uv environment
into outputs/hub/<repo name>/<revision>, once, and kept out of the page cache
as it loads, which Ray's memory monitor counts against the host."""

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD = (
    "import sys; from huggingface_hub import snapshot_download; "
    "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
)


def checkpoint(repo: str, revision: str) -> Path:
    """repo's checkpoint at revision, downloaded unless it is here."""
    path = ROOT / "outputs/hub" / repo.split("/")[1] / revision
    if not (path / "config.json").exists():
        uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
        subprocess.run(
            [uv, "run", "--frozen", "--no-dev", "python", "-c", DOWNLOAD,
             repo, revision, str(path)],
            cwd=ROOT, env=os.environ, check=True,
        )  # fmt: skip
    return path


def evict(path: Path) -> threading.Event:
    """Drop path's weights from the page cache every 5 s until the event
    returned is set."""
    stop = threading.Event()

    def run() -> None:
        while not stop.is_set():
            for weights in path.glob("*.safetensors"):
                try:
                    fd = os.open(weights, os.O_RDONLY)
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
                    os.close(fd)
                except OSError:
                    pass
            stop.wait(5)

    threading.Thread(target=run, daemon=True).start()
    return stop


def policy_type(path: Path) -> str:
    """The checkpoint's policy, e.g. pi05 or act."""
    return json.loads((path / "config.json").read_text())["type"]
