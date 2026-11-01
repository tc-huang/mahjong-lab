"""The test job's run (cloud/jobs/test.yaml): the Isaac Lab tests on a GPU,
those marked sim among them (--run-sim), on PHYSICS, e.g. ovphysx, which
the CPU image cannot run. Runs in Isaac Lab's environment from the
repository's root.

pytest goes into Isaac Lab's environment at the repository's version; the
tests are tests/test_mahjong_*.py, the others needing LeRobot or OpenCV,
which that environment lacks. PYTEST_ARGS go to pytest last, e.g. -k
feedforward. The junit report goes to outputs/test/NAME/junit.xml. DEVICE
is cuda:0 by default. Exits with pytest's code.
"""

import os
import shlex
import subprocess
import sys

from job_common import ROOT, UV

PYTEST = "pytest==9.1.1"
"""The uv environment's pytest."""


def main() -> None:
    env = os.environ
    subprocess.run(
        [UV, "pip", "install", "-q", "--python", sys.executable, PYTEST], check=True
    )
    out = ROOT / "outputs/test" / (env.get("NAME") or "test")
    out.mkdir(parents=True, exist_ok=True)
    tests = sorted(str(p) for p in (ROOT / "tests").glob("test_mahjong_*.py"))
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--run-sim"]
    cmd += ["--physics", env.get("PHYSICS") or "isaacsim_physx"]
    cmd += ["--device", env.get("DEVICE") or "cuda:0"]
    cmd += [f"--junitxml={out / 'junit.xml'}", *tests]
    cmd += shlex.split(env.get("PYTEST_ARGS", ""))
    sys.exit(subprocess.run(cmd, cwd=ROOT, check=False).returncode)


if __name__ == "__main__":
    main()
