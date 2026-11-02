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

"""ssh, and bringing a rented instance up: wait for ssh, check the host,
upload what package made and start the run."""

import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from launcher import api, store

SSH_KEY = Path(os.environ.get("VAST_SSH_KEY", Path.home() / ".ssh/id_ed25519"))
SELF_STOP = (Path(__file__).parent / "host_scripts/self_stop.sh").read_text()
SELF_STOP_GRACE_MINUTES = 15
"""How long after DONE the instance stops itself by default: time for this
machine to bring an evaluation's results home (about 320 MB) and destroy it."""
BOOT_MINUTES = 30
SSH_MINUTES = 5
"""A new instance whose container has run this long with ssh refused is
destroyed: on 2026-10-23 the hosts that answered did within a minute of
running, and three that had not after 5 minutes never did, in 12 to 20;
on 2026-10-30 two answered within 30 s and one had not in 8 minutes."""
STATUS_MINUTES = 10
"""A new instance with no status at all this long is destroyed: hosts that
started showed loading or running within a minute; one showed nothing for
20 minutes and never started."""
ERROR_MINUTES = 3
"""A new instance whose status message reports an error this long is
destroyed: one host repeated "docker_build() error writing dockerfile" for
16 minutes."""
MIN_DOWN_MBPS = 20.0
"""[MB/s] Setup fetches about 15 GB, Isaac Sim's and PyTorch's wheels and
pi0.5's checkpoint: some 13 minutes at this, where good hosts did 80 to 90.
An offer's listed bandwidth was no guide, one host fetching at 1 MB/s."""
SPEED_URLS = (
    "https://huggingface.co/lerobot/pi05_base/resolve/main/model.safetensors",
    "https://download.pytorch.org/whl/cu128/torch-2.7.1%2Bcu128-cp312-cp312-manylinux_2_28_x86_64.whl",
)
"""Large files where setup's downloads come from, the Hub and PyTorch's."""


def ssh_args(state: dict, command: str) -> list[str]:
    return [
        "ssh", "-i", str(SSH_KEY), "-o", "IdentitiesOnly=yes",
        "-p", str(state["ssh_port"]),
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20",
        "-o", "ServerAliveInterval=15",
        f"root@{state['ssh_host']}", command,
    ]  # fmt: skip


def ssh(state: dict, command: str, data: bytes | None = None, check: bool = True):
    args = ssh_args(state, command)
    return subprocess.run(args, input=data, check=check, capture_output=True)


def download_mbps(state: dict, seconds: int = 8) -> float | None:
    """The slowest of the instance's downloads of SPEED_URLS, each for up
    to seconds [MB/s]; None without curl there."""
    script = (
        "command -v curl >/dev/null || exit 3; for u in "
        + " ".join(shlex.quote(u) for u in SPEED_URLS)
        + f'; do curl -sL -o /dev/null --max-time {seconds} -w "%{{speed_download}}\\n" "$u"; done'
    )
    reply = ssh(state, script, check=False)
    speeds = [float(x) for x in reply.stdout.decode().split()]
    if reply.returncode == 3 or not speeds:
        return None
    return min(speeds) / 1e6


def cpu_quota(state: dict) -> tuple[int, float | None] | None:
    """The cores the instance's container sees, and the cores its cgroup's
    quota allows, None without a quota; None if they cannot be read."""
    script = (
        "nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null || "
        "echo $(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us) "
        "$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
    )
    words = ssh(state, script, check=False).stdout.decode().split()
    try:
        seen, quota, period = int(words[0]), words[1], int(words[2])
        return seen, None if quota in ("max", "-1") else int(quota) / period
    except (IndexError, ValueError):
        return None


def self_stop_command(grace_s: float, cap: float) -> str:
    """Replace any self-stop already watching, then start one."""
    return (
        "kill $(cat ~/self_stop.pid 2>/dev/null) 2>/dev/null; "
        f"setsid nohup bash ~/self_stop.sh {int(grace_s)} {int(cap)} "
        "> ~/self_stop.log 2>&1 < /dev/null &"
    )


def _destroy_and_exit(state: dict, reason: str) -> None:
    api.destroy(state["id"])
    sys.exit(f"{reason}; destroyed")


def _wait_for_ssh(state: dict, reuse: bool) -> None:
    """Wait until ssh answers. A new instance holds nothing, so one that shows
    it will not start is destroyed; one reused may hold what a run made, and
    is left as it is."""
    deadline = (time.time() if reuse else state["created"]) + BOOT_MINUTES * 60
    running_since = error_since = None
    # A fixed beat, whatever the requests and ssh tries in between take.
    beat = time.monotonic()
    while time.time() < deadline:
        info = api.instance(state["id"])
        status = info.get("actual_status")
        if info and not state.get("key_attached"):
            # The account's key alone was refused.
            api.attach_key(state["id"], SSH_KEY.with_suffix(".pub"))
            state["key_attached"] = True
            store.save(state)
        if status == "running" and info.get("ssh_host"):
            state.update(ssh_host=info["ssh_host"], ssh_port=info["ssh_port"])
            store.save(state)
            if ssh(state, "true", check=False).returncode == 0:
                print(
                    time.strftime("%H:%M:%S"),
                    f"ssh up: {state['ssh_host']}:{state['ssh_port']}",
                )
                return
            running_since = running_since or time.time()
        if "error" in (info.get("status_msg") or "").lower():
            error_since = error_since or time.time()
        else:
            error_since = None
        if not reuse:
            now = time.time()
            if error_since and now - error_since > ERROR_MINUTES * 60:
                _destroy_and_exit(state, f"an error status for {ERROR_MINUTES} minutes")
            if running_since and now - running_since > SSH_MINUTES * 60:
                _destroy_and_exit(
                    state, f"ssh refused {SSH_MINUTES} minutes after running"
                )
            silent = not status and not info.get("status_msg")
            if silent and now - state["created"] > STATUS_MINUTES * 60:
                _destroy_and_exit(state, f"no status after {STATUS_MINUTES} minutes")
        print(time.strftime("%H:%M:%S"), status, (info.get("status_msg") or "")[:300])
        beat += 20
        time.sleep(max(0.0, beat - time.monotonic()))
    if reuse:
        sys.exit(f"no ssh after {BOOT_MINUTES} minutes; instance left as it is")
    _destroy_and_exit(state, f"no ssh after {BOOT_MINUTES} minutes")


def _check_downloads(state: dict, min_down_mbps: float) -> None:
    mbps = download_mbps(state)
    if mbps is None:
        print("no curl on the instance; downloads not timed")
    elif mbps < min_down_mbps:
        _destroy_and_exit(state, f"downloads at {mbps:.1f} MB/s, under {min_down_mbps}")
    else:
        print(time.strftime("%H:%M:%S"), f"downloads at {mbps:.1f} MB/s")


def _report_cores(state: dict) -> None:
    cores = cpu_quota(state)
    if cores is None:
        print("cores: not read")
        return
    seen, quota = cores
    print(
        f"cores: {seen} seen, "
        + ("no quota" if quota is None else f"quota {quota:.1f}")
    )
    if quota is not None and quota < seen / 2:
        # OpenMP sizes its pools by the cores seen, and the idle threads spin
        # through the quota: on 2026-10-23 a recording ran a quarter as fast.
        print("cores: the quota is under the cores seen; set OMP_NUM_THREADS")


def _start_self_stop(state: dict, reuse: bool, hours: float, minutes: float) -> None:
    # A DONE left by an earlier run would stop this one; a run on a reused
    # host is a new one, its cap counting from now.
    ssh(state, "rm -f ~/DONE && cat > ~/self_stop.sh", data=SELF_STOP.encode())
    cap = (time.time() if reuse else state["created"]) + hours * 3600
    ssh(state, self_stop_command(minutes * 60, cap))
    print(
        time.strftime("%H:%M:%S"),
        f"self-stop: {minutes:g} min after DONE or at "
        + time.strftime("%H:%M", time.localtime(cap)),
    )


def _start_run(state: dict) -> None:
    # A dropped connection here once cost a host that had passed every check:
    # retry, but only once main.sh is seen not running, or it would run twice.
    start = "rm -f ~/DONE; setsid nohup bash ~/main.sh > ~/train.log 2>&1 < /dev/null &"
    for _ in range(3):
        if ssh(state, start, check=False).returncode == 0:
            break
        time.sleep(10)
        if ssh(state, "pgrep -f 'bash .*main[.]sh'", check=False).returncode == 0:
            break
    else:
        sys.exit("main.sh did not start")
    print(
        time.strftime("%H:%M:%S"),
        f"started; logs: vast.py --state {state['name']} logs",
    )


def fetch_code(state: dict, url: str, token: str) -> bool:
    """Have the host fetch the code from url; whether it did. The token goes by
    stdin, so that it is in no command line and no file there."""
    script = (
        "set -o pipefail; mkdir -p ~/workdir && "
        f"curl -fsSL --retry 3 -H @- {shlex.quote(url)} "
        "| tar -xz --strip-components=1 -C ~/workdir"
    )
    header = f"Authorization: Bearer {token}\n".encode()
    return (
        ssh(
            state, f"bash -c {shlex.quote(script)}", data=header, check=False
        ).returncode
        == 0
    )


def bring_up(
    state: dict,
    files: dict[str, str],
    archive: bytes,
    reuse: bool = False,
    min_down_mbps: float = MIN_DOWN_MBPS,
    max_hours: float | None = None,
    self_stop_minutes: float = SELF_STOP_GRACE_MINUTES,
    github: tuple[str, str] | None = None,
    meshes: bytes | None = None,
) -> None:
    """Take an instance from rented to running the task. github, a tarball's URL
    and a token, is where the host fetches the code from; archive is uploaded
    without it, or if that fails."""
    _wait_for_ssh(state, reuse)
    if not reuse and min_down_mbps > 0:
        _check_downloads(state, min_down_mbps)
    _report_cores(state)
    # Before the upload, which took 17 minutes for two hosts at once: this machine
    # lost then would otherwise leave the host billing with nothing to stop it.
    if max_hours is not None:
        _start_self_stop(state, reuse, max_hours, self_stop_minutes)
    if github and fetch_code(state, *github):
        print(time.strftime("%H:%M:%S"), "code fetched from GitHub")
    else:
        if github:
            print("could not fetch the code from GitHub; uploading it")
        ssh(state, "mkdir -p ~/workdir && tar -x -C ~/workdir", data=archive)
    if meshes:
        ssh(state, "tar -x -C ~/workdir", data=meshes)
    for name, text in files.items():
        ssh(state, f"cat > ~/{name} && chmod 600 ~/{name}", data=text.encode())
    _start_run(state)
