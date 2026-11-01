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

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from launcher import api, host, launch, offers, package, store
from launcher import follow as following

ROOT = Path(__file__).parents[1]


def job_task(name: str) -> dict:
    return yaml.safe_load((ROOT / f"cloud/jobs/{name}.yaml").read_text())


@pytest.fixture(scope="module")
def vast():
    """vast.py, the command line, which is not on the import path."""
    spec = importlib.util.spec_from_file_location("vast", ROOT / "cloud/vast/vast.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def task():
    return {
        "envs": {"POLICY": "pi05", "TRAIN_ARGS": "", "AMP": ""},
        "secrets": {"HF_TOKEN": None},
        "setup": "echo setup\n",
        "run": 'echo "$POLICY $TRAIN_ARGS"\n',
    }


def test_scripts_take_the_task_as_it_is(task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "hf_x y")
    files = package.scripts(task, {"TRAIN_ARGS": "--steps=5 --a='b c'"})
    assert files["setup.sh"] == "echo setup\n"
    assert files["run.sh"] == 'echo "$POLICY $TRAIN_ARGS"\n'
    script = files["env.sh"] + files["secrets.sh"] + files["run.sh"]
    out = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, check=True
    )
    assert out.stdout == "pi05 --steps=5 --a='b c'\n"
    assert files["secrets.sh"] == f"export HF_TOKEN={shlex.quote('hf_x y')}\n"
    for name in ("env.sh", "secrets.sh", "setup.sh", "run.sh", "main.sh"):
        subprocess.run(["bash", "-n"], input=files[name], text=True, check=True)


def test_scripts_refuse_an_env_the_task_lacks(task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    with pytest.raises(SystemExit):
        package.scripts(task, {"STATE_NOISE": "4"})


def test_scripts_set_the_commit_whatever_the_overrides(task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    task["envs"]["GIT_COMMIT"] = ""
    files = package.scripts(task, {"GIT_COMMIT": "made-up"}, commit="a" * 40)
    assert f"export GIT_COMMIT={'a' * 40}\n" in files["env.sh"]
    assert "made-up" not in files["env.sh"]


def test_no_commit_means_the_head_of_a_clean_tree(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a\n")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
    head = git("rev-parse", "HEAD")
    monkeypatch.setattr(store, "REPO", tmp_path)
    assert package.commit_to_run(None) == head
    assert package.commit_to_run("HEAD") == head

    (tmp_path / "b.txt").write_text("b\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        package.commit_to_run(None)
    assert package.commit_to_run(head[:7]) == head


def test_a_commit_resolves_to_its_full_sha():
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert package.full_sha("HEAD") == head
    assert package.full_sha(head[:7]) == head
    with pytest.raises(SystemExit):
        package.full_sha("no-such-commit")


def test_the_training_task_scripts(vast, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    task = yaml.safe_load(vast.TASK.read_text())
    files = package.scripts(task, {"SPLIT_FRONT_CAM": "1"})
    assert files["run.sh"] == task["run"]
    assert "export SPLIT_FRONT_CAM=1\n" in files["env.sh"]


def test_driver_floor():
    assert offers.driver_ok("580.95.05")
    assert offers.driver_ok("610.43.02")
    assert not offers.driver_ok("570.172.08")
    assert not offers.driver_ok(None)


def test_secrets_left_out(task, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(store, "REPO", tmp_path)
    files = package.scripts(task, {}, left_out=("HF_TOKEN",))
    assert files["secrets.sh"] == ""
    with pytest.raises(SystemExit):
        package.scripts(task, {}, left_out=("WANDB_API_KEY",))


def test_lab_takes_what_the_guide_gives_it(monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    files = package.scripts(job_task("lab"), {"ACCEPT_EULA": "Y", "NAME": "n"})
    assert "export ACCEPT_EULA=Y\n" in files["env.sh"]
    assert "export NAME=n\n" in files["env.sh"]


def test_resume_never_destroys(monkeypatch, tmp_path):
    """A resumed instance, created long ago, is waited on from now and,
    if ssh never answers, left alone rather than destroyed."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(host, "BOOT_MINUTES", 0.001)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(api, "instance", lambda i: {"actual_status": "loading"})
    destroyed = []
    monkeypatch.setattr(api, "destroy", destroyed.append)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="left as it is"):
        host.bring_up(state, {}, b"", resume=True)
    assert destroyed == []
    with pytest.raises(SystemExit, match="destroyed"):
        host.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_resume_waits_from_now(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    calls = []

    def fake_ssh(state, command, data=None, check=True):
        calls.append(command)
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(host, "ssh", fake_ssh)
    monkeypatch.setattr(api, "destroy", lambda i: pytest.fail("destroyed"))
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    host.bring_up(state, {"run.sh": "x"}, b"", resume=True)
    assert calls[0] == "true" and "main.sh" in calls[-1]


def test_bring_up_has_the_instance_stop_itself_before_the_run(monkeypatch, tmp_path
):
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    sent = []

    def fake_ssh(state, command, data=None, check=True):
        sent.append((command, data))
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(host, "ssh", fake_ssh)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    host.bring_up(state, {"run.sh": "x"}, b"", resume=True, max_hours=2.0)
    commands = [command for command, _ in sent]
    upload = commands.index("rm -f ~/DONE && cat > ~/self_stop.sh")
    assert sent[upload][1] == host.SELF_STOP.encode()
    assert "self_stop.sh 900 " in commands[upload + 1]
    assert "main.sh" in commands[-1] and upload < len(commands) - 1
    sent.clear()
    host.bring_up(
        state, {"run.sh": "x"}, b"", resume=True, max_hours=2.0, self_stop_minutes=3
    )
    assert any("self_stop.sh 180 " in command for command, _ in sent)


def test_watchdog_runs_the_given_action():
    assert launch.watchdog(7, 1.0, "stop")[2:] == [
        "stop",
        "--id",
        "7",
        "--after",
        "3600.0",
    ]
    assert launch.watchdog(7, 0.5, "destroy")[2] == "destroy"


def test_stop_puts_stopped(monkeypatch):
    calls = []
    monkeypatch.setattr(
        api, "call", lambda *a, **k: calls.append(a) or {"success": True}
    )
    api.stop(7)
    assert calls == [("PUT", "/instances/7/", {"state": "stopped"})]


def clock(monkeypatch, step: float = 60.0):
    """time.time advancing step seconds a call, from 0."""
    now = [0.0]

    def tick():
        now[0] += step
        return now[0]

    monkeypatch.setattr(time, "time", tick)
    monkeypatch.setattr(time, "sleep", lambda s: None)


def test_running_without_ssh_is_destroyed(monkeypatch, tmp_path):
    """A new instance whose container runs with ssh refused is destroyed
    after SSH_MINUTES, well before BOOT_MINUTES."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    clock(monkeypatch)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    monkeypatch.setattr(
        host, "ssh", lambda *a, **k: subprocess.CompletedProcess([], 255, b"", b"")
    )
    destroyed = []
    monkeypatch.setattr(
        api, "destroy", lambda i: destroyed.append(time.time())
    )
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="ssh refused"):
        host.bring_up(state, {}, b"")
    assert destroyed and destroyed[0] < host.BOOT_MINUTES * 60


def test_no_status_is_destroyed(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "OUT", tmp_path)
    clock(monkeypatch)
    monkeypatch.setattr(api, "instance", lambda i: {"actual_status": None})
    destroyed = []
    monkeypatch.setattr(api, "destroy", destroyed.append)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="no status"):
        host.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_loading_waits_out_the_boot(monkeypatch, tmp_path):
    """An image still loading is not taken for a host that never starts."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    clock(monkeypatch)
    monkeypatch.setattr(api, "instance", lambda i: {"actual_status": "loading"})
    monkeypatch.setattr(api, "destroy", lambda i: None)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match=f"no ssh after {host.BOOT_MINUTES} minutes"):
        host.bring_up(state, {}, b"")


@pytest.mark.parametrize(
    "out, cores",
    [
        (b"255\n3060000 100000\n", (255, 30.6)),
        (b"16\nmax 100000\n", (16, None)),
        (b"16\n-1 100000\n", (16, None)),
        (b"", None),
    ],
)
def test_cpu_quota(monkeypatch, out, cores):
    monkeypatch.setattr(
        host, "ssh", lambda *a, **k: subprocess.CompletedProcess([], 0, out, b"")
    )
    assert host.cpu_quota({}) == cores


def test_hourly_adds_the_disk():
    assert offers.hourly({"dph_total": 0.4, "storage_cost": 0.2}, 365) == pytest.approx(
        0.5
    )


def test_api_waits_out_the_rate_limit(monkeypatch, tmp_path):
    """A 429 is retried after its retry_after rather than ending the run."""
    import io
    import urllib.error

    key = tmp_path / "key"
    key.write_text("k")
    monkeypatch.setattr(api, "KEY", key)
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    replies = [
        urllib.error.HTTPError("u", 429, "", {}, io.BytesIO(b'{"retry_after": 10}')),
        io.BytesIO(b'{"instances": []}'),
    ]

    def urlopen(req, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert api.call("GET", "/instances/") == {"instances": []}
    assert slept == [10.0]


def test_error_status_is_destroyed(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "OUT", tmp_path)
    clock(monkeypatch)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {
            "actual_status": "loading",
            "status_msg": "docker_build() error writing dockerfile",
        },
    )
    destroyed = []
    monkeypatch.setattr(api, "destroy", destroyed.append)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="an error status"):
        host.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_start_retried_only_if_not_running(monkeypatch, tmp_path):
    """A dropped connection on the start is retried unless main.sh runs."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    calls = []

    def fake_ssh(state, command, data=None, check=True):
        calls.append(command)
        if "main.sh >" in command:
            return subprocess.CompletedProcess([], 255, b"", b"")
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(host, "ssh", fake_ssh)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    host.bring_up(state, {}, b"", resume=True)
    assert sum("main.sh >" in c for c in calls) == 1
    assert calls[-1].startswith("pgrep")


def test_finish_stops_waiting_on_a_stopped_instance(monkeypatch, capsys):
    """A watchdog-stopped instance stays in the list, but ssh no longer
    answers it."""
    monkeypatch.setattr(
        host,
        "ssh",
        lambda *a, **k: subprocess.CompletedProcess([], 255, b"", b""),
    )
    monkeypatch.setattr(api, "instance", lambda iid: {"actual_status": "exited"})
    monkeypatch.setattr(
        time, "sleep", lambda s: pytest.fail("finish kept waiting")
    )
    following.finish({"id": 7, "name": "s"}, "me/model")
    assert "instance exited" in capsys.readouterr().out


def test_ram_floor_grows_with_a_recording_s_workers(task):
    assert offers.ram_floor(task, {}) == offers.RAM_GB
    record = job_task("record")
    args = "--task stand_rack --faces twos --episodes 1000 --chunk 16 --root dataset"
    assert offers.ram_floor(record, {"RECORD_ARGS": args}) == offers.RAM_GB
    three = {"RECORD_ARGS": args + " --workers 3", "PHYSICS": "ovphysx"}
    # Above the 100 GB stand_rack's 3 workers peaked at on 2026-10-30.
    assert offers.ram_floor(record, three) == 123
    tray = {"RECORD_ARGS": args.replace("stand_rack", "tray") + " --workers 3"}
    assert offers.ram_floor(record, tray) == 72


def test_driver_floor_follows_the_task(task):
    assert offers.driver_floor(task, None) == offers.MIN_DRIVER
    assert offers.driver_floor(task, "590.10") == (590, 10)
    assert offers.driver_floor(job_task("lab"), None) == (580, 95)


def run_self_stop(tmp_path, *args, done=False, environ=None):
    """Run SELF_STOP with a fake instance environment and a curl that
    records its arguments and answers as vast.ai does."""
    env_file = tmp_path / "environ"
    env_file.write_bytes(
        environ
        if environ is not None
        else b"PATH=/bin\0CONTAINER_API_KEY=instance-key\0CONTAINER_ID=42\0"
    )
    if done:
        (tmp_path / "DONE").write_text("0\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$CURL_ARGS"\necho \'{"success": true}\'\n'
    )
    curl.chmod(0o755)
    script = tmp_path / "self_stop.sh"
    script.write_text(host.SELF_STOP)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "ENVIRON": str(env_file),
        "CURL_ARGS": str(tmp_path / "curl_args"),
    }
    out = subprocess.run(
        ["bash", str(script), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    sent = tmp_path / "curl_args"
    return out, sent.read_text() if sent.exists() else None


def test_self_stop_dry_run_names_the_instance(tmp_path):
    out, sent = run_self_stop(tmp_path, "60", "0", "dry")
    assert f"PUT {api.BASE}/instances/42/" in out.stdout
    assert sent is None


def test_self_stop_stops_the_instance_after_done(tmp_path):
    out, sent = run_self_stop(tmp_path, "0", "9999999999", done=True)
    assert out.returncode == 0, out.stderr
    assert "Authorization: Bearer instance-key" in sent
    assert '{"state": "stopped"}' in sent and f"{api.BASE}/instances/42/" in sent
    assert (tmp_path / "self_stop.pid").exists()


def test_self_stop_stops_the_instance_at_the_cap(tmp_path):
    out, _ = run_self_stop(tmp_path, "2700", "1")
    assert out.returncode == 0, out.stderr
    assert "DONE seen" not in out.stdout and "stopping" in out.stdout


def test_self_stop_without_the_instance_key_leaves_the_stop_to_the_watchdog(tmp_path
):
    out, sent = run_self_stop(tmp_path, "0", "1", environ=b"PATH=/bin\0")
    assert out.returncode == 1
    assert "watchdog" in out.stdout and sent is None


def test_self_stop_command_replaces_a_running_one():
    cmd = host.self_stop_command(2700.0, 1791963900.4)
    assert cmd.startswith("kill $(cat ~/self_stop.pid")
    assert "self_stop.sh 2700 1791963900 >" in cmd and cmd.endswith("&")


def test_the_task_is_read_as_the_commit_has_it(tmp_path):
    head = package.full_sha("HEAD")
    task = ROOT / "cloud/jobs/record.yaml"
    read = package.task_at(task, head)
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{head}:./cloud/jobs/record.yaml"],
        capture_output=True,
        check=True,
    ).stdout
    assert read == yaml.safe_load(shown)
    outside = tmp_path / "community.yaml"
    outside.write_text("envs: {A: b}\n")
    assert package.task_at(outside, head) == {"envs": {"A": "b"}}


def test_scripts_name_the_image(task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    files = package.scripts(task, {})
    assert f"export IMAGE={package.IMAGE}\n" in files["env.sh"]


def test_the_host_gets_the_organizations_token(task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "account")
    monkeypatch.setenv("HF_TOKEN_JOBS", "org")
    files = package.scripts(task, {})
    assert files["secrets.sh"] == "export HF_TOKEN=org\n"


def offer(id_, machine, dph=0.5):
    return {
        "id": id_, "machine_id": machine, "dph_total": dph, "storage_cost": 0,
        "gpu_name": "RTX 3090", "reliability2": 0.99, "cpu_ram": 32768,
    }  # fmt: skip


def test_a_taken_offer_gives_way_to_the_next_machines(monkeypatch):
    rented = []

    def call(method, path, body=None, query=None):
        rented.append(path)
        if path in ("/asks/1/", "/asks/2/"):
            raise SystemExit(f"PUT {path}: 400 no_such_ask")
        return {"success": True, "new_contract": 9}

    monkeypatch.setattr(api, "call", call)
    # 2 is the machine 1 was on; 3 costs more than the credit.
    candidates = [offer(1, 10), offer(2, 10), offer(3, 30, dph=5.0), offer(4, 40)]
    made, chosen = offers.rent(candidates, {}, credit=2.0, disk=100, max_hours=1.0)
    assert rented == ["/asks/1/", "/asks/4/"]
    assert chosen["id"] == 4 and made["new_contract"] == 9


def test_renting_stops_at_other_errors_and_after_its_tries(monkeypatch):
    monkeypatch.setattr(offers, "RENT_TRIES", 2)

    def call(method, path, body=None, query=None):
        raise SystemExit(f"PUT {path}: 400 no_such_ask")

    monkeypatch.setattr(api, "call", call)
    with pytest.raises(SystemExit, match="/asks/2/"):
        offers.rent([offer(1, 10), offer(2, 20), offer(3, 30)], {}, 9.0, 100, 1.0)


def test_gpus_take_only_the_listed_names():
    assert offers.gpu_name("RTX 4090") == "RTX 4090"
    with pytest.raises(
        argparse.ArgumentTypeError, match="did you mean 'RTX 4090'"
    ):
        offers.gpu_name("RTX4090")
    # No RT cores, which RTX rendering needs.
    with pytest.raises(argparse.ArgumentTypeError, match="not a GPU"):
        offers.gpu_name("H100 SXM")


@pytest.mark.parametrize(
    "argv, missing",
    [
        (["launch", "--max-hours", "2"], "--gpus"),
        (["launch", "--gpus", "RTX 4090"], "--max-hours"),
        (["offers"], "--gpus"),
    ],
)
def test_launch_and_offers_have_no_default_gpu_or_hours(
    vast, monkeypatch, capsys, argv, missing
):
    monkeypatch.setattr(vast.sys, "argv", ["vast.py", *argv])
    with pytest.raises(SystemExit) as exited:
        vast.main()
    assert exited.value.code == 2
    assert missing in capsys.readouterr().err


def _replying(monkeypatch, tmp_path, replies):
    key = tmp_path / "key"
    key.write_text("k")
    monkeypatch.setattr(api, "KEY", key)
    slept = []
    monkeypatch.setattr(time, "sleep", slept.append)
    sent = []

    def urlopen(req, timeout):
        sent.append(req.full_url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return slept, sent


def test_api_retries_gateway_errors_and_dropped_connections(monkeypatch, tmp_path
):
    import io
    import urllib.error

    slept, _ = _replying(
        monkeypatch,
        tmp_path,
        [
            urllib.error.HTTPError("u", 503, "", {}, io.BytesIO(b"busy")),
            urllib.error.URLError(ConnectionResetError()),
            TimeoutError(),
            io.BytesIO(b'{"instances": []}'),
        ],
    )
    assert api.call("GET", "/instances/") == {"instances": []}
    assert slept == [10, 15, 20]


def test_api_gives_up_after_its_tries(monkeypatch, tmp_path):
    import io
    import urllib.error

    monkeypatch.setattr(api, "TRIES", 2)
    errors = [
        urllib.error.HTTPError("u", 502, "", {}, io.BytesIO(b"bad gateway"))
        for _ in range(2)
    ]
    _replying(monkeypatch, tmp_path, errors)
    with pytest.raises(SystemExit, match="502"):
        api.call("DELETE", "/instances/9/")


def test_renting_is_never_retried_on_a_lost_reply(monkeypatch, tmp_path):
    """The offer may be rented already; a second try would rent another."""
    import io
    import urllib.error

    replies = [
        urllib.error.HTTPError("u", 504, "", {}, io.BytesIO(b"timeout")),
        io.BytesIO(b'{"success": true}'),
    ]
    _, sent = _replying(monkeypatch, tmp_path, replies)
    with pytest.raises(SystemExit, match="504"):
        api.call("PUT", "/asks/1/", {})
    replies[:] = [TimeoutError()]
    with pytest.raises(SystemExit, match="/asks/1/"):
        api.call("PUT", "/asks/1/", {})
    assert len(sent) == 2


@pytest.fixture
def followed(monkeypatch, tmp_path):
    """A followed run on a fake host; what it was sent is in commands."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(store, "REPO", tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    run = SimpleNamespace(
        destroyed=[],
        commands=[],
        done="0",
        log=b"",
        code=0,
        state={"id": 9, "name": "rec", "ssh_host": "h", "ssh_port": 22},
    )

    def ssh(state, command, data=None, check=True):
        run.commands.append(command)
        if command.startswith("grep"):
            return SimpleNamespace(returncode=run.code, stdout=run.log)
        if "DONE" in command:
            return SimpleNamespace(returncode=0, stdout=run.done.encode())
        return SimpleNamespace(returncode=0, stdout=b"")

    monkeypatch.setattr(host, "ssh", ssh)
    monkeypatch.setattr(api, "destroy", run.destroyed.append)
    return run


def test_follow_destroys_after_a_run_with_nothing_to_fetch(followed):
    following.follow(followed.state, "", None, False)
    assert len(followed.destroyed) == 1


def test_follow_leaves_a_failed_run_up(followed):
    followed.done = "1"
    with pytest.raises(SystemExit, match="left up for a look"):
        following.follow(followed.state, "", None, False)
    assert not followed.destroyed


def test_follow_leaves_results_not_home_to_the_watchdog(followed, monkeypatch):
    monkeypatch.setattr(following, "fetch_home", lambda *a, **k: False)
    with pytest.raises(SystemExit, match="not all home"):
        following.follow(followed.state, "outputs/eval/x", None, False)
    assert not followed.destroyed


def test_follow_keeps_the_instance_with_keep(followed):
    following.follow(followed.state, "", None, True)
    assert not followed.destroyed


def test_follow_early_stop_is_not_a_failure(followed, monkeypatch):
    rows = [{"outcome": "failure"}] * 3
    followed.log = "".join(f"[serve] {json.dumps(r)}\n" for r in rows).encode()
    replies = iter(["", "143"])
    ssh = host.ssh

    def answer(state, command, data=None, check=True):
        if "DONE" in command:
            return SimpleNamespace(returncode=0, stdout=next(replies).encode())
        return ssh(state, command, data, check)

    monkeypatch.setattr(host, "ssh", answer)
    following.follow(followed.state, "", [3, 0], False)
    assert any("pkill" in c for c in followed.commands)
    assert len(followed.destroyed) == 1


def test_follow_waits_out_a_dropped_connection(followed, monkeypatch):
    followed.code = 255
    statuses = iter(["running", "stopped"])
    monkeypatch.setattr(api, "instance", lambda i: {"actual_status": next(statuses)})
    with pytest.raises(SystemExit, match="stopped before the run ended"):
        following.follow(followed.state, "", None, False)


@pytest.mark.parametrize(
    "job, name, fetch",
    [
        ("eval", "x", "outputs/eval/x"),
        ("eval", None, ""),
        ("lab", "x", "outputs/eval/x"),
        ("accept", None, "outputs/accept"),
        ("test", None, "outputs/test/test"),
        ("record", "x", ""),
    ],
)
def test_default_fetch(job, name, fetch):
    assert following.default_fetch(job, name) == fetch


def test_episode_tally():
    log = '[serve] {"outcome": "success"}\nother\n[serve] {"outcome": "failure"}\n'
    assert following.episode_tally(log) == (2, 1)


def test_a_named_machines_offer_is_chosen():
    found = [offer(1, 10), offer(2, 20)]
    assert launch._choose(found, None, 100)["id"] == 1
    assert launch._choose(found, 20, 100)["id"] == 2
    with pytest.raises(SystemExit, match="machine 30 is gone"):
        launch._choose(found, 30, 100)
    with pytest.raises(SystemExit, match="no offer"):
        launch._choose([], None, 100)


def test_state_holds_its_name(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "OUT", tmp_path)
    store.save({"name": "rec", "id": 9})
    assert (tmp_path / "rec.json").exists()
    assert store.load("rec") == {"name": "rec", "id": 9}


def _followed(monkeypatch, job, env, train=()):
    """launch() with --follow on a job's task, resuming a stored instance;
    what it calls in follow."""
    calls, seen = [], {}
    spec = yaml.safe_load((launch.ENTRY.parents[1] / f"jobs/{job}.yaml").read_text())
    monkeypatch.setattr(package, "commit_to_run", lambda given: "abc")
    monkeypatch.setattr(package, "task_at", lambda path, commit: spec)
    monkeypatch.setattr(launch.hub_repos, "prepare", lambda *a, **k: {})
    monkeypatch.setattr(
        package, "scripts", lambda task, overrides, *a: seen.update(overrides) or {"env.sh": ""}
    )
    monkeypatch.setattr(package, "code_archive", lambda commit: b"")
    monkeypatch.setattr(store, "load", lambda name: {"id": 7, "name": name})
    monkeypatch.setattr(host, "bring_up", lambda *a, **k: None)
    monkeypatch.setattr(following, "follow", lambda *a, **k: calls.append("follow"))
    monkeypatch.setattr(
        following, "finish", lambda state, repo: calls.append(("finish", repo))
    )
    args = SimpleNamespace(
        task=Path(f"cloud/jobs/{job}.yaml"), commit=None, env=env, yes=True,
        no_secret=[], follow=True, fetch=None, keep=False, self_stop_minutes=None,
        resume=True, state="s", early_stop=None, min_down_mbps=0, max_hours=1,
        train_args=list(train),
    )  # fmt: skip
    launch.launch(args)
    return calls if not train else seen


def test_a_followed_training_ends_with_the_weights_checked(monkeypatch):
    calls = _followed(monkeypatch, "train_pi05", ["HUB_REPO=o/pi05_x"])
    assert calls == [("finish", "o/pi05_x")]


def test_a_followed_training_without_a_hub_repo_is_refused(monkeypatch):
    with pytest.raises(SystemExit, match="set HUB_REPO"):
        _followed(monkeypatch, "train_act", [])


def test_a_followed_evaluation_still_follows(monkeypatch):
    assert _followed(monkeypatch, "eval", ["NAME=run"]) == ["follow"]


def test_lerobot_train_arguments_after_dashes_become_train_args(monkeypatch):
    seen = _followed(
        monkeypatch, "train_pi05", ["HUB_REPO=o/pi05_x"], ["--", "--steps=5", "--save_freq=2"]
    )
    assert seen["TRAIN_ARGS"] == "--steps=5 --save_freq=2"


def test_train_args_are_given_after_dashes_or_as_an_env_not_both(monkeypatch):
    with pytest.raises(SystemExit, match="not both"):
        _followed(
            monkeypatch,
            "train_pi05",
            ["HUB_REPO=o/pi05_x", "TRAIN_ARGS=--steps=1"],
            ["--", "--steps=5"],
        )
