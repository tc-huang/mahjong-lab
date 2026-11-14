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


def test_a_reused_host_is_never_destroyed(monkeypatch, tmp_path):
    """A reused instance, created long ago, is waited on from now and,
    if ssh never answers, left alone rather than destroyed."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(host, "BOOT_MINUTES", 0.001)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(api, "instance", lambda i: {"actual_status": "loading"})
    destroyed = []
    monkeypatch.setattr(api, "destroy", destroyed.append)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="left as it is"):
        host.bring_up(state, {}, b"", reuse=True)
    assert destroyed == []
    with pytest.raises(SystemExit, match="destroyed"):
        host.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_a_reused_host_waits_from_now(monkeypatch, tmp_path):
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
    host.bring_up(state, {"run.sh": "x"}, b"", reuse=True)
    assert calls[0] == "true" and "main.sh" in calls[-1]


def test_bring_up_has_the_instance_stop_itself_before_the_run(monkeypatch, tmp_path):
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
    host.bring_up(state, {"run.sh": "x"}, b"", reuse=True, max_hours=2.0)
    commands = [command for command, _ in sent]
    upload = commands.index("rm -f ~/DONE && cat > ~/self_stop.sh")
    assert sent[upload][1] == host.SELF_STOP.encode()
    assert "self_stop.sh 900 " in commands[upload + 1]
    assert "main.sh" in commands[-1] and upload < len(commands) - 1
    sent.clear()
    host.bring_up(
        state, {"run.sh": "x"}, b"", reuse=True, max_hours=2.0, self_stop_minutes=3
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
    monkeypatch.setattr(api, "destroy", lambda i: destroyed.append(time.time()))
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


def cpu_offers(monkeypatch, names):
    found = [
        {"machine_id": i, "cpu_name": name, "driver_version": "580.95.05"}
        for i, name in enumerate(names)
    ]
    monkeypatch.setattr(api, "call", lambda *a, **k: {"offers": found})
    return lambda **kw: [
        o["machine_id"] for o in offers.search(["RTX 4090"], True, **kw)
    ]


OLD = ["Xeon® E5-2695 v4", "Xeon® E3-1230 v5", "Xeon® X5650"]
NEW = [
    "AMD EPYC 7763 64-Core Processor",
    "Xeon® 6767P",
    "Xeon® Gold 6148",
    "Ryzen 9 7950X",
]


def test_old_cpus_are_left_out_by_default(monkeypatch):
    search = cpu_offers(monkeypatch, [*OLD, *NEW])
    assert search() == [3, 4, 5, 6]


def test_an_unknown_cpu_is_kept(monkeypatch):
    search = cpu_offers(monkeypatch, [None, "Xeon® E5-2695 v4"])
    assert search() == [0]


def test_an_empty_cpu_exclude_skips_none(monkeypatch):
    search = cpu_offers(monkeypatch, [*OLD, *NEW])
    assert search(cpu_exclude="") == list(range(7))


def test_cpu_exclude_takes_any_pattern(monkeypatch):
    search = cpu_offers(monkeypatch, [*OLD, *NEW])
    assert search(cpu_exclude="EPYC|Ryzen") == [0, 1, 2, 4, 5]


def test_max_traffic_skips_hosts_dear_either_way(monkeypatch):
    found = [
        {"id": 0, "inet_up_cost": 0.005, "inet_down_cost": 0.005},
        {"id": 1, "inet_up_cost": 0.05, "inet_down_cost": 0.005},
        {"id": 2, "inet_up_cost": 0.005, "inet_down_cost": 0.05},
    ]
    monkeypatch.setattr(offers.api, "call", lambda *a, **k: {"offers": found})
    monkeypatch.setattr(offers, "driver_ok", lambda *a: True)
    ids = lambda **k: [o["id"] for o in offers.search(["A40"], **k)]
    assert ids() == [0, 1, 2]
    assert ids(max_traffic=0.01) == [0]


def test_the_offer_line_names_its_cpu():
    line = offers.describe(
        {"id": 1, "gpu_name": "RTX 4090", "dph_total": 0.4, "cpu_name": "AMD EPYC 7763"}
    )
    assert "(AMD EPYC 7763)" in line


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
    host.bring_up(state, {}, b"", reuse=True)
    assert sum("main.sh >" in c for c in calls) == 1
    assert calls[-1].startswith("pgrep")


def test_follow_exits_for_a_stopped_instance(monkeypatch, tmp_path):
    """A watchdog-stopped instance stays in the list, but ssh no longer
    answers it."""
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(
        host,
        "ssh",
        lambda *a, **k: subprocess.CompletedProcess([], 255, b"", b""),
    )
    monkeypatch.setattr(api, "instance", lambda iid: {"actual_status": "exited"})
    monkeypatch.setattr(time, "sleep", lambda s: pytest.fail("follow kept waiting"))
    state = {"id": 7, "name": "s", "ssh_host": "h", "ssh_port": 1}
    with pytest.raises(SystemExit, match="instance exited"):
        following.follow(state)


def test_the_driver_floor_follows_the_envs_the_launch_gives():
    assert offers.driver_floor({}) == offers.MIN_DRIVER
    assert offers.driver_floor({"MIN_DRIVER": "590.10"}) == (590, 10)
    assert offers.driver_floor(package.task_envs(job_task("lab"))) == (580, 95)
    envs = package.task_envs(job_task("lab"), {"MIN_DRIVER": "600.1"})
    assert offers.driver_floor(envs) == (600, 1)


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


def test_self_stop_without_the_instance_key_leaves_the_stop_to_the_watchdog(tmp_path):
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
    assert offers.gpu_name("H200 NVL") == "H200 NVL"
    with pytest.raises(argparse.ArgumentTypeError, match="did you mean 'RTX 4090'"):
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


def test_api_retries_gateway_errors_and_dropped_connections(monkeypatch, tmp_path):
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


def _fetching(monkeypatch, tmp_path, there):
    """fetch_home from a fake host's ~/workdir, which there is, by a local shell."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(store, "REPO", home)
    monkeypatch.setattr(time, "sleep", lambda s: None)

    def run(command):
        return command.replace("~/workdir", str(there))

    monkeypatch.setattr(
        host, "ssh_args", lambda state, command: ["sh", "-c", run(command)]
    )
    monkeypatch.setattr(
        host,
        "ssh",
        lambda state, command, check=True: subprocess.run(
            ["sh", "-c", run(command)], capture_output=True, check=False
        ),
    )
    return home


def test_a_fetch_ignores_files_already_home_from_earlier_runs(monkeypatch, tmp_path):
    there = tmp_path / "there"
    (there / "outputs/gpu").mkdir(parents=True)
    (there / "outputs/gpu/new.csv").write_text("new")
    home = _fetching(monkeypatch, tmp_path, there)
    (home / "outputs/gpu").mkdir(parents=True)
    (home / "outputs/gpu/old.csv").write_text("old")

    assert following.fetch_home({}, "outputs/gpu")
    assert (home / "outputs/gpu/new.csv").read_text() == "new"
    assert (home / "outputs/gpu/old.csv").read_text() == "old"


def test_a_fetch_that_misses_a_file_fails(monkeypatch, tmp_path):
    there = tmp_path / "there"
    (there / "outputs/gpu").mkdir(parents=True)
    (there / "outputs/gpu/a.csv").write_text("a")
    home = _fetching(monkeypatch, tmp_path, there)
    monkeypatch.setattr(host, "ssh_args", lambda state, command: ["sh", "-c", "exit 0"])
    assert not following.fetch_home({}, "outputs/gpu", tries=2)
    assert not (home / "outputs/gpu/a.csv").exists()


def test_a_new_instance_can_stop_itself_before_the_code_goes_up(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    sent = []

    def fake_ssh(state, command, data=None, check=True):
        sent.append(command)
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(host, "ssh", fake_ssh)
    state = {"id": 7, "name": "s", "created": 0.0, "key_attached": True}
    host.bring_up(state, {"run.sh": "x"}, b"", reuse=True, max_hours=2.0)
    stop = next(i for i, c in enumerate(sent) if "self_stop.sh" in c)
    upload = next(i for i, c in enumerate(sent) if "tar -x" in c)
    assert stop < upload


def test_follow_destroys_after_a_run_with_nothing_to_fetch(followed):
    following.follow(followed.state)
    assert len(followed.destroyed) == 1


def test_follow_leaves_a_failed_run_up(followed):
    followed.done = "1"
    with pytest.raises(SystemExit, match="left up for a look"):
        following.follow(followed.state)
    assert not followed.destroyed


def test_follow_leaves_results_not_home_to_the_watchdog(followed, monkeypatch):
    monkeypatch.setattr(following, "fetch_home", lambda *a, **k: False)
    with pytest.raises(SystemExit, match="not all home"):
        following.follow(followed.state | {"fetch": "outputs/eval/x"})
    assert not followed.destroyed


def test_follow_waits_out_a_dropped_connection(followed, monkeypatch):
    followed.code = 255
    statuses = iter(["running", "stopped"])
    monkeypatch.setattr(api, "instance", lambda i: {"actual_status": next(statuses)})
    with pytest.raises(SystemExit, match="stopped before the run ended"):
        following.follow(followed.state)


def test_follow_repeats_a_jobs_progress(followed, capsys):
    followed.log = b"[serve] {}\n[progress] pushed 25 episodes\n"
    following.follow(followed.state)
    out = capsys.readouterr().out
    assert "pushed 25 episodes" in out and "[serve]" not in out


HUB = {"repo": "o/m", "type": "model", "file": "model.safetensors"}


def test_follow_destroys_once_the_hub_holds_the_results(followed, monkeypatch):
    replies = iter([False, True])
    monkeypatch.setattr(following, "_hub_holds", lambda hub: next(replies))
    following.follow(followed.state | {"hub": HUB})
    assert len(followed.destroyed) == 1


def test_follow_leaves_up_a_run_whose_results_never_reach_the_hub(
    followed, monkeypatch
):
    monkeypatch.setattr(following, "_hub_holds", lambda hub: False)
    with pytest.raises(SystemExit, match="no model.safetensors"):
        following.follow(followed.state | {"hub": HUB})
    assert not followed.destroyed


def test_a_failed_run_with_hub_results_exits_with_a_failure(followed, monkeypatch):
    followed.done = "1"
    monkeypatch.setattr(following, "_hub_holds", lambda hub: pytest.fail("checked"))
    with pytest.raises(SystemExit, match="left up for a look"):
        following.follow(followed.state | {"hub": HUB})
    assert not followed.destroyed


def test_follow_refuses_results_with_nowhere_to_go(followed):
    state = followed.state | {"missing": ["NAME"]}
    with pytest.raises(SystemExit, match="NAME"):
        following.follow(state)
    assert not followed.commands and not followed.destroyed
    following.follow(state, fetch="")
    assert len(followed.destroyed) == 1


@pytest.mark.parametrize(
    "job, envs, fetch, hub, missing",
    [
        ("eval", {"NAME": "x"}, "outputs/eval/x", None, []),
        ("eval", {}, "outputs/eval/", None, ["NAME"]),
        ("dagger", {}, "outputs/eval/", None, ["NAME"]),
        ("lab", {"NAME": "x"}, "outputs/eval/x", None, []),
        ("lab", {}, "", None, []),
        ("accept", {}, "outputs/accept", None, []),
        ("test", {}, "outputs/test/test", None, []),
        (
            "record",
            {"HUB_DATASET": "o/d"},
            "",
            {"repo": "o/d", "type": "dataset", "file": "meta/info.json"},
            [],
        ),
        (
            "train_act",
            {"HUB_REPO": "o/m"},
            "",
            {"repo": "o/m", "type": "model", "file": "model.safetensors"},
            [],
        ),
    ],
)
def test_a_task_declares_its_results(job, envs, fetch, hub, missing):
    task = job_task(job)
    assert following.results_of(task, package.task_envs(task, envs)) == {
        "fetch": fetch,
        "hub": hub,
        "missing": missing,
    }


def test_the_fetch_given_is_the_choice_of_what_comes_home():
    task = job_task("record")
    found = following.results_of(task, package.task_envs(task), "dataset/d")
    assert found == {"fetch": "dataset/d", "hub": None, "missing": []}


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


def _followed(monkeypatch, job, env, train=(), updates=None, num_gpus=1):
    """launch() with --follow on a job's task, on a stored instance; what it
    calls follow with, or with train what the scripts are given."""
    calls, seen = [], {}
    spec = job_task(job)
    monkeypatch.setattr(package, "commit_to_run", lambda given: "abc")
    monkeypatch.setattr(package, "task_at", lambda path, commit: spec)
    monkeypatch.setattr(launch, "preflight", lambda *a, **k: dict(updates or {}))
    monkeypatch.setattr(
        package,
        "scripts",
        lambda task, overrides, *a: seen.update(overrides) or {"env.sh": ""},
    )
    monkeypatch.setattr(package, "code_archive", lambda commit: b"")
    monkeypatch.setattr(package, "github_token", lambda: None)
    monkeypatch.setattr(package, "meshes_archive", lambda: None)
    monkeypatch.setattr(store, "load", lambda name: {"id": 7, "name": name})
    monkeypatch.setattr(store, "save", lambda state: None)
    monkeypatch.setattr(host, "bring_up", lambda *a, **k: None)
    monkeypatch.setattr(
        following, "follow", lambda state, fetch=None: calls.append(state)
    )
    args = SimpleNamespace(
        task=Path(f"cloud/jobs/{job}.yaml"), commit=None, env=env, yes=True,
        no_secret=[], follow=True, fetch=None, ram=None,
        reuse_host=True, state="s", min_down_mbps=0, max_hours=1,
        train_args=list(train), num_gpus=num_gpus,
    )  # fmt: skip
    launch.launch(args)
    return calls if not train else seen


def test_a_followed_training_holds_the_weights_to_the_hub(monkeypatch):
    state = _followed(monkeypatch, "train_pi05", ["HUB_REPO=o/pi05_x"])[0]
    assert state["hub"]["repo"] == "o/pi05_x" and not state["fetch"]


def test_a_followed_recording_takes_the_repo_its_preflight_names(monkeypatch):
    state = _followed(
        monkeypatch, "record", ["HUB_DATASET=o"], updates={"HUB_DATASET": "o/d"}
    )[0]
    assert state["hub"]["repo"] == "o/d"


@pytest.mark.parametrize(
    "job, env_name",
    [
        ("train_act", "HUB_REPO"),
        ("record", "HUB_DATASET"),
        ("eval", "NAME"),
        ("dagger", "NAME"),
    ],
)
def test_a_followed_run_whose_results_have_nowhere_to_go_is_refused(
    monkeypatch, job, env_name
):
    with pytest.raises(SystemExit, match=env_name):
        _followed(monkeypatch, job, [])


def test_a_followed_evaluation_brings_its_results_home(monkeypatch):
    state = _followed(monkeypatch, "eval", ["NAME=run"])[0]
    assert state["fetch"] == "outputs/eval/run" and state["hub"] is None


def test_lerobot_train_arguments_after_dashes_become_train_args(monkeypatch):
    seen = _followed(
        monkeypatch,
        "train_pi05",
        ["HUB_REPO=o/pi05_x"],
        ["--", "--steps=5", "--save_freq=2"],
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


def test_a_preflight_runs_with_the_tasks_envs_and_gives_its_lines(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(store, "REPO", tmp_path)
    script = tmp_path / "check.py"
    script.write_text(
        "import os, sys\n"
        "print('noise')\n"
        "print(f\"A={os.environ['A']}\")\n"
        "print(f\"DRY={os.environ['PREFLIGHT_DRY']}\")\n"
        "sys.exit(int(os.environ['CODE']))\n"
    )
    task = {"preflight": "check.py", "envs": {"A": "from-task", "CODE": "0"}}
    assert launch.preflight(task, {"A": "given"}, dry=True) == {
        "A": "given",
        "DRY": "1",
    }
    with pytest.raises(SystemExit, match="nothing rented"):
        launch.preflight(task, {"CODE": "3"}, dry=False)
    assert launch.preflight({}, {}, dry=False) == {}


def test_no_launcher_module_knows_a_job():
    """A task declares what it needs: the launcher reads no job's name, and
    imports nothing of the jobs or the tasks."""
    jobs = ("record", "eval", "dagger", "accept", "hub_repos", "mahjong_lab", "serve")
    for path in (ROOT / "cloud/vast/launcher").glob("*.py"):
        text = path.read_text()
        assert "cloud/jobs" not in text.replace("cloud/jobs/*.yaml", ""), path
        imports = [
            ln for ln in text.splitlines() if ln.startswith(("import ", "from "))
        ]
        for name in jobs:
            assert not any(name in line for line in imports), (path, name)


def test_every_task_declares_how_it_ends():
    for path in (ROOT / "cloud/jobs").glob("*.yaml"):
        assert yaml.safe_load(path.read_text())["results"], path


def test_an_old_commits_task_without_results_is_not_followed_to_its_end(monkeypatch):
    """Its results would otherwise go with the host."""
    task = {"envs": {"NAME": "x"}}
    assert following.results_of(task, {"NAME": "x"})["missing"] == ["a results field"]
    assert following.results_of(task, {"NAME": "x"}, "outputs/eval/x") == {
        "fetch": "outputs/eval/x",
        "hub": None,
        "missing": [],
    }


def _bringing_up(monkeypatch, tmp_path, code):
    monkeypatch.setattr(store, "OUT", tmp_path)
    monkeypatch.setattr(
        api,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    sent = []

    def fake_ssh(state, command, data=None, check=True):
        sent.append((command, data))
        failed = "curl" in command and code
        return subprocess.CompletedProcess([], code if failed else 0, b"", b"")

    monkeypatch.setattr(host, "ssh", fake_ssh)
    return sent, {"id": 7, "name": "s", "created": 0.0, "key_attached": True}


def test_the_host_fetches_the_code_with_the_token_on_stdin_alone(monkeypatch, tmp_path):
    sent, state = _bringing_up(monkeypatch, tmp_path, 0)
    host.bring_up(state, {}, b"tar", reuse=True, github=("https://x/t", "secret"))
    command, data = next(s for s in sent if "curl" in s[0])
    assert "secret" not in command and b"secret" in data
    assert not any("tar -x -C" in c and d == b"tar" for c, d in sent)
    assert not any("secret" in c for c, _ in sent)


def test_a_failed_fetch_falls_back_to_the_upload(monkeypatch, tmp_path):
    sent, state = _bringing_up(monkeypatch, tmp_path, 22)
    host.bring_up(state, {}, b"tar", reuse=True, github=("https://x/t", "secret"))
    assert any(d == b"tar" for _, d in sent)


def test_without_github_the_code_is_uploaded(monkeypatch, tmp_path):
    sent, state = _bringing_up(monkeypatch, tmp_path, 0)
    host.bring_up(state, {}, b"tar", reuse=True)
    assert any(d == b"tar" for _, d in sent) and not any("curl" in c for c, _ in sent)


def test_meshes_go_up_beside_the_code(monkeypatch, tmp_path):
    sent, state = _bringing_up(monkeypatch, tmp_path, 0)
    host.bring_up(state, {}, b"tar", reuse=True, meshes=b"meshes")
    assert any(d == b"meshes" for _, d in sent)


def test_a_commit_not_reachable_is_not_on_github(monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    assert not package.on_github("abc", "t")


def test_min_inet_mbps_replaces_the_download_floor(monkeypatch):
    queries = []

    def call(*a, **k):
        queries.append(k["query"]["q"])
        return {"offers": []}

    monkeypatch.setattr(offers.api, "call", call)
    offers.search(["RTX 5090"])
    offers.search(["RTX 5090"], True)
    offers.search(["RTX 5090"], min_inet_mbps=400)
    floors = [q["inet_down"]["gte"] for q in queries]
    assert floors == [1000, 400, 400]
    assert queries[2]["datacenter"] == {"eq": True}
    assert queries[2]["verified"] == {"eq": True}


def test_num_gpus_picks_offers_of_that_many_gpus(monkeypatch):
    queries = []

    def call(*a, **k):
        queries.append(k["query"]["q"])
        return {"offers": []}

    monkeypatch.setattr(offers.api, "call", call)
    offers.search(["RTX 5090"])
    offers.search(["RTX 5090"], num_gpus=4)
    assert [q["num_gpus"] for q in queries] == [{"eq": 1}, {"eq": 4}]


def test_num_gpus_reaches_the_tasks_env(monkeypatch):
    seen = _followed(
        monkeypatch, "train_pi05", ["HUB_REPO=o/x"], train=("--steps=1",), num_gpus=4
    )
    assert seen["NUM_GPUS"] == "4"
    seen = _followed(monkeypatch, "train_pi05", ["HUB_REPO=o/x"], train=("--steps=1",))
    assert "NUM_GPUS" not in seen


def test_num_gpus_needs_a_task_that_takes_it_and_agrees(monkeypatch):
    with pytest.raises(SystemExit, match="has no NUM_GPUS"):
        _followed(monkeypatch, "eval", ["NAME=run"], num_gpus=4)
    with pytest.raises(SystemExit, match="differ"):
        _followed(monkeypatch, "train_pi05", ["HUB_REPO=o/x", "NUM_GPUS=2"], num_gpus=4)
