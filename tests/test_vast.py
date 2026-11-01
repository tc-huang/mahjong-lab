import importlib.util
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def vast():
    spec = importlib.util.spec_from_file_location("vast", ROOT / "cloud/vast/vast.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def task(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "envs": {"POLICY": "pi05", "TRAIN_ARGS": "", "AMP": ""},
                "secrets": {"HF_TOKEN": None},
                "setup": "echo setup\n",
                "run": 'echo "$POLICY $TRAIN_ARGS"\n',
            }
        )
    )
    return path


def test_scripts_take_the_task_as_it_is(vast, task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "hf_x y")
    files = vast.scripts(task, {"TRAIN_ARGS": "--steps=5 --a='b c'"})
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


def test_scripts_refuse_an_env_the_task_lacks(vast, task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    with pytest.raises(SystemExit):
        vast.scripts(task, {"STATE_NOISE": "4"})


def test_scripts_set_the_commit_whatever_the_overrides(vast, task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    spec = yaml.safe_load(task.read_text())
    spec["envs"]["GIT_COMMIT"] = ""
    task.write_text(yaml.safe_dump(spec))
    files = vast.scripts(task, {"GIT_COMMIT": "made-up"}, commit="a" * 40)
    assert f"export GIT_COMMIT={'a' * 40}\n" in files["env.sh"]
    assert "made-up" not in files["env.sh"]


def test_no_commit_means_the_head_of_a_clean_tree(vast, tmp_path, monkeypatch):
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
    monkeypatch.setattr(vast, "REPO", tmp_path)
    assert vast.commit_to_run(None) == head
    assert vast.commit_to_run("HEAD") == head

    (tmp_path / "b.txt").write_text("b\n")
    with pytest.raises(SystemExit, match="uncommitted"):
        vast.commit_to_run(None)
    assert vast.commit_to_run(head[:7]) == head


def test_a_commit_resolves_to_its_full_sha(vast):
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert vast.full_sha("HEAD") == head
    assert vast.full_sha(head[:7]) == head
    with pytest.raises(SystemExit):
        vast.full_sha("no-such-commit")


def test_the_training_task_scripts(vast, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    files = vast.scripts(vast.TASK, {"SPLIT_FRONT_CAM": "1"})
    task = yaml.safe_load(vast.TASK.read_text())
    assert files["run.sh"] == task["run"]
    assert "export SPLIT_FRONT_CAM=1\n" in files["env.sh"]


def test_wandb_key_from_netrc(vast, monkeypatch, tmp_path):
    (tmp_path / ".netrc").write_text(
        "machine example.com login a password b\n"
        "machine api.wandb.ai\n  login user\n  password key123\n"
    )
    monkeypatch.setattr(vast.Path, "home", lambda: tmp_path)
    assert vast.from_netrc("api.wandb.ai") == "key123"
    assert vast.from_netrc("absent.example") is None


def test_driver_floor(vast):
    assert vast.driver_ok("580.95.05")
    assert vast.driver_ok("610.43.02")
    assert not vast.driver_ok("570.172.08")
    assert not vast.driver_ok(None)


def test_secrets_left_out_and_run_replaced(vast, task, monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(vast, "REPO", tmp_path)
    run = tmp_path / "run.sh"
    run.write_text("echo mine\n")
    files = vast.scripts(task, {}, left_out=("HF_TOKEN",), run=run)
    assert files["secrets.sh"] == ""
    assert files["run.sh"] == "echo mine\n"
    with pytest.raises(SystemExit):
        vast.scripts(task, {}, left_out=("WANDB_API_KEY",))


def test_every_task_runs_on_the_public_image_with_no_login(vast, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    for task in (
        ROOT / "cloud/jobs/lab.yaml",
        *(ROOT / "cloud/jobs").glob("*.yaml"),
    ):
        assert vast.image(task) == vast.IMAGE, task.name
        assert "SKYPILOT_DOCKER" not in task.read_text(), task.name
    files = vast.scripts(ROOT / "cloud/jobs/lab.yaml", {"ACCEPT_EULA": "Y"})
    assert "export ACCEPT_EULA=Y\n" in files["env.sh"]


def test_run_envs(vast, task, monkeypatch, tmp_path):
    monkeypatch.setattr(vast, "REPO", tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    run = tmp_path / "run.sh"
    run.write_text("echo $HUB_DATASET\n")
    files = vast.scripts(
        task,
        {"HUB_DATASET": "u/d"},
        left_out=("HF_TOKEN",),
        run=run,
    )
    assert files["secrets.sh"] == ""
    assert "export HUB_DATASET=u/d\n" in files["env.sh"]
    with pytest.raises(SystemExit):
        vast.scripts(task, {"HUB_DATASET": "u/d"}, left_out=("HF_TOKEN",))


def test_resume_never_destroys(vast, monkeypatch, tmp_path):
    """A resumed instance, created long ago, is waited on from now and,
    if ssh never answers, left alone rather than destroyed."""
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(vast, "BOOT_MINUTES", 0.001)
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    monkeypatch.setattr(vast, "instance", lambda i: {"actual_status": "loading"})
    destroyed = []
    monkeypatch.setattr(vast, "destroy", lambda state: destroyed.append(state["id"]))
    state = {"id": 7, "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="left as it is"):
        vast.bring_up(state, {}, b"", resume=True)
    assert destroyed == []
    with pytest.raises(SystemExit, match="destroyed"):
        vast.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_resume_waits_from_now(vast, monkeypatch, tmp_path):
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        vast,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    calls = []

    def fake_ssh(state, command, data=None, check=True):
        calls.append(command)
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(vast, "ssh", fake_ssh)
    monkeypatch.setattr(vast, "destroy", lambda state: pytest.fail("destroyed"))
    state = {"id": 7, "created": 0.0, "key_attached": True}
    vast.bring_up(state, {"run.sh": "x"}, b"", resume=True)
    assert calls[0] == "true" and "main.sh" in calls[-1]


def test_bring_up_has_the_instance_stop_itself_before_the_run(
    vast, monkeypatch, tmp_path
):
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        vast,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    sent = []

    def fake_ssh(state, command, data=None, check=True):
        sent.append((command, data))
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(vast, "ssh", fake_ssh)
    state = {"id": 7, "created": 0.0, "key_attached": True}
    vast.bring_up(state, {"run.sh": "x"}, b"", resume=True, max_hours=2.0)
    commands = [command for command, _ in sent]
    upload = commands.index("rm -f ~/DONE && cat > ~/self_stop.sh")
    assert sent[upload][1] == vast.SELF_STOP.encode()
    assert "self_stop.sh 900 " in commands[upload + 1]
    assert "main.sh" in commands[-1] and upload < len(commands) - 1
    sent.clear()
    vast.bring_up(
        state, {"run.sh": "x"}, b"", resume=True, max_hours=2.0, self_stop_minutes=3
    )
    assert any("self_stop.sh 180 " in command for command, _ in sent)


def test_watchdog_runs_the_given_action(vast):
    assert vast.watchdog(7, 1.0, "stop")[2:] == [
        "stop",
        "--id",
        "7",
        "--after",
        "3600.0",
    ]
    assert vast.watchdog(7, 0.5, "destroy")[2] == "destroy"


def test_stop_puts_stopped(vast, monkeypatch):
    calls = []
    monkeypatch.setattr(
        vast, "api", lambda *a, **k: calls.append(a) or {"success": True}
    )
    vast.stop({"id": 7})
    assert calls == [("PUT", "/instances/7/", {"state": "stopped"})]


def clock(vast, monkeypatch, step: float = 60.0):
    """time.time advancing step seconds a call, from 0."""
    now = [0.0]

    def tick():
        now[0] += step
        return now[0]

    monkeypatch.setattr(vast.time, "time", tick)
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)


def test_running_without_ssh_is_destroyed(vast, monkeypatch, tmp_path):
    """A new instance whose container runs with ssh refused is destroyed
    after SSH_MINUTES, well before BOOT_MINUTES."""
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    clock(vast, monkeypatch)
    monkeypatch.setattr(
        vast,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    monkeypatch.setattr(
        vast, "ssh", lambda *a, **k: subprocess.CompletedProcess([], 255, b"", b"")
    )
    destroyed = []
    monkeypatch.setattr(
        vast, "destroy", lambda state: destroyed.append(vast.time.time())
    )
    state = {"id": 7, "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="ssh refused"):
        vast.bring_up(state, {}, b"")
    assert destroyed and destroyed[0] < vast.BOOT_MINUTES * 60


def test_no_status_is_destroyed(vast, monkeypatch, tmp_path):
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    clock(vast, monkeypatch)
    monkeypatch.setattr(vast, "instance", lambda i: {"actual_status": None})
    destroyed = []
    monkeypatch.setattr(vast, "destroy", lambda state: destroyed.append(state["id"]))
    state = {"id": 7, "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="no status"):
        vast.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_loading_waits_out_the_boot(vast, monkeypatch, tmp_path):
    """An image still loading is not taken for a host that never starts."""
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    clock(vast, monkeypatch)
    monkeypatch.setattr(vast, "instance", lambda i: {"actual_status": "loading"})
    monkeypatch.setattr(vast, "destroy", lambda state: None)
    state = {"id": 7, "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match=f"no ssh after {vast.BOOT_MINUTES} minutes"):
        vast.bring_up(state, {}, b"")


@pytest.mark.parametrize(
    "out, cores",
    [
        (b"255\n3060000 100000\n", (255, 30.6)),
        (b"16\nmax 100000\n", (16, None)),
        (b"16\n-1 100000\n", (16, None)),
        (b"", None),
    ],
)
def test_cpu_quota(vast, monkeypatch, out, cores):
    monkeypatch.setattr(
        vast, "ssh", lambda *a, **k: subprocess.CompletedProcess([], 0, out, b"")
    )
    assert vast.cpu_quota({}) == cores


def test_hourly_adds_the_disk(vast):
    assert vast.hourly({"dph_total": 0.4, "storage_cost": 0.2}, 365) == pytest.approx(
        0.5
    )


def test_api_waits_out_the_rate_limit(vast, monkeypatch, tmp_path):
    """A 429 is retried after its retry_after rather than ending the run."""
    import io
    import urllib.error

    key = tmp_path / "key"
    key.write_text("k")
    monkeypatch.setattr(vast, "API_KEY", key)
    slept = []
    monkeypatch.setattr(vast.time, "sleep", slept.append)
    replies = [
        urllib.error.HTTPError("u", 429, "", {}, io.BytesIO(b'{"retry_after": 10}')),
        io.BytesIO(b'{"instances": []}'),
    ]

    def urlopen(req, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(vast.urllib.request, "urlopen", urlopen)
    assert vast.api("GET", "/instances/") == {"instances": []}
    assert slept == [10.0]


def test_error_status_is_destroyed(vast, monkeypatch, tmp_path):
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    clock(vast, monkeypatch)
    monkeypatch.setattr(
        vast,
        "instance",
        lambda i: {
            "actual_status": "loading",
            "status_msg": "docker_build() error writing dockerfile",
        },
    )
    destroyed = []
    monkeypatch.setattr(vast, "destroy", lambda state: destroyed.append(state["id"]))
    state = {"id": 7, "created": 0.0, "key_attached": True}
    with pytest.raises(SystemExit, match="an error status"):
        vast.bring_up(state, {}, b"")
    assert destroyed == [7]


def test_start_retried_only_if_not_running(vast, monkeypatch, tmp_path):
    """A dropped connection on the start is retried unless main.sh runs."""
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "s.json")
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        vast,
        "instance",
        lambda i: {"actual_status": "running", "ssh_host": "h", "ssh_port": 1},
    )
    calls = []

    def fake_ssh(state, command, data=None, check=True):
        calls.append(command)
        if "main.sh >" in command:
            return subprocess.CompletedProcess([], 255, b"", b"")
        return subprocess.CompletedProcess([], 0, b"", b"")

    monkeypatch.setattr(vast, "ssh", fake_ssh)
    state = {"id": 7, "created": 0.0, "key_attached": True}
    vast.bring_up(state, {}, b"", resume=True)
    assert sum("main.sh >" in c for c in calls) == 1
    assert calls[-1].startswith("pgrep")


def test_finish_stops_waiting_on_a_stopped_instance(vast, monkeypatch, capsys):
    """A watchdog-stopped instance stays in the list, but ssh no longer
    answers it."""
    monkeypatch.setattr(vast, "load", lambda: {"id": 7})
    monkeypatch.setattr(
        vast,
        "ssh",
        lambda *a, **k: subprocess.CompletedProcess([], 255, b"", b""),
    )
    monkeypatch.setattr(vast, "instance", lambda iid: {"actual_status": "exited"})
    monkeypatch.setattr(
        vast.time, "sleep", lambda s: pytest.fail("finish kept waiting")
    )
    vast.finish("me/model")
    assert "instance exited" in capsys.readouterr().out


def test_ram_floor_grows_with_a_recording_s_workers(vast, task):
    assert vast.ram_floor(task, {}) == vast.RAM_GB
    record = ROOT / "cloud/jobs/record.yaml"
    args = "--task stand_rack --faces twos --episodes 1000 --chunk 16 --root dataset"
    assert vast.ram_floor(record, {"RECORD_ARGS": args}) == vast.RAM_GB
    three = {"RECORD_ARGS": args + " --workers 3", "PHYSICS": "ovphysx"}
    # Above the 100 GB stand_rack's 3 workers peaked at on 2026-10-30.
    assert vast.ram_floor(record, three) == 123
    tray = {"RECORD_ARGS": args.replace("stand_rack", "tray") + " --workers 3"}
    assert vast.ram_floor(record, tray) == 72


def test_driver_floor_follows_the_task(vast, task):
    assert vast.driver_floor(task, None) == vast.MIN_DRIVER
    assert vast.driver_floor(task, "590.10") == (590, 10)
    lab = ROOT / "cloud/jobs/lab.yaml"
    assert vast.driver_floor(lab, None) == (580, 95)


def run_self_stop(vast, tmp_path, *args, done=False, environ=None):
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
    script.write_text(vast.SELF_STOP)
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


def test_self_stop_dry_run_names_the_instance(vast, tmp_path):
    out, sent = run_self_stop(vast, tmp_path, "60", "0", "dry")
    assert f"PUT {vast.API}/instances/42/" in out.stdout
    assert sent is None


def test_self_stop_stops_the_instance_after_done(vast, tmp_path):
    out, sent = run_self_stop(vast, tmp_path, "0", "9999999999", done=True)
    assert out.returncode == 0, out.stderr
    assert "Authorization: Bearer instance-key" in sent
    assert '{"state": "stopped"}' in sent and f"{vast.API}/instances/42/" in sent
    assert (tmp_path / "self_stop.pid").exists()


def test_self_stop_stops_the_instance_at_the_cap(vast, tmp_path):
    out, _ = run_self_stop(vast, tmp_path, "2700", "1")
    assert out.returncode == 0, out.stderr
    assert "DONE seen" not in out.stdout and "stopping" in out.stdout


def test_self_stop_without_the_instance_key_leaves_the_stop_to_the_watchdog(
    vast, tmp_path
):
    out, sent = run_self_stop(vast, tmp_path, "0", "1", environ=b"PATH=/bin\0")
    assert out.returncode == 1
    assert "watchdog" in out.stdout and sent is None


def test_self_stop_command_replaces_a_running_one(vast):
    cmd = vast.self_stop_command(2700.0, 1791963900.4)
    assert cmd.startswith("kill $(cat ~/self_stop.pid")
    assert "self_stop.sh 2700 1791963900 >" in cmd and cmd.endswith("&")


def test_the_task_is_read_as_the_commit_has_it(vast, tmp_path, monkeypatch):
    monkeypatch.setattr(vast, "OUT", tmp_path)
    head = vast.full_sha("HEAD")
    task = ROOT / "cloud/jobs/record.yaml"
    read = vast.at_commit(task, head)
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{head}:./cloud/jobs/record.yaml"],
        capture_output=True,
        check=True,
    ).stdout
    assert read.parent.parent.parent == tmp_path / "at_commit" / head
    assert read.read_bytes() == shown
    outside = tmp_path / "community.yaml"
    assert vast.at_commit(outside, head) == outside
    assert vast.at_commit(None, head) is None


def test_scripts_name_the_image(vast, task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN_JOBS", "x")
    files = vast.scripts(task, {}, image="ghcr.io/x/isaac-lab:3.0.0")
    assert "export IMAGE=ghcr.io/x/isaac-lab:3.0.0\n" in files["env.sh"]


def test_the_host_gets_the_organizations_token(vast, task, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "account")
    monkeypatch.setenv("HF_TOKEN_JOBS", "org")
    files = vast.scripts(task, {})
    assert files["secrets.sh"] == "export HF_TOKEN=org\n"


def offer(id_, machine, dph=0.5):
    return {
        "id": id_, "machine_id": machine, "dph_total": dph, "storage_cost": 0,
        "gpu_name": "RTX 3090", "reliability2": 0.99, "cpu_ram": 32768,
    }  # fmt: skip


def test_a_taken_offer_gives_way_to_the_next_machines(vast, monkeypatch):
    rented = []

    def api(method, path, body=None, query=None):
        rented.append(path)
        if path in ("/asks/1/", "/asks/2/"):
            raise SystemExit(f"PUT {path}: 400 no_such_ask")
        return {"success": True, "new_contract": 9}

    monkeypatch.setattr(vast, "api", api)
    args = type("Args", (), {"disk": 100, "max_hours": 1.0})()
    # 2 is the machine 1 was on; 3 costs more than the credit.
    offers = [offer(1, 10), offer(2, 10), offer(3, 30, dph=5.0), offer(4, 40)]
    made, chosen = vast.rent(offers, {}, credit=2.0, args=args)
    assert rented == ["/asks/1/", "/asks/4/"]
    assert chosen["id"] == 4 and made["new_contract"] == 9


def test_renting_stops_at_other_errors_and_after_its_tries(vast, monkeypatch):
    monkeypatch.setattr(vast, "RENT_TRIES", 2)

    def api(method, path, body=None, query=None):
        raise SystemExit(f"PUT {path}: 400 no_such_ask")

    monkeypatch.setattr(vast, "api", api)
    args = type("Args", (), {"disk": 100, "max_hours": 1.0})()
    with pytest.raises(SystemExit, match="/asks/2/"):
        vast.rent([offer(1, 10), offer(2, 20), offer(3, 30)], {}, 9.0, args)


def test_gpus_take_only_the_listed_names(vast):
    assert vast.gpu_name("RTX 4090") == "RTX 4090"
    with pytest.raises(
        vast.argparse.ArgumentTypeError, match="did you mean 'RTX 4090'"
    ):
        vast.gpu_name("RTX4090")
    # No RT cores, which RTX rendering needs.
    with pytest.raises(vast.argparse.ArgumentTypeError, match="not a GPU"):
        vast.gpu_name("H100 SXM")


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


def _replying(vast, monkeypatch, tmp_path, replies):
    key = tmp_path / "key"
    key.write_text("k")
    monkeypatch.setattr(vast, "API_KEY", key)
    slept = []
    monkeypatch.setattr(vast.time, "sleep", slept.append)
    sent = []

    def urlopen(req, timeout):
        sent.append(req.full_url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(vast.urllib.request, "urlopen", urlopen)
    return slept, sent


def test_api_retries_gateway_errors_and_dropped_connections(
    vast, monkeypatch, tmp_path
):
    import io
    import urllib.error

    slept, _ = _replying(
        vast,
        monkeypatch,
        tmp_path,
        [
            urllib.error.HTTPError("u", 503, "", {}, io.BytesIO(b"busy")),
            urllib.error.URLError(ConnectionResetError()),
            TimeoutError(),
            io.BytesIO(b'{"instances": []}'),
        ],
    )
    assert vast.api("GET", "/instances/") == {"instances": []}
    assert slept == [10, 15, 20]


def test_api_gives_up_after_its_tries(vast, monkeypatch, tmp_path):
    import io
    import urllib.error

    monkeypatch.setattr(vast, "API_TRIES", 2)
    errors = [
        urllib.error.HTTPError("u", 502, "", {}, io.BytesIO(b"bad gateway"))
        for _ in range(2)
    ]
    _replying(vast, monkeypatch, tmp_path, errors)
    with pytest.raises(SystemExit, match="502"):
        vast.api("DELETE", "/instances/9/")


def test_renting_is_never_retried_on_a_lost_reply(vast, monkeypatch, tmp_path):
    """The offer may be rented already; a second try would rent another."""
    import io
    import urllib.error

    replies = [
        urllib.error.HTTPError("u", 504, "", {}, io.BytesIO(b"timeout")),
        io.BytesIO(b'{"success": true}'),
    ]
    _, sent = _replying(vast, monkeypatch, tmp_path, replies)
    with pytest.raises(SystemExit, match="504"):
        vast.api("PUT", "/asks/1/", {})
    replies[:] = [TimeoutError()]
    with pytest.raises(SystemExit, match="/asks/1/"):
        vast.api("PUT", "/asks/1/", {})
    assert len(sent) == 2


@pytest.fixture
def followed(vast, monkeypatch, tmp_path):
    """A followed run whose host answers from replies; what it ran, in ran."""
    monkeypatch.setattr(vast, "OUT", tmp_path)
    monkeypatch.setattr(vast, "STATE", tmp_path / "rec.json")
    monkeypatch.setattr(vast, "REPO", tmp_path)
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    vast.STATE.write_text(json.dumps({"id": 9, "ssh_host": "h", "ssh_port": 22}))
    run = SimpleNamespace(destroyed=[], commands=[], done="0", log=b"", code=0)

    def ssh(state, command, data=None, check=True):
        run.commands.append(command)
        if command.startswith("grep"):
            return SimpleNamespace(returncode=run.code, stdout=run.log)
        if "DONE" in command:
            return SimpleNamespace(returncode=0, stdout=run.done.encode())
        return SimpleNamespace(returncode=0, stdout=b"")

    monkeypatch.setattr(vast, "ssh", ssh)
    monkeypatch.setattr(vast, "destroy", lambda state: run.destroyed.append(state))
    return run


def test_follow_destroys_after_a_run_with_nothing_to_fetch(vast, followed):
    vast.follow("", None, False)
    assert len(followed.destroyed) == 1


def test_follow_leaves_a_failed_run_up(vast, followed):
    followed.done = "1"
    with pytest.raises(SystemExit, match="left up for a look"):
        vast.follow("", None, False)
    assert not followed.destroyed


def test_follow_leaves_results_not_home_to_the_watchdog(vast, followed, monkeypatch):
    monkeypatch.setattr(vast, "fetch_home", lambda *a, **k: False)
    with pytest.raises(SystemExit, match="not all home"):
        vast.follow("outputs/eval/x", None, False)
    assert not followed.destroyed


def test_follow_keeps_the_instance_with_keep(vast, followed):
    vast.follow("", None, True)
    assert not followed.destroyed


def test_follow_early_stop_is_not_a_failure(vast, followed):
    rows = [{"outcome": "failure"}] * 3
    followed.log = "".join(f"[serve] {json.dumps(r)}\n" for r in rows).encode()
    replies = iter(["", "143"])
    ssh = vast.ssh

    def host(state, command, data=None, check=True):
        if "DONE" in command:
            return SimpleNamespace(returncode=0, stdout=next(replies).encode())
        return ssh(state, command, data, check)

    vast.ssh = host
    try:
        vast.follow("", [3, 0], False)
    finally:
        vast.ssh = ssh
    assert any("pkill" in c for c in followed.commands)
    assert len(followed.destroyed) == 1


def test_follow_waits_out_a_dropped_connection(vast, followed, monkeypatch):
    followed.code = 255
    statuses = iter(["running", "stopped"])
    monkeypatch.setattr(vast, "instance", lambda i: {"actual_status": next(statuses)})
    with pytest.raises(SystemExit, match="stopped before the run ended"):
        vast.follow("", None, False)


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
def test_default_fetch(vast, job, name, fetch):
    assert vast.default_fetch(job, name) == fetch


def test_episode_tally(vast):
    log = '[serve] {"outcome": "success"}\nother\n[serve] {"outcome": "failure"}\n'
    assert vast.episode_tally(log) == (2, 1)
