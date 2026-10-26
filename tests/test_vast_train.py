import importlib.util
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def vast():
    spec = importlib.util.spec_from_file_location(
        "vast_train", ROOT / "cloud/vast/vast_train.py"
    )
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
    monkeypatch.setenv("HF_TOKEN", "hf_x y")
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
    monkeypatch.setenv("HF_TOKEN", "x")
    with pytest.raises(SystemExit):
        vast.scripts(task, {"STATE_NOISE": "4"})


def test_the_training_task_scripts(vast, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("WANDB_API_KEY", "y")
    files = vast.scripts(vast.TASK, {"STATE_NOISE_DEG": "4"})
    task = yaml.safe_load(vast.TASK.read_text())
    assert files["run.sh"] == task["run"]
    assert "export STATE_NOISE_DEG=4\n" in files["env.sh"]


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


def test_lab_task_image_and_registry(vast, monkeypatch):
    monkeypatch.setenv("SKYPILOT_DOCKER_PASSWORD", "ghp_x")
    lab = ROOT / "cloud/skypilot/isaaclab/lab.yaml"
    name, login = vast.image(lab)
    assert name == "ghcr.io/tc-huang/isaac-lab:3.0.0"
    assert login == "-u tc-huang -p ghp_x ghcr.io"
    files = vast.scripts(lab, {"ACCEPT_EULA": "Y"})
    assert "SKYPILOT_DOCKER" not in files["secrets.sh"] + files["env.sh"]
    assert "export ACCEPT_EULA=Y\n" in files["env.sh"]
    assert vast.image(vast.TASK) == (vast.IMAGE, None)


def test_extra_secret_and_run_envs(vast, task, monkeypatch, tmp_path):
    monkeypatch.setattr(vast, "REPO", tmp_path)
    monkeypatch.setenv("HF_TOKEN_ONE_REPO", "hf_scoped")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    run = tmp_path / "run.sh"
    run.write_text("echo $HUB_DATASET\n")
    files = vast.scripts(
        task,
        {"HUB_DATASET": "u/d"},
        left_out=("HF_TOKEN",),
        run=run,
        extra={"HF_TOKEN": "HF_TOKEN_ONE_REPO"},
    )
    assert files["secrets.sh"] == "export HF_TOKEN=hf_scoped\n"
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


def test_driver_floor_follows_the_task(vast, task):
    assert vast.driver_floor(task, None) == vast.MIN_DRIVER
    assert vast.driver_floor(task, "590.10") == (590, 10)
    lab = ROOT / "cloud/skypilot/isaaclab/lab.yaml"
    assert vast.driver_floor(lab, None) == (580, 95)
