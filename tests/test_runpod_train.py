import importlib.util
import os
import subprocess
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="module")
def runpod():
    spec = importlib.util.spec_from_file_location(
        "runpod_train", ROOT / "cloud/runpod/runpod_train.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_deploy_query_rents_community_with_volume(runpod):
    args = Namespace(
        cloud="COMMUNITY", gpu=runpod.GPU, label="t", image=runpod.IMAGE,
        container_disk=40, volume=250, cpus=8, ram=60,
    )  # fmt: skip
    q = runpod.deploy_query(args, "ssh-ed25519 AAA me")
    assert "cloudType: COMMUNITY" in q
    assert 'gpuTypeId: "NVIDIA RTX PRO 6000 Blackwell Server Edition"' in q
    assert 'volumeMountPath: "/workspace"' in q and "volumeInGb: 250" in q
    assert 'env: [{key: "PUBLIC_KEY", value: "ssh-ed25519 AAA me"}]' in q
    assert q.count("{") == q.count("}")


def test_prepare_moves_work_onto_the_volume(runpod, tmp_path):
    home, ws = tmp_path / "home", tmp_path / "ws"
    (home / ".cache/uv").mkdir(parents=True)
    (home / ".cache/uv/x").write_text("kept")
    subprocess.run(
        ["bash", "-s"], input=runpod.PREPARE, text=True, check=True,
        env={**os.environ, "HOME": str(home), "WORKSPACE": str(ws)}, capture_output=True,
    )  # fmt: skip
    for d in ("sky_workdir", "datasets", "pi05_base", ".cache"):
        assert (home / d).is_symlink() and (home / d).resolve() == (ws / d).resolve()
    assert (ws / ".cache/uv/x").read_text() == "kept"


def test_prepare_keeps_what_it_could_not_copy(runpod, tmp_path):
    home, ws = tmp_path / "home", tmp_path / "ws"
    (home / ".cache").mkdir(parents=True)
    (home / ".cache/x").write_text("kept")
    (ws / ".cache").mkdir(parents=True)
    (ws / ".cache").chmod(0o555)
    try:
        r = subprocess.run(
            ["bash", "-s"], input=runpod.PREPARE, text=True, check=False,
            env={**os.environ, "HOME": str(home), "WORKSPACE": str(ws)}, capture_output=True,
        )  # fmt: skip
    finally:
        (ws / ".cache").chmod(0o755)
    assert r.returncode != 0
    assert (home / ".cache/x").read_text() == "kept"


def test_ssh_address_and_watchdog(runpod):
    info = {"runtime": {"ports": [
        {"ip": "10.0.0.1", "publicPort": 1, "privatePort": 22, "isIpPublic": False},
        {"ip": "1.2.3.4", "publicPort": 4022, "privatePort": 22, "isIpPublic": True},
    ]}}  # fmt: skip
    assert runpod.ssh_address(info) == ("1.2.3.4", 4022)
    assert runpod.ssh_address({}) is None
    assert runpod.watchdog("p1", 2.0)[2:] == ["stop", "--id", "p1", "--after", "7200.0"]


def run_self_stop(runpod, tmp_path, *args, done=False):
    """Run SELF_STOP with a fake pod environment and a curl that records
    its arguments and answers as RunPod does."""
    environ = tmp_path / "environ"
    environ.write_bytes(b"PATH=/bin\0RUNPOD_API_KEY=pod-key\0RUNPOD_POD_ID=p1\0")
    (tmp_path / "sky_workdir").mkdir()
    if done:
        (tmp_path / "sky_workdir/DONE").write_text("0\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$CURL_ARGS"\n'
        'echo \'{"data":{"podStop":{"id":"p1","desiredStatus":"EXITED"}}}\'\n'
    )
    curl.chmod(0o755)
    script = tmp_path / "self_stop.sh"
    script.write_text(runpod.SELF_STOP)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "ENVIRON": str(environ),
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


def test_self_stop_dry_run_names_the_pod(runpod, tmp_path):
    out, sent = run_self_stop(runpod, tmp_path, "60", "0", "dry")
    assert 'podStop(input: {podId: \\"p1\\"})' in out.stdout
    assert sent is None


def test_self_stop_stops_the_pod_after_done(runpod, tmp_path):
    out, sent = run_self_stop(runpod, tmp_path, "0", "9999999999", done=True)
    assert out.returncode == 0, out.stderr
    assert "Authorization: Bearer pod-key" in sent
    assert 'podStop(input: {podId: \\"p1\\"})' in sent
    assert (tmp_path / "sky_workdir/self_stop.pid").exists()


def test_self_stop_stops_the_pod_at_the_cap(runpod, tmp_path):
    out, _ = run_self_stop(runpod, tmp_path, "2700", "1")
    assert out.returncode == 0, out.stderr
    assert "DONE seen" not in out.stdout and "stopping" in out.stdout


def test_self_stop_command_replaces_a_running_one(runpod):
    cmd = runpod.self_stop_command(2700.0, 1791963900.4)
    assert cmd.startswith("kill $(cat ~/sky_workdir/self_stop.pid")
    assert "self_stop.sh 2700 1791963900 >" in cmd and cmd.endswith("&")
