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
        "runpod_train", ROOT / "runpod/runpod_train.py"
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


def test_ssh_address_and_watchdog(runpod):
    info = {"runtime": {"ports": [
        {"ip": "10.0.0.1", "publicPort": 1, "privatePort": 22, "isIpPublic": False},
        {"ip": "1.2.3.4", "publicPort": 4022, "privatePort": 22, "isIpPublic": True},
    ]}}  # fmt: skip
    assert runpod.ssh_address(info) == ("1.2.3.4", 4022)
    assert runpod.ssh_address({}) is None
    assert runpod.watchdog("p1", 2.0)[2:] == ["stop", "--id", "p1", "--after", "7200.0"]
