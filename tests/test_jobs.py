import importlib.util
import sys
from pathlib import Path

import pytest

JOBS = Path(__file__).parents[1] / "cloud/jobs"


def load(name: str):
    """A script of cloud/jobs/, not a package module: load it from its path."""
    sys.path.insert(0, str(JOBS))
    spec = importlib.util.spec_from_file_location(name, JOBS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy_options = load("policy_options")
accept = load("accept")

TRAY = (
    "--task tray --faces twos --detour --vary --start-still --skip-frames 10"
    " --start-offset-deg 5 --episodes 1000 --chunk 25 --root dataset/x --seed 400"
)


def test_the_policy_leaves_out_what_does_not_change_the_episodes():
    p = policy_options.policy(TRAY)
    assert (p["task"], p["faces"], p["detour"], p["vary"]) == (
        "tray",
        "twos",
        True,
        True,
    )
    assert p["start_still_steps"] == 10 and p["start_offset_deg"] == 5
    assert "episodes" not in p and "root" not in p and "seed" not in p
    assert policy_options.policy(TRAY.replace("--episodes 1000", "--episodes 20")) == p


def test_skip_frames_counts_only_as_the_start_still_hold():
    assert (
        policy_options.policy("--task tray --skip-frames 10")["start_still_steps"] == 0
    )


def test_the_tray_acceptance_runs_as_record_tray_sh_ran_it():
    cmd = policy_options.acceptance(policy_options.policy(TRAY), 16, 8)
    assert cmd[0] == "mahjong_lab.scripts.run_tray"
    assert cmd[cmd.index("--faces") + 1] == "twos"
    assert cmd[cmd.index("--envs") + 1 :][:3] == ["16", "--episodes", "8"]
    assert "--detour" in cmd and "--vary" in cmd
    assert cmd[cmd.index("--start-still-steps") + 1] == "10"


def test_a_rack_acceptance_takes_start_still_as_a_switch():
    p = policy_options.policy(
        "--task stand_rack --faces red --vary --start-still --skip-frames 10"
    )
    cmd = policy_options.acceptance(p, 16, 8)
    assert cmd[:3] == ["mahjong_lab.scripts.run_rack", "--task", "stand_rack"]
    assert "--start-still" in cmd and "--start-still-steps" not in cmd


def test_the_scene_moves_go_to_the_tray_acceptance_only():
    moved = " --arm-shift-mm 5 --arm-turn-deg 3"
    cmd = policy_options.acceptance(policy_options.policy(TRAY + moved), 16, 8)
    assert cmd[cmd.index("--arm-shift-mm") + 1] == "5.0"
    with pytest.raises(ValueError, match="tray task's"):
        policy_options.acceptance(policy_options.policy("--task stand" + moved), 16, 8)


def test_a_reach_acceptance_lays_out_its_tiles():
    p = policy_options.policy(
        "--num-tiles 7 --faces twos --perturb --start-offset-deg 5"
    )
    cmd = policy_options.acceptance(p, 16, 8)
    assert cmd[:3] == ["mahjong_lab.scripts.run_reach", "--num-tiles", "7"]
    assert "--perturb" in cmd


def test_the_key_changes_with_the_policy_the_engine_and_the_code():
    p = policy_options.policy(TRAY)
    k = policy_options.key(p, "isaacsim_physx", "abc")
    assert k.startswith("tray_twos_")
    assert k == policy_options.key(dict(p), "isaacsim_physx", "abc")
    assert k != policy_options.key(p, "ovphysx", "abc")
    assert k != policy_options.key(p, "isaacsim_physx", "xyz")
    assert k != policy_options.key(
        policy_options.policy(TRAY + " --perturb"), "isaacsim_physx", "abc"
    )


def test_the_code_hash_follows_the_package_files(tmp_path):
    package = tmp_path / "src/mahjong_lab"
    package.mkdir(parents=True)
    (package / "a.py").write_text("x = 1\n")
    before = policy_options.code_hash(tmp_path)
    (package / "__pycache__").mkdir()
    (package / "__pycache__/a.pyc").write_bytes(b"cache")
    assert policy_options.code_hash(tmp_path) == before
    (package / "a.py").write_text("x = 2\n")
    assert policy_options.code_hash(tmp_path) != before


def test_the_tally_is_the_tools_last_ended_line():
    log = "ended: success 3\n...\nended: success 125, time_out 2, pushed 1\n"
    assert accept.tally(log) == {"success": 125, "time_out": 2, "pushed": 1}
    assert accept.tally("tiles  ended  success s\n") == {}
