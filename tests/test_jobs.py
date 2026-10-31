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
git_commit = load("git_commit")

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
    held = policy_options.policy("--task tray --skip-frames 10")
    assert "skip_frames" not in held and "start_still" not in held
    assert held == policy_options.policy("--task tray --skip-frames 3")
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


record = load("record")


class Recording(Exception):
    """Raised where the record job would go on to record."""


@pytest.fixture
def gate(monkeypatch, tmp_path):
    """The record job up to its recording: an acceptance record of the
    tray RECORD_ARGS written there passes or fails it."""
    monkeypatch.setattr(record, "ACCEPTED", tmp_path / "accept")
    monkeypatch.setattr(record, "code_hash", lambda root: "code")
    monkeypatch.setattr(record, "uv_python", lambda *a, **k: None)

    def recording(argv, physics):
        raise Recording

    monkeypatch.setattr(record, "dataset_dir", recording)
    monkeypatch.setenv("RECORD_ARGS", TRAY)
    monkeypatch.delenv("SKIP_ACCEPTANCE", raising=False)
    monkeypatch.delenv("HUB_DATASET", raising=False)
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    name = policy_options.key(policy_options.policy(TRAY), "isaacsim_physx", "code")

    def accept_as(passed: bool) -> None:
        (tmp_path / "accept").mkdir(exist_ok=True)
        (tmp_path / "accept" / f"{name}.json").write_text(
            f'{{"passed": {str(passed).lower()}, "ended": {{}}}}'
        )

    return accept_as


def test_nothing_is_recorded_without_an_acceptance(gate):
    with pytest.raises(SystemExit) as stopped:
        record.main()
    assert stopped.value.code == 3


def test_nothing_is_recorded_after_a_failed_acceptance(gate):
    gate(False)
    with pytest.raises(SystemExit) as stopped:
        record.main()
    assert stopped.value.code == 3


def test_a_passed_acceptance_lets_it_record(gate):
    gate(True)
    with pytest.raises(Recording):
        record.main()


def test_an_acceptance_of_another_engine_does_not_count(gate, monkeypatch):
    gate(True)
    monkeypatch.setenv("PHYSICS", "ovphysx")
    with pytest.raises(SystemExit) as stopped:
        record.main()
    assert stopped.value.code == 3


def test_skip_acceptance_records_without_one(gate, monkeypatch):
    monkeypatch.setenv("SKIP_ACCEPTANCE", "1")
    with pytest.raises(Recording):
        record.main()


def test_nothing_is_recorded_without_a_commit(gate, monkeypatch, tmp_path):
    gate(True)
    monkeypatch.delenv("GIT_COMMIT")
    monkeypatch.setattr(record, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as stopped:
        record.main()
    assert stopped.value.code == git_commit.NO_COMMIT


def test_a_hub_dataset_of_another_name_is_refused(gate, monkeypatch):
    gate(True)
    name = "mahjong_v1_tray07_twos_physx_detour_vary_off5"
    monkeypatch.setattr(
        record, "dataset_dir", lambda argv, physics: (Path("dataset") / name, 10)
    )
    monkeypatch.setenv("HUB_DATASET", "u/mahjong_v1_tray07_twos")
    with pytest.raises(SystemExit) as stopped:
        record.main()
    assert stopped.value.code == 9


def resuming(tmp_path, codes, gains, retries=3):
    """record_resuming over runs exiting codes in turn, each adding gains'
    episodes to a dataset at tmp_path; the exit code and runs made."""
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    runs = []

    def run(cmd):
        held = record.recorded(root) + gains[len(runs)]
        (root / "meta/info.json").write_text(f'{{"total_episodes": {held}}}')
        runs.append(cmd)
        return codes[len(runs) - 1]

    return record.record_resuming(["record"], root, retries, run), len(runs)


def test_a_crash_is_a_signal_or_a_worker_killed_by_one():
    from mahjong_lab.scripts.record_args import CRASHED, crashed

    assert all(crashed(code) for code in (-11, 139, CRASHED))
    assert not any(crashed(code) for code in (0, 1, 3))


def test_an_env_that_failed_to_build_is_a_crash():
    from mahjong_lab.scripts.record_args import BUILD_FAILED, crashed

    assert crashed(BUILD_FAILED)


def test_a_crashed_recording_is_rerun_until_it_ends(tmp_path):
    assert resuming(tmp_path, [-11, 139, 75, 0], [16, 0, 16, 32]) == (0, 4)


def test_a_recording_that_fails_otherwise_is_not_rerun(tmp_path):
    assert resuming(tmp_path, [1, 0], [16, 16]) == (1, 1)


def test_crashes_that_add_nothing_give_up(tmp_path):
    assert resuming(tmp_path, [-11] * 5, [0] * 5, retries=2) == (-11, 3)


def test_a_crashed_conversion_goes_back_to_the_pushed_copy(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    restored = []

    def run(cmd):
        if not restored:
            (root / "meta/info.json").write_text('{"total_episodes": 470}')
            return 76
        (root / "meta/info.json").write_text('{"total_episodes": 500}')
        return 0

    def restore():
        (root / "meta/info.json").write_text('{"total_episodes": 250}')
        restored.append(True)
        return True

    assert record.record_resuming(["record"], root, 3, run, restore) == 0
    assert restored == [True]


def test_a_crashed_conversion_without_a_pushed_copy_ends_it(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    calls = []

    def run(cmd):
        calls.append(cmd)
        return 76

    assert record.record_resuming(["record"], root, 3, run, lambda: False) == 76
    assert len(calls) == 1


def test_a_crash_that_adds_episodes_starts_the_count_again(tmp_path):
    codes, gains = [-11, -11, -11, -11, 0], [0, 0, 16, 0, 16]
    assert resuming(tmp_path, codes, gains, retries=2) == (0, 5)


def test_a_push_comes_after_whole_rounds_of_the_workers_chunks():
    argv = TRAY.replace("--chunk 25", "--chunk 16 --workers 3").split()
    assert record.push_step(250, argv, "ovphysx") == 240
    assert record.push_step(270, argv, "ovphysx") == 288
    assert record.push_step(10, argv, "ovphysx") == 48
    # Without PUSH_EVERY: about a quarter of the recording.
    assert record.push_step(1000 / record.PUSHES, argv, "ovphysx") == 240
    assert record.push_step(500 / record.PUSHES, argv, "ovphysx") == 144
    # PUSHES=8, as for an hours-long StandRack recording.
    assert record.push_step(1000 / 8, argv, "ovphysx") == 144


def test_a_stretch_records_to_its_episodes():
    argv = ["--task", "tray", "--episodes", "1000", "--root", "dataset/x"]
    assert record.with_episodes(argv, 25)[3] == "25"
    assert argv[3] == "1000"


LAB_JOBS = ("accept", "record", "eval", "dagger", "test")
LOCAL_ONLY = {"DEVICE"}
"""Read by the jobs but meant for a run in the CPU image, not a host."""


def job_yaml(name: str) -> dict:
    import yaml

    return yaml.safe_load((JOBS / f"{name}.yaml").read_text())


@pytest.mark.parametrize("job", LAB_JOBS)
def test_a_lab_job_declares_every_env_its_script_reads(job):
    import re

    source = (JOBS / f"{job}.py").read_text()
    read = set(re.findall(r"""env(?:iron)?(?:\.get)?[\[(]["'](\w+)["']""", source))
    assert read, f"{job}.py reads no env"
    assert read - LOCAL_ONLY <= set(job_yaml(job)["envs"])


@pytest.mark.parametrize("job", LAB_JOBS)
def test_the_lab_jobs_share_the_hosts_setup(job):
    first, this = job_yaml("accept"), job_yaml(job)
    lab = __import__("yaml").safe_load(
        (JOBS.parent / "skypilot/isaaclab/lab.yaml").read_text()
    )
    assert this["resources"] == first["resources"]
    assert this["resources"]["image_id"] == lab["resources"]["image_id"]
    for env in ("MIN_DRIVER", "ISAACLAB_REF"):
        assert this["envs"][env] == lab["envs"][env]
    registry = {k: v for k, v in this["secrets"].items() if k.startswith("SKYPILOT")}
    assert registry == {k: v for k, v in lab["secrets"].items()}
    assert this["setup"].strip() == "bash cloud/jobs/setup_lab.sh"
    script = this["run"].split()[-1]
    assert (JOBS.parents[1] / script).exists()


evaluation = load("eval")


def test_one_model_at_one_step_count_is_one_evaluation_in_name():
    env = {"REPO": "u/m", "REV": "step-1", "NAME": "run"}
    assert evaluation.runs(env) == [("u/m", "step-1", "10", "run")]


def test_several_models_go_each_to_its_own_directory():
    env = {"REPO": "u/a@step-1,u/b@main", "NAME": "run", "N_ACTION_STEPS": "10"}
    assert [r[3] for r in evaluation.runs(env)] == ["run/a_step-1", "run/b_main"]


def test_several_step_counts_go_each_to_its_own_directory():
    env = {"REPO": "u/a", "REV": "r", "NAME": "run", "N_ACTION_STEPS": "5,10"}
    assert [(r[2], r[3]) for r in evaluation.runs(env)] == [
        ("5", "run/n5"),
        ("10", "run/n10"),
    ]
    both = {"REPO": "u/a@r,u/b@r", "NAME": "run", "N_ACTION_STEPS": "5,10"}
    assert len(evaluation.runs(both)) == 4
    assert evaluation.runs(both)[-1][3] == "run/b_r/n10"


@pytest.mark.parametrize(("keep", "frames"), [("all", 3), ("first", 1), ("none", None)])
def test_a_trace_keeps_its_frames_as_asked(tmp_path, keep, frames):
    import numpy as np

    np.savez_compressed(
        tmp_path / "batch000.npz",
        front_cam=np.zeros((3, 2, 2, 3), np.uint8),
        joint_pos=np.zeros((3, 6)),
    )
    evaluation.trim(tmp_path, keep)
    with np.load(tmp_path / "batch000.npz") as z:
        assert z["joint_pos"].shape == (3, 6)
        assert (len(z["front_cam"]) if "front_cam" in z.files else None) == frames


def test_every_evaluation_runs_after_one_fails(monkeypatch):
    ran = []

    def evaluate(env, repo, rev, steps, name, sha):
        ran.append(name)
        return 2 if name.endswith("a_r") else 0

    monkeypatch.setattr(evaluation, "evaluate", evaluate)
    monkeypatch.setattr(
        evaluation.os,
        "environ",
        {"REPO": "u/a@r,u/b@r", "NAME": "run", "GIT_COMMIT": "abc123"},
    )
    with pytest.raises(SystemExit) as stopped:
        evaluation.main()
    assert ran == ["run/a_r", "run/b_r"] and stopped.value.code == 2


def git(root, *args):
    import subprocess

    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A clean git checkout with one commit, no GIT_COMMIT set."""
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("a\n")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-qm", "a")
    return tmp_path


def test_git_commit_takes_the_env_first(checkout, monkeypatch):
    (checkout / "a.txt").write_text("changed\n")
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    assert git_commit.commit(checkout) == "abc123"


def test_git_commit_is_a_clean_checkouts_head(checkout):
    sha = git_commit.commit(checkout)
    assert len(sha) == 40


@pytest.mark.parametrize("change", ("a.txt", "new.txt"))
def test_git_commit_refuses_a_dirty_checkout(checkout, change):
    (checkout / change).write_text("changed\n")
    with pytest.raises(SystemExit) as stopped:
        git_commit.commit(checkout)
    assert stopped.value.code == git_commit.NO_COMMIT


def test_git_commit_refuses_no_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    with pytest.raises(SystemExit) as stopped:
        git_commit.commit(tmp_path)
    assert stopped.value.code == git_commit.NO_COMMIT


run_record = load("run_record")


def test_a_run_names_its_commit_model_and_seed(tmp_path):
    import json

    cmd = ["python", "-m", "mahjong_lab.scripts.serve", "--task", "tray", "--seed", "7"]
    run_record.write_run(tmp_path / "run", "abc123", "u/m", "step-1", cmd, "m_eval")
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["commit"] == "abc123" and run["repo"] == "u/m"
    assert run["seed"] == 7 and run["module"] == "mahjong_lab.scripts.serve"
    assert run["args"] == ["--task", "tray", "--seed", "7"]
    assert run["dataset"] == "m_eval"


def test_a_run_tells_whether_the_model_trained_on_its_seed(tmp_path):
    import json

    assert run_record.seed_overlap(tmp_path, 7) is None
    (tmp_path / "training_seeds.json").write_text(json.dumps({"seeds": [0, 1, 7]}))
    assert run_record.seed_overlap(tmp_path, 7) is True
    assert run_record.seed_overlap(tmp_path, 1_000_000) is False
    assert run_record.seed_overlap(tmp_path, None) is None
    (tmp_path / "training_seeds.json").write_text(json.dumps({"seeds": None}))
    assert run_record.seed_overlap(tmp_path, 7) is None


def test_an_evaluation_from_a_training_seed_stops_before_it_runs(tmp_path, monkeypatch):
    import json

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "training_seeds.json").write_text(
        json.dumps({"seeds": [evaluation.EVAL_SEED]})
    )
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "checkpoint", lambda repo, rev: ckpt)
    monkeypatch.setattr(evaluation, "policy_type", lambda ckpt: "act")

    def never(*args, **kwargs):
        raise AssertionError("the evaluation ran")

    monkeypatch.setattr(evaluation, "evict", never)
    monkeypatch.setattr(evaluation.subprocess, "run", never)
    with pytest.raises(SystemExit) as stopped:
        evaluation.evaluate({"NAME": "run"}, "u/m", "main", "10", "run", "abc123")
    assert stopped.value.code == run_record.SEED_OVERLAP
    run = json.loads((tmp_path / "outputs/eval/run/run.json").read_text())
    assert run["seed"] == evaluation.EVAL_SEED and run["seed_overlap"] is True


@pytest.mark.parametrize("job", ("train_pi05", "train_act"))
@pytest.mark.parametrize(
    "hub_repo, ok",
    [
        ("", True),
        ("u/{policy}_mahjong_v1_tray07_twos_physx", True),
        ("u/{policy}_mahjong_v1_tray07_twos_physx_split", True),
        ("u/{policy}_mahjong_v1_tray07_twos", False),
        ("u/{policy}_mahjong_v1_tray07_twos_physxsplit", False),
        ("u/other_mahjong_v1_tray07_twos_physx", False),
    ],
)
def test_a_model_is_named_after_its_dataset(job, hub_repo, ok):
    """The train job's setup up to its HUB_REPO check, DATASET taken from
    DATASET_REPO."""
    import subprocess

    spec = job_yaml(job)
    setup = spec["setup"]
    head = setup[: setup.index("esac") + len("esac")]
    policy = spec["envs"]["POLICY"]
    env = {
        "GIT_COMMIT": "abc123",
        "POLICY": policy,
        "DATASET_REPO": "u/mahjong_v1_tray07_twos_physx",
        "HUB_REPO": hub_repo.format(policy=policy),
        "PATH": "/usr/bin:/bin",
    }
    script = head + '\necho "$DATASET"\n'
    done = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert (done.returncode == 0) == ok, done.stderr
    if ok:
        assert done.stdout.strip() == "mahjong_v1_tray07_twos_physx"


@pytest.fixture
def ran(tmp_path):
    """An evaluation's directory with run.json and one recorded file."""
    out = tmp_path / "run"
    (out / "episodes").mkdir(parents=True)
    (out / "episodes" / "episodes.hdf5").write_bytes(b"")
    (out / "episodes.jsonl").write_text("{}\n")
    cmd = ["python", "-m", "mahjong_lab.scripts.serve", "--seed", "7"]
    run_record.write_run(out, "abc123", "u/m", "main", cmd, "m_eval", False)
    return out


def fake_uv(monkeypatch, exists: bool = False):
    """uv_python standing in: the conversion makes the dataset's meta/, the
    Hub says whether the repo exists; the commands go to the list returned."""
    calls = []

    def uv_python(*args):
        calls.append(args)
        if args[0] == "-m":
            root = Path(args[args.index("--root") + 1])
            (root / "meta").mkdir(parents=True)
        if args[0] == "-c":
            return int(exists)
        return 0

    monkeypatch.setattr(run_record, "uv_python", uv_python)
    return calls


def test_a_runs_episodes_become_a_dataset_and_go_to_a_new_repo(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    assert run_record.publish_run(ran, "m_eval", "u") == 0
    convert, there, push = calls
    assert "--include-failed" in convert and str(ran / "m_eval") in convert
    assert convert[convert.index("--outcomes") + 1] == str(ran / "episodes.jsonl")
    assert there[-1] == "u/m_eval"
    assert push[:3] == ("src/data/push_to_hub.py", str(ran / "m_eval"), "u/m_eval")
    assert (ran / "m_eval/meta/run.json").exists()
    assert (ran / "m_eval/meta/eval_episodes.jsonl").exists()


def test_a_run_is_not_pushed_over_a_repo_there(ran, monkeypatch):
    calls = fake_uv(monkeypatch, exists=True)
    assert run_record.publish_run(ran, "m_eval", "u") == run_record.NOT_PUBLISHED
    assert len(calls) == 2


def test_a_run_is_not_converted_onto_a_dataset_there(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    (ran / "m_eval").mkdir()
    assert run_record.publish_run(ran, "m_eval", "u") == run_record.NOT_PUBLISHED
    assert calls == []


def test_a_run_without_an_owner_stays_on_the_host(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    assert run_record.publish_run(ran, "m_eval", "") == 0
    assert len(calls) == 1


def test_a_recording_pushes_its_failed_episodes_too(tmp_path, monkeypatch):
    root = tmp_path / "mahjong_v1_x"
    failed = tmp_path / "mahjong_v1_x_failed"
    for d in (root, failed):
        (d / "meta").mkdir(parents=True)
        (d / "meta/info.json").write_text("{}")
    calls = []

    class Done:
        returncode = 0

    def uv_python(*args, check=False):
        calls.append(args)
        return Done()

    monkeypatch.setattr(record, "uv_python", uv_python)
    monkeypatch.delenv("HUB_PRIVATE", raising=False)
    record.publish(root, 10, "o/mahjong_v1_x")
    pushes = [c for c in calls if c[0] == "src/data/push_to_hub.py"]
    assert pushes == [
        ("src/data/push_to_hub.py", str(root), "o/mahjong_v1_x"),
        ("src/data/push_to_hub.py", str(failed), "o/mahjong_v1_x_failed"),
    ]


def test_a_collection_is_pushed_with_its_run(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    (ran / "m_dagger" / "meta").mkdir(parents=True)
    assert run_record.push_run(ran, "m_dagger", "u", private=True) == 0
    held, push = calls
    assert held[-1] == "u/m_dagger"
    assert push == (
        "src/data/push_to_hub.py",
        str(ran / "m_dagger"),
        "u/m_dagger",
        "--private",
    )
    assert (ran / "m_dagger/meta/run.json").exists()


@pytest.mark.parametrize("job", ("train_pi05", "train_act"))
def test_hub_training_uses_trackio_without_a_wandb_key(job):
    spec = job_yaml(job)
    assert "WANDB_API_KEY" not in (spec.get("secrets") or {})
    assert "--trackio.enable=true" in spec["run"]
    assert "--wandb." not in spec["run"]
