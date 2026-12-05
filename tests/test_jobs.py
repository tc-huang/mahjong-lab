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

import importlib.util
import json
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
job_common = load("job_common")


def policy_of(record_args: str, physics: str = "isaacsim_physx") -> dict:
    return policy_options.policy(record_args, physics)


TRAY = (
    "--task tray --faces twos --detour --vary --skip-frames 10"
    " --start-offset-deg 5 --episodes 1000 --chunk 25 --root dataset/x --seed 400"
)


def test_the_policy_leaves_out_what_does_not_change_the_episodes():
    p = policy_of(TRAY)
    assert (p["task"], p["faces"], p["detour"], p["vary"]) == (
        "tray",
        "twos",
        True,
        True,
    )
    assert p["start_still_steps"] == 10 and p["start_offset_deg"] == 5
    assert "episodes" not in p and "root" not in p and "seed" not in p
    assert policy_of(TRAY.replace("--episodes 1000", "--episodes 20")) == p


def test_skip_frames_is_the_policy_start_still_hold():
    held = policy_of("--task tray --skip-frames 10")
    assert "skip_frames" not in held
    assert held["start_still_steps"] == 10
    assert held != policy_of("--task tray --skip-frames 3")


def test_skip_frames_defaults_by_engine_and_holds_reach_too():
    assert policy_of("--task tray", "isaacsim_physx")["start_still_steps"] == 10
    assert policy_of("--task tray", "ovphysx")["start_still_steps"] == 10
    assert policy_of("--task tray", "newton_mjwarp")["start_still_steps"] == 0
    assert policy_of("--faces red", "ovphysx")["start_still_steps"] == 10
    assert policy_of("--task tray --skip-frames 0")["start_still_steps"] == 0


def test_the_tray_acceptance_runs_as_record_tray_sh_ran_it():
    cmd = policy_options.acceptance(policy_of(TRAY), 16, 8)
    assert cmd[0] == "mahjong_lab.scripts.run_tray"
    assert cmd[cmd.index("--faces") + 1] == "twos"
    assert cmd[cmd.index("--envs") + 1 :][:3] == ["16", "--episodes", "8"]
    assert "--detour" in cmd and "--vary" in cmd
    assert cmd[cmd.index("--start-still-steps") + 1] == "10"


def test_a_rack_acceptance_takes_the_hold_in_steps():
    p = policy_of("--task stand_rack --faces red --vary --skip-frames 7")
    cmd = policy_options.acceptance(p, 16, 8)
    assert cmd[:3] == ["mahjong_lab.scripts.run_rack", "--task", "stand_rack"]
    assert cmd[cmd.index("--start-still-steps") + 1] == "7"


def test_the_scene_moves_go_to_the_tray_acceptance_only():
    moved = " --arm-shift-mm 5 --arm-turn-deg 3"
    cmd = policy_options.acceptance(policy_of(TRAY + moved), 16, 8)
    assert cmd[cmd.index("--arm-shift-mm") + 1] == "5.0"
    with pytest.raises(ValueError, match="tray task's"):
        policy_options.acceptance(policy_of("--task stand" + moved), 16, 8)


def test_a_reach_acceptance_lays_out_its_tiles():
    p = policy_of("--num-tiles 7 --faces twos --perturb --start-offset-deg 5")
    cmd = policy_options.acceptance(p, 16, 8)
    assert cmd[:3] == ["mahjong_lab.scripts.run_reach", "--num-tiles", "7"]
    assert "--perturb" in cmd
    assert cmd[cmd.index("--start-still-steps") + 1] == "10"


def test_the_tally_is_the_tools_last_ended_line():
    log = "ended: success 3\n...\nended: success 125, time_out 2, pushed 1\n"
    assert accept.tally(log) == {"success": 125, "time_out": 2, "pushed": 1}
    assert accept.tally("tiles  ended  success s\n") == {}


record = load("record")


class Recording(Exception):
    """Raised where the record job would go on to record."""


@pytest.fixture
def job(monkeypatch):
    """The record job up to its recording."""
    monkeypatch.setattr(record, "uv_python", lambda *a, **k: None)

    def recording(argv, physics):
        raise Recording

    monkeypatch.setattr(record, "dataset_dir", recording)
    monkeypatch.setenv("RECORD_ARGS", TRAY)
    monkeypatch.delenv("HUB_DATASET", raising=False)
    monkeypatch.setenv("GIT_COMMIT", "abc123")


def test_it_records_with_no_acceptance(job):
    with pytest.raises(Recording):
        record.main()


def test_nothing_is_recorded_without_a_commit(job, monkeypatch, tmp_path):
    monkeypatch.delenv("GIT_COMMIT")
    monkeypatch.setattr(record, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as stopped:
        record.main()
    assert stopped.value.code == job_common.NO_COMMIT


def test_a_hub_dataset_of_another_name_is_refused(job, monkeypatch):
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
    # About a quarter of the recording.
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
    this = job_yaml(job)
    lab = job_yaml("lab")
    for env in ("MIN_DRIVER", "ISAACLAB_REF"):
        assert this["envs"][env] == lab["envs"][env]
    assert not any(k.startswith("SKYPILOT") for k in this.get("secrets", {}))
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
    assert job_common.commit(checkout) == "abc123"


def test_git_commit_is_a_clean_checkouts_head(checkout):
    sha = job_common.commit(checkout)
    assert len(sha) == 40


@pytest.mark.parametrize("change", ("a.txt", "new.txt"))
def test_git_commit_refuses_a_dirty_checkout(checkout, change):
    (checkout / change).write_text("changed\n")
    with pytest.raises(SystemExit) as stopped:
        job_common.commit(checkout)
    assert stopped.value.code == job_common.NO_COMMIT


def test_git_commit_refuses_no_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    with pytest.raises(SystemExit) as stopped:
        job_common.commit(tmp_path)
    assert stopped.value.code == job_common.NO_COMMIT


def test_a_run_names_its_commit_model_and_seed(tmp_path):
    import json

    cmd = ["python", "-m", "mahjong_lab.scripts.serve", "--task", "tray", "--seed", "7"]
    job_common.write_run(tmp_path / "run", "abc123", "u/m", "step-1", cmd, "m_eval")
    run = json.loads((tmp_path / "run" / "run.json").read_text())
    assert run["commit"] == "abc123" and run["repo"] == "u/m"
    assert run["seed"] == 7 and run["module"] == "mahjong_lab.scripts.serve"
    assert run["args"] == ["--task", "tray", "--seed", "7"]
    assert run["dataset"] == "m_eval"


def test_a_run_tells_whether_the_model_trained_on_its_seed(tmp_path):
    import json

    assert job_common.seed_overlap(tmp_path, 7) is None
    (tmp_path / "training_seeds.json").write_text(json.dumps({"seeds": [0, 1, 7]}))
    assert job_common.seed_overlap(tmp_path, 7) is True
    assert job_common.seed_overlap(tmp_path, 1_000_000) is False
    assert job_common.seed_overlap(tmp_path, None) is None
    (tmp_path / "training_seeds.json").write_text(json.dumps({"seeds": None}))
    assert job_common.seed_overlap(tmp_path, 7) is None


def test_an_evaluation_from_a_training_seed_stops_before_it_runs(tmp_path, monkeypatch):
    import json

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "training_seeds.json").write_text(
        json.dumps({"seeds": [evaluation.EVAL_SEED]})
    )
    (ckpt / "config.json").write_text('{"type": "act"}')
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "checkpoint", lambda repo, rev: ckpt)

    def never(*args, **kwargs):
        raise AssertionError("the evaluation ran")

    monkeypatch.setattr(evaluation, "evict", never)
    monkeypatch.setattr(evaluation.subprocess, "run", never)
    with pytest.raises(SystemExit) as stopped:
        evaluation.evaluate({"NAME": "run"}, "u/m", "main", "10", "run", "abc123")
    assert stopped.value.code == job_common.SEED_OVERLAP
    run = json.loads((tmp_path / "outputs/eval/run/run.json").read_text())
    assert run["seed"] == evaluation.EVAL_SEED and run["seed_overlap"] is True


train = load("train")
train_card = load("train_card")
preflight = load("preflight")


def train_env(job: str, **more) -> dict[str, str]:
    declared = job_yaml(job)["envs"]
    envs = {k: "" if v is None else str(v) for k, v in declared.items()}
    return envs | {"DATASET_REPO": "u/mahjong_v1_tray07_twos_physx"} | more


@pytest.mark.parametrize(
    "job", ("train_pi05", "train_fineart_vla", "train_act", "train_smolvla")
)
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
    """The train job's checks, DATASET taken from DATASET_REPO."""
    env = train_env(job)
    env["HUB_REPO"] = hub_repo.format(policy=env["POLICY"])
    assert train.dataset_of(env) == "mahjong_v1_tray07_twos_physx"
    if ok:
        train.checks(env)
    else:
        with pytest.raises(SystemExit, match="HUB_REPO is to be"):
            train.checks(env)


def test_a_training_needs_a_hub_dataset():
    with pytest.raises(SystemExit, match="DATASET_REPO"):
        train.checks(train_env("train_pi05", DATASET_REPO=""))


@pytest.mark.parametrize(
    "task, workers, ram",
    [("stand_rack", 3, 123), ("tray", 3, 72), ("stand_rack", 1, 60)],
)
def test_a_recordings_memory_grows_with_its_workers(task, workers, ram):
    # Above the 100 GB stand_rack's 3 workers peaked at on 2026-10-30.
    assert preflight.record_ram_gb(task, workers) == ram


def test_a_preflight_tells_how_a_recording_runs(capsys):
    args = "--task tray --episodes 1000 --chunk 25 --envs 16 --workers 3 --root dataset"
    found = preflight.check("record", {"RECORD_ARGS": args, "PHYSICS": "ovphysx"})
    assert found == {"MIN_RAM_GB": "72"}
    assert "3 worker(s) of 16 environments" in capsys.readouterr().err


@pytest.mark.parametrize("job", ("eval", "dagger"))
def test_a_run_of_a_model_needs_it_and_a_name(job):
    with pytest.raises(SystemExit, match="REPO, NAME"):
        preflight.check(job, {})
    assert preflight.check(job, {"REPO": "u/m", "NAME": "n"}) == {}


@pytest.mark.parametrize(
    "job, shown",
    [
        ("train_act", "--policy.type=act"),
        ("train_pi05", "--policy.compile_model=true"),
        ("train_fineart_vla", "--policy.type=fineart_vla"),
        ("train_smolvla", "--policy.train_expert_only=false"),
    ],
)
def test_a_preflight_shows_what_the_host_will_train_with(capsys, job, shown):
    preflight.check("train", train_env(job, TRAIN_ARGS="--steps=5"))
    err = capsys.readouterr().err
    assert shown in err and "--steps=5" in err
    assert "--dataset.root=~/datasets/mahjong_v1_tray07_twos_physx" in err
    assert "--output_dir=~/workdir/outputs/lerobot/" in err


def test_a_preflight_checks_a_training():
    with pytest.raises(SystemExit, match="HUB_REPO is to be"):
        preflight.check("train", train_env("train_act", HUB_REPO="u/other"))


@pytest.mark.parametrize("kind, compile_arg", [("act", False), ("pi05", True)])
def test_a_policy_is_run_with_the_arguments_its_config_takes(
    tmp_path, kind, compile_arg
):
    (tmp_path / "config.json").write_text(f'{{"type": "{kind}"}}')
    args = job_common.policy_args(tmp_path, "5")
    assert "--eval-arg=--policy.n_action_steps=5" in args
    assert ("--eval-arg=--policy.compile_model=false" in args) == compile_arg
    assert not any(a.startswith("--eval-arg=--rename_map") for a in args)


def test_a_checkpoint_trained_with_renamed_cameras_is_evaluated_with_them(
    tmp_path,
):
    renames = {"observation.images.front_cam": "observation.images.camera1"}
    (tmp_path / "config.json").write_text('{"type": "smolvla"}')
    (tmp_path / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "rename_observations_processor",
                        "config": {"rename_map": renames},
                    }
                ]
            }
        )
    )
    args = job_common.policy_args(tmp_path, "10")
    assert f"--eval-arg=--rename_map={json.dumps(renames)}" in args


def test_the_preprocessor_pads_the_prompt_to_80(tmp_path):
    path = tmp_path / "policy_preprocessor.json"
    path.write_text(
        '{"steps": [{"registry_name": "tokenizer_processor",'
        ' "config": {"max_length": 200}}]}'
    )
    train.edit_preprocessor(path)
    assert json.loads(path.read_text())["steps"] == [
        {"registry_name": "tokenizer_processor", "config": {"max_length": 80}}
    ]


@pytest.fixture
def ran(tmp_path):
    """An evaluation's directory with run.json and one recorded file."""
    out = tmp_path / "run"
    (out / "episodes").mkdir(parents=True)
    (out / "episodes" / "episodes.hdf5").write_bytes(b"")
    (out / "episodes.jsonl").write_text("{}\n")
    cmd = ["python", "-m", "mahjong_lab.scripts.serve", "--seed", "7"]
    job_common.write_run(out, "abc123", "u/m", "main", cmd, "m_eval", False)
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

    monkeypatch.setattr(job_common, "uv_python", uv_python)
    return calls


def test_a_runs_episodes_become_a_dataset_and_go_to_a_new_repo(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    assert job_common.publish_run(ran, "m_eval", "u") == 0
    convert, there, push = calls
    assert "--include-failed" in convert and str(ran / "m_eval") in convert
    assert convert[convert.index("--outcomes") + 1] == str(ran / "episodes.jsonl")
    assert there[-1] == "u/m_eval"
    assert push[:3] == ("src/data/push_to_hub.py", str(ran / "m_eval"), "u/m_eval")
    assert (ran / "m_eval/meta/run.json").exists()
    assert (ran / "m_eval/meta/eval_episodes.jsonl").exists()


def test_a_run_is_not_pushed_over_a_repo_there(ran, monkeypatch):
    calls = fake_uv(monkeypatch, exists=True)
    assert job_common.publish_run(ran, "m_eval", "u") == job_common.NOT_PUBLISHED
    assert len(calls) == 2


def test_a_run_is_not_converted_onto_a_dataset_there(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    (ran / "m_eval").mkdir()
    assert job_common.publish_run(ran, "m_eval", "u") == job_common.NOT_PUBLISHED
    assert calls == []


def test_a_run_without_an_owner_stays_on_the_host(ran, monkeypatch):
    calls = fake_uv(monkeypatch)
    assert job_common.publish_run(ran, "m_eval", "") == 0
    assert len(calls) == 1


def test_a_recording_pushes_its_failed_episodes_too(tmp_path, monkeypatch):
    root = tmp_path / "mahjong_v1_x"
    failed = tmp_path / "mahjong_v1_x_failed"
    for d in (root, failed):
        (d / "meta").mkdir(parents=True)
        (d / "meta/info.json").write_text("{}")
    calls = []

    def uv_python(*args):
        calls.append(args)
        return 0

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
    assert job_common.push_run(ran, "m_dagger", "u", private=True) == 0
    held, push = calls
    assert held[-1] == "u/m_dagger"
    assert push == (
        "src/data/push_to_hub.py",
        str(ran / "m_dagger"),
        "u/m_dagger",
        "--private",
    )
    assert (ran / "m_dagger/meta/run.json").exists()


@pytest.mark.parametrize("job", ("train_pi05", "train_act", "train_smolvla"))
def test_hub_training_uses_trackio_without_a_wandb_key(job):
    spec = job_yaml(job)
    assert "WANDB_API_KEY" not in (spec.get("secrets") or {})
    assert "--trackio.enable=true" in spec["envs"]["TRAIN_DEFAULTS"]


class RepoMaker:
    def create_repo(self, repo, private, exist_ok):
        self.made = (repo, private)


def test_a_training_stays_public_unless_asked():
    env = train_env("train_act", HUB_REPO="u/m", RESUME_REPO="none")
    api = RepoMaker()
    assert train.open_hub(env, "job", None, api).repo == "u/m"
    assert api.made == ("u/m", False)
    train.open_hub(env | {"HUB_PRIVATE": "1"}, "job", None, api)
    assert api.made == ("u/m", True)


def test_a_training_without_a_hub_repo_pushes_nothing():
    assert train.open_hub(train_env("train_act"), "job", None) is None


@pytest.fixture
def training_here(tmp_path, monkeypatch):
    """train.run with this machine's paths under tmp_path, its training command
    one that writes down what it was given."""
    home, root = tmp_path / "home", tmp_path / "root"
    home.mkdir()
    root.mkdir()
    monkeypatch.setattr(train, "HOME", home)
    monkeypatch.setattr(train, "ROOT", root)
    monkeypatch.setattr(train.shutil, "which", lambda name: None)
    script = (
        "import os, sys; open('job', 'w').write(os.environ['JOB_NAME']); "
        "open('path', 'w').write(os.environ.get('PI05_PATH', '')); sys.exit(3)"
    )
    command = [sys.executable, "-c", script]

    def printed(*args, **kwargs):
        return "lerobot-train --a=1"

    monkeypatch.setattr(train, "train_command", lambda env: command)
    monkeypatch.setattr(train, "printed_command", printed)
    return home, root


def test_a_run_trains_from_the_root_and_exits_with_the_trainings_code(
    training_here, monkeypatch
):
    _, root = training_here
    pushing = train.hub_checkpoints.run
    monkeypatch.setattr(
        train.hub_checkpoints, "run", lambda *a, **k: pushing(*a, every=0.01, **k)
    )
    assert train.run(train_env("train_act")) == 3
    assert (root / "job").read_text().startswith("act_")
    assert (root / "path").read_text() == ""


def test_a_pi05_run_writes_its_card_and_notice_and_names_its_checkpoint(
    training_here, monkeypatch
):
    home, root = training_here
    seen = {}

    def run(command, checkpoints, job, hub, card=None, **kwargs):
        seen.update(checkpoints=checkpoints, job=job, card=card, hub=hub)
        return 0

    monkeypatch.setattr(train.hub_checkpoints, "run", run)
    env = train_env("train_pi05", GIT_COMMIT="abc")
    assert train.run(env) == 0
    assert seen["hub"] is None
    assert seen["checkpoints"] == root / f"outputs/lerobot/{seen['job']}/checkpoints"
    assert "lerobot-train --a=1" in seen["card"].read_text()
    assert (home / "NOTICE").read_text() == train_card.NOTICE


def test_the_training_command_takes_the_jobs_arguments_then_yours():
    env = {"POLICY": "act", "TRAIN_DEFAULTS": "--a=1 --b=2", "TRAIN_ARGS": "--a=3"}
    assert train.train_command(env) == [
        "scripts/train/train_lerobot.sh", "act", "--a=1", "--b=2", "--a=3",
    ]  # fmt: skip


def test_the_card_shows_the_arguments_the_training_runs_with():
    env = train_env("train_pi05", GIT_COMMIT="abc")
    text = train_card.card(
        env, "mahjong_x", "pi05_job", "uv run lerobot-train \\\n  --a=1"
    )
    assert "```\nuv run lerobot-train \\\n  --a=1\n```" in text
    assert "Cangjie6" in text and "Gemma Terms of Use" in text
    assert "with bf16 autocast" in text
    assert "with bf16 autocast" not in train_card.card(env | {"AMP": ""}, "x", "j", "c")
    assert "front_cam_right" in train_card.card(
        env | {"SPLIT_FRONT_CAM": "1"}, "x", "j", "c"
    )


def test_relative_actions_turn_the_policy_on_and_keep_global_quantiles_off():
    env = train_env("train_pi05", RELATIVE_ACTIONS="1")
    train.checks(env)
    assert "--policy.use_relative_actions=true" in train.train_command(env)
    assert "--policy.use_relative_actions=true" not in train.train_command(
        train_env("train_pi05")
    )
    with pytest.raises(SystemExit, match="GLOBAL_QUANTILES"):
        train.checks(env | {"GLOBAL_QUANTILES": "1"})
    assert "relative to the state" in train_card.card(
        env | {"GIT_COMMIT": "abc"}, "x", "j", "c"
    )


def test_fineart_vla_trains_only_on_subtasks_and_subtasks_only_it():
    train.checks(train_env("train_fineart_vla"))
    with pytest.raises(SystemExit, match="SUBTASKS=1"):
        train.checks(train_env("train_fineart_vla", SUBTASKS="0"))
    with pytest.raises(SystemExit, match="SUBTASKS is FineART-VLA's"):
        train.checks(train_env("train_pi05", SUBTASKS="1"))
    train.checks(train_env("train_fineart_vla", RELATIVE_ACTIONS="1"))
    with pytest.raises(SystemExit, match="RELATIVE_ACTIONS"):
        train.checks(train_env("train_act", RELATIVE_ACTIONS="1"))


def test_a_fineart_vla_setup_annotates_the_dataset_it_fetched(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(train, "HOME", tmp_path)
    monkeypatch.setattr(train, "BASE", tmp_path / "pi05_base")
    monkeypatch.setattr(train, "fetch", lambda *a: calls.append(("fetch", a[0])))
    monkeypatch.setattr(train, "_run", lambda *a, **k: calls.append(a[1:2]))
    monkeypatch.setattr(train, "edit_preprocessor", lambda path: None)
    train.setup(train_env("train_fineart_vla", GIT_COMMIT="abc"))
    assert calls[:3] == [
        ("fetch", "lerobot/pi05_base"),
        ("fetch", "u/mahjong_v1_tray07_twos_physx"),
        ("src/data/subtask_annotations.py",),
    ]
    assert ("src/data/training_seeds.py",) in calls
    assert (
        train.train_environment(train_env("train_fineart_vla"), "~", "j")["PI05_PATH"]
        == "~/pi05_base"
    )


def test_a_fineart_vla_card_names_it_and_its_subtasks():
    env = train_env("train_fineart_vla", GIT_COMMIT="abc")
    text = train_card.card(env, "x", "j", "c")
    assert "# FineART-VLA (pi0.5 with subtask prediction) fine-tuned on x" in text
    assert "fineart_vla" in text and "subtask annotations" in text
    assert "subtask" not in train_card.card(
        train_env("train_pi05", GIT_COMMIT="abc"), "x", "j", "c"
    )


def test_a_training_backs_its_state_up_by_default():
    env = train_env("train_act", HUB_REPO="u/act_x")
    assert train.resume_repo(env) == "u/act_x_resume"
    assert train.resume_repo(env | {"RESUME_REPO": "u/r"}) == "u/r"
    assert train.resume_repo(env | {"RESUME_REPO": "none"}) == ""
    assert train.resume_repo(train_env("train_act")) == ""


def test_a_resume_needs_a_repo_to_resume_from():
    with pytest.raises(SystemExit, match="RESUME=1"):
        train.checks(train_env("train_act", RESUME="1"))
    with pytest.raises(SystemExit, match="RESUME=1"):
        train.checks(train_env("train_act", RESUME="1", RESUME_REPO="none"))
    train.checks(train_env("train_act", RESUME="1", RESUME_REPO="u/r"))


def test_a_preflight_shows_a_resumed_trainings_config():
    env = train_env("train_act", RESUME="1", RESUME_REPO="u/r")
    shown = train.train_environment(env, "~", "j") | {
        "TRAIN_UNAME": "Linux",
        "RESUME_FROM": "~/resume/checkpoints/NEWEST/train_config.json",
    }
    printed = train.printed_command(env, shown)
    assert "--resume=true" in printed and "--policy.type=act" not in printed
