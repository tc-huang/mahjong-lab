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

"""Run in Isaac Lab's environment, which mahjong_lab.scripts.record imports:
which chunks a dataset still needs, that a recorded chunk's file is closed
for the conversion, that chunks recorded one after another in one env are
those an env of their own records, on pytest's --physics and --device, and
how the converter runs conversions, here commands standing in for them."""

import hashlib
import subprocess
import sys

import pytest

pytest.importorskip("isaaclab_newton")

from mahjong_lab.engines import KITLESS
from mahjong_lab.scripts import record
from mahjong_lab.scripts.record import (
    Chunk,
    Converter,
    RecordOptions,
    WorkerFailed,
    chunks_left,
    create_env_cfg,
    dataset_name,
    done_path,
    parse_args,
    parse_share,
    record_chunk,
    remove_stale,
    renderer_name,
    share_arg,
    wait_recorded,
    worker_argv,
    worker_shares,
)
from mahjong_lab.scripts.record_args import BUILD_FAILED

SUCCEEDS = [sys.executable, "-c", "pass"]
FAILS = [sys.executable, "-c", "raise SystemExit(1)"]
TAKES_A_SECOND = [sys.executable, "-c", "import time; time.sleep(1)"]


@pytest.fixture
def make_env(physics, device, mirabilis):
    """Builds the reach task with one tile and envs environments, seeded with
    seed, first closing the one built before: a process holds one env at a
    time. The last is closed once the test ends."""
    from isaaclab.envs import ManagerBasedRLEnv

    made = []

    def make(envs: int, seed: int):
        if made:
            made.pop().close()
        options = RecordOptions(mirabilis=mirabilis)
        made.append(
            ManagerBasedRLEnv(create_env_cfg(1, envs, physics, device, seed, options))
        )
        return made[-1]

    yield make
    if made:
        made.pop().close()


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.sim
def test_another_process_can_open_a_recorded_chunk(make_env, physics, tmp_path):
    """The conversion opens the file from another process, which HDF5's file
    lock refuses while the recording process still has it open."""
    path = tmp_path / "seed0.hdf5"
    recorded = record_chunk(make_env(1, 0), 1, Chunk(0, 0, 1), path, physics)

    assert recorded.succeeded == 1
    opened = subprocess.run(
        [sys.executable, "-c", "import h5py, sys; h5py.File(sys.argv[1], 'r')", path],
        capture_output=True,
        text=True,
        check=False,
    )
    assert opened.returncode == 0, opened.stderr


@pytest.mark.sim
def test_a_chunk_after_another_in_one_env_is_the_chunk_of_a_new_env(
    make_env, physics, tmp_path
):
    """With two environments, one is still mid-episode when the first chunk
    ends, so the second chunk starts from a reseeded, reset env."""
    if physics != "newton_mjwarp":
        # Bit for bit on Newton alone: on PhysX a chunk's motions differ
        # slightly from a new env's (scripts/record.py).
        pytest.skip("the same chunk bit for bit is Newton's alone")
    shared, own = tmp_path / "shared", tmp_path / "own"
    env = make_env(2, 0)
    record_chunk(env, 1, Chunk(0, 0, 1), shared / "seed0.hdf5", physics)
    record_chunk(env, 1, Chunk(1, 1, 1), shared / "seed1.hdf5", physics)
    record_chunk(make_env(2, 1), 1, Chunk(1, 1, 1), own / "seed1.hdf5", physics)

    assert digest(shared / "seed1.hdf5") == digest(own / "seed1.hdf5")


def test_a_new_dataset_needs_every_chunk():
    assert chunks_left(0, 250, 100, first_seed=0) == [
        Chunk(0, 0, 100),
        Chunk(1, 1, 100),
        Chunk(2, 2, 50),
    ]


def test_resumes_after_the_chunks_done():
    assert chunks_left(200, 250, 100, first_seed=5) == [Chunk(2, 7, 50)]


def test_skips_a_chunk_cut_short_rather_than_record_its_seed_again():
    assert chunks_left(130, 250, 100, first_seed=0) == [
        Chunk(2, 2, 100),
        Chunk(3, 3, 20),
    ]


def test_a_full_dataset_needs_none():
    assert chunks_left(250, 250, 100, first_seed=0) == []


def test_stretches_ending_on_short_chunks_resume_after_their_last_seed():
    """Three pushes of 250 in chunks of 16 drew from seeds 0 to 47."""
    todo = chunks_left(750, 1000, 16, first_seed=0, first_free=48)
    assert todo[0] == Chunk(48, 48, 16)
    assert sum(c.successes for c in todo) == 250


def test_the_files_name_the_engines_renderer_or_mirabilis():
    assert renderer_name("isaacsim_physx", RecordOptions()) == "isaacsim_rtx"
    assert renderer_name("ovphysx", RecordOptions()) == "ovrtx"
    assert (
        renderer_name("newton_mjwarp", RecordOptions(mirabilis="high"))
        == "mirabilis_high"
    )


def record_args(monkeypatch, *flags: str):
    monkeypatch.setattr(
        sys, "argv", ["record", "--faces", "red", "--episodes", "1", *flags]
    )
    return parse_args()


def test_mirabilis_and_its_quality_reach_the_options(monkeypatch):
    newton = ("--physics", "newton_mjwarp")
    args = record_args(
        monkeypatch, *newton, "--renderer", "mirabilis", "--mirabilis-quality", "high"
    )

    assert RecordOptions.from_args(args).mirabilis == "high"
    assert RecordOptions.from_args(record_args(monkeypatch, *newton)).mirabilis is None


def test_physics_has_no_default(monkeypatch):
    with pytest.raises(SystemExit):
        record_args(monkeypatch)


def test_mirabilis_renders_an_engine_without_kit(monkeypatch):
    with pytest.raises(SystemExit):
        record_args(
            monkeypatch, "--physics", "isaacsim_physx", "--renderer", "mirabilis"
        )
    for physics in KITLESS:
        args = record_args(monkeypatch, "--physics", physics, "--renderer", "mirabilis")
        assert args.renderer == "mirabilis"


def recorded_file(tmp_path, name: str = "seed0.hdf5"):
    path = tmp_path / name
    path.touch()
    return path


def test_a_crashed_chunks_files_go_before_it_is_recorded_again(tmp_path):
    path = tmp_path / "seed0.hdf5"
    left = [path, tmp_path / "seed0_failed.hdf5", done_path(path)]
    for stale in left:
        stale.write_bytes(b"\x89HDF cut short")
    (tmp_path / "seed1.hdf5").write_bytes(b"another chunk")
    remove_stale(path)
    assert not any(p.exists() for p in left)
    assert (tmp_path / "seed1.hdf5").exists()


def test_a_converted_file_is_deleted(tmp_path):
    path = recorded_file(tmp_path)
    with Converter() as converter:
        converter.submit(SUCCEEDS, path)

    assert not path.exists()


def test_a_failed_conversion_raises_and_keeps_its_file(tmp_path):
    path = recorded_file(tmp_path)
    with pytest.raises(subprocess.CalledProcessError), Converter() as converter:
        converter.submit(FAILS, path)

    assert path.exists()


def test_converts_one_file_at_a_time(tmp_path):
    """The disk holds the file being converted and the one being written."""
    first, second = (
        recorded_file(tmp_path, "seed0.hdf5"),
        recorded_file(tmp_path, "seed1.hdf5"),
    )
    with Converter() as converter:
        converter.submit(TAKES_A_SECOND, first)
        waited_s = converter.submit(SUCCEEDS, second)

        assert not first.exists()
        assert waited_s > 0.5


def test_an_error_waits_for_the_conversion_running(tmp_path):
    """Kit's shutdown, which the error goes on to, ends the process: the
    conversion must be done before, its file deleted."""
    path = recorded_file(tmp_path)
    with pytest.raises(RuntimeError, match="recording"), Converter() as converter:
        converter.submit(TAKES_A_SECOND, path)
        raise RuntimeError("recording failed")

    assert not path.exists()


def test_every_engine_names_its_datasets():
    from mahjong_lab import dataset_names
    from mahjong_lab.runtime import PHYSICS

    assert set(dataset_names.PHYSICS) == set(PHYSICS)


def test_the_name_follows_the_parsed_arguments(monkeypatch):
    args = record_args(monkeypatch, "--physics", "isaacsim_physx")
    assert dataset_name(args) == "mahjong_v1_reach01_red_physx"


def test_workers_take_the_chunks_in_turn():
    todo = chunks_left(0, 120, 25, 7)
    shares = worker_shares(todo, 3)
    assert [[c.index for c in share] for share in shares] == [[0, 3], [1, 4], [2]]
    assert parse_share(share_arg(shares[1]), 7) == shares[1]
    assert worker_shares(todo[:1], 3) == [todo[:1]]


def test_a_worker_neither_spawns_workers_nor_converts():
    argv = [
        "--task",
        "tray",
        "--workers",
        "3",
        "--root",
        "d",
        "--root=e",
        "--envs",
        "16",
    ]
    assert worker_argv(argv) == ["--task", "tray", "--envs", "16"]


def test_workers_need_root(monkeypatch):
    argv = ["--task", "tray", "--episodes", "4", "--physics", "ovphysx"]
    with pytest.raises(SystemExit):
        parse_args([*argv, "--workers", "2"])
    assert parse_args([*argv, "--workers", "2", "--root", "d"]).workers == 2


def test_a_chunk_its_worker_left_unrecorded_fails(tmp_path):
    worker = subprocess.Popen(FAILS)
    with pytest.raises(WorkerFailed):
        wait_recorded(tmp_path / "seed3.hdf5", worker)


def test_another_worker_crashing_fails_the_wait_at_once(tmp_path):
    owner = subprocess.Popen(TAKES_A_SECOND)
    other = subprocess.Popen(
        [sys.executable, "-c", f"raise SystemExit({BUILD_FAILED})"]
    )
    other.wait()
    with pytest.raises(WorkerFailed) as failed:
        wait_recorded(tmp_path / "seed3.hdf5", owner, (owner, other))
    assert failed.value.returncode == BUILD_FAILED and owner.poll() is None
    owner.wait()


def test_another_worker_failing_otherwise_is_left_to_its_own_chunk(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(record, "WORKER_POLL_S", 0.05)
    path = tmp_path / "seed3.hdf5"
    other = subprocess.Popen(FAILS)
    other.wait()
    writes = (
        "import sys, time; time.sleep(0.3);"
        " open(sys.argv[1], 'w').write('{\"build_s\": 4.0, \"succeeded\": 2}')"
    )
    owner = subprocess.Popen([sys.executable, "-c", writes, str(done_path(path))])
    assert wait_recorded(path, owner, (owner, other))["succeeded"] == 2
    owner.wait()


def test_a_recorded_chunk_reads_its_done_file_once(tmp_path):
    path = tmp_path / "seed3.hdf5"
    done_path(path).write_text('{"build_s": 4.0, "succeeded": 2}')
    worker = subprocess.Popen(SUCCEEDS)
    assert wait_recorded(path, worker) == {"build_s": 4.0, "succeeded": 2}
    assert not done_path(path).exists()
