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

import json
import shlex
from pathlib import Path

from data.push_to_hub import ATTRIBUTION, card_description
from data.recording_card import recording_card, seed_ranges

ARGV = [
    "--task", "tray", "--faces", "twos", "--detour", "--episodes", "50",
    "--chunk", "25", "--root", "dataset", "--physics", "isaacsim_physx",
    "--device", "cuda:0",
]  # fmt: skip
GPU = {"name": "NVIDIA A40", "memory_gb": 44.4, "driver": "580.95.05", "cuda": "12.8"}


def dataset(tmp_path: Path, image: str | None) -> Path:
    (tmp_path / "meta").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(
        json.dumps({"total_episodes": 100, "total_frames": 23000, "fps": 30})
    )
    stretch = {
        "commit": "a" * 40, "started": "2026-10-29T01:00:00Z",
        "ended": "2026-10-29T02:00:00Z", "episodes": [0, 50], "seeds": [0, 1],
        "argv": ARGV,
        "environment": {"os": "Ubuntu 22.04", "cpu": "EPYC, 16 cores",
                        "ram_gb": 64.0, "gpu": GPU, "image": image,
                        "python": "3.11.13", "lerobot": "0.6.1"},
    }  # fmt: skip
    later = stretch | {"episodes": [50, 100], "seeds": [2, 4]}
    recording = {
        "identity": {
            "args": {"task": "tray", "num_tiles": 7, "faces": "twos", "detour": True,
                     "physics": "isaacsim_physx", "seed": 0, "chunk": 25},
            "data_code": "f" * 64, "isaaclab_ref": "e3f7d9ff",
        },
        "stretches": [stretch, later],
    }  # fmt: skip
    (tmp_path / "meta/recording.json").write_text(json.dumps(recording))
    return tmp_path


def test_seeds_show_as_runs():
    assert seed_ranges([5, 0, 1, 2, 7, 8]) == "0-2, 5, 7-8"
    assert seed_ranges(None) == "unknown"


def test_the_card_records_it_again_with_the_whole_dataset(tmp_path):
    card = recording_card(dataset(tmp_path, "ghcr.io/x/isaac-lab:3.0.0"), "u/d")
    assert card is not None
    total = ARGV[:6] + ["100"] + ARGV[7:]
    assert f"python -m mahjong_lab.scripts.record {shlex.join(total)}" in card
    record_args = shlex.join(total[:-4])
    assert f"--env RECORD_ARGS={shlex.quote(record_args)}" in card
    assert f"--commit {'a' * 40}" in card and "--env HUB_DATASET=u/d" in card
    assert "| 2 | " in card and "| 50 to 100 | 2, 4 |" in card
    assert "NVIDIA A40, 44.4 GB, driver 580.95.05, CUDA 12.8" in card
    assert "e3f7d9ff" in card and "f" * 64 in card


def test_a_recording_off_a_launcher_gets_record_py_alone(tmp_path):
    card = recording_card(dataset(tmp_path, None), "u/d")
    assert card is not None
    assert "python -m mahjong_lab.scripts.record" in card
    assert "cloud/vast/vast.py" not in card
    assert "| Image | none | none |" in card


def test_a_dataset_without_its_recording_gets_the_attribution_alone(tmp_path):
    assert recording_card(tmp_path, "u/d") is None
    assert card_description(tmp_path, "u/d") == ATTRIBUTION
    full = card_description(dataset(tmp_path / "d", None), "u/d")
    assert "\n## Recording\n" in full and full.endswith(ATTRIBUTION)


def test_a_runs_dataset_gets_its_run_on_the_card(tmp_path):
    from data.push_to_hub import card_description

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(
        json.dumps({"total_episodes": 56, "total_frames": 9000, "fps": 30})
    )
    run = {
        "commit": "b" * 40, "started": "2026-10-29T03:00:00Z", "repo": "u/pi05_m",
        "revision": "step-030000", "seed": 1000000, "seed_overlap": False,
        "dataset": "pi05_m_eval_step-030000", "module": "mahjong_lab.scripts.serve",
        "args": ["--task", "tray", "--seed", "1000000"],
    }  # fmt: skip
    (tmp_path / "meta/run.json").write_text(json.dumps(run))
    outcomes = [
        {"episode_index": 0, "success": True, "outcome": "success"},
        {"episode_index": 1, "success": False, "outcome": "time_out"},
        {"episode_index": 2, "success": False, "outcome": "time_out"},
    ]
    (tmp_path / "meta/outcomes.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in outcomes)
    )
    card = card_description(tmp_path, "u/pi05_m_eval_step-030000")
    assert "| success | 1 |" in card and "| time_out | 2 |" in card
    assert card.startswith("## Run")
    assert "an evaluation of [u/pi05_m]" in card and "seed 1000000" in card
    assert "did not train on" in card
    assert "python -m mahjong_lab.scripts.serve --task tray --seed 1000000" in card


def test_the_cards_link_a_dataset_and_its_failed_episodes(tmp_path):
    root = dataset(tmp_path / "d", None)
    recording = json.loads((root / "meta/recording.json").read_text())
    for stretch, failed in zip(recording["stretches"], (3, 2), strict=True):
        stretch["failed"] = failed
    (root / "meta/recording.json").write_text(json.dumps(recording))
    card = recording_card(root, "u/d")
    assert card is not None
    assert "5 more episodes failed, 95.2 % succeeding" in card
    assert "[u/d_failed](https://huggingface.co/datasets/u/d_failed)" in card
    failed_card = recording_card(root, "u/d_failed")
    assert failed_card is not None
    assert "failed in the recording of [u/d]" in failed_card


def test_the_card_leaves_the_recording_machine_out(tmp_path):
    recording = dataset(tmp_path, None) / "meta/recording.json"
    kept = json.loads(recording.read_text())
    kept["stretches"][-1]["argv"] = [
        *ARGV[:8], "--root", "/home/me/datasets", "--out", "/home/me/hdf5", *ARGV[10:]
    ]  # fmt: skip
    recording.write_text(json.dumps(kept))
    card = recording_card(tmp_path, "u/d")
    assert card is not None
    assert "/home/me" not in card and "--root dataset" in card


def test_a_newton_recording_of_one_tile_says_so(tmp_path):
    recording = dataset(tmp_path, None) / "meta/recording.json"
    kept = json.loads(recording.read_text())
    kept["identity"]["args"] |= {
        "task": "reach", "num_tiles": 1, "faces": None,
        "physics": "newton_mjwarp", "renderer": "mirabilis",
    }  # fmt: skip
    recording.write_text(json.dumps(kept))
    card = recording_card(tmp_path, "u/d")
    assert card is not None
    assert "of the reach task with 1 tile," in card
    assert "Newton steps them the same bit for bit." in card
    assert "PhysX" not in card and "RTX" not in card


def test_a_timed_stretch_shows_its_speed_and_cost(tmp_path):
    recording = dataset(tmp_path, None) / "meta/recording.json"
    kept = json.loads(recording.read_text())
    kept["identity"]["args"]["envs"] = 16
    kept["stretches"][-1]["environment"] |= {"hourly_usd": 0.45, "cpu_quota": 5.8}
    kept["stretches"][-1]["timing"] = {
        "build_s": 31.0,
        "chunks": [
            {"seed": 2, "succeeded": 25, "failed": 1, "planning_s": 100.0,
             "stepping_s": 1500.0, "waiting_s": 200.0},
            {"seed": 3, "succeeded": 25, "failed": 0, "planning_s": 100.0,
             "stepping_s": 1500.0, "waiting_s": 200.0},
        ],
    }  # fmt: skip
    recording.write_text(json.dumps(kept))
    card = recording_card(tmp_path, "u/d")
    assert card is not None
    # 50 episodes in 3600 s of recording, and in the stretch's hour of wall time.
    assert "With `--envs 16`" in card
    assert (
        "| 2 | NVIDIA A40, 44.4 GB, driver 580.95.05, CUDA 12.8 | 1 | 31 | 50 | 50 | 50"
        " | 9.00 |" in card
    )
    assert (
        "| CPU | EPYC, 16 cores on the host | EPYC, 16 cores on the host, 5.8 allowed |"
        in card
    )
    assert "| Price [$/h] | none | 0.45 |" in card


def test_the_arguments_name_the_renderer_that_drew_the_frames(tmp_path):
    recording = dataset(tmp_path, None) / "meta/recording.json"
    kept = json.loads(recording.read_text())
    kept["identity"]["args"] |= {"renderer": "engine", "mirabilis_quality": "newton"}
    recording.write_text(json.dumps(kept))
    card = recording_card(tmp_path, "u/d")
    assert card is not None
    assert "| `--renderer` | `isaacsim_rtx` |" in card
    assert "--mirabilis-quality" not in card.split("### Recording it again")[0]


def test_the_card_says_what_the_episodes_show(tmp_path):
    import pandas as pd

    root = dataset(tmp_path, None)
    info = json.loads((root / "meta/info.json").read_text())
    info["features"] = {
        "observation.images.front_cam": {}, "observation.images.gripper_cam": {},
        "scene.tile_pose": {},
    }  # fmt: skip
    (root / "meta/info.json").write_text(json.dumps(info))
    told = [
        "Put the Two Dots tile in the tray.",
        "Put the Red Dragon tile in the tray.",
    ]
    pd.DataFrame({"task_index": [1, 0]}, index=told[::-1]).to_parquet(
        root / "meta/tasks.parquet"
    )
    card = recording_card(root, "u/d")
    assert card is not None
    assert card.index("set it in the tray") < card.index("## Recording")
    assert "one of 2 instructions" in card and "among 7 tiles on the pad" in card
    assert "- 0: Put the Two Dots tile in the tray." in card
    assert "`front_cam`, `gripper_cam`" in card and "`scene.tile_pose`" in card


def test_a_recording_short_of_its_target_says_it_is_not_done(tmp_path):
    card = recording_card(dataset(tmp_path, None), "u/d", target=1000)
    assert card is not None and "**Not done:** 100 of 1000 episodes" in card
    done = recording_card(tmp_path, "u/d", target=100)
    assert done is not None and "Not done" not in done


def test_an_ovphysx_recording_names_ovrtx(tmp_path):
    recording = dataset(tmp_path, None) / "meta/recording.json"
    kept = json.loads(recording.read_text())
    kept["identity"]["args"] |= {"physics": "ovphysx", "renderer": "engine"}
    recording.write_text(json.dumps(kept))
    card = recording_card(tmp_path, "u/d")
    assert card is not None
    assert "OvPhysX's motions" in card and "OVRTX's images differ" in card
    assert "PhysX's motions" not in card.replace("OvPhysX's motions", "")
