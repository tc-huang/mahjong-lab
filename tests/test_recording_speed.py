from data.recording_speed import rows, table

GPU = {
    "name": "NVIDIA GeForce RTX 3090",
    "memory_gb": 23.6,
    "driver": "580",
    "cuda": "13.0",
}


def recording(envs, hourly, gpu=GPU, task="reach"):
    stretch = {
        "started": "2026-10-29T18:00:00Z", "ended": "2026-10-29T19:00:00Z",
        "environment": {"gpu": gpu, "hourly_usd": hourly, "cpu_quota": 5.8},
        "timing": {"build_s": 30.0, "chunks": [
            {"seed": 0, "succeeded": 100, "failed": 0, "planning_s": 600.0,
             "stepping_s": 2400.0, "waiting_s": 0.0},
        ]},
    }  # fmt: skip
    args = {"task": task, "num_tiles": 1, "envs": envs, "chunk": 25, "seed": 0}
    return {"identity": {"args": args}, "stretches": [stretch, {"started": "x"}]}


def test_how_a_recording_ran_leaves_its_work_alike():
    a = rows("a", recording(2, 0.45))
    b = rows("b", recording(16, 1.0))
    assert len(a) == 1 and a[0]["work"] == b[0]["work"]
    assert a[0]["usd_per_1000"] == 4.5


def test_each_work_lists_its_recordings_cheapest_first():
    found = [
        *rows("dear", recording(16, 1.0)),
        *rows("cheap", recording(2, 0.45)),
        *rows("tray", recording(2, 0.45, task="tray")),
    ]
    text = table(found)
    assert text.count("### ") == 2
    reach = text[text.index("task=reach") :]
    assert reach.index("| cheap |") < reach.index("| dear |")
    assert "| 4.50 |" in text and "| 10.00 |" in text
