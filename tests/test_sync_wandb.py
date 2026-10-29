import importlib.util
import sys
from pathlib import Path

JOBS = Path(__file__).parents[1] / "cloud/jobs"
sys.path.insert(0, str(JOBS))
spec = importlib.util.spec_from_file_location("sync_wandb", JOBS / "sync_wandb.py")
assert spec is not None and spec.loader is not None
sync_wandb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync_wandb)


def test_the_offline_runs_are_found_under_the_logs(tmp_path):
    (tmp_path / "wandb/offline-run-20261029_1-abc/files").mkdir(parents=True)
    (tmp_path / "wandb/latest-run").mkdir()
    assert [p.name for p in sync_wandb.offline_runs(tmp_path)] == [
        "offline-run-20261029_1-abc"
    ]
