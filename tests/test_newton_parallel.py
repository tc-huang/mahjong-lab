import importlib.util
import json
from pathlib import Path

# A PEP 723 script, not a package module: load it from its path.
_SPEC = importlib.util.spec_from_file_location(
    "newton_parallel", Path(__file__).parents[1] / "scripts/eval/newton_parallel.py"
)
assert _SPEC is not None and _SPEC.loader is not None
newton_parallel = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(newton_parallel)


def test_split_shares_out_every_episode():
    assert newton_parallel.split(10, 4) == [3, 3, 2, 2]
    assert newton_parallel.split(8, 4) == [2, 2, 2, 2]
    assert sum(newton_parallel.split(7, 7)) == 7


def test_merge_tags_rows_with_their_shard(tmp_path):
    logs = []
    for shard, outcomes in enumerate([["success", "time_out"], [], ["success"]]):
        log = tmp_path / f"shard{shard}.jsonl"
        if outcomes:
            log.write_text(
                "".join(
                    json.dumps({"episode": [1_000_000 + shard, 0, k], "outcome": how})
                    + "\n"
                    for k, how in enumerate(outcomes)
                )
            )
        logs.append(log)
    merged = tmp_path / "episodes.jsonl"

    counts = newton_parallel.merge(logs, merged)

    rows = [json.loads(line) for line in merged.read_text().splitlines()]
    assert counts == {"success": 2, "time_out": 1}
    assert [r["shard"] for r in rows] == [0, 0, 2]
    assert rows[2]["episode"] == [1_000_002, 0, 0]
