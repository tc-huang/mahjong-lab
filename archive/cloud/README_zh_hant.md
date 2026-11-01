# archive/cloud

[English](README.md) | 繁體中文

job 已經不再經過的雲端啟動器，2026-11-01 封存。job 現在都在 vast.ai 上用 [`cloud/vast/vast.py`](../../cloud/vast/README_zh_hant.md) 跑：secure cloud 主機直接跑，community 主機透過 `cloud/vast/community.sh`。檔案保持原樣，留給引用它們的實驗紀錄；這裡的東西都不會從 `main` 執行，ruff、pre-commit 和 pytest 也都略過。

原本在 `cloud/<路徑>` 的檔案，現在在 `archive/cloud/<路徑>`。檔案裡的路徑仍指向 `cloud/`：要照原樣執行，checkout 封存前的 commit。

| 路徑                       | 原本是                                                                              | 最後一次實機 | 由什麼取代                                       |
| -------------------------- | ----------------------------------------------------------------------------------- | ------------ | ------------------------------------------------ |
| `skypilot/`                | RunPod secure cloud 的 SkyPilot task 與 `launch.sh`；PI0、SmolVLA、VLABench 的 task | 2026-10-13   | `cloud/vast/vast.py` 加上 `cloud/jobs` 的 yaml   |
| `skypilot/isaaclab/lab.sh` | 開發叢集的 `up`、`run`、`gui`                                                       | 未記錄       | `cloud/vast/community.sh cloud/jobs/lab.yaml`    |
| `runpod/runpod.py`         | 用 GraphQL API 在 RunPod community cloud 跑訓練 task                                | 2026-10-14   | `cloud/vast/vast.py --community`                 |
| `vast/legacy/`             | vast.ai 主機上的驗收、評估、DAgger、錄製腳本                                        | 見它的小節   | `cloud/jobs` 的 job 與 `cloud/vast/community.sh` |
| `../tests/test_runpod.py`  | `runpod.py` 的離線測試                                                              |              |                                                  |

`cloud/skypilot/isaaclab/lab.yaml` 沒有封存：`community.sh` 還在跑它，所以搬到 `cloud/jobs/lab.yaml`。SkyPilot 也不再是依賴；要再跑這些 task，另外裝 SkyPilot，例如 `uvx --from 'skypilot[runpod]' sky`。`scripts/vlabench/` 仍在使用，它讀的是 `skypilot/vlabench_eval.yaml` 跑出的結果。

vast.ai 舊腳本各自的最後一個 commit 與用途見 [cloud/vast](../../cloud/vast/README_zh_hant.md#舊腳本archivecloudvastlegacy)。
