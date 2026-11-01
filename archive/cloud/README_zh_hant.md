# archive/cloud

[English](README.md) | 繁體中文

job 已經不再經過的雲端啟動器，2026-11-01 封存。job 現在都在 vast.ai 上用 [`cloud/vast/vast.py`](../../cloud/README_zh_hant.md) 跑，secure cloud 和 community 主機都是。檔案保持原樣，留給引用它們的實驗紀錄；這裡的東西都不會從 `main` 執行，ruff、pre-commit 和 pytest 也都略過。

原本在 `cloud/<路徑>` 的檔案，現在在 `archive/cloud/<路徑>`。檔案裡的路徑仍指向 `cloud/`：要照原樣執行，checkout 封存前的 commit。

| 路徑                       | 原本是                                                                              | 最後一次實機 | 由什麼取代                                       |
| -------------------------- | ----------------------------------------------------------------------------------- | ------------ | ------------------------------------------------ |
| `skypilot/`                | RunPod secure cloud 的 SkyPilot task 與 `launch.sh`；PI0、SmolVLA、VLABench 的 task | 2026-10-13   | `cloud/vast/vast.py` 加上 `cloud/jobs` 的 yaml   |
| `skypilot/isaaclab/lab.sh` | 開發叢集的 `up`、`run`、`gui`                                                       | 未記錄       | `cloud/vast/community.sh cloud/jobs/lab.yaml`    |
| `runpod/runpod.py`         | 用 GraphQL API 在 RunPod community cloud 跑訓練 task                                | 2026-10-14   | `cloud/vast/vast.py --community`                 |
| `vast/community.sh`        | 在 community 主機上跑 job，從租機器到結果傳回本機                                   | 2026-10-30   | `cloud/vast/vast.py --community --follow`        |
| `vast/legacy/`             | vast.ai 主機上的驗收、評估、DAgger、錄製腳本                                        | 見它的小節   | `cloud/jobs` 的 job 與 `cloud/vast/community.sh` |
| `../tests/test_runpod.py`  | `runpod.py` 的離線測試                                                              |              |                                                  |

`cloud/skypilot/isaaclab/lab.yaml` 沒有封存：`vast.py` 還在跑它，所以搬到 `cloud/jobs/lab.yaml`。SkyPilot 也不再是依賴；要再跑這些 task，另外裝 SkyPilot，例如 `uvx --from 'skypilot[runpod]' sky`。`scripts/vlabench/` 仍在使用，它讀的是 `skypilot/vlabench_eval.yaml` 跑出的結果。

## vast.ai 舊腳本

`vast/legacy/` 是已由 `cloud/jobs` 的 job 與 `vast.py --follow` 取代的腳本，留著是為了它們記下的內容，以及引用它們的實驗紀錄。要照紀錄重現時，checkout 它還直接放在 `cloud/vast/` 的最後一個 commit：下表前六支是 `ccd177e`，後四支是 `da94574`。

| 腳本                 | 原本做什麼                                               | 由誰取代                                                           |
| -------------------- | -------------------------------------------------------- | ------------------------------------------------------------------ |
| `record_tray.sh`     | 在 vast.ai 上驗收、錄製、檢查並上傳                      | `cloud/jobs/accept.yaml`，再來是 `cloud/jobs/record.yaml`          |
| `eval_tray.sh`       | 在 community 主機上跑主機腳本並把結果拉回本機            | `cloud/vast/vast.py --follow`，可跑任何 job 或 `lab.yaml` 的 `CMD` |
| `eval_tray.py`       | 評估 Hub 上的托盤模型                                    | `cloud/jobs/eval.yaml`，任何 task 都可                             |
| `accept_tray.py`     | 托盤 policy 兩種設定的驗收                               | `cloud/jobs/accept.yaml`，一次一種設定                             |
| `accept_rack.py`     | 立牌與牌架 policy 的驗收，可追蹤或重跑                   | `cloud/jobs/accept.yaml` 加 `ACCEPT_ARGS`，要跑幾次就跑幾次        |
| `dagger_tray.py`     | 托盤 task 的模擬 DAgger                                  | `cloud/jobs/dagger.yaml`                                           |
| `eval_tray_many.py`  | 在一台主機上評估多個托盤模型                             | `cloud/jobs/eval.yaml` 加 `REPO=a@rev,b@rev` 與 `TRACE=first`      |
| `eval_tray_sweep.py` | 以多組 `n_action_steps` 評估同一個托盤模型               | `cloud/jobs/eval.yaml` 加 `N_ACTION_STEPS=5,10` 與 `TRACE=none`    |
| `validate_tray.py`   | 某次托盤錄製前的檢查：開啟所有選項的驗收，再評估三個模型 | 先跑 accept job、再跑 eval job，見下                               |
| `merge_datasets.py`  | 在訓練主機上合併錄製資料與其他資料集                     | 還沒有替代：從 `da94574` 執行                                      |

`ovphysx_gates.py` 是把雲端物理引擎遷移到 ovphysx 的各道檢查，遷移完成後於 2026-11-01 封存。要照當時的方式執行，請 checkout `91661ad`（`cloud/vast/` 裡還有它的最後一個 commit），再交給 `lab.yaml` 的 `CMD`。

它們累積的經驗都帶進了 job：OpenMP 依看到的核心數開執行緒池（`run_lab.sh`）、過濾 PhysX 的警告、驗收 128 回合至少 125 次成功且不推牌、各 `run_*` 工具接受的參數、從 Hub 接續錄製與失敗時先上傳已錄好的部分（`record.py`）、權重不留在 page cache 與 ACT 沒有 `compile_model`（`job_common.py`、`eval.py`）、DAgger 的 seed 和錄製分開；`vast.py` 則保留了依 machine 租用（主機會重新編 offer 號碼）、輪詢 `DONE`、複製失敗重試並比對檔案數。舊驗收腳本的 `EPISODES` 是平均分給各 env 的總數，accept job 的則是每個 env 的。

後四支保留下來的經驗：

- `eval_tray_many.py` 只留每批 trace 的第一幀相機畫面（reset 後殘留的牌會在這裡出現），`eval_tray_sweep.py` 則一幀都不留，讓結果幾分鐘就能傳回本機，也就是 eval job 的 `TRACE=first` 與 `TRACE=none`。
- `validate_tray.py` 用下一次錄製可能開啟的所有選項驗收：起始靜止 10 步（record.py 的 `--skip-frames`）、手臂底座最多移 5 mm、3°，`front_cam` 5 mm、1°，托盤 5 mm、3°，並保留 front_cam 的畫面檢查；接著以 `--settle-steps 10` 評估模型的前幾個回合。改用 job 時，先以 `RECORD_ARGS="--start-still --skip-frames 10 --arm-shift-mm 5 --arm-turn-deg 3 --cam-shift-mm 5 --cam-turn-deg 1 --tray-shift-mm 5 --tray-turn-deg 3"` 跑 accept job（front_cam 移動時會自己保留畫面），再以 `SERVE_ARGS="--settle-steps 10" TRACE=first` 跑 eval job。
- `merge_datasets.py` 把錄製資料（不在 `~/datasets` 時從 Hub 的指定 revision 下載）和主機上的資料夾依序合併到 `~/datasets/OUT`，訓練 job 看到它就不再下載。同一個資料夾列兩次就合併兩次，訓練取樣時權重加倍；合併後比對回合數與幀數是否等於各部分的總和。它用的是 LeRobot 的 `aggregate_datasets`。
