# jobs

[English](README.md) | 繁體中文

在雲端 GPU 主機上執行的工作，不論由哪個平台租用。一個 job 是一份 SkyPilot task yaml（`envs`、`secrets`、`setup`、`run`），加上它的 `run` 呼叫的腳本；各平台的啟動器執行同一份 yaml：

| 平台                | 啟動器                                                                                        | 最後一次實機            |
| ------------------- | --------------------------------------------------------------------------------------------- | ----------------------- |
| RunPod secure cloud | [`cloud/skypilot/launch.sh`](../skypilot/README_zh_hant.md)                                   | 2026-10-13，已凍結      |
| vast.ai             | [`cloud/vast/vast.py`](../vast/README_zh_hant.md)；community 主機用 `cloud/vast/community.sh` | 2026-10-30（community） |
| RunPod community    | [`cloud/runpod/runpod.py`](../runpod/README_zh_hant.md)                                       | 2026-10-14，已凍結      |

已凍結的啟動器不再加功能，只靠離線測試檢查；job 的開發都在 vast.ai 上。

job 只從自己的 `envs` 取得輸入，產出邊做邊送離主機：訓練 job 每存一個 checkpoint 就推上 Hub（`hub_checkpoints.py`），所以主機中途不見時，最多只遺失正在寫的那一個。

job 只跑已 commit 的程式碼。每個啟動器都送出某個 commit 的檔案（`git archive`），並把它的完整 SHA 設成 `GIT_COMMIT`；`launch.sh` 和 `community.sh` 送的是 HEAD，所以 working tree 有未 commit 的修改時會拒絕啟動。accept、record、eval、dagger 和訓練 job 拿不到 commit 就在一開始停下（`git_commit.py`，Isaac Lab job 的結束碼是 8），並把 commit 記進產出：驗收紀錄、評估與 DAgger 結果旁的 `run.json`（含 seed）、每個 checkpoint 在 Hub 上的 commit message，以及 pi0.5 的 card。test job 是用來檢查程式碼本身的，不需要。

每個 checkpoint 都附上 `training_seeds.json`，記錄訓練資料用過的 seed（`src/data/training_seeds.py`）。eval 和 dagger job 要用的 seed 如果在其中，就在執行前以結束碼 10 停下，因為那會抽到模型訓練時看過的場景；`run.json` 記下是否重疊，沒有這個檔案的舊模型記為 null。

各 job 是平行的，彼此不互相呼叫。record job 只錄 accept job 驗收通過的 policy，用相同的 `RECORD_ARGS`、`PHYSICS` 和程式碼找到驗收紀錄；訓練 job 在 Hub 資料集上訓練。

| Job               | 內容                                                                                                                   |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `accept.yaml`     | 在 `PHYSICS` 上驗收 `RECORD_ARGS` 錄製時用的 scripted policy                                                           |
| `record.yaml`     | 驗收通過後錄 `RECORD_ARGS` 的資料集，檢查後推到 `HUB_DATASET`                                                          |
| `eval.yaml`       | 在 `TASK` 上評估 Hub 的 checkpoint，可依序評估多個模型或多組 `N_ACTION_STEPS`；`RECORD=1` 同時錄下評估回合並轉成資料集 |
| `dagger.yaml`     | 托盤 task 的模擬 DAgger：錄下 scripted policy 接手的過程                                                               |
| `test.yaml`       | 在 GPU 上以 `PHYSICS` 跑 Isaac Lab 的測試，含 `--run-sim`                                                              |
| `train_act.yaml`  | 用 `scripts/train_lerobot.sh act` 在 Hub 資料集上訓練 ACT                                                              |
| `train_pi05.yaml` | 從 `lerobot/pi05_base` 在 Hub 資料集上微調 pi0.5                                                                       |

Isaac Lab 的 job（訓練以外）setup 與執行方式相同，各有一份 yaml；`tests/test_jobs.py` 檢查它們主機的設定彼此一致，driver 和 Isaac Lab 的版本也和 `cloud/skypilot/isaaclab/lab.yaml` 一致。它們跑在 `vast.py` 的公開基本 image 上，需要的函式庫由 `setup_lab.sh` 補齊。它們的腳本接受 `DEVICE`（預設 `cuda:0`），所以像 `accept.py`、`test.py` 一樣也能在 CPU image 裡跑。

| 腳本                   | 使用者                                                                 |
| ---------------------- | ---------------------------------------------------------------------- |
| `setup_lab.sh`         | 每個 Isaac Lab job 和 `lab.yaml` 的 setup：Kit 的函式庫、uv、Isaac Lab |
| `run_lab.sh`           | 每個 Isaac Lab job 的 run：用 Isaac Lab 的 Python 執行它的腳本         |
| `policy_options.py`    | `accept.py`、`record.py`：`RECORD_ARGS` 錄製時的 policy 與它的 key     |
| `policy_checkpoint.py` | `eval.py`、`dagger.py`：Hub 上的 checkpoint，只下載一次                |
| `git_commit.py`        | test 以外的 Isaac Lab job：程式碼的 commit，拿不到就以 8 結束          |
| `hub_checkpoints.py`   | 訓練 job：執行訓練，每存一個 checkpoint 就推上 Hub                     |

PI0、SmolVLA 和 VLABench 的 task 留在 [`cloud/skypilot`](../skypilot/README_zh_hant.md)。

## Hub repo 與 token

每個 job 都用 `.env` 裡的 `HF_TOKEN_JOBS` 寫入 Hub：這是一把只限定 `tc-huang-mahjong` organization 的 fine-grained token，能開、能寫這個 organization 的 repo，碰不到個人帳號的 repo。每個啟動器都把它當成主機的 `HF_TOKEN`，並在租機器前用它開好 job 要寫的 repo、確認寫得進去（`hub_repos.py`），名稱或 token 有問題時在本機就會停下：

| Job      | Repo                                                                  |
| -------- | --------------------------------------------------------------------- |
| `record` | `HUB_DATASET`，以及失敗回合的 `<HUB_DATASET>_failed`                  |
| `accept` | `HUB_DATASET`，record job 會讀它的 `acceptance/`                      |
| 訓練     | `HUB_REPO`                                                            |
| `eval`   | `RECORD=1` 且有 `HUB_OWNER` 時，每次評估的 `<HUB_OWNER>/<模型>_eval…` |
| `dagger` | 有 `HUB_OWNER` 時，這次收集的 `<HUB_OWNER>/<模型>_dagger…`            |

`HUB_DATASET` 可以只給 owner，例如 `HUB_DATASET=tc-huang-mahjong`，啟動器會補上資料集的名稱。repo 預設開成公開，`HUB_PRIVATE=1` 才是 private；已經存在的 repo 保留原本的可見度。pi0.5 需要的 PaliGemma tokenizer 是 gated repo，token 要有讀取帳號可存取的公開 gated repo 的權限才讀得到。

這些訓練 job 使用本機 Trackio；每次推送 checkpoint 時，都把一致的紀錄快照放到模型 repo 的 `trackio/`（`hub_checkpoints.py --logs`）。`sync_wandb.py` 保留給先前存在 `wandb/` 的 LeRobot 0.6.1 訓練紀錄。
