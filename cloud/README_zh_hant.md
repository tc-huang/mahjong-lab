# 雲端 GPU job

[English](README.md) | 繁體中文

所有在租來的 GPU 上執行的工作：驗收、錄製、訓練、評估、DAgger 和模擬測試。一個 job 是 `cloud/jobs/` 裡的一份 task yaml；`cloud/vast/` 負責租 vast.ai 的主機並執行它。

| 路徑                          | 內容                                                                    |
| ----------------------------- | ----------------------------------------------------------------------- |
| `cloud/jobs/`                 | job 的 yaml，以及它們在主機上執行的腳本                                 |
| `cloud/vast/vast.py`          | 啟動器：租機器、上傳、啟動、監看、停機                                  |
| `cloud/vast/community.sh`     | 一個指令在 community 主機上跑 job，從租機器到結果傳回本機               |
| `cloud/vast/ovphysx_gates.py` | 遷移到 ovphysx 的各道檢查，在變成 job 之前透過 `lab.yaml` 的 `CMD` 執行 |
| `outputs/vast/`               | 機器狀態、看門狗的 log、每次訓練 log 的結尾                             |

yaml 用的是 SkyPilot 的 task 格式（`envs`、`secrets`、`setup`、`run`），但不是由 SkyPilot 執行：0.13 版租不到 vast.ai 的機器。`vast.py` 呼叫 vast.ai 的 REST API，把 yaml 的這幾個部分原樣在主機的 `~/sky_workdir` 裡執行，其他部分都不讀：yaml 裡的 `resources` 在這裡沒有作用，要租哪種主機由下面的旗標決定。最後一次實機是 2026-10-30，在 community 主機上。SkyPilot 與 RunPod 的啟動器放在 [`archive/cloud`](../archive/cloud/README_zh_hant.md)。

## 設定

| 項目            | 位置                                                 | 說明                                                                                   |
| --------------- | ---------------------------------------------------- | -------------------------------------------------------------------------------------- |
| vast.ai API key | `~/.config/vastai/vast_api_key`                      | 檔案內容只有 key；`vastai` CLI 的 `set api-key` 也會寫這裡，但這個專案不再安裝 CLI     |
| SSH 金鑰        | `~/.ssh/id_ed25519`，或 `VAST_SSH_KEY`               | 公鑰會掛到每台新機器上：只靠帳號上登記的金鑰連線會被拒絕                               |
| Hub token       | shell 或 repository 根目錄 `.env` 的 `HF_TOKEN_JOBS` | 見 [Hub repo 與 token](#hub-repo-與-token)                                             |
| 其他 secret     | 依序從 shell、`.env` 取值                            | yaml 的 `secrets` 列出的項目；`WANDB_API_KEY` 還會查 `~/.netrc`，不過現在沒有 job 用到 |

## 啟動

```bash
# 印出會租的 offer，把腳本寫到 outputs/vast/preview_*；不計費。
uv run python cloud/vast/vast.py --state rec launch --gpus "RTX 4090" --max-hours 3 \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env RECORD_ARGS="..."

# 同樣的參數加 --yes：租機器並開始。
uv run python cloud/vast/vast.py --state rec launch <同樣的參數> --yes
```

| 指令                                  | 作用                                              |
| ------------------------------------- | ------------------------------------------------- |
| `offers --gpus <GPU> ...`             | 列出符合預設條件的 offer；不接受其他條件          |
| `launch`                              | 租機器、上傳程式碼、開始跑 task                   |
| `status`、`logs [N]`                  | 機器的狀態與時數；log 的最後 `N` 行               |
| `finish --repo <Hub 上的 model repo>` | 等訓練跑完、確認 Hub 的 `main` 有權重，然後刪機器 |
| `stop`、`destroy`                     | 暫停機器並保留硬碟；刪除機器                      |
| `exec '<指令>' < 輸入`                | 在機器上執行指令                                  |
| `copy <目錄> --to <state> <目的目錄>` | 把目錄複製到另一台機器                            |
| `attach-key <公鑰檔>`                 | 再掛一把 SSH 金鑰                                 |

`--state NAME` 寫在指令前面，把機器的狀態存在 `outputs/vast/NAME.json`，所以可以同時開好幾台：每台機器用一個名字，之後對它下的指令都帶同一個名字。

| `launch` 旗標                                          | 預設                 | 意思                                                                                       |
| ------------------------------------------------------ | -------------------- | ------------------------------------------------------------------------------------------ |
| `--gpus <GPU> ...`                                     | 必填                 | 要從哪些 GPU 裡租；只收 `GPU_NAMES` 裡、照 vast.ai 拼法的名稱：有 RT core、24 GB 以上      |
| `--max-hours <H>`                                      | 必填                 | 時間一到就暫停機器，不論狀況如何；也是租之前印出的費用上限                                 |
| `--task <yaml>`                                        | `train_pi05.yaml`    | 要跑的 job                                                                                 |
| `--env KEY=VALUE`                                      |                      | 設定 task 的 `envs`；task 沒有的 key 會被拒絕                                              |
| `--commit <ref>`                                       | `HEAD`               | 要跑的程式碼；沒給時，working tree 有未 commit 或 untracked 的檔案就拒絕啟動               |
| `--max-dph`、`--disk`                                  | 每小時 $2.1、220 GB  | 機器每小時的價格上限；硬碟大小                                                             |
| `--ram`、`--cpus`                                      | 見下、8              | 主機記憶體（GB）；CPU 核心數                                                               |
| `--min-driver`                                         | task 的 `MIN_DRIVER` | 最舊可接受的 NVIDIA driver；task 沒有設定時是 580.65                                       |
| `--community`                                          | 關                   | 租個人提供的主機：先讀 [community 主機](#community-主機)                                   |
| `--offer`、`--machine`                                 | 最便宜的             | 租這個 offer，或這台機器的 offer                                                           |
| `--no-secret`、`--secret`                              |                      | 不把 task 的某個 secret 放上主機；用 shell 或 `.env` 裡另一個名稱的值填入（`NAME=SOURCE`） |
| `--run`、`--hold`、`--resume`                          |                      | 用自己的腳本取代 task 的 run；只上傳不啟動；在已租的機器上啟動                             |
| `--label`                                              | `pi05-train`         | 機器在 vast.ai 後台顯示的名稱                                                              |
| `--watchdog`、`--self-stop-minutes`、`--min-down-mbps` | stop、15、20         | 見[安全機制](#安全機制)                                                                    |

`--resume` 一樣要帶必填的旗標，所以把同樣的參數再給一次。修好並 commit 之後，用 `launch <同樣的參數> --commit <新的 sha> --resume` 在同一台機器重跑，setup 只要幾秒。

### 會上傳什麼

程式碼是該 commit 的 `git archive`，完整 SHA 會設成 task 的 `GIT_COMMIT`；task yaml 和 `--run` 腳本也是讀該 commit 裡的版本。另外會多帶兩樣：

- **手臂的 mesh**：本機用 `fetch_so_arm.py` 抓好、不在 git 裡，一起上傳後 setup 看到已是最新，就不呼叫 GitHub API：共用 IP 的主機曾經把匿名額度用完。
- **2026-10-23 以前的 commit 釘的 submodule**：從本機的 checkout 打包（先 `git submodule update --init`）。`git archive` 會讓它是空的，`uv sync` 就會因為那些 commit 以 editable 路徑依賴它而失敗。之後的 commit 沒有 submodule。

### 會租到哪些主機

| 條件       | 內容                                                                                                                                 |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| GPU        | 一張 `--gpus` 裡的 GPU                                                                                                               |
| 主機       | 驗證過的資料中心（vast.ai 的 secure cloud），`--community` 例外；可靠度 0.98 以上                                                    |
| Driver     | 不舊於 `--min-driver`；`cloud/jobs/setup_lab.sh` 在主機上會再檢查一次                                                                |
| 價格       | 不超過 `--max-dph`，選最便宜的                                                                                                       |
| 上架期限   | 至少還有 `--max-hours` 再加 1 小時：上架期限一到，vast.ai 就會收回機器                                                               |
| 下載速度   | 標示 1,000 Mb/s 以上，`--community` 是 400                                                                                           |
| 主機記憶體 | 64 GB；record job 則依 `RECORD_ARGS` 的 `--workers` 算，再多留兩成（`ram_floor`）：2026-10-30 stand_rack 3 個 worker 的峰值是 100 GB |
| Image      | `vastai/base-image:cuda-12.8.1-auto`，設定 `NVIDIA_DRIVER_CAPABILITIES=all`                                                          |

vast.ai 的清單裡還留著已經被租走的 offer，所以被拒絕時會改試下一台機器，最多 4 台。

### 安全機制

每一項都是為了限制忘了關或壞掉的機器最多會花多少錢。

| 機制       | 作用                                                                                                                                                                                                                                                                                                              |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 餘額檢查   | 拒絕 `--max-hours` 內費用超過剩餘餘額的 offer：vast.ai 的餘額用完時會停掉帳號的所有機器                                                                                                                                                                                                                           |
| 壞主機檢查 | 刪掉這幾種新機器：容器跑了 5 分鐘 ssh 還被拒（`SSH_MINUTES`）、10 分鐘都沒有狀態（`STATUS_MINUTES`）、狀態持續報錯 3 分鐘（`ERROR_MINUTES`）、下載低於 `--min-down-mbps`（20 MB/s；0 表示不測）                                                                                                                   |
| 看門狗     | 本機的 process 在 `--max-hours` 後暫停機器：GPU 釋放、只收硬碟費，還沒上傳的 checkpoint 或錄製資料都會留著。`--watchdog destroy` 改成刪除；2026-10-14 當時預設的刪除，把一台已被餘額保護暫停、最後一個 checkpoint 還沒上傳的訓練機刪掉了                                                                          |
| 自行停機   | 機器自己暫停，不管本機怎麼了：run 寫下 `DONE` 後 `--self-stop-minutes` 分鐘，或 `--max-hours` 一到（`self_stop.sh`，用 vast.ai 放在每台機器上的金鑰 `CONTAINER_API_KEY`，[文件](https://docs.vast.ai/guides/instances/docker-environment)）。log 在主機的 `~/self_stop.log`；拿不到金鑰時會記下來，改由看門狗停機 |
| `finish`   | 訓練成功、Hub 的 `main` 有權重之後才刪機器；失敗時留著機器讓你看，看門狗仍會在時間到時暫停它                                                                                                                                                                                                                      |
| API 重試   | 遇到 429、502、503、504 和連線中斷會等待重試，避免看門狗因此結束、機器繼續計費。租機器只重試 429：回應掉了的時候可能其實已經租到了                                                                                                                                                                                |

自行停機預設 15 分鐘，留時間把評估結果傳回本機。`community.sh` 對結果全推到 Hub 的 job 給 3 分鐘：2026-10-30 一台錄完的主機等了 45 分鐘才停，其中約 40 分鐘是白付的。

## Job

各 job 是平行的，彼此不互相呼叫。job 只從自己的 `envs` 取得輸入，產出邊做邊送離主機，所以主機中途不見也損失不多：訓練 job 每存一個 checkpoint 就推上 Hub，錄製則分段上傳。

| Job               | 內容                                                                                                                   |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `accept.yaml`     | 在 `PHYSICS` 上驗收 `RECORD_ARGS` 錄製時用的 scripted policy                                                           |
| `record.yaml`     | 錄 `RECORD_ARGS` 的資料集，檢查後推到 `HUB_DATASET`                                                                    |
| `eval.yaml`       | 在 `TASK` 上評估 Hub 的 checkpoint，可依序評估多個模型或多組 `N_ACTION_STEPS`；`RECORD=1` 同時錄下評估回合並轉成資料集 |
| `dagger.yaml`     | 托盤 task 的模擬 DAgger：錄下 scripted policy 接手的過程                                                               |
| `test.yaml`       | 在 GPU 上以 `PHYSICS` 跑 Isaac Lab 的測試，含 `--run-sim`                                                              |
| `train_act.yaml`  | 用 `scripts/train_lerobot.sh act` 在 Hub 資料集上訓練 ACT                                                              |
| `train_pi05.yaml` | 從 `lerobot/pi05_base` 在 Hub 資料集上微調 pi0.5                                                                       |
| `lab.yaml`        | 不是獨立的 job：在主機上裝好 Isaac Lab，執行 `CMD` 指定的腳本                                                          |

PI0、SmolVLA 和 VLABench 的 task 已封存在 [`archive/cloud/skypilot`](../archive/cloud/skypilot/README_zh_hant.md)。

| 腳本                   | 使用者                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------ |
| `setup_lab.sh`         | 每個 Isaac Lab job 和 `lab.yaml` 的 setup：Kit 的函式庫、uv、Isaac Lab               |
| `run_lab.sh`           | 每個 Isaac Lab job 的 run：用 Isaac Lab 的 Python 執行它的腳本                       |
| `policy_options.py`    | `accept.py`：`RECORD_ARGS` 錄製時的 policy，轉成 `run_*` 工具的參數                  |
| `policy_checkpoint.py` | `eval.py`、`dagger.py`：Hub 上的 checkpoint，只下載一次                              |
| `run_record.py`        | `eval.py`、`dagger.py`：`run.json`、seed 檢查，以及推送結果                          |
| `git_commit.py`        | `accept.py`、`record.py`、`eval.py`、`dagger.py`：程式碼的 commit，拿不到就以 8 結束 |
| `hub_repos.py`         | `vast.py`：租機器前開好 job 要寫的 repo                                              |
| `hub_checkpoints.py`   | 訓練 job：執行訓練，每存一個 checkpoint 就推上 Hub                                   |
| `sync_wandb.py`        | 手動執行：同步先前 LeRobot 0.6.1 訓練存在 `wandb/` 的紀錄                            |

### Isaac Lab job

訓練以外的 job，setup 與執行方式都相同。`tests/test_jobs.py` 檢查它們主機的設定彼此一致，driver 和 Isaac Lab 的版本也和 `lab.yaml` 一致。它們跑在 `vast.py` 的公開基本 image 上，`setup_lab.sh` 補上 Kit 需要的系統函式庫，以及 NVIDIA 的 Vulkan、EGL 載入檔。`PHYSICS=ovphysx` 不裝 Isaac Sim，setup 約 1 分鐘；`isaacsim_physx` 要多下載 Isaac Sim，開機慢很多。它們的腳本接受 `DEVICE`（預設 `cuda:0`），所以也能在 CPU image 裡跑。

### 可追溯性

**程式碼。** job 只跑已 commit 的程式碼。accept、record、eval、dagger 和訓練 job 拿不到 `GIT_COMMIT` 就在一開始停下，並把 commit 記進產出：驗收紀錄、評估與 DAgger 結果旁的 `run.json`（含 seed）、每個 checkpoint 在 Hub 上的 commit message，以及 pi0.5 的 card。test job 是用來檢查程式碼本身的，不需要。

**Seed。** 每個 checkpoint 都附上 `training_seeds.json`，記錄訓練資料用過的 seed（`src/data/training_seeds.py`）。eval 和 dagger job 要用的 seed 如果在其中，就在執行前停下，因為那會抽到模型訓練時看過的場景；`run.json` 記下是否重疊，沒有這個檔案的舊模型記為 null。

**紀錄。** 訓練使用本機 Trackio，不需要追蹤服務的金鑰：每次推送 checkpoint 時，都把一致的紀錄快照放到模型 repo 的 `trackio/`（`hub_checkpoints.py --logs`）。

### 錄製

`record.yaml` 不檢查有沒有驗收過，所以要先跑 `accept.yaml`。它錄完會跑 `src/data/hover_dwell.py --check` 和 `src/data/check_dataset.py`，設了 `HUB_DATASET` 就分段上傳。在新機器上重跑時會從 Hub 接續，條件是資料集的 `meta/recording.json` 顯示當初用的參數和影響資料的程式碼都相同，且用過的 seed 都在接下來的之前。錄製當掉會重跑並接續，直到連續 `CRASH_RETRIES`（3）次當掉都沒有新回合。

### 結束碼

| 結束碼 | Job                          | 意思                                      |
| ------ | ---------------------------- | ----------------------------------------- |
| 4、5   | record                       | 檢查沒過                                  |
| 6      | record                       | 上傳失敗                                  |
| 7      | record                       | 抓不到 `HUB_DATASET` 上的資料             |
| 8      | accept、record、eval、dagger | 不知道程式碼的 commit                     |
| 9      | record                       | `HUB_DATASET` 不是 `<owner>/<資料集名稱>` |
| 10     | eval、dagger                 | 模型訓練時用過這次的 seed                 |
| 11     | eval、dagger                 | 錄下的回合沒有轉成資料集或沒有上傳成功    |

其他結束碼來自失敗的工具本身。詳情見 `cloud/jobs/*.py` 的 docstring。

## Hub repo 與 token

每個 job 都用 `.env` 裡的 `HF_TOKEN_JOBS` 寫入 Hub：這是一把只限定 `tc-huang-mahjong` organization 的 fine-grained token，能開、能寫這個 organization 的 repo，碰不到個人帳號的 repo。帳號層級的 token 不能放到任何主機上。`vast.py` 把 `HF_TOKEN_JOBS` 當成主機的 `HF_TOKEN`，並在租機器前用它開好 job 要寫的 repo、確認寫得進去（`hub_repos.py`），名稱或 token 有問題時在本機就會停下。

| Job      | Repo                                                                  |
| -------- | --------------------------------------------------------------------- |
| `record` | `HUB_DATASET`，以及失敗回合的 `<HUB_DATASET>_failed`                  |
| 訓練     | `HUB_REPO`                                                            |
| `eval`   | `RECORD=1` 且有 `HUB_OWNER` 時，每次評估的 `<HUB_OWNER>/<模型>_eval…` |
| `dagger` | 有 `HUB_OWNER` 時，這次收集的 `<HUB_OWNER>/<模型>_dagger…`            |

- `HUB_DATASET` 可以只給 owner，例如 `HUB_DATASET=tc-huang-mahjong`，啟動器會補上資料集的名稱。
- repo 預設開成公開，`HUB_PRIVATE=1` 才是 private；已經存在的 repo 保留原本的可見度。
- pi0.5 需要的 PaliGemma tokenizer 是 gated repo，token 要有讀取帳號可存取的公開 gated repo 的權限才讀得到。

## community 主機

`--community` 拿掉資料中心和 verified 的條件。個人提供的主機價格約一半，但**主機方看得到機器上的所有東西，包括 secret**。要自己決定放什麼上去：

- `vast.py --community` 會帶上 yaml 的 secret，除非用 `--no-secret NAME` 排除。
- `community.sh` 只留下 `HF_TOKEN`，其他都排除；`HF_TOKEN` 的值來自 `HF_SECRET`，預設是 `HF_TOKEN_JOBS`。所以預設情況下，主機上有 organization 的 token，可以寫它所有的 repo。要縮小範圍，把 `HF_SECRET` 設成 `.env` 裡一把只能存取這次 repo 的 token 名稱。

挑機器要算整趟的總價：有些主機下載每 GB 收 $0.016，基本 image、Isaac Lab 的套件加 Isaac Sim 的 wheel 約 50 GB（這是 job 還跑在私有 image 上時量的）。

### 用 community.sh 跑 job

yaml 後面的參數是它的 envs：

```bash
MACHINE=<machine id> GPUS=A40 cloud/vast/community.sh cloud/jobs/eval.yaml \
  REPO=tc-huang/pi05_mahjong_v1_tray07_twos_split_cont REV=step-030000 \
  NAME=pi05_split_cont_30k_vast
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/eval.yaml \
  REPO=<repo> REV=step-030000 N_ACTION_STEPS=5,10 TRACE=none NAME=<name>
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/lab.yaml \
  CMD="cloud/vast/ovphysx_gates.py <repo> <rev> twos 14 84 10 <name> --settle-steps 10"
```

| 設定                     | 預設                           | 意思                                                                                 |
| ------------------------ | ------------------------------ | ------------------------------------------------------------------------------------ |
| `MACHINE` 或 `OFFER`     | 必填                           | 機器（租之前才查它當下的 offer），或 offer 編號                                      |
| `GPUS`                   | `A40`                          | `GPU_NAMES` 裡的一個名稱                                                             |
| `MAX_DPH`、`DISK`、`RAM` | $1.2、150 GB、`ram_floor` 的值 | 同 `vast.py`                                                                         |
| `MAX_HOURS`              | 3                              | 時間一到看門狗就刪機器，不論狀況如何                                                 |
| `STATE`                  | yaml 的名稱                    | `outputs/vast/STATE.json`                                                            |
| `HF_SECRET`              | `HF_TOKEN_JOBS`                | `.env` 裡要當成主機 `HF_TOKEN` 的 token                                              |
| `TOKENIZER`              | eval、dagger、lab 是 1         | 在 `--hold` 和 `--resume` 之間，把 PaliGemma 的 tokenizer 從本機 Hub 快取複製到主機  |
| `FETCH`                  | 依 job，見下                   | 要傳回本機的目錄（repository 底下）                                                  |
| `EARLY_STOP="MIN MOST"`  | 關                             | 評估至少 `MIN` 回合結束時成功不超過 `MOST` 次就停，例如 `"28 2"`                     |
| `KEEP=1`                 | 關                             | 結束時留著機器，看門狗改成暫停而不是刪除，並只傳回 log，不傳 `lerobot/` 和 `videos/` |
| `ATTACH=1`               | 關                             | 只接上已經在跑的機器，不租新的                                                       |

- **程式碼**：送上去的是 HEAD，所以有未 commit 的修改（包括 untracked 檔案）時會拒絕啟動。
- **斷線**：task 在主機上背景執行，結束時寫 `~/DONE`。本機每分鐘用 ssh 看一次進度，連線斷了只是暫時看不到，task 照跑。2026-10-16 RunPod 上的評估就是因為本機連線斷掉、腳本誤判為結束而被關機。
- **收尾**：把 `FETCH` 傳回本機，失敗會重試，比對檔案數相同才刪機器。預設值：eval、dagger job 與 `lab.yaml` 是 `outputs/eval/NAME`，accept 是 `outputs/accept`，test 是 `outputs/test/NAME`，會自己推上 Hub 的 job 則不拉。結果都傳回本機就以 0 結束（`EARLY_STOP` 也算），執行或複製失敗則以 1 結束。
- **評估選項**：eval job 的 `SERVE_ARGS` 會傳給 `serve.py`，例如 `--action-ema 0.5`。

### 在 community 主機上訓練

直接用 `vast.py`，先 hold 住不啟動，等 gated 的 tokenizer 放上主機：

```bash
uv run python cloud/vast/vast.py --state split launch --commit <sha> --community \
  --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-dph 1.4 --disk 300 \
  --max-hours 8 --env HUB_REPO=tc-huang-mahjong/<模型> --env BASE_REPO=lerobot/pi05_base \
  --env TRAIN_ARGS="--batch_size=12 ..." --env ... --hold --yes
COPYFILE_DISABLE=1 tar -C ~/.cache/huggingface/hub -czf - models--google--paligemma-3b-pt-224 |
  uv run python cloud/vast/vast.py --state split exec \
    'mkdir -p ~/.cache/huggingface/hub && tar -xzf - -C ~/.cache/huggingface/hub'
uv run python cloud/vast/vast.py --state split launch <同樣的參數，不含 --hold> --resume
uv run python cloud/vast/vast.py --state split finish --repo tc-huang-mahjong/<模型>
```

- 第一個 checkpoint 上到 Hub 之後就確認一次：token 推不上去的話，之後的 checkpoint 全都推不上去。
- pi0.5 用 float32 和 fused AdamW，batch 16 的峰值是 72 GB。帶三張 224 影像（front_cam 分切）時，batch 16 在 96 GB 上 out-of-memory，batch 12 用到 91.7 GB。
- `--max-hours` 要涵蓋訓練加上傳。餘額不夠時，在本機另跑一個每 2 分鐘查餘額的迴圈，低於門檻就**暫停**（不是刪除）機器，硬碟和 checkpoint 都會留著。
- 完全不放 token 時（`--no-secret HF_TOKEN`），要設 `HUB_REPO=`（不上傳），並從公開的 checkpoint 開始。PaliGemma 的 tokenizer 在 Hub 快取裡就不需要 token：照上面的方式複製過去（5 MB）。
- `copy` 把資料集從錄製機直接傳到訓練機（訓練機用 `--hold` 先不啟動），用這次臨時產生的 SSH 金鑰，傳完比對兩邊的檔案和大小。訓練 task 看到 `~/datasets/$DATASET` 已有資料集就不下載。

## 挑主機

- **GPU**：Isaac Sim 渲染要有 RT core 的 GPU（A40、L40、RTX 4090、RTX 5090、RTX PRO 系列；A100、H100 不行），driver 580.95 以上。
- **offer 編號會變**：有些主機的 offer 每分鐘換一個編號，`launch --offer` 會回「is gone」。用 machine id 找當下的 offer（`--machine`、`community.sh` 的 `MACHINE=`），找到馬上租。
- **開不成的主機**：GPU 掛不進容器（`failed to inject CDI devices`，機器停在 created），或 ssh 一直拒絕金鑰。看 `status_msg`，確定開不成就刪掉、換一台，不要等 `BOOT_MINUTES`（30）。2026-10-23 有三台 ssh 被拒 12 到 20 分鐘、一台 20 分鐘沒有狀態，開得起來的都在 1 分鐘內連上；現在 `launch` 會自己刪掉這些機器（見[安全機制](#安全機制)）。
- **網路**：要上傳程式碼、下載模型與 Isaac Sim。太慢的主機會被 `--min-down-mbps` 刪掉：曾有一台下載 setup 的套件只有 1 MB/s，offer 標示的頻寬並不可靠。本機上傳若只有約 1 MB/s，程式碼上傳就要幾分鐘。

### 同時跑幾個環境

`ENVS` 決定一次同時跑幾個環境（評估、DAgger 收集都是），要是 7 的倍數（每種牌一樣多），回合數要是它的倍數。2026-10-17 DAgger 收集時量的：

| GPU（顯示記憶體）                        | 環境數 | 顯示記憶體 | 每秒步數   | 每分鐘完成的回合 |
| ---------------------------------------- | ------ | ---------- | ---------- | ---------------- |
| RTX PRO 6000 WS（96 GB）                 | 14     | 30.3 GB    | 3.7        | 約 3.5           |
| RTX PRO 6000 WS（96 GB）                 | 28     | 37.8 GB    | 2.5        | 約 5.1           |
| A40、RTX 6000 Ada、RTX PRO 5000（48 GB） | 14     | 未量       | 1.5 到 3.2 | 約 1.6 到 3.5    |

**長時間收集用 14 個。** 28 個環境不穩：跑到第 6 輪（約 140 回合、25 分鐘）Isaac Sim 的 Kit 當掉（crash reporter 寫下 CUDA dump），lerobot-eval 隨之結束；14 個環境在 A40、RTX 6000 Ada、RTX PRO 5000、RTX PRO 6000 上都跑完過。

RTX PRO 6000 那台的 CPU 是 24 核心的 Core Ultra 9 285K。28 個環境比 14 個多用約 7.5 GB（每個環境約 0.54 GB，其餘約 23 GB 是 pi0.5 和 Isaac Sim），96 GB 以記憶體算可以放到 100 個以上，但沒試過。GPU 利用率在兩種環境數下都在 1% 到 100% 間跳動：模擬、渲染、推論一步接一步，瓶頸在 CPU 和這個流程，環境數加倍只快約 1.45 倍。

### CPU 配額比容器看到的核心少

有些主機讓容器看到整台機器的核心，卻只給其中幾個的配額。OpenMP 依看到的核心數開 thread pool，閒著的 thread 空轉吃掉配額，真正在做事的 thread 只分到一小部分。`launch` 在 ssh 連上後會印出看到的核心數與配額，`cloud/jobs/run_lab.sh` 預設 `OMP_NUM_THREADS=4`。要手動確認，比對 `nproc` 和 `/sys/fs/cgroup/cpu.max`（cgroup v1 是 `cpu/cpu.cfs_quota_us` 除以 `cpu/cpu.cfs_period_us`），看 `cpu.stat` 的 `nr_throttled` 是否跟著 `nr_periods` 一起增加。

2026-10-23 在 RTX 4090 主機（荷蘭，AMD EPYC 7742）錄 StandRack7TwosFaces 時遇到：看到 255 核、配額 30.6 核，每個錄製 process 625 個 thread，容器每個週期都被 throttle，每個 process 的 main thread 只拿到約四分之一個核心。加上 `--env OMP_NUM_THREADS=4` 後每個 process 降到 362 個 thread，不再被 throttle，main thread 拿到整個核心。不開相機的驗收速度不受影響，一樣 76 分鐘。

| 一批 25 回合 | 被 throttle 時   | 加上 `OMP_NUM_THREADS=4` | StandRack1RedFaces（對照） |
| ------------ | ---------------- | ------------------------ | -------------------------- |
| Kit 啟動     | 425 到 476 s     |                          | 16 到 22 s                 |
| 規劃         | 2,170 到 2,683 s | 856 到 958 s             | 884 到 1,018 s             |
| Stepping     | 3,972 到 4,067 s | 293 到 316 s             | 277 到 392 s               |
| 總計         | 約 1 小時 55 分  |                          | 約 23 分                   |

## 時間與費用

下面是 2026 年 10 月在 community 主機上的紀錄，價格隨主機不同。`launch` 租之前會印出 `--max-hours` 的費用上限。

| Job  | 規模                                              | 時間                                                                                | 費用                                                               |
| ---- | ------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 驗收 | StandRack，預設的 128 個回合（`isaacsim_physx`）  | 約 76 分鐘                                                                          | 沒有單獨記錄；其他任務也沒有量過                                   |
| 錄製 | 1,000 個回合（RTX 4090，3 個 worker × 16 個環境） | Reach 約 0.4 小時、托盤 0.7、Rack 0.8、Stand 2.3、StandRack 3.2                     | 主機 $0.74 每小時，約 $0.3、0.5、0.6、1.7、2.4（由量測的速度推算） |
| 訓練 | pi0.5，30K 步（RTX PRO 6000，96 GB）              | 約 6 小時                                                                           | 約 $9                                                              |
| 評估 | 托盤 84 個回合                                    | 開機到第一個回合 15 到 25 分鐘，84 回合在 RTX PRO 5000 上 20 分鐘、A40 上約 40 分鐘 | $0.6 到 $0.9                                                       |

錄製的速度見[量測](../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)，訓練見[托盤 pi0.5 的紀錄](../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)。評估結果主要是 trace，約 320 MB，傳回本機的這段時間機器還在計費。

### 執行紀錄

- **2026-10-16**：pi0.5 帶 front_cam 分切從 `pi05_base` 訓練 3 萬步，community RTX PRO 6000（南韓），$1.399/小時，batch 12，每秒 1.47 步，5 小時 57 分約 $8.9，checkpoint 用只能寫該 repo 的 token 推上 Hub；之前三台開不成或太慢的機器約 $1.4。同一天在 community 主機上評估：RTX PRO 5000（加拿大）約 $0.83（含兩次修正重跑）、A40（英國）約 $0.93（含一次中途停掉）。見 [front_cam 分切，在 vast 上從 base 訓練 30K](../experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)。
- **2026-10-13**：pi0.5 加 state 雜訊的訓練，RTX PRO 6000 Server（德州），$1.736/小時加硬碟 $0.08/小時，5,000 步 55 分鐘，連開機和兩次問題約 $2.7。見 [pi0.5 DART 接著訓練](../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)。
