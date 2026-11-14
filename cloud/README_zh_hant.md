# 雲端 GPU job

[English](README.md) | 繁體中文

所有在租來的 GPU 上執行的工作：驗收、錄製、訓練、評估、DAgger 和模擬測試。一個 job 是 `cloud/jobs/` 裡的一份 task yaml；`cloud/vast/` 負責租 vast.ai 的主機並執行它。

| 路徑                                   | 內容                                                                                                              |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| `cloud/jobs/`                          | job 做什麼：它的 yaml、在本機跑的 `preflight`、在主機上跑的腳本；不呼叫 vast.ai                                   |
| `cloud/vast/vast.py`                   | 啟動器的命令列                                                                                                    |
| `cloud/vast/launcher/`                 | 租機器和執行，不認識任何 job，一個模組負責一件事：`store`、`api`、`offers`、`package`、`host`、`launch`、`follow` |
| `outputs/vast/`                        | 機器狀態、看門狗的 log、每次 run log 的結尾                                                                       |
| [`HOSTS_zh_hant.md`](HOSTS_zh_hant.md) | 挑主機、主機的狀況、各 job 花的時間與費用                                                                         |

## Task

task yaml 就是啟動器對 job 所知道的全部。`vast.py` 呼叫 vast.ai 的 REST API，把 yaml 的各部分原樣在主機的 `~/workdir` 裡執行；要租哪種主機由下面的旗標決定。目前這個結構只通過離線測試：最後一次實機跑的是 2026-11-01 的 commit `1fada79`。SkyPilot 與 RunPod 的啟動器放在 [`archive/cloud`](../archive/cloud/README_zh_hant.md)。

| 欄位        | 在哪跑 | 內容                                                                                                                                                                          |
| ----------- | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `envs`      |        | job 的輸入；`--env` 設定，其他 key 會被拒絕。設了 `MIN_DRIVER` 也會用來篩選 offer                                                                                             |
| `secrets`   |        | 放進主機 `secrets.sh` 的項目                                                                                                                                                  |
| `preflight` | 本機   | 租機前帶著 envs 執行：失敗就停止啟動，發現的事寫到 stderr，並在 stdout 印出要設定的 `KEY=VALUE` 和 `MIN_RAM_GB`。dry run 時 `PREFLIGHT_DRY=1`                                 |
| `setup`     | 主機   | 接著是 `run`，各用一個 bash 執行；`~/DONE` 記下結束碼                                                                                                                         |
| `results`   |        | 結果的去處，`--follow` 依此驗證：`fetch` 是要傳回本機的路徑；`hub` 是 Hub `main` 上的 `repo`、`type`、`file`；`optional: true` 表示 env 空白時沒有結果。`$NAME` 代入 env 的值 |

## 設定

| 項目            | 位置                                                 | 說明                                                                               |
| --------------- | ---------------------------------------------------- | ---------------------------------------------------------------------------------- |
| vast.ai API key | `~/.config/vastai/vast_api_key`                      | 檔案內容只有 key；`vastai` CLI 的 `set api-key` 也會寫這裡，但這個專案不再安裝 CLI |
| SSH 金鑰        | `~/.ssh/id_ed25519`，或 `VAST_SSH_KEY`               | 公鑰會掛到每台新機器上：只靠帳號上登記的金鑰連線會被拒絕                           |
| Hub token       | shell 或 repository 根目錄 `.env` 的 `HF_TOKEN_JOBS` | 見 [Hub repo 與 token](#hub-repo-與-token)                                         |
| GitHub token    | shell 或 `.env` 的 `GITHUB_TOKEN_JOBS`               | 選用：讓主機從 GitHub 抓程式碼；見[會上傳什麼](#會上傳什麼)                        |
| 其他 secret     | 依序從 shell、`.env` 取值                            | yaml 的 `secrets` 列出的項目                                                       |

## 啟動

```bash
# 印出會租的 offer，把腳本寫到 outputs/vast/preview_*；不計費。
uv run python cloud/vast/vast.py --state rec launch --gpus "RTX 4090" --max-hours 3 \
  --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y --env RECORD_ARGS="..."

# 同樣的參數加 --yes：租機器並開始。
uv run python cloud/vast/vast.py --state rec launch <同樣的參數> --yes
```

| 指令                      | 作用                                                                  |
| ------------------------- | --------------------------------------------------------------------- |
| `offers --gpus <GPU> ...` | 列出 offer 和 machine id；也接受 `--community`、`--max-dph`、`--disk` |
| `launch`                  | 租機器、上傳程式碼、開始跑 task                                       |
| `status`、`logs [N]`      | 機器的狀態與時數；log 的最後 `N` 行                                   |
| `follow`                  | 依機器狀態接上已經在跑的 run；見[跟到結束](#跟到結束)                 |
| `stop`、`destroy`         | 暫停機器並保留硬碟；刪除機器                                          |
| `exec '<指令>' < 輸入`    | 在機器上執行指令                                                      |

`--state NAME` 寫在指令前面，把機器的狀態存在 `outputs/vast/NAME.json`，所以可以同時開好幾台：每台機器用一個名字，之後對它下的指令都帶同一個名字。

| `launch` 旗標                   | 預設                       | 意思                                                                                                                                                                                                                                |
| ------------------------------- | -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--gpus <GPU> ...`              | 必填                       | 要從哪些 GPU 裡租；只收 `GPU_NAMES` 裡、照 vast.ai 拼法的名稱：有 RT core、24 GB 以上                                                                                                                                               |
| `--max-hours <H>`               | 必填                       | 時間一到就暫停機器，不論狀況如何；也是租之前印出的費用上限                                                                                                                                                                          |
| `--task <yaml>`                 | `train_pi05.yaml`          | 要跑的 job                                                                                                                                                                                                                          |
| `--env KEY=VALUE`               |                            | 設定 task 的 `envs`；task 沒有的 key 會被拒絕                                                                                                                                                                                       |
| `--commit <ref>`                | `HEAD`                     | 要跑的程式碼；沒給時，working tree 有未 commit 或 untracked 的檔案就拒絕啟動                                                                                                                                                        |
| `--max-dph`、`--disk`           | 每小時 $2.1、220 GB        | 機器每小時的價格上限；硬碟大小                                                                                                                                                                                                      |
| `--ram`、`--cpus`               | 見下、8                    | 主機記憶體（GB）；CPU 核心數                                                                                                                                                                                                        |
| `--cpu-exclude <regex>`         | Xeon E3、E5、E7 與 X5000   | 略過 CPU 名稱符合的主機；預設是 2016 年或更早的 Xeon，`''` 不略過任何一台。`offers` 會列出每筆的 CPU。托盤在 E5-2695 v4 上錄製比量測慢 1.4 倍，Stand 慢 1.6 倍                                                                      |
| `--max-traffic <usd>`           | 不限                       | 略過上傳或下載每 GB 超過此價的主機；pi0.5 的完整 checkpoint 約 40 GB                                                                                                                                                                |
| `--num-gpus <n>`                | 1                          | 租有 n 張 GPU 的機器，並把 task 的 `NUM_GPUS` 設成 n，`train_lerobot.sh` 就用 torchrun 開 n 個 process（DDP；加 `-- --parallelism.dp_shard=<n>` 改用 FSDP2，它的訓練狀態只能在同樣拆開的 run 上續練）；主機記憶體至少每張 GPU 24 GB |
| `--min-inet-mbps <mbps>`        | 1000，`--community` 是 400 | 標示下載速度的下限；要租 400 Mb/s 的 secure 主機就用它，因為 `--community` 也會放進個人主機                                                                                                                                         |
| `--community`                   | 關                         | 租個人提供的主機：先讀 [community 主機](#community-主機)                                                                                                                                                                            |
| `--machine`                     | 最便宜的                   | 租這台機器的 offer                                                                                                                                                                                                                  |
| `--no-secret`                   |                            | 不把 task 的某個 secret 放上主機                                                                                                                                                                                                    |
| `--reuse-host`                  |                            | 在已租的機器上執行                                                                                                                                                                                                                  |
| `--follow`                      | 關                         | 留到 run 結束，驗證結果後刪機器；`results` 用到的 env 是空的就拒絕啟動                                                                                                                                                              |
| `-- <lerobot-train 參數>`       |                            | 訓練用，放在其他旗標之後：額外的 `lerobot-train` 參數，優先於 job 的 `TRAIN_DEFAULTS` 和 `train_lerobot.sh` 的 preset；同一個 `--key=value` 給兩次取最後一個。dry run 會印出主機實際會跑的完整指令                                  |
| `--watchdog`、`--min-down-mbps` | stop、20                   | 見[安全機制](#安全機制)                                                                                                                                                                                                             |

`--reuse-host` 一樣要帶必填的旗標，所以把同樣的參數再給一次。修好並 commit 之後，用 `launch <同樣的參數> --commit <新的 sha> --reuse-host` 在同一台機器重跑，setup 只要幾秒。`--ram` 會覆蓋 task 的 preflight 算出的 `MIN_RAM_GB`。 task 還沒宣告 `results` 之前的 commit，請用當時版本的 `vast.py` 跑；用現在的版本時，`--follow` 必須搭配 `--fetch`，當時的 `lab.yaml` 也還在找 `~/sky_workdir`。

### 會上傳什麼

設定了 `GITHUB_TOKEN_JOBS` 且 commit 已 push 時，主機會自己從 GitHub 抓該 commit 的 tarball，比從家用網路上傳快很多。這是一把只能讀這個 repository 內容的 fine-grained token，透過 ssh 的 stdin 傳到主機，不會寫進主機的檔案；但 community 主機方仍可能從記憶體取得，所以請設短一點的期限。沒有 token 或抓取失敗時，才會用以下方式上傳。

程式碼是該 commit 的 `git archive`，完整 SHA 會設成 task 的 `GIT_COMMIT`；task yaml 也是讀該 commit 裡的版本。手臂的 mesh 本機用 `fetch_so_arm.py` 抓好、不在 git 裡，會一起上傳，setup 看到已是最新就不呼叫 GitHub API：共用 IP 的主機曾經把匿名額度用完。

2026-10-23 以前的 commit 釘了 submodule，`git archive` 會讓它是空的，`uv sync` 因此失敗：要重跑這些 commit，請用 `6ca0e5d` 版本的 `vast.py`。

### 會租到哪些主機

| 條件       | 內容                                                                                                                                                  |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU        | 一張 `--gpus` 裡的 GPU                                                                                                                                |
| 主機       | 驗證過的資料中心（vast.ai 的 secure cloud），`--community` 例外；可靠度 0.98 以上                                                                     |
| Driver     | 不舊於 task 的 `MIN_DRIVER`，沒有設定時是 580.65；`cloud/jobs/setup_lab.sh` 在主機上會再檢查一次                                                      |
| 價格       | 不超過 `--max-dph`，選最便宜的                                                                                                                        |
| 上架期限   | 至少還有 `--max-hours` 再加 1 小時：上架期限一到，vast.ai 就會收回機器                                                                                |
| 下載速度   | 標示 1,000 Mb/s 以上，`--community` 是 400，或 `--min-inet-mbps`                                                                                      |
| 主機記憶體 | 64 GB，task 的 preflight 要求更多時依它：record job 依 `RECORD_ARGS` 的 `--workers` 算，再多留兩成，2026-10-30 stand_rack 3 個 worker 的峰值是 100 GB |
| Image      | `vastai/base-image:cuda-12.8.1-auto`，設定 `NVIDIA_DRIVER_CAPABILITIES=all`                                                                           |

vast.ai 的清單裡還留著已經被租走的 offer，所以被拒絕時會改試下一台機器，最多 4 台。

### 安全機制

每一項都是為了限制忘了關或壞掉的機器最多會花多少錢。

| 機制       | 作用                                                                                                                                                                                                                                                                                                                                   |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 餘額檢查   | 拒絕 `--max-hours` 內費用超過剩餘餘額的 offer：vast.ai 的餘額用完時會停掉帳號的所有機器                                                                                                                                                                                                                                                |
| 壞主機檢查 | 刪掉這幾種新機器：容器跑了 5 分鐘 ssh 還被拒（`SSH_MINUTES`）、10 分鐘都沒有狀態（`STATUS_MINUTES`）、狀態持續報錯 3 分鐘（`ERROR_MINUTES`）、下載低於 `--min-down-mbps`（20 MB/s；0 表示不測）                                                                                                                                        |
| 看門狗     | 本機的 process 在 `--max-hours` 後暫停機器：GPU 釋放、只收硬碟費，還沒上傳的 checkpoint 或錄製資料都會留著。`--watchdog destroy` 改成刪除；2026-10-14 當時預設的刪除，把一台已被餘額保護暫停、最後一個 checkpoint 還沒上傳的訓練機刪掉了                                                                                               |
| 自行停機   | 機器自己暫停，不管本機怎麼了：run 寫下 `DONE` 後 15 分鐘（`--follow` 且沒有東西要傳回時 3 分鐘），或 `--max-hours` 一到（`self_stop.sh`，用 vast.ai 放在每台機器上的金鑰 `CONTAINER_API_KEY`，[文件](https://docs.vast.ai/guides/instances/docker-environment)）。log 在主機的 `~/self_stop.log`；拿不到金鑰時會記下來，改由看門狗停機 |
| `--follow` | run 成功、`results` 也確認到位之後才刪機器；否則以 1 結束並留著機器讓你看，看門狗仍會在時間到時暫停它                                                                                                                                                                                                                                  |
| API 重試   | 遇到 429、502、503、504 和連線中斷會等待重試，避免看門狗因此結束、機器繼續計費。租機器只重試 429：回應掉了的時候可能其實已經租到了                                                                                                                                                                                                     |

自行停機預設 15 分鐘，留時間把評估結果傳回本機。`--follow` 跑沒有東西要傳回的 job 時給 3 分鐘，因為結果都推到 Hub 了：2026-10-30 一台錄完的主機等了 45 分鐘才停，其中約 40 分鐘是白付的。

## 跟到結束

`launch` 在 task 啟動後就結束。加 `--follow` 會留到 run 結束，兩種主機都適用；`vast.py --state <名稱> follow` 則是接上已經在跑的 run。

| 階段 | 內容                                                                                                                                                                                                                                     |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 進度 | 每分鐘用 ssh 查一次，把 job 的 log 行寫到 `outputs/vast/<state>.log`，並轉印標為 `[progress]` 的行。task 在主機上背景執行，結束時寫 `~/DONE`，所以連線斷了只是暫時看不到。2026-10-16 RunPod 上的評估就是因為連線斷掉被誤判為結束而被關機 |
| 結果 | 依 task 的 `results`：把 `fetch` 或 `--fetch` 傳回本機，失敗會重試並確認每個檔案都已傳回；等 `hub` 的檔案出現在 Hub 的 `main`，最多 5 分鐘                                                                                               |
| 結束 | 刪機器並以 0 結束                                                                                                                                                                                                                        |
| 失敗 | 以 1 結束，機器保持原狀：run 失敗是留著查看，結果不齊是留著重試，也可能已經被暫停。自行停機和看門狗會暫停它，但硬碟會持續計費，直到你 `destroy`                                                                                          |

eval job 的 `SERVE_ARGS` 會傳給 `serve.py`，例如 `--action-ema 0.5`。

## Job

各 job 是平行的，彼此不互相呼叫。job 只從自己的 `envs` 取得輸入，產出邊做邊送離主機，所以主機中途不見也損失不多：訓練 job 每存一個 checkpoint 就推上 Hub，錄製則分段上傳。

| Job               | 內容                                                                                                                   |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `accept.yaml`     | 在 `PHYSICS` 上驗收 `RECORD_ARGS` 錄製時用的 scripted policy                                                           |
| `record.yaml`     | 錄 `RECORD_ARGS` 的資料集，檢查後推到 `HUB_DATASET`                                                                    |
| `eval.yaml`       | 在 `TASK` 上評估 Hub 的 checkpoint，可依序評估多個模型或多組 `N_ACTION_STEPS`；`RECORD=1` 同時錄下評估回合並轉成資料集 |
| `dagger.yaml`     | 托盤 task 的模擬 DAgger：錄下 scripted policy 接手的過程                                                               |
| `test.yaml`       | 在 GPU 上以 `PHYSICS` 跑 Isaac Lab 的測試，含 `--run-sim`                                                              |
| `train_act.yaml`  | 用 `scripts/train/train_lerobot.sh act` 在 Hub 資料集上訓練 ACT                                                        |
| `train_pi05.yaml` | 從 `lerobot/pi05_base` 在 Hub 資料集上微調 pi0.5                                                                       |
| `lab.yaml`        | 不是獨立的 job：在主機上裝好 Isaac Lab，執行 `CMD` 指定的腳本                                                          |

PI0、SmolVLA 和 VLABench 的 task 已封存在 [`archive/cloud/skypilot`](../archive/cloud/skypilot/README_zh_hant.md)。

| 腳本                 | 使用者                                                                                                              |
| -------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `setup_lab.sh`       | 每個 Isaac Lab job 和 `lab.yaml` 的 setup：Kit 的函式庫、uv、Isaac Lab                                              |
| `run_lab.sh`         | 每個 Isaac Lab job 的 run：用 Isaac Lab 的 Python 執行它的腳本                                                      |
| `policy_options.py`  | `accept.py`：`RECORD_ARGS` 錄製時的 policy，轉成 `run_*` 工具的參數                                                 |
| `preflight.py`       | 會寫 Hub 的 job，在本機租機前：檢查、`MIN_RAM_GB`、訓練完整的 `lerobot-train` 指令，並透過 `hub_repos.py` 開好 repo |
| `setup_train.sh`     | 訓練 job 的 setup：uv、系統函式庫、環境，再執行 `train.py setup`                                                    |
| `train.py`           | 訓練 job：準備訓練所需，再執行訓練並推送                                                                            |
| `train_card.py`      | `train.py`：pi0.5 的 Hub card 與 Gemma notice                                                                       |
| `job_common.py`      | job 腳本：程式碼的 commit，拿不到就以 8 結束；Hub 上的 checkpoint，只下載一次；`run.json`、seed 檢查，以及推送結果  |
| `hub_repos.py`       | `preflight.py`：租機器前開好 job 要寫的 repo                                                                        |
| `hub_checkpoints.py` | 訓練 job：執行訓練，每存一個 checkpoint 就推上 Hub                                                                  |

### 訓練 job

`DATASET_REPO` 指定 Hub 上的資料集，`HUB_REPO` 的名稱是 `<POLICY>_<DATASET>`，有變體時再加 `_<variant>`，這樣模型跑出的資料集才能依它命名（`mahjong_lab.dataset_names`）。每個 checkpoint 的 `pretrained_model` 推到 `HUB_REPO` 的 `step-<步數>` 分支，訓練成功時，最後一個也推到 `main`。pi05_base 是 Gemma 的衍生模型，所以 pi0.5 的推送還會附上 card 和 Gemma Terms of Use（第 3.1 節）要求的 `NOTICE`。其餘內容（含 `GLOBAL_QUANTILES`、`SPLIT_FRONT_CAM`）見 `train.py` 的 docstring。

### Isaac Lab job

訓練以外的 job，setup 與執行方式都相同。`tests/test_jobs.py` 檢查它們主機的設定彼此一致，driver 和 Isaac Lab 的版本也和 `lab.yaml` 一致。它們跑在 `vast.py` 的公開基本 image 上，`setup_lab.sh` 補上 Kit 需要的系統函式庫，以及 NVIDIA 的 Vulkan、EGL 載入檔。`PHYSICS=ovphysx` 不裝 Isaac Sim，setup 約 1 分鐘；`isaacsim_physx` 要多下載 Isaac Sim，開機慢很多。它們的腳本接受 `DEVICE`（預設 `cuda:0`），所以也能在 CPU image 裡跑。

### 可追溯性

**程式碼。** job 只跑已 commit 的程式碼。accept、record、eval、dagger 和訓練 job 拿不到 `GIT_COMMIT` 就在一開始停下，並把 commit 記進產出：驗收紀錄、評估與 DAgger 結果旁的 `run.json`（含 seed）、每個 checkpoint 在 Hub 上的 commit message，以及 pi0.5 的 card。test job 是用來檢查程式碼本身的，不需要。

**Seed。** 每個 checkpoint 都附上 `training_seeds.json`，記錄訓練資料用過的 seed（`src/data/training_seeds.py`）。eval 和 dagger job 要用的 seed 如果在其中，就在執行前停下，因為那會抽到模型訓練時看過的場景；`run.json` 記下是否重疊，沒有這個檔案的舊模型記為 null。

**紀錄。** 訓練使用本機 Trackio，不需要追蹤服務的金鑰：每次推送 checkpoint 時，都把一致的紀錄快照放到模型 repo 的 `trackio/`（`hub_checkpoints.py`）。

### 錄製

`record.yaml` 不檢查有沒有驗收過，所以要先跑 `accept.yaml`。它錄完會跑 `src/data/hover_dwell.py --check` 和 `src/data/check_dataset.py`，設了 `HUB_DATASET` 就分段上傳。在新機器上重跑時會從 Hub 接續，條件是資料集的 `meta/recording.json` 顯示當初用的參數和影響資料的程式碼都相同，且用過的 seed 都在接下來的之前。錄製當掉會重跑並接續，直到連續 3 次當掉都沒有新回合。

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

yaml 的 secret 和其他主機一樣會放上去，而所有要寫 Hub 的 job 都宣告了 `HF_TOKEN`：主機上因此有 organization 的 token，可以寫它所有的 repo。`--no-secret HF_TOKEN` 可以排除，適合不需要存取 Hub 的 job；pi0.5 要讀 gated 的 tokenizer，不能這樣跑。

挑機器要算整趟的總價：有些主機下載每 GB 收 $0.016，基本 image、Isaac Lab 的套件加 Isaac Sim 的 wheel 約 50 GB（這是 job 還跑在私有 image 上時量的）。

用 `offers --community` 找主機，它會列出每個 offer 的 machine id，再用 `--machine` 租：有些主機的 offer 編號每分鐘會變。其他用法都和 secure 主機相同，包括 [`--follow`](#跟到結束)。

```bash
# 評估模型；結果傳回 outputs/eval/<name>。
uv run python cloud/vast/vast.py --state eval launch --community --machine <machine id> \
  --gpus A40 --max-dph 1.2 --disk 150 --max-hours 3 --task cloud/jobs/eval.yaml --env ACCEPT_EULA=Y \
  --env REPO=<repo> --env REV=step-030000 --env NAME=<name> --follow --yes

# 多組步數，不留 trace。
... --env REPO=<repo> --env REV=step-030000 --env N_ACTION_STEPS=5,10 --env TRACE=none --env NAME=<name> --follow --yes

# 透過 lab.yaml 跑自己的腳本。
... --task cloud/jobs/lab.yaml --env ACCEPT_EULA=Y \
  --env CMD="path/to/script.py <args>" --env NAME=<name> --follow --yes
```

### 接續訓練

訓練時，每個存下的 checkpoint 都會完整推到另一個 repo（預設 `<HUB_REPO>_resume`，和模型一樣預設公開，`HUB_PRIVATE=1` 才是 private，並附上 `NOTICE`），包含 optimizer、scheduler 和亂數狀態（`hub_checkpoints.py`）。主機死掉或 `--max-hours` 把它暫停之後，用同樣的參數（包含 `-- ...`）再 launch 一次，加上 `--env RESUME=1` 和新的 `--state` 名稱。`RESUME_REPO=<owner>/<名稱>` 可指定其他 repo，`RESUME_REPO=none` 則關閉推送。

- 只保留最新的 checkpoint，pi0.5 約 40 GB，private 時會佔用 organization 的 private 空間。`--save_freq` 拉大可以少推幾次；推送失敗只會記在 log，不會讓訓練失敗。訓練結束時，不論成功與否，最後一個 checkpoint 也會推上去，`--max-hours` 要留時間給它。
- 接續的 run 是一次新的 run：job 名稱和 Trackio run 都是新的，`HUB_REPO` 的 `step-<步數>` 分支從 checkpoint 的步數接著長。
- 接的是中斷的 run，不是已經跑完的：LeRobot 沿用舊的排程（`docs/mahjong_pitfalls_zh_hant.md`）。要繼續訓練，另開新的 run，`BASE_REPO` 指向舊的模型，`HUB_REPO` 也要換新的，因為步數會從 0 重新算。
- 推送、下載和接續目前只有離線測試。

### 在 community 主機上訓練

gated 的 tokenizer 由主機上的 `HF_TOKEN` 讀取。訓練加 `--follow` 會等 run 結束、確認 `HUB_REPO` 的 `main` 有權重，才刪機器，所以一定要給 `HUB_REPO`（沒加 `--follow` 啟動的 run 用 `follow` 收尾）：

```bash
uv run python cloud/vast/vast.py --state split launch --commit <sha> --community \
  --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-dph 1.4 --disk 300 \
  --max-hours 8 --env HUB_REPO=tc-huang-mahjong/<模型> --env BASE_REPO=lerobot/pi05_base \
  --env ... --follow --yes -- --batch_size=12 ...
```

- 第一個 checkpoint 上到 Hub 之後就確認一次：token 推不上去的話，之後的 checkpoint 全都推不上去。
- pi0.5 在這裡的預設是 float32 權重加 bf16 autocast、fused AdamW、關掉 gradient checkpointing（`TRAIN_DEFAULTS`）：比 float32 加 checkpointing 快 1.93 倍，96 GB 卡上峰值接近 90 GB（`docs/mahjong_pitfalls_zh_hant.md`，預設改了之後沒有重測）。較小的卡或 front_cam 分切的第三張影像，要給 `-- --policy.gradient_checkpointing=true`。float32 加 checkpointing（`AMP=` 留空）時，batch 16 的峰值是 72 GB；帶三張 224 影像（front_cam 分切）時，batch 16 在 96 GB 上 out-of-memory，batch 12 用到 91.7 GB。
- `--max-hours` 要涵蓋訓練加上傳。餘額不夠時，在本機另跑一個每 2 分鐘查餘額的迴圈，低於門檻就**暫停**（不是刪除）機器，硬碟和 checkpoint 都會留著。
- 完全不放 token（`--no-secret HF_TOKEN`）時，主機讀不到 gated 的 PaliGemma tokenizer，所以 pi0.5 不能這樣跑。
- 資料集都透過 Hub 送到主機：`DATASET_REPO` 必填，`~/datasets/$DATASET` 已有資料集時（例如重複使用主機）不會重新下載。只在本機的資料集要先推上 Hub（`src/data/push_to_hub.py`）：主機幾秒就能抓完 0.9 GB，從家裡的網路上傳卻花了 45 分鐘以上。
