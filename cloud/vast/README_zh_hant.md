# vast

[English](README.md) | 繁體中文

在 vast.ai 的 secure cloud（驗證過的資料中心）跑 SkyPilot 的 task yaml（[`cloud/jobs`](../jobs/README_zh_hant.md) 的 job 或其他），不經 SkyPilot：SkyPilot 0.13 租不到 vast.ai 的機器（見 [skypilot](../../archive/cloud/skypilot/README_zh_hant.md)）。`vast.py` 直接用 vast.ai 的 REST API，讀 task yaml 的 `envs`、`setup`、`run` 原樣執行，所以 job 的流程和以前在 SkyPilot 上的相同；SkyPilot 的檔案已封存。

在 community 主機上（不放金鑰）也能訓練（用只能寫一個 repo 的 token 推送），以及透過 `community.sh` 跑 [`cloud/jobs`](../jobs/README_zh_hant.md) 的 Isaac Lab job，見 [community 主機](#community-主機)與[在 community 主機上跑 job](#在-community-主機上跑-job)。

## 設定

- vast.ai 的 API key 放在 `~/.config/vastai/vast_api_key`（`vastai set api-key` 會寫在這裡；這裡不再裝 vastai CLI，沒有的話自己寫這個檔案）。
- SSH 金鑰預設是 `~/.ssh/id_ed25519`，`VAST_SSH_KEY` 可以換。每台機器建立後，程式會把它的公鑰掛上去：只靠帳號上登記的金鑰（SkyPilot 產生的 RSA 金鑰）連線會被拒絕。
- task 的 secrets 依序從 shell、repository 根目錄的 `.env`、`~/.netrc`（只用於 `WANDB_API_KEY`）取值。

## 用法

```bash
uv run python cloud/vast/vast.py offers --gpus <GPU> ...   # 符合條件的機器
uv run python cloud/vast/vast.py launch --gpus <GPU> ... --max-hours <H> --commit <sha> \
  --env DATASET=... --env TRAIN_ARGS="..."       # 只印出會租的機器，腳本寫到 outputs/vast/preview_*
uv run python cloud/vast/vast.py launch <同樣的參數> --yes             # 租機器並開始
uv run python cloud/vast/vast.py finish --repo <Hub 上的 model repo>     # 等跑完、確認權重，刪機器
uv run python cloud/vast/vast.py status | logs [N] | destroy
uv run python cloud/vast/vast.py exec '<指令>' < 輸入
uv run python cloud/vast/vast.py --state rec copy <目錄> --to train <目的目錄>
```

`--state NAME` 把機器的狀態存在 `outputs/vast/NAME.json`，錄製和訓練的機器可以同時存在。

- `--env` 和 `sky launch --env` 一樣覆蓋 task 的 `envs`，task 沒有的 key 會被拒絕。
- 程式碼是 `git archive` 指定的 commit，未 commit 的修改不會帶上去。沒給 `--commit` 就是 `HEAD`，工作樹有未 commit 的修改（包括 untracked 檔案）時會拒絕啟動。2026-10-23 以前的 commit 釘了一個 submodule，會依釘住的版本從本機的 checkout 一起打包（先 `git submodule update --init`）：`git archive` 會讓它是空的，`uv sync` 就會因為那些 commit 以 editable 路徑依賴它而失敗。之後的 commit 沒有 submodule。本機用 `fetch_so_arm.py` 抓好的手臂 mesh 不在 git 裡，會跟程式碼一起上傳，lab.yaml 的 setup 看到已是最新就不呼叫 GitHub API：共用 IP 的主機曾經把匿名額度用完。
- 機器條件：一張 `--gpus` 裡的 GPU。`--gpus` 沒有預設值，以免沒注意就租到 RTX PRO 6000，而且只收 `GPU_NAMES` 裡、照 vast.ai 拼法的名稱：有 RT core、24 GB 以上（pi0.5 訓練要 RTX PRO 6000 的 96 GB）。另外要資料中心、verified、可靠度 0.98 以上、driver 不舊於 task 的 `MIN_DRIVER` env（lab.yaml 是 580.95），沒有的話 580.65 以上、每小時 $2.1 以內，選最便宜的；主機的上架期限至少還有 `--max-hours` 再加 1 小時，因為上架期限一到，vast.ai 就會收回機器。image 是 `vastai/base-image:cuda-12.8.1-auto`，硬碟 220 GB。主機記憶體 64 GB；record job 則依 `RECORD_ARGS` 的 `--workers` 算，再多留兩成（`ram_floor`）：2026-10-30 stand_rack 3 個 worker 的峰值是 100 GB。`--ram` 可以另外指定。
- 租到機器的同時，本機會起一個看門狗，`--max-hours`（必填，沒有預設值）一到，不論狀況如何都**暫停**機器：GPU 釋放、只收硬碟費，還沒上傳的 checkpoint 或錄製資料都會留著。`--watchdog destroy` 改成刪除。2026-10-14 舊的預設（刪除）把一台已被餘額保護暫停、最後一個 checkpoint 還沒上傳的訓練機刪掉了。
- `finish` 在訓練成功、Hub 的 `main` 有權重之後才刪機器；訓練失敗時留著機器讓你看，看門狗仍會在時間到時暫停它。修好後 commit，用 `launch --resume --commit <新的 sha>` 在同一台機器重跑，模型和資料已經下載過，setup 只要幾秒。
- 機器也會自己暫停，不管本機怎麼了：跑完 `--self-stop-minutes` 分鐘後（預設 15，留時間把評估結果傳回本機；`community.sh` 對結果全推到 Hub 的 job 給 3 分鐘：2026-10-30 一台錄完的主機等了 45 分鐘才停，白付約 40 分鐘），或 `--max-hours` 一到（`self_stop.sh`，用 vast.ai 放在每台機器上的金鑰 `CONTAINER_API_KEY`，[文件](https://docs.vast.ai/guides/instances/docker-environment)）。log 在機器上的 `~/self_stop.log`；拿不到金鑰時會記下來，改由看門狗停機。
- 狀態、看門狗的 log、訓練 log 的結尾存在 `outputs/vast/`。

## community 主機

`--community` 拿掉資料中心和 verified 的條件。個人提供的主機價格約一半，但主機方看得到機器上的所有東西，所以不放任何金鑰：

- `--no-secret NAME` 不帶 task 的某個 secret。訓練 task 因此要設 `HUB_REPO=`（不上傳）、在 `TRAIN_ARGS` 加 `--trackio.enable=false`，並從公開的 checkpoint 開始。PaliGemma 的 tokenizer 雖然 gated，但 Hub 快取裡有就不需要 token：把 `~/.cache/huggingface/hub/models--google--paligemma-3b-pt-224`（5 MB）複製過去。
- 錄製分成兩個 job：`cloud/jobs/accept.yaml` 驗收 policy；`cloud/jobs/record.yaml` 不檢查有沒有驗收過，直接錄，錄完跑 `hover_dwell.py --check` 和 `src/data/check_dataset.py`，設了 `HUB_DATASET` 就上傳到 Hub，在新機器上重跑時從那裡接續；資料集的 `meta/recording.json` 必須顯示當初用的參數和影響資料的程式碼都相同，且用過的 seed 都在接下來的之前，才會接續。結束碼 4 到 9 見 `cloud/jobs/record.py` 的開頭。
- `copy` 把資料集從錄製機直接傳到訓練機（訓練機用 `--hold` 先不啟動），用這次臨時產生的 SSH 金鑰，傳完比對兩邊的檔案和大小。訓練 task 看到 `~/datasets/$DATASET` 已有資料集就不下載。
- 挑機器要算整趟的總價：有些主機下載每 GB 收 $0.016，基本 image、Isaac Lab 的套件加 Isaac Sim 的 wheel 約 50 GB（這是 job 還跑在私有 image 上時量的）。

### 推送 checkpoint：organization 的 token

訓練要把 checkpoint 推上 Hub，但帳號層級的 token 不能放到任何主機上。每個啟動器都把 `.env` 裡的 `HF_TOKEN_JOBS` 當成主機的 `HF_TOKEN`，這是一把只限定 `tc-huang-mahjong` organization 的 fine-grained token，啟動器也在租機器前用它開好 job 要寫的 repo（[jobs](../jobs/README_zh_hant.md#hub-repo-與-token)）：

```bash
uv run python cloud/vast/vast.py --state split launch --commit <sha> --community \
  --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-dph 1.4 --disk 300 \
  --max-hours 8 --env HUB_REPO=tc-huang-mahjong/<模型> --env BASE_REPO=lerobot/pi05_base \
  --env TRAIN_ARGS="--batch_size=12 ... --trackio.enable=false" --env ... --hold --yes
COPYFILE_DISABLE=1 tar -C ~/.cache/huggingface/hub -czf - models--google--paligemma-3b-pt-224 |
  uv run python cloud/vast/vast.py --state split exec \
    'mkdir -p ~/.cache/huggingface/hub && tar -xzf - -C ~/.cache/huggingface/hub'
uv run python cloud/vast/vast.py --state split launch --commit <sha> <同樣的參數> --resume
uv run python cloud/vast/vast.py --state split finish --repo tc-huang-mahjong/<模型>
```

- 第一個 checkpoint 上到 Hub 之後就確認一次：token 推不上去的話，之後的 checkpoint 全都推不上去。
- pi0.5 帶三張 224 影像（front_cam 分切）時，batch 16 在 96 GB 上 out-of-memory，batch 12 用到 91.7 GB。
- `--max-hours` 要涵蓋訓練加上傳；餘額不夠時，在本機另跑一個每 2 分鐘查餘額的迴圈，低於門檻就**暫停**（不是刪除）機器，硬碟和 checkpoint 都會留著。
- 不需在主機放 W&B 金鑰：訓練以本機 Trackio 記錄，每個 checkpoint 都附上目前的紀錄。

## 在 community 主機上跑 job

`cloud/vast/community.sh` 在不放任何金鑰的 community 主機上跑 `cloud/jobs` 的 job，或用 `CMD` 指定腳本跑 `lab.yaml`，並把結果拉回本機；yaml 後面的參數是它的 envs：

```bash
MACHINE=<machine id> GPUS=A40 cloud/vast/community.sh cloud/jobs/eval.yaml \
  REPO=tc-huang/pi05_mahjong_v1_tray07_twos_split_cont REV=step-030000 \
  NAME=pi05_split_cont_30k_vast
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/eval.yaml \
  REPO=<repo> REV=step-030000 N_ACTION_STEPS=5,10 TRACE=none NAME=<name>
MACHINE=<machine id> cloud/vast/community.sh cloud/jobs/lab.yaml \
  CMD="cloud/vast/ovphysx_gates.py <repo> <rev> twos 14 84 10 <name> --settle-steps 10"
```

- **task**：就是 yaml 本身，和其他 job 一樣跑在 `vast.py` 的公開基本 image 上；`cloud/jobs/setup_lab.sh` 會裝 Kit 需要、基本 image 沒有的系統函式庫，以及 NVIDIA 的 Vulkan、EGL 載入檔。yaml 的 secrets 全都不放上主機，`HF_TOKEN` 也是，除非 `HF_SECRET` 指定 `.env` 裡一把只能存取這次 repo 的 token。
- **tokenizer**：`TOKENIZER=1` 時（eval、dagger job 與 `lab.yaml` 預設如此），PaliGemma 的 tokenizer 從本機的 Hub 快取複製到主機的快取。
- **斷線**：評估在主機上背景執行，結束時寫 `~/DONE`。本機每分鐘用 ssh 看一次進度，連線斷了只是暫時看不到，評估照跑。2026-10-16 RunPod 上的評估就是因為本機連線斷掉、腳本誤判為結束而被關機。
- **收尾**：結束後把 `FETCH` 傳回本機，失敗會重試，比對檔案數相同才刪機器；eval、dagger job 與 `lab.yaml` 預設是 `outputs/eval/NAME`，accept、test job 是 `outputs/accept`、`outputs/test/NAME`，會自己推上 Hub 的 job 則不拉。看門狗在 `MAX_HOURS`（預設 3）後不論如何都會刪機器。
- **其他選項**：eval job 的 `SERVE_ARGS` 會傳給 `serve.py`（例如 `--action-ema 0.5`）；`EARLY_STOP="28 2"` 表示評估至少 28 回合結束時成功不超過 2 次就停；`KEEP=1` 留著機器；`ATTACH=1` 只接上已經在跑的機器。送上去的程式碼是 HEAD 的，所以有未 commit 的修改（包括 untracked 檔案）時會拒絕啟動。
- **時間與費用**（托盤模型的評估）：開機到開始評估約 15 到 25 分鐘（拉基本 image、裝 Isaac Lab）。84 回合在 RTX PRO 5000 上 20 分鐘、A40 上約 40 分鐘。結果主要是 trace，約 320 MB，傳回本機的速度看本機網路，這段時間機器還在計費。一次完整評估約 $0.6 到 $0.9。

## 挑主機

- **GPU**：Isaac Sim 渲染要有 RT core 的 GPU（A40、L40、RTX 4090、RTX 5090、RTX PRO 系列；A100、H100 不行），driver 580.95 以上（`cloud/jobs/setup_lab.sh` 會檢查）。
- **offer 編號會變**：有些主機的 offer 每分鐘換一個編號，`launch --offer` 會回「is gone」。用 machine id 找當下的 offer（`community.sh` 的 `MACHINE=`），找到馬上租。
- **開不成的主機**：GPU 掛不進容器（`failed to inject CDI devices`，機器停在 created），或 ssh 一直拒絕金鑰。看 `status_msg`，確定開不成就刪掉、換一台，不要等 `BOOT_MINUTES`。`launch` 會自己刪掉兩種：容器跑了 5 分鐘 ssh 還被拒（`SSH_MINUTES`），以及 10 分鐘都沒有狀態（`STATUS_MINUTES`）；2026-10-23 有三台 ssh 被拒 12 到 20 分鐘、一台 20 分鐘沒有狀態，開得起來的都在 1 分鐘內連上。
- **餘額**：vast.ai 的餘額用完時會停掉帳號的所有機器。`launch` 會拒絕 `--max-hours` 內的費用超過剩餘餘額的 offer。
- **環境數**：`ENVS` 決定一次同時跑幾個環境（評估、DAgger 收集都是），要是 7 的倍數（每種牌一樣多），回合數要是它的倍數。實測：

  | GPU（顯示記憶體）                        | 環境數 | 顯示記憶體 | 每秒步數   | 每分鐘完成的回合 |
  | ---------------------------------------- | ------ | ---------- | ---------- | ---------------- |
  | RTX PRO 6000 WS（96 GB）                 | 14     | 30.3 GB    | 3.7        | 約 3.5           |
  | RTX PRO 6000 WS（96 GB）                 | 28     | 37.8 GB    | 2.5        | 約 5.1           |
  | A40、RTX 6000 Ada、RTX PRO 5000（48 GB） | 14     | 未量       | 1.5 到 3.2 | 約 1.6 到 3.5    |

  RTX PRO 6000 那台的 CPU 是 24 核心的 Core Ultra 9 285K。28 個環境比 14 個多用約 7.5 GB（每個環境約 0.54 GB，其餘約 22 GB 是 pi0.5 和 Isaac Sim），96 GB 以記憶體算可以放到 100 個以上，但沒試過。GPU 利用率在兩種環境數下都在 1% 到 100% 間跳動：模擬、渲染、推論一步接一步，瓶頸在 CPU 和這個流程，環境數加倍只快約 1.45 倍。**但 28 個環境不穩**：跑到第 6 輪（約 140 回合、25 分鐘）Isaac Sim 的 Kit 當掉（crash reporter 寫下 CUDA dump），lerobot-eval 隨之結束；14 個環境在 A40、RTX 6000 Ada、RTX PRO 5000、RTX PRO 6000 上都跑完過。長時間收集用 14 個。2026-10-17 DAgger 收集時量的。

- **CPU 配額比容器看到的核心少**：有些主機讓容器看到整台機器的核心，卻只給其中幾個的配額。OpenMP 依看到的核心數開 thread pool，閒著的 thread 空轉吃掉配額，真正在做事的 thread 只分到一小部分。比對 `nproc` 和 `/sys/fs/cgroup/cpu/cpu.cfs_quota_us` 除以 `cpu.cfs_period_us`，看 `cpu.stat` 的 `nr_throttled` 是否跟著 `nr_periods` 一起增加。2026-10-23 在 RTX 4090 主機（荷蘭，AMD EPYC 7742）錄 StandRack7TwosFaces 時遇到：看到 255 核、配額 30.6 核，每個錄製 process 625 個 thread，容器每個週期都被 throttle，每個 process 的 main thread 只拿到約四分之一個核心。一批 25 回合花了約 1 小時 55 分（StandRack1RedFaces 約 23 分）：Kit 啟動 425 到 476 s（原本 16 到 22），規劃 2,170 到 2,683 s（884 到 1,018），stepping 3,972 到 4,067 s（277 到 392）。加上 `--env OMP_NUM_THREADS=4` 後每個 process 降到 362 個 thread，不再被 throttle，main thread 拿到整個核心，之後的批次和 StandRack1RedFaces 一樣快：規劃 856 到 958 s，stepping 293 到 316 s。不開相機的驗收速度不受影響，一樣 76 分鐘。`launch` 在 ssh 連上後會印出看到的核心數與配額，`cloud/jobs/run_lab.sh` 預設 `OMP_NUM_THREADS=4`。
- **網路**：要上傳程式碼、下載模型與 Isaac Sim，主機下載太慢（例如約 5 MB/s）就換一台；本機上傳若只有約 1 MB/s，程式碼上傳就要幾分鐘。

## 時間與費用

下面是 2026 年 10 月在 community 主機上的紀錄，價格隨主機不同；`vast.py launch` 租之前會印出 `--max-hours` 的費用上限，不加 `--yes` 只預覽、不計費。

| Job  | 規模                                              | 時間                                                                                | 費用                                                               |
| ---- | ------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 驗收 | StandRack，預設的 128 個回合（`isaacsim_physx`）  | 約 76 分鐘                                                                          | 沒有單獨記錄；其他任務也沒有量過                                   |
| 錄製 | 1,000 個回合（RTX 4090，3 個 worker × 16 個環境） | Reach 約 0.4 小時、托盤 0.7、Rack 0.8、Stand 2.3、StandRack 3.2                     | 主機 $0.74 每小時，約 $0.3、0.5、0.6、1.7、2.4（由量測的速度推算） |
| 訓練 | pi0.5，30K 步（RTX PRO 6000，96 GB）              | 約 6 小時                                                                           | 約 $9                                                              |
| 評估 | 托盤 84 個回合                                    | 開機到第一個回合 15 到 25 分鐘，84 回合在 RTX PRO 5000 上 20 分鐘、A40 上約 40 分鐘 | $0.6 到 $0.9                                                       |

錄製的速度見[量測](../../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)，訓練見[托盤 pi0.5 的紀錄](../../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)，評估見下面「在 community 主機上跑 job」。`ovphysx` 不裝 Isaac Sim，setup 約 1 分鐘；`isaacsim_physx` 要多下載 Isaac Sim，開機慢很多。

## 紀錄

2026-10-16：pi0.5 帶 front_cam 分切從 `pi05_base` 訓練 3 萬步，community RTX PRO 6000（南韓），$1.399/小時，batch 12，每秒 1.47 步，5 小時 57 分約 $8.9，checkpoint 用只能寫該 repo 的 token 推上 Hub；之前三台開不成或太慢的機器約 $1.4。同一天在 community 主機上評估三次：RTX PRO 5000（加拿大）約 $0.83（含兩次修正重跑）、A40（英國）約 $0.93（含一次中途停掉）。見 [front_cam 分切，在 vast 上從 base 訓練 30K](../../experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)。

2026-10-13：pi0.5 加 state 雜訊的訓練，RTX PRO 6000 Server（德州），$1.736/小時加硬碟 $0.08/小時，5,000 步 55 分鐘，連開機和兩次問題約 $2.7。見 [pi0.5 DART 接著訓練](../../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)。

## 舊腳本：`archive/cloud/vast/legacy/`

已由 [`cloud/jobs`](../jobs/README_zh_hant.md) 的 job 與 `cloud/vast/community.sh` 取代的腳本，留著是為了它們記下的內容，以及引用它們的實驗紀錄，現在放在 `archive/cloud/vast/legacy/`。不要在那裡執行：裡面的路徑仍指向 `cloud/vast/`。要照紀錄重現時，checkout 它還在 `cloud/vast/` 的最後一個 commit：下表前六支是 `784997e`，後四支是 `d81b444`。

| 腳本                 | 原本做什麼                                               | 由誰取代                                                        |
| -------------------- | -------------------------------------------------------- | --------------------------------------------------------------- |
| `record_tray.sh`     | 在 vast.ai 上驗收、錄製、檢查並上傳                      | `cloud/jobs/accept.yaml`，再來是 `cloud/jobs/record.yaml`       |
| `eval_tray.sh`       | 在 community 主機上跑主機腳本並把結果拉回本機            | `cloud/vast/community.sh`，可跑任何 job 或 `lab.yaml` 的 `CMD`  |
| `eval_tray.py`       | 評估 Hub 上的托盤模型                                    | `cloud/jobs/eval.yaml`，任何 task 都可                          |
| `accept_tray.py`     | 托盤 policy 兩種設定的驗收                               | `cloud/jobs/accept.yaml`，一次一種設定                          |
| `accept_rack.py`     | 立牌與牌架 policy 的驗收，可追蹤或重跑                   | `cloud/jobs/accept.yaml` 加 `ACCEPT_ARGS`，要跑幾次就跑幾次     |
| `dagger_tray.py`     | 托盤 task 的模擬 DAgger                                  | `cloud/jobs/dagger.yaml`                                        |
| `eval_tray_many.py`  | 在一台主機上評估多個托盤模型                             | `cloud/jobs/eval.yaml` 加 `REPO=a@rev,b@rev` 與 `TRACE=first`   |
| `eval_tray_sweep.py` | 以多組 `n_action_steps` 評估同一個托盤模型               | `cloud/jobs/eval.yaml` 加 `N_ACTION_STEPS=5,10` 與 `TRACE=none` |
| `validate_tray.py`   | 某次托盤錄製前的檢查：開啟所有選項的驗收，再評估三個模型 | 先跑 accept job、再跑 eval job，見下                            |
| `merge_datasets.py`  | 在訓練主機上合併錄製資料與其他資料集                     | 還沒有替代：從 `d81b444` 執行                                   |

它們累積的經驗都帶進了 job：OpenMP 依看到的核心數開執行緒池（`run_lab.sh`）、過濾 PhysX 的警告、驗收 128 回合至少 125 次成功且不推牌、各 `run_*` 工具接受的參數、從 Hub 接續錄製與失敗時先上傳已錄好的部分（`record.py`）、權重不留在 page cache 與 ACT 沒有 `compile_model`（`policy_checkpoint.py`、`eval.py`）、DAgger 的 seed 和錄製分開；`community.sh` 則保留了依 machine 租用（主機會重新編 offer 號碼）、從本機快取帶 gated 的 tokenizer、輪詢 `DONE`、複製失敗重試並比對檔案數。另外兩點寫進了說明：舊驗收腳本的 `EPISODES` 是平均分給各 env 的總數，accept job 的則是每個 env 的；StandRack 的驗收約需 76 分鐘。

後四支保留下來的經驗：`eval_tray_many.py` 只留每批 trace 的第一幀相機畫面（reset 後殘留的牌會在這裡出現），`eval_tray_sweep.py` 則一幀都不留，讓結果幾分鐘就能傳回本機，也就是 eval job 的 `TRACE=first` 與 `TRACE=none`。`validate_tray.py` 用下一次錄製可能開啟的所有選項驗收：起始靜止 10 步（record.py 的 `--skip-frames`）、手臂底座最多移 5 mm、3°，`front_cam` 5 mm、1°，托盤 5 mm、3°，並保留 front_cam 的畫面檢查；接著以 `--settle-steps 10` 評估模型的前幾個回合。改用 job 時，先以這些 `RECORD_ARGS`（`--start-still --skip-frames 10 --arm-shift-mm 5 --arm-turn-deg 3 --cam-shift-mm 5 --cam-turn-deg 1 --tray-shift-mm 5 --tray-turn-deg 3`，front_cam 移動時 accept job 會自己保留畫面）跑 accept job，再以 `SERVE_ARGS="--settle-steps 10" TRACE=first` 跑 eval job。`merge_datasets.py` 把錄製資料（不在 `~/datasets` 時從 Hub 的指定 revision 下載）和主機上的資料夾依序合併到 `~/datasets/OUT`，訓練 job 看到它就不再下載；同一個資料夾列兩次就合併兩次，訓練取樣時權重加倍；合併後比對回合數與幀數是否等於各部分的總和。它用的是 LeRobot 的 `aggregate_datasets`。
