# skypilot

[English](README.md) | 繁體中文

> **已凍結。** `launch.sh` 和這裡的 task 最後一次在實機上跑是 2026-10-13（RunPod RTX PRO 6000 上的 pi0.5 訓練，[分位數統計](../../../experiments/mahjong/v1_lerobot_quantile_stats_zh_hant.md)）；現在 job 都在 [vast](../../../cloud/vast/README_zh_hant.md) 上跑，之後這裡的修改只跑過離線測試。task yaml 的格式仍然維護：`vast.py` 執行的 `cloud/jobs` 和 `isaaclab/lab.yaml` 都用這個格式。這裡不再加功能；要再用它啟動前，先跑一次 `cloud/jobs/test.yaml`，並把日期記在這裡。

麻將專案在雲端 GPU 上用的 SkyPilot task，在 repo 根目錄用這個 uv 專案裡的 SkyPilot CLI 啟動。一次性設定見[一次性設定](#一次性設定)。訓練 task 用 `cloud/skypilot/launch.sh` 啟動：它只傳 task 在 `secrets:` 下要求的 key（值為 `null` 的那些），每個依序從 shell 的環境變數、`.env`（見[一次性設定](#一次性設定)）、`~/.netrc`（只用於 `WANDB_API_KEY`，`uv run wandb login` 會寫入）取值，再以 `--secret` 逐一傳入。不要用 `--secret-file .env`：它會傳出 `.env` 的每個 key。`launch.sh` 也會擋下要從本機經 `file_mounts` 上傳超過 200 MB（`LAUNCH_MAX_UPLOAD_MB`）的 task：從家用網路上傳 0.9 GB 的資料集就要 45 分鐘以上，這段時間叢集一直計費。資料先推到 Hugging Face Hub，讓 task 在雲端下載；確定要上傳時加 `ALLOW_UPLOAD=1`。workdir 同步的是 `git archive` 取出的 HEAD 檔案，不是整個 checkout，所以上傳哪些檔案不再由 `.skyignore` 決定；working tree 有未 commit 的修改（包括 untracked 檔案）時會拒絕啟動，並把 HEAD 的 SHA 以 `GIT_COMMIT` 傳給 task。叢集閒置後會自動關閉。

目前只有 RunPod 能用。Vast 無法搭配 SkyPilot 0.13 使用，2026-10-12 還租到比 task 要求大得多的機器，所以所有 task 都不再列 Vast；見 [isaac](https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/isaac/README_zh_hant.md#限制)。訓練 task 可以不經 SkyPilot，在 vast.ai 上照原樣執行，見 [vast](../../../cloud/vast/README_zh_hant.md)。courses 也會用到的 task，例如 Isaac Lab image 內附的 Isaac Lab 2.3.2，放在 [skypilot](https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/README_zh_hant.md)。

## 一次性設定

```sh
uv sync
source .venv/bin/activate
sky check runpod
brew install --cask tigervnc-viewer   # only for the Isaac Lab GUI
uv run pytest                         # run the unit tests before launching
```

- `ACCEPT_EULA=Y` 表示接受 NVIDIA Isaac Sim 授權，沒設定時 Isaac Lab 的 setup 會直接失敗。
- 叢集閒置後自動刪除，上面的檔案也一起消失；開著的 SSH 連線（包含 VNC tunnel）算是使用中。
- SkyPilot 會把 secret 以明文寫進 pod 上的 setup script（`/tmp/sky_setup_*`），不要把這個檔案印出來或分享出去。

## 訓練與開發機

這些 task 把這個資料夾當成 workdir 同步過去，在一般 VM 上執行 `uv sync`。

| Task                         | 執行內容                                                                    | RunPod GPU                           | 每小時上限 | 閒置關機 | `.env`                      | 指南                                        |
| ---------------------------- | --------------------------------------------------------------------------- | ------------------------------------ | ---------- | -------- | --------------------------- | ------------------------------------------- |
| `cloud/jobs/train_act.yaml`  | 在 Hub 資料集 `DATASET_REPO` 上跑 `scripts/train_lerobot.sh act`            | RTX PRO 4500                         | $1.00      | 5 分鐘   | `HF_TOKEN`                  | [訓練 ACT 或 PI0](#訓練-lerobot-act-或-pi0) |
| `train_pi0.yaml`             | 在 Hub 資料集 `DATASET_REPO` 上跑 `scripts/train_lerobot.sh pi0`            | 48 GB：RTX A6000、RTX 6000 Ada、L40S | $1.50      | 5 分鐘   | `WANDB_API_KEY`、`HF_TOKEN` | [訓練 ACT 或 PI0](#訓練-lerobot-act-或-pi0) |
| `cloud/jobs/train_pi05.yaml` | 在 Hub 資料集 `DATASET_REPO` 上跑 `scripts/train_lerobot.sh pi05`，推到 Hub | 96 GB：RTX PRO 6000                  | $2.50      | 10 分鐘  | `HF_TOKEN`                  | [訓練 pi0.5](#訓練-pi05)                    |
| `dev.yaml`                   | 什麼都不跑；用 `sky exec dev` 或 `ssh dev` 操作                             | RTX PRO 4500                         | $1.00      | 30 分鐘  | 無                          | [dev 叢集](#dev-叢集)                       |

### 訓練 LeRobot ACT 或 PI0

`scripts/train_lerobot.sh` 會在 `DATASET_ROOT` 指定的本機 LeRobot dataset 上執行 `lerobot-train`；沒有設定時會直接停止。policy 名稱後面的 flag 會覆蓋 script 裡的預設值。checkpoint 會存到 `outputs/lerobot/<job name>/checkpoints/`。

```sh
export DATASET_ROOT=dataset/mahjong_v1/reach07_twos
scripts/train_lerobot.sh act
scripts/train_lerobot.sh act --steps=2 --batch_size=2 --num_workers=0  # smoke test
scripts/train_lerobot.sh pi0 --trackio.enable=true
```

本機執行時加上 `--trackio.enable=true` 會把紀錄存到 `outputs/lerobot/<job name>/trackio/`。

PI0 會 fine-tune `lerobot/pi0_base`（下載 14 GB，Gemma 授權），並從需要申請存取的 `google/paligemma-3b-pt-224` 載入 tokenizer：請在 Hugging Face 上接受該授權，並設定 `HF_TOKEN`。預設設定需要 48 GB 的 GPU；用 24 GB 的 GPU 時，請加上 `--policy.train_expert_only=true` 或調低 `--batch_size`。

> [!NOTE]
> PI0 的預設設定能通過 `lerobot-train` 的參數解析，但還沒真正訓練過，batch 32 能放進 48 GB 也只是估計。正式訓練前，請先跑一次 `--steps=500` 之類的短訓練。

從最後一個 checkpoint 接續訓練：

```sh
uv run lerobot-train --resume=true \
  --config_path=outputs/lerobot/<job name>/checkpoints/last/pretrained_model/train_config.json
```

在雲端 GPU 上，pod 會把 Hub 資料集 `DATASET_REPO` 下載到 `~/datasets/$DATASET`，兩者沒給 setup 就會停止；只在本機的資料集要先用 `src/data/push_to_hub.py` 推上 Hub。`train_act.yaml` 只需要 `HF_TOKEN`，也就是 organization 的 token（[jobs](../../../cloud/jobs/README_zh_hant.md#hub-repo-與-token)）：它以 Trackio 記錄，每個 `HUB_REPO` 的 checkpoint 都附上目前的紀錄，最後一個的 `training_state` 也推到 `main` 的 `training_state/`。`train_pi0.yaml` 還需要 `WANDB_API_KEY`，最後一個 checkpoint 和 Trackio 紀錄會以 artifact `lerobot/<job name>` 上傳到 W&B。額外的 flag 透過 `TRAIN_ARGS` 傳入。v1 的 ACT 訓練紀錄見 [experiments/mahjong](../../../experiments/mahjong/v1_act_tray01_red_zh_hant.md)。

```sh
cloud/skypilot/launch.sh -r cloud/jobs/train_act.yaml \
  --env DATASET=tray01_red --env DATASET_REPO=tc-huang/mahjong_v1_tray01_red
cloud/skypilot/launch.sh --env TRAIN_ARGS="--steps=10000" -r cloud/skypilot/train_pi0.yaml \
  --env DATASET=tray01_red --env DATASET_REPO=tc-huang/mahjong_v1_tray01_red
```

叢集閒置後會自動關閉，所以對 `train_pi0.yaml` 來說，wandb artifact 是雲端 checkpoint 唯一的副本。用 run log 裡印出的 job name（也就是 wandb 的 run name）下載它，再像本機 checkpoint 一樣載入：

```sh
uv run wandb artifact get --root outputs/lerobot/<job name>/pretrained_model \
  <wandb entity>/lerobot/<job name>:latest
```

### 訓練 pi0.5

`cloud/jobs/train_pi05.yaml` 從 `lerobot/pi05_base` 微調 pi0.5：凍結視覺編碼器，語言模型與 action expert 以 fp32 訓練，開 compile；batch 16、12,000 步，每 4,000 步存一次。`setup` 從 Hub 下載 `pi05_base`（`BASE_REPO`、`BASE_REVISION` 可改成另一次訓練推上去的 checkpoint，從那裡接著練）與資料集 `DATASET_REPO`，兩者都在 15 分鐘內下載不完就讓 setup 失敗；接著修改 `policy_preprocessor.json`，每個 checkpoint 都帶著它，所以訓練、評估與 probe 的前處理一致；`CROP_SIDE_CAM=1` 會加上把 `side_cam` 裁到墊子的步驟，只用於有 `side_cam` 的 v0 資料集。`DATASET` 與 `DATASET_REPO` 一定要給。每個 checkpoint 的 `pretrained_model` 存好後就推到 `HUB_REPO` 的私有 repo（branch `step-<步數>`，最後一個也放在 `main`）；`HUB_REPO` 留空就不推。設定的理由、速度與費用見 [experiments/mahjong](../../../experiments/mahjong/v0_eval_reach_random_1k_zh_hant.md#2026-10-05pi05-跑-reachrandom1000-回合)，評估見 [pi0.5 的完整流程](../../../experiments/mahjong/v0_pipeline_zh_hant.md#23-pi05-的完整流程)。

```sh
cloud/skypilot/launch.sh -c pi05-tray -i 10 --down cloud/jobs/train_pi05.yaml \
  --env DATASET=mahjong_v1_tray07_twos \
  --env DATASET_REPO=tc-huang/mahjong_v1_tray07_twos \
  --env AMP=bf16 --env HUB_REPO=tc-huang/<model repo>
```

叢集用 RTX PRO 6000（96 GB）：fp32 的權重、梯度與 AdamW 狀態約 55 GB，batch 16 的峰值 72 GB。12,000 步約 4.6 小時，約 $10。

### dev 叢集

`cloud/skypilot/dev.yaml` 會開一台 GPU 機器、同步 repository 並執行 `uv sync`，除此之外什麼都不跑。閒置 30 分鐘後會自動關閉；開著的 SSH session 算是有在使用。

```sh
sky launch -c dev cloud/skypilot/dev.yaml
sky exec dev -- uv run python path/to/your_script.py
```

每次 `sky exec` 都會先重新同步 working tree。同步永遠不會刪除遠端的檔案，所以過時的輸出要自己手動刪。其他常用指令：

```sh
ssh dev           # interactive shell; the code is in ~/sky_workdir
sky status        # list clusters
sky down dev      # tear down now
```

## VLABench 評測（作者的流程）

`vlabench_eval.yaml` 照官方 VLABench checkpoint 的 model card 評測：用作者 openpi fork 的 policy server，以及它的 `examples/vlabench/eval.py`，在 VLABench 評測 track 的固定 episode 上跑。它不用這個 uv 專案；`setup` 依 task 裡固定的 commit，建立 fork 自己的 uv 環境和評測端的 Python 3.10 環境。預設評測 `VLABench/pi05-primitive-10task` 的五格麻將任務（track 1、2、4、6 的 `select_mahjong`，track 3 的 `select_unique_type_mahjong`），每格 50 回合。不需要任何 secret。

```sh
# set up, then a 2-episode smoke run of one cell
cloud/skypilot/launch.sh -c vlabench -i 15 --down cloud/skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# every cell, 50 episodes each; skips setup
sky exec vlabench cloud/skypilot/vlabench_eval.yaml
rsync -a vlabench:sky_workdir/outputs/vlabench/ outputs/vlabench/
sky down vlabench
```

每次執行寫到 `outputs/vlabench/<checkpoint>_<UTC 時間>/`：`run.json`（固定的版本、GPU 和 MuJoCo 的算圖方式）、server 與每格的 log、VLABench 每個 track 和 task 的 `metrics.json` 與 `detail_info.json`、每回合一支影片，以及 `summary.md`。`summary.md` 列出每格的成功數、實際計入的回合數和 Wilson 區間。VLABench 會把 crash 的回合從成功率裡拿掉，所以一格計入的回合可能少於 50。

作者的說明照做跑不起來的地方，task 有偏離，各處都在註解裡寫明：不拉 fork 的 submodule；評測端沒鎖版本的套件，解析到 2025-11-11（checkpoint 發布那天）為止；PyOpenGL 維持 3.1.7；第一回合之前先送一次請求讓 server 暖機。任何一格的 `eval.py` 失敗，job 就算失敗。主機上的 MuJoCo 不能用 EGL 算圖時（作者用的是 EGL），`setup` 會中止；加 `--env ALLOW_OSMESA=1` 則改用 CPU 算圖。VLABench 的資產只能經 `gdown` 從 Google Drive 下載，檔案被下載太多次時 Google Drive 會拒絕，晚點重新 launch 即可。目前跑過的結果記錄在 [experiments/vlabench](../../../experiments/vlabench/README_zh_hant.md)。

設定 `LEROBOT_POLICY`（與 `LEROBOT_REVISION`）可以用同一套 `eval.py` 與 episode 評估 Hub 上的 LeRobot checkpoint：`src/vlabench/openpi_server.py` 以 fork 的 websocket 協定服務它，所以成功率能和官方 checkpoint 直接比。PaliGemma 的 tokenizer 是 gated repo，要另外傳 `--secret HF_TOKEN`。50 GB 記憶體的 pod 上一次跑 3 格（`--env PARALLEL=3`）。

```sh
HF_TOKEN=... cloud/skypilot/launch.sh -c vlabench -i 15 --down \
  cloud/skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=<commit> --env PARALLEL=3
```

### 用 VLABench 的資料訓練 pi0.5

`vlabench_train.yaml` 和 `train_pi05.yaml` 一樣訓練 pi0.5，但改用 VLABench 官方微調資料集裡指令含有 `VLABENCH_TASK` 的回合，並盡量照作者 openpi 的 `pi05_ft_vlabench_primitive` 設定訓練。`setup` 用 `scripts/vlabench/finetune_dataset.py` 建資料集：只下載那些回合的影片、改成 LeRobot 的 feature 名稱、修正資料集 episode 表裡錯誤的 frame 範圍，並換上 `VLABench/pi05-primitive-10task` 的 normalization stats。preprocessor 的 prompt 不放 state，影像照 openpi 的方式增強（`src/models/openpi_processors.py`）；訓練預測 10 步的 chunk，action 相對於 state（gripper 維持絕對值），weight decay 與學習率曲線的形狀都照 openpi。batch 16 跑 5,800 步，看到的麻將樣本數和作者在十個任務上跑 30,000 步、batch 32 相同。這樣訓練出的 checkpoint 要把 `src/` 加進 `PYTHONPATH` 才載得入。

```sh
cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/<model repo>
```

## Isaac Sim 與 Isaac Lab（RunPod）

這些 task 只在 RunPod 上執行，需要 `--env ACCEPT_EULA=Y` 接受 Isaac Sim 授權。NVIDIA driver 太舊或主機沒有掛載 NVIDIA 圖形函式庫時，`setup` 會直接中止。`lab.sh` 和其他 RunPod launcher 一樣已經凍結：它不再跑在 NVIDIA image 的私有複本上，vast.ai 的 job 也一樣，也沒有在 RunPod 的預設 image 上檢查過。

| Task                | 執行內容                                                           | RunPod GPU                         | 每小時上限 | 閒置關機 | 指南                                                       |
| ------------------- | ------------------------------------------------------------------ | ---------------------------------- | ---------- | -------- | ---------------------------------------------------------- |
| `isaaclab/lab.yaml` | 透過 `lab.sh` 在 Isaac Lab `v3.0.0` 上跑這個 repository 的麻將任務 | A40、RTX A6000、RTX 6000 Ada、L40S | $1.00      | 20 分鐘  | [src/mahjong_lab](../../../src/mahjong_lab/README_zh_hant.md) |

`isaaclab/` 把 Isaac Lab 安裝在和 `docker/Dockerfile` 相同的 commit，所以麻將任務在 CPU 上和這裡的行為一致。NVIDIA image 內附的 Isaac Lab 2.3.2 則透過 [skypilot/isaac](https://github.com/tc-huang/isaac-lab-notes/blob/main/skypilot/isaac/README_zh_hant.md) 執行。

v0 的回放算圖 `render_replay.yaml` 已封存在 [archive/v0/cloud/skypilot](../../v0/cloud/skypilot/render_replay.yaml)。

`isaaclab/lab.sh gui` 在 `lab.yaml` 開好的 VNC 畫面上跑 SkyPilot job，共用 task 的 `skypilot/isaac/gui.sh` 也是同樣的做法。

### Isaac Lab 叢集

開機，安裝 `v3.0.0` 的 Isaac Lab 與 Isaac Sim。`CMD=-V` 讓 launch 只印出 Python 版本，不跑 `lab.yaml` 預設的 `CMD`：

```sh
sky launch -c isaaclab --env ACCEPT_EULA=Y --env CMD=-V cloud/skypilot/isaaclab/lab.yaml
```

在 pod 上用 Isaac Lab 的 uv 專案執行 Python。整段指令要加引號；python 要寫絕對路徑，`~` 會在本機就被展開：

```sh
sky exec isaaclab "/root/IsaacLab/.venv/bin/python -c 'print(\"hello world\")'"
```

這種寫法不會同步 working tree。要跑 repository 裡的程式，改用 yaml，`sky exec` 會先同步，再在同步過去的這個資料夾以 `PYTHONPATH=src` 執行 `python $CMD`；把路徑換成你的 script：

```sh
sky exec isaaclab --env ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py"
```

連線進去；這個資料夾在 `~/sky_workdir`，Isaac Lab 在 `~/IsaacLab`：

```sh
ssh isaaclab
```

停止。`sky launch` 和 `sky exec` 按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行：

```sh
sky queue isaaclab      # list jobs
sky cancel isaaclab -a  # cancel all jobs, keep the pod
sky down isaaclab       # delete the pod and stop billing
sky status              # confirm nothing is left running
```

沒有 job 也沒有 SSH 連線 20 分鐘後，pod 會自動刪除。`lab.sh` 把常用的操作包成子指令（`up`、`run`、`viser`、`gui`、`vnc`、`pull`、`push`、`down`），用法見 [`isaaclab/lab.sh`](isaaclab/lab.sh) 開頭的註解。

### VNC 畫面

RunPod 不支援 UDP，Isaac Sim 的 WebRTC 串流不能用，所以改用只聽 localhost 的 VNC，透過 SSH tunnel 連線，不對外開 port。

`lab.yaml` 的 setup 已在 pod 上開好顯示器 `:1`，並產生隨機的 VNC 密碼。以下都在 Mac 上執行，不用登入 pod，也不用輸入密碼。

帶 `DISPLAY=:1` 執行，Isaac Sim 視窗就會開在 VNC 顯示器上：

```sh
sky exec isaaclab --env ACCEPT_EULA=Y --env DISPLAY=:1 cloud/skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py --viz kit"
```

`cloud/skypilot/isaaclab/lab.sh gui <python 參數>` 是同一件事的簡寫。Kit 視窗會以顯示器的大小啟動。pod 上第一次啟動 Kit 要先編譯 shader，約 3 到 4 分鐘後畫面才會出現，之後約 20 秒。按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行。

開背景 tunnel，取回密碼檔交給 TigerVNC。Tight 加 JPEG 編碼比 macOS 內建的螢幕共享省頻寬許多；仍然卡頓時把 `-QualityLevel` 降到 3：

```sh
ssh -fN -o ExitOnForwardFailure=yes -L 127.0.0.1:5901:localhost:5901 isaaclab
passwd_file=$(mktemp) && ssh isaaclab cat .vnc/passwd >"$passwd_file"
/Applications/TigerVNC.app/Contents/MacOS/vncviewer -AutoSelect=0 -PreferredEncoding=Tight \
  -QualityLevel=5 -CompressLevel=6 -RemoteResize=0 -passwd "$passwd_file" localhost:5901
rm -f "$passwd_file"
```

用完關掉 tunnel；tunnel 開著時 pod 不會自動刪除：

```sh
pkill -f 'ssh -fN .*5901:localhost:5901'
```

## RunPod community cloud

> **已凍結。** `runpod.py` 最後一次在實機上跑是 2026-10-14；之後的修改，包括組織的 token（2026-10-29）和 15 分鐘自動停機，只跑過 `tests/test_runpod.py`。它用到的 `vast.py` 程式被改壞時，這些測試也會失敗。這裡不再加功能；要再用它租機器前，先跑一個短的 job，例如 `cloud/jobs/test.yaml`，並把日期記在這裡。

在 RunPod 的 community cloud 跑 SkyPilot 的訓練 task，不經 SkyPilot：SkyPilot 的 RunPod 清單只有 secure cloud。`runpod.py` 用 RunPod 的 GraphQL API 租 pod，task yaml 的 `envs`、`setup`、`run` 照 [vast](../../../cloud/vast/README_zh_hant.md) 的 `vast.py` 的做法執行，所以訓練流程和 SkyPilot 上的相同。

### runpod.py 的設定

- RunPod 的 API key 放在 `~/.runpod/config.toml`（`runpodctl config` 會寫在這裡）。
- SSH 金鑰和 vast 相同：`~/.ssh/id_ed25519`，或 `VAST_SSH_KEY`。公鑰以 `PUBLIC_KEY` 傳給 pod。
- task 的 secrets 和 vast 的取法相同，`HF_TOKEN` 是 organization 的 token `HF_TOKEN_JOBS`，租 pod 前也用它開好 job 要寫的 repo（[jobs](../../../cloud/jobs/README_zh_hant.md#hub-repo-與-token)）。community 的主機由個人經營：其他 secrets 用 `--no-secret` 不帶上去。

### runpod.py 的用法

```bash
uv run python cloud/runpod/runpod.py offers      # 90 GB 以上的 GPU 和價格
uv run python cloud/runpod/runpod.py --state NAME launch --commit <sha> \
  --env DATASET_REPO=... --env HUB_REPO=tc-huang-mahjong/...    # 腳本寫到 outputs/runpod/preview_*
uv run python cloud/runpod/runpod.py --state NAME launch ... --yes   # 租機器並開始
uv run python cloud/runpod/runpod.py --state NAME status | stop | terminate
uv run python cloud/runpod/runpod.py --state NAME exec '<指令>' < input
```

- 一張 RTX PRO 6000 Blackwell Server Edition，community cloud，映像檔 `runpod/base:0.7.0-cuda1281-ubuntu2404`，容器硬碟 40 GB，volume 250 GB 掛在 `/workspace`。2026-10-14 每小時 $1.69 加硬碟，合計 $1.73，pi0.5 每秒 1.59 步。
- pod 暫停時會清空容器硬碟、保留 volume，所以工作都放在 volume：`~/sky_workdir`、`~/datasets`、`~/pi05_base`、`~/.cache` 都連到 `/workspace`。訓練 log 是 `~/sky_workdir/train.log`；跑完把結束碼寫進 `~/sky_workdir/DONE`。
- `--hold` 只上傳、不開始；`launch --resume` 開始，或在修正 commit 後於同一台 pod 重跑。

### 暫停與刪除 pod

這裡沒有任何東西會刪除 pod：結果逐檔核對、確定存在別處後，才手動 `terminate`。會暫停 pod（保留 volume）的有兩個：

- 本機的看門狗：`--max-hours`（預設 4.5）到了就暫停。
- pod 自己停機，以免本機斷線：`~/sky_workdir/self_stop.sh` 在 `DONE` 後 15 分鐘，或 `--max-hours` 到了，用 RunPod 放進每台 pod 環境變數的 key 暫停它。2026-10-14 這把 key 透過 GraphQL API 讀得到自己這台 pod，用它跑 `runpodctl get pod` 則被拒；它的 `podStop` 還沒在真的 pod 上跑過，所以本機的看門狗照樣保留。log 是 `~/sky_workdir/self_stop.log`。
