# skypilot

[English](README.md) | 繁體中文

雲端 GPU 用的 SkyPilot task，在 repository 根目錄用 repository 的 uv 專案裡的 SkyPilot CLI 啟動。一次性設定見[一次性設定](#一次性設定)。訓練 task 用 `skypilot/launch.sh` 啟動：它只傳 task 在 `secrets:` 下要求的 key（值為 `null` 的那些），每個依序從 shell 的環境變數、repository 根目錄的 `.env`、`~/.netrc`（只用於 `WANDB_API_KEY`，`uv run wandb login` 會寫入）取值，再以 `--secret` 逐一傳入。不要用 `--secret-file .env`：它會傳出 `.env` 的每個 key，`.env` 裡有給 Isaac Lab image 用的 `SKYPILOT_DOCKER_PASSWORD` 時，SkyPilot 會要求另外兩個 Docker 登入變數而拒絕啟動。Isaac Lab 的 task 由 `isaaclab/lab.sh` 啟動，它照舊用 `--secret-file .env`。`launch.sh` 也會擋下要從本機經 `file_mounts` 上傳超過 200 MB（`LAUNCH_MAX_UPLOAD_MB`）的 task：從家用網路上傳 0.9 GB 的資料集就要 45 分鐘以上，這段時間叢集一直計費。資料先推到 Hugging Face Hub，讓 task 在雲端下載；確定要上傳時加 `ALLOW_UPLOAD=1`。叢集閒置後會自動關閉。

目前只有 RunPod 能用。Vast 無法搭配 SkyPilot 0.13 使用，2026-10-12 還租到比 task 要求大得多的機器，所以所有 task 都不再列 Vast；見 [isaac](isaac/README_zh_hant.md#限制)。訓練 task 可以不經 SkyPilot，在 vast.ai 上照原樣執行，見 [vast](../vast/README_zh_hant.md)。

## 一次性設定

```sh
uv sync
source .venv/bin/activate
sky check runpod
brew install --cask tigervnc-viewer   # only for the Isaac Lab GUI
uv run pytest                         # run the unit tests before launching
```

Isaac Lab 的 task 要拉私有 image：在 `.env`（已被 git 忽略）放 GHCR 唯讀 token。`isaaclab/lab.sh` 用 `--secret-file`，會把 `.env` 的每個 key 都送到 pod，所以只放需要的：

```sh
SKYPILOT_DOCKER_PASSWORD=<classic PAT, read:packages only>
```

- `ACCEPT_EULA=Y` 表示接受 NVIDIA Isaac Sim 授權，沒設定時 Isaac Lab 的 setup 會直接失敗。
- 叢集閒置後自動刪除，上面的檔案也一起消失；開著的 SSH 連線（包含 VNC tunnel）算是使用中。
- SkyPilot 會把 secret 以明文寫進 pod 上的 setup script（`/tmp/sky_setup_*`），不要把這個檔案印出來或分享出去。

## 訓練與開發機（repository 的 uv 專案）

這些 task 把 repository 當成 workdir 同步過去，在一般 VM 上執行 `uv sync`。

| Task              | 執行內容                                                                | RunPod GPU                           | 每小時上限 | 閒置關機 | `.env`                      | 指南                                        |
| ----------------- | ----------------------------------------------------------------------- | ------------------------------------ | ---------- | -------- | --------------------------- | ------------------------------------------- |
| `train.yaml`      | `src/train.py +experiment=$EXP`                                         | RTX PRO 4500                         | $1.00      | 5 分鐘   | `WANDB_API_KEY`             | [訓練一個實驗](#訓練一個實驗)               |
| `train_act.yaml`  | 在 `dataset/$DATASET`（預設 SO-101）上跑 `scripts/train_lerobot.sh act` | 同 `train.yaml`                      | $1.00      | 5 分鐘   | `WANDB_API_KEY`             | [訓練 ACT 或 PI0](#訓練-lerobot-act-或-pi0) |
| `train_pi0.yaml`  | 在 `dataset/$DATASET`（預設 SO-101）上跑 `scripts/train_lerobot.sh pi0` | 48 GB：RTX A6000、RTX 6000 Ada、L40S | $1.50      | 5 分鐘   | `WANDB_API_KEY`、`HF_TOKEN` | [訓練 ACT 或 PI0](#訓練-lerobot-act-或-pi0) |
| `train_pi05.yaml` | 在 `dataset/$DATASET` 上跑 `scripts/train_lerobot.sh pi05`，推到 Hub    | 96 GB：RTX PRO 6000                  | $2.50      | 10 分鐘  | `WANDB_API_KEY`、`HF_TOKEN` | [訓練 pi0.5](#訓練-pi05)                    |
| `dev.yaml`        | 什麼都不跑；用 `sky exec dev` 或 `ssh dev` 操作                         | 同 `train.yaml`                      | $1.00      | 30 分鐘  | 無                          | [dev 叢集](#dev-叢集)                       |

### 訓練一個實驗

`EXP` 指定要用的 `conf/experiment/<EXP>.yaml`，見 [conf/experiment](../conf/experiment/README_zh_hant.md)。它沒有預設值，所以沒帶 `EXP` 的 launch 會在開任何 VM 之前就失敗。需要 `WANDB_API_KEY`。

```
skypilot/launch.sh --env EXP=E001-R001 -r skypilot/train.yaml
```

### 訓練 LeRobot ACT 或 PI0

`scripts/train_lerobot.sh` 會在本機的 LeRobot dataset `dataset/so101_pick_place_sim`（由 `src/data/sim_to_lerobot.py` 產生）上執行 `lerobot-train`。policy 名稱後面的 flag 會覆蓋 script 裡的預設值。checkpoint 會存到 `outputs/lerobot/<job name>/checkpoints/`。

```sh
scripts/train_lerobot.sh act
scripts/train_lerobot.sh act --steps=2 --batch_size=2 --num_workers=0  # smoke test
scripts/train_lerobot.sh pi0 --wandb.enable=true
```

本機執行時，只有加上 `--wandb.enable=true` 才會記錄到 wandb，這需要先執行一次 `uv run wandb login`。

PI0 會 fine-tune `lerobot/pi0_base`（下載 14 GB，Gemma 授權），並從需要申請存取的 `google/paligemma-3b-pt-224` 載入 tokenizer：請在 Hugging Face 上接受該授權，並設定 `HF_TOKEN`。預設設定需要 48 GB 的 GPU；用 24 GB 的 GPU 時，請加上 `--policy.train_expert_only=true` 或調低 `--batch_size`。

> [!NOTE]
> PI0 的預設設定能通過 `lerobot-train` 的參數解析，但還沒真正訓練過，batch 32 能放進 48 GB 也只是估計。正式訓練前，請先跑一次 `--steps=500` 之類的短訓練。

從最後一個 checkpoint 接續訓練：

```sh
uv run lerobot-train --resume=true \
  --config_path=outputs/lerobot/<job name>/checkpoints/last/pretrained_model/train_config.json
```

在雲端 GPU 上，dataset 會透過 `file_mounts` 上傳，最後一個 checkpoint 會以 artifact `lerobot/<job name>` 上傳到 wandb。需要 `WANDB_API_KEY`，PI0 另外需要 `HF_TOKEN`。`DATASET` 選 `dataset/` 下的目錄，額外的 flag 透過 `TRAIN_ARGS` 傳入。麻將資料集的實際訓練紀錄見 [experiments/mahjong](../experiments/mahjong/v0_pipeline_zh_hant.md#21-訓練-act)。

```sh
skypilot/launch.sh -r skypilot/train_act.yaml
skypilot/launch.sh --env TRAIN_ARGS="--steps=10000" -r skypilot/train_pi0.yaml
```

叢集閒置後會自動關閉，所以 wandb artifact 是雲端 checkpoint 唯一的副本。用 run log 裡印出的 job name（也就是 wandb 的 run name）下載它，再像本機 checkpoint 一樣載入：

```sh
uv run wandb artifact get --root outputs/lerobot/<job name>/pretrained_model \
  <wandb entity>/lerobot/<job name>:latest
```

### 訓練 pi0.5

`skypilot/train_pi05.yaml` 從 `lerobot/pi05_base` 微調 pi0.5：凍結視覺編碼器，語言模型與 action expert 以 fp32 訓練，開 compile；batch 16、12,000 步，每 4,000 步存一次。`setup` 從 Hub 下載 `pi05_base`（`BASE_REPO`、`BASE_REVISION` 可改成另一次訓練推上去的 checkpoint，從那裡接著練）與資料集 `DATASET_REPO`，兩者都在 15 分鐘內下載不完就讓 setup 失敗；接著在 `policy_preprocessor.json` 加上把 `side_cam` 裁到墊子的步驟，所以訓練、評估與 probe 都看到同一個裁切。每個 checkpoint 的 `pretrained_model` 存好後就推到 `HUB_REPO` 的私有 repo（branch `step-<步數>`，最後一個也放在 `main`）；`HUB_REPO` 留空就不推。設定的理由、速度與費用見 [experiments/mahjong](../experiments/mahjong/v0_eval_reach_random_1k_zh_hant.md#2026-10-05pi05-跑-reachrandom1000-回合)，評估見 [pi0.5 的完整流程](../experiments/mahjong/v0_pipeline_zh_hant.md#23-pi05-的完整流程)。

```sh
skypilot/launch.sh -c pi05-reach -i 10 --down skypilot/train_pi05.yaml \
  --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k
```

叢集用 RTX PRO 6000（96 GB）：fp32 的權重、梯度與 AdamW 狀態約 55 GB，batch 16 的峰值 72 GB。12,000 步約 4.6 小時，約 $10。

設定 `VLABENCH_TASK` 時，改用 VLABench 官方微調資料集裡指令含有該字串的回合，並盡量照作者 openpi 的 `pi05_ft_vlabench_primitive` 設定訓練。`setup` 用 `scripts/vlabench/finetune_dataset.py` 建資料集：只下載那些回合的影片、改成 LeRobot 的 feature 名稱、修正資料集 episode 表裡錯誤的 frame 範圍，並換上 `VLABench/pi05-primitive-10task` 的 normalization stats。preprocessor 的 prompt 不放 state，影像照 openpi 的方式增強（`src/models/openpi_processors.py`）；訓練預測 10 步的 chunk，action 相對於 state（gripper 維持絕對值），weight decay 與學習率曲線的形狀都照 openpi。batch 16 跑 5,800 步，看到的麻將樣本數和作者在十個任務上跑 30,000 步、batch 32 相同。這樣訓練出的 checkpoint 要把 `src/` 加進 `PYTHONPATH` 才載得入。

```sh
skypilot/launch.sh -c pi05-vlabench -i 10 --down skypilot/train_pi05.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env CROP_SIDE_CAM=0 --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/<model repo>
```

### dev 叢集

`skypilot/dev.yaml` 會開一台 GPU 機器、同步 repository 並執行 `uv sync`，除此之外什麼都不跑。閒置 30 分鐘後會自動關閉；開著的 SSH session 算是有在使用。

```sh
sky launch -c dev skypilot/dev.yaml
sky exec dev -- uv run python path/to/your_script.py
```

每次 `sky exec` 都會先重新同步 working tree。同步永遠不會刪除遠端的檔案，所以過時的輸出要自己手動刪。其他常用指令：

```sh
ssh dev           # interactive shell; the code is in ~/sky_workdir
sky status        # list clusters
sky down dev      # tear down now
```

## VLABench 評測（作者的流程）

`vlabench_eval.yaml` 照官方 VLABench checkpoint 的 model card 評測：用作者 openpi fork 的 policy server，以及它的 `examples/vlabench/eval.py`，在 VLABench 評測 track 的固定 episode 上跑。它不用 repository 的 uv 專案；`setup` 依 task 裡固定的 commit，建立 fork 自己的 uv 環境和評測端的 Python 3.10 環境。預設評測 `VLABench/pi05-primitive-10task` 的五格麻將任務（track 1、2、4、6 的 `select_mahjong`，track 3 的 `select_unique_type_mahjong`），每格 50 回合。不需要任何 secret。

```sh
# set up, then a 2-episode smoke run of one cell
skypilot/launch.sh -c vlabench -i 15 --down skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# every cell, 50 episodes each; skips setup
sky exec vlabench skypilot/vlabench_eval.yaml
rsync -a vlabench:sky_workdir/outputs/vlabench/ outputs/vlabench/
sky down vlabench
```

每次執行寫到 `outputs/vlabench/<checkpoint>_<UTC 時間>/`：`run.json`（固定的版本、GPU 和 MuJoCo 的算圖方式）、server 與每格的 log、VLABench 每個 track 和 task 的 `metrics.json` 與 `detail_info.json`、每回合一支影片，以及 `summary.md`。`summary.md` 列出每格的成功數、實際計入的回合數和 Wilson 區間。VLABench 會把 crash 的回合從成功率裡拿掉，所以一格計入的回合可能少於 50。

作者的說明照做跑不起來的地方，task 有偏離，各處都在註解裡寫明：不拉 fork 的 submodule；評測端沒鎖版本的套件，解析到 2025-11-11（checkpoint 發布那天）為止；PyOpenGL 維持 3.1.7；第一回合之前先送一次請求讓 server 暖機。任何一格的 `eval.py` 失敗，job 就算失敗。主機上的 MuJoCo 不能用 EGL 算圖時（作者用的是 EGL），`setup` 會中止；加 `--env ALLOW_OSMESA=1` 則改用 CPU 算圖。VLABench 的資產只能經 `gdown` 從 Google Drive 下載，檔案被下載太多次時 Google Drive 會拒絕，晚點重新 launch 即可。目前跑過的結果記錄在 [experiments/vlabench](../experiments/vlabench/README_zh_hant.md)。

設定 `LEROBOT_POLICY`（與 `LEROBOT_REVISION`）可以用同一套 `eval.py` 與 episode 評估 Hub 上的 LeRobot checkpoint：`src/openpi_server.py` 以 fork 的 websocket 協定服務它，所以成功率能和官方 checkpoint 直接比。PaliGemma 的 tokenizer 是 gated repo，要另外傳 `--secret HF_TOKEN`。50 GB 記憶體的 pod 上一次跑 3 格（`--env PARALLEL=3`）。

```sh
HF_TOKEN=... skypilot/launch.sh -c vlabench -i 15 --down \
  skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=<commit> --env PARALLEL=3
```

## Isaac Sim 與 Isaac Lab（私有 image）

這些 task 只在 RunPod 上執行，用的是 NVIDIA Isaac Lab image 的私有複本，由 [docker/isaac-lab](../docker/isaac-lab/README_zh_hant.md) 建置。需要 `--env ACCEPT_EULA=Y` 接受 Isaac Sim 授權，`.env` 裡的 `SKYPILOT_DOCKER_PASSWORD` 是拉取 image 用的 GHCR 唯讀 token。NVIDIA driver 太舊或主機沒有掛載 NVIDIA 圖形函式庫時，`setup` 會直接中止。

| Task                 | 執行內容                                                                                | Image       | RunPod GPU                         | 每小時上限 | 閒置關機 | `.env`                                      | 指南                                                      |
| -------------------- | --------------------------------------------------------------------------------------- | ----------- | ---------------------------------- | ---------- | -------- | ------------------------------------------- | --------------------------------------------------------- |
| `isaac/task.yaml`    | Isaac Lab 2.3.2 內建的 RSL-RL 訓練，Isaac Sim 5.1                                       | `2.3.2`     | RTX 5090、RTX PRO 4500、L40S       | $1.20      | 10 分鐘  | `SKYPILOT_DOCKER_PASSWORD`、`WANDB_API_KEY` | [isaac](isaac/README_zh_hant.md)                          |
| `isaaclab/lab.yaml`  | 透過 `lab.sh` 在 Isaac Lab `c9f9e22` 上跑這個 repository 的燈箱任務                     | `3.0.0-rc1` | A40、RTX A6000、RTX 6000 Ada、L40S | $1.00      | 20 分鐘  | `SKYPILOT_DOCKER_PASSWORD`                  | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md) |
| `render_replay.yaml` | 對 `build_replay_stage.py` 產生的 bundle 跑 `scripts/replay/render_replay_isaac_sim.py` | `3.0.0-rc1` | 同 `isaaclab/lab.yaml`             | $1.00      | 20 分鐘  | `SKYPILOT_DOCKER_PASSWORD`                  | 檔案開頭的註解                                            |

`isaac/` 和 `isaaclab/` 的差別在 Isaac Lab 從哪裡來。`isaac/` 直接用 image 內附、位於 `/workspace/isaaclab` 的 Isaac Lab 2.3.2。`isaaclab/` 只拿 3.0 image 的系統函式庫，Isaac Lab 則另外安裝在和 `docker/isaaclab-newton-cpu` 相同的 commit，所以燈箱任務在 CPU 上和這裡的行為一致。

`isaac/gui.sh` 會在叢集上開一個只聽 localhost 的 VNC 畫面，並在上面執行 app。`isaac/README_zh_hant.md` 和 `courses/isaac-sim-basics/` 用到它；`isaaclab/lab.sh gui` 則是在 `lab.yaml` 開好的畫面上跑 SkyPilot job。

### Isaac Lab 叢集

開機，安裝 `c9f9e22` 的 Isaac Lab 與 Isaac Sim。`CMD=-V` 讓 launch 只印出 Python 版本，不跑 `lab.yaml` 預設的 `CMD`：

```sh
sky launch -c isaaclab --secret-file .env --env ACCEPT_EULA=Y --env CMD=-V skypilot/isaaclab/lab.yaml
```

在 pod 上用 Isaac Lab 的 uv 專案執行 Python。整段指令要加引號；python 要寫絕對路徑，`~` 會在本機就被展開：

```sh
sky exec isaaclab "/root/IsaacLab/.venv/bin/python -c 'print(\"hello world\")'"
```

這種寫法不會同步 working tree。要跑 repository 裡的程式，改用 yaml，`sky exec` 會先同步，再在 repository 根目錄以 `PYTHONPATH=src` 執行 `python $CMD`；把路徑換成你的 script：

```sh
sky exec isaaclab --secret-file .env --env ACCEPT_EULA=Y skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py"
```

連線進去；repository 在 `~/sky_workdir`，Isaac Lab 在 `~/IsaacLab`：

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

沒有 job 也沒有 SSH 連線 20 分鐘後，pod 會自動刪除。`lab.sh` 把常用的操作包成子指令（`up`、`run`、`viser`、`gui`、`vnc`、`eval`、`pull`、`push`、`convert`、`down`），用法見 [src/env/lightbox](../src/env/lightbox/README_zh_hant.md)。

### VNC 畫面

RunPod 不支援 UDP，Isaac Sim 的 WebRTC 串流不能用，所以改用只聽 localhost 的 VNC，透過 SSH tunnel 連線，不對外開 port。

`lab.yaml` 的 setup 已在 pod 上開好顯示器 `:1`，並產生隨機的 VNC 密碼。以下都在 Mac 上執行，不用登入 pod，也不用輸入密碼。

帶 `DISPLAY=:1` 執行，Isaac Sim 視窗就會開在 VNC 顯示器上：

```sh
sky exec isaaclab --secret-file .env --env ACCEPT_EULA=Y --env DISPLAY=:1 skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py --viz kit"
```

`skypilot/isaaclab/lab.sh gui <python 參數>` 是同一件事的簡寫。Kit 視窗會以顯示器的大小啟動。pod 上第一次啟動 Kit 要先編譯 shader，約 3 到 4 分鐘後畫面才會出現，之後約 20 秒。按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行。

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
