# skypilot

[English](README.md) | 繁體中文

雲端 GPU 用的 SkyPilot task，在 repository 根目錄用根目錄 uv 專案裡的 SkyPilot CLI 啟動。一次性設定見[用 SkyPilot 在雲端 GPU 上測試](../README_zh_hant.md#用-skypilot-在雲端-gpu-上測試)。每個 task 都透過 `--secret-file .env` 從 repository 根目錄的 `.env` 讀取 secrets，叢集閒置後會自動關閉。

目前只有 RunPod 能用。有些 task 也列了 vast.ai 的 GPU，但 Vast 無法搭配 SkyPilot 0.13 使用，這些候選會失敗，接著 failover 到 RunPod；見 [isaac](isaac/README_zh_hant.md#限制)。

## 訓練與開發機（根目錄 uv 專案）

這些 task 把 repository 當成 workdir 同步過去，在一般 VM 上執行 `uv sync`。它們的 Vast 候選（RTX 3090/4090/5090、L40S 等）會如上所述 failover。

| Task             | 執行內容                                                                | RunPod GPU                           | 每小時上限 | 閒置關機 | `.env`                      | 指南                                                                                |
| ---------------- | ----------------------------------------------------------------------- | ------------------------------------ | ---------- | -------- | --------------------------- | ----------------------------------------------------------------------------------- |
| `train.yaml`     | `src/train.py +experiment=$EXP`                                         | RTX PRO 4500                         | $1.00      | 5 分鐘   | `WANDB_API_KEY`             | [訓練一個實驗](../README_zh_hant.md#訓練一個實驗)                                   |
| `train_act.yaml` | 在 `dataset/$DATASET`（預設 SO-101）上跑 `scripts/train_lerobot.sh act` | 同 `train.yaml`                      | $1.00      | 5 分鐘   | `WANDB_API_KEY`             | [訓練 ACT 或 PI0](../README_zh_hant.md#在-so-101-dataset-上訓練-lerobot-act-或-pi0) |
| `train_pi0.yaml` | 在 `dataset/$DATASET`（預設 SO-101）上跑 `scripts/train_lerobot.sh pi0` | 48 GB：RTX A6000、RTX 6000 Ada、L40S | $1.50      | 5 分鐘   | `WANDB_API_KEY`、`HF_TOKEN` | [訓練 ACT 或 PI0](../README_zh_hant.md#在-so-101-dataset-上訓練-lerobot-act-或-pi0) |
| `dev.yaml`       | 什麼都不跑；用 `sky exec dev` 或 `ssh dev` 操作                         | 同 `train.yaml`                      | $1.00      | 30 分鐘  | 無                          | [dev 叢集](../README_zh_hant.md#在-dev-叢集上執行自己的程式碼)                      |

`EXP` 指定要用的 `conf/experiment/<EXP>.yaml`。它沒有預設值，所以沒帶 `EXP` 的 launch 會在開任何 VM 之前就失敗：

```
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
```

## Isaac Sim 與 Isaac Lab（私有 image）

這些 task 只在 RunPod 上執行，用的是 NVIDIA Isaac Lab image 的私有複本，由 [docker/isaac-lab](../docker/isaac-lab/README_zh_hant.md) 建置。需要 `--env ACCEPT_EULA=Y` 接受 Isaac Sim 授權，`.env` 裡的 `SKYPILOT_DOCKER_PASSWORD` 是拉取 image 用的 GHCR 唯讀 token。NVIDIA driver 太舊或主機沒有掛載 NVIDIA 圖形函式庫時，`setup` 會直接中止。

| Task                 | 執行內容                                                                         | Image       | RunPod GPU                         | 每小時上限 | 閒置關機 | `.env`                                      | 指南                                                      |
| -------------------- | -------------------------------------------------------------------------------- | ----------- | ---------------------------------- | ---------- | -------- | ------------------------------------------- | --------------------------------------------------------- |
| `isaac/task.yaml`    | Isaac Lab 2.3.2 內建的 RSL-RL 訓練，Isaac Sim 5.1                                | `2.3.2`     | RTX 5090、RTX PRO 4500、L40S       | $1.20      | 10 分鐘  | `SKYPILOT_DOCKER_PASSWORD`、`WANDB_API_KEY` | [isaac](isaac/README_zh_hant.md)                          |
| `isaaclab/lab.yaml`  | 透過 `lab.sh` 在 Isaac Lab `c9f9e22` 上跑這個 repository 的燈箱任務              | `3.0.0-rc1` | A40、RTX A6000、RTX 6000 Ada、L40S | $1.00      | 20 分鐘  | `SKYPILOT_DOCKER_PASSWORD`                  | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md) |
| `render_replay.yaml` | 對 `build_replay_stage.py` 產生的 bundle 跑 `scripts/render_replay_isaac_sim.py` | `3.0.0-rc1` | 同 `isaaclab/lab.yaml`             | $1.00      | 20 分鐘  | `SKYPILOT_DOCKER_PASSWORD`                  | 檔案開頭的註解                                            |

`isaac/` 和 `isaaclab/` 的差別在 Isaac Lab 從哪裡來。`isaac/` 直接用 image 內附、位於 `/workspace/isaaclab` 的 Isaac Lab 2.3.2。`isaaclab/` 只拿 3.0 image 的系統函式庫，Isaac Lab 則另外安裝在和 `docker/isaaclab-newton-cpu` 相同的 commit，所以燈箱任務在 CPU 上和這裡的行為一致。

`isaac/gui.sh` 會在叢集上開一個只聽 localhost 的 VNC 畫面，並在上面執行 app。`isaac/README_zh_hant.md` 和 `courses/isaac-sim-basics/` 用到它；`isaaclab/lab.sh gui` 則是在 `lab.yaml` 開好的畫面上跑 SkyPilot job。
