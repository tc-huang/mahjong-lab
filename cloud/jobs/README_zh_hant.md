# jobs

[English](README.md) | 繁體中文

在雲端 GPU 主機上執行的工作，不論由哪個平台租用。一個 job 是一份 SkyPilot task yaml（`envs`、`secrets`、`setup`、`run`），加上它的 `run` 呼叫的腳本；各平台的啟動器執行同一份 yaml：

| 平台                | 啟動器                                                        |
| ------------------- | ------------------------------------------------------------- |
| RunPod secure cloud | [`cloud/skypilot/launch.sh`](../skypilot/README_zh_hant.md)   |
| vast.ai             | [`cloud/vast/vast_train.py`](../vast/README_zh_hant.md)       |
| RunPod community    | [`cloud/runpod/runpod_train.py`](../runpod/README_zh_hant.md) |

job 只從自己的 `envs` 取得輸入，產出邊做邊送離主機：訓練 job 每存一個 checkpoint 就推上 Hub（`hub_checkpoints.py`），所以主機中途不見時，最多只遺失正在寫的那一個。

| Job               | 內容                                                      |
| ----------------- | --------------------------------------------------------- |
| `train_act.yaml`  | 用 `scripts/train_lerobot.sh act` 在 Hub 資料集上訓練 ACT |
| `train_pi05.yaml` | 從 `lerobot/pi05_base` 在 Hub 資料集上微調 pi0.5          |

| 腳本                 | 使用者                                             |
| -------------------- | -------------------------------------------------- |
| `hub_checkpoints.py` | 訓練 job：執行訓練，每存一個 checkpoint 就推上 Hub |

PI0、SmolVLA 和 VLABench 的 task 留在 [`cloud/skypilot`](../skypilot/README_zh_hant.md)。
