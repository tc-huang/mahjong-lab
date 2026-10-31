# runpod

[English](README.md) | 繁體中文

> **已凍結。** `runpod.py` 最後一次在實機上跑是 2026-10-14；之後的修改，包括組織的 token（2026-10-29）和 15 分鐘自動停機，只跑過 `tests/test_runpod.py`。它用到的 `vast.py` 程式被改壞時，這些測試也會失敗。這裡不再加功能；要再用它租機器前，先跑一個短的 job，例如 `cloud/jobs/test.yaml`，並把日期記在這裡。

在 RunPod 的 community cloud 跑 SkyPilot 的訓練 task，不經 SkyPilot：SkyPilot 的 RunPod 清單只有 secure cloud。`runpod.py` 用 RunPod 的 GraphQL API 租 pod，task yaml 的 `envs`、`setup`、`run` 照 [vast](../vast/README_zh_hant.md) 的 `vast.py` 的做法執行，所以訓練流程和 SkyPilot 上的相同。

## 設定

- RunPod 的 API key 放在 `~/.runpod/config.toml`（`runpodctl config` 會寫在這裡）。
- SSH 金鑰和 vast 相同：`~/.ssh/id_ed25519`，或 `VAST_SSH_KEY`。公鑰以 `PUBLIC_KEY` 傳給 pod。
- task 的 secrets 和 vast 的取法相同，`HF_TOKEN` 是 organization 的 token `HF_TOKEN_JOBS`，租 pod 前也用它開好 job 要寫的 repo（[jobs](../jobs/README_zh_hant.md#hub-repo-與-token)）。community 的主機由個人經營：其他 secrets 用 `--no-secret` 不帶上去。

## 用法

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

## 暫停與刪除

這裡沒有任何東西會刪除 pod：結果逐檔核對、確定存在別處後，才手動 `terminate`。會暫停 pod（保留 volume）的有兩個：

- 本機的看門狗：`--max-hours`（預設 4.5）到了就暫停。
- pod 自己停機，以免本機斷線：`~/sky_workdir/self_stop.sh` 在 `DONE` 後 15 分鐘，或 `--max-hours` 到了，用 RunPod 放進每台 pod 環境變數的 key 暫停它。2026-10-14 這把 key 透過 GraphQL API 讀得到自己這台 pod，用它跑 `runpodctl get pod` 則被拒；它的 `podStop` 還沒在真的 pod 上跑過，所以本機的看門狗照樣保留。log 是 `~/sky_workdir/self_stop.log`。
