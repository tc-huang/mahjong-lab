# vast

[English](README.md) | 繁體中文

在 vast.ai 的 secure cloud（驗證過的資料中心）跑 SkyPilot 的訓練 task，不經 SkyPilot：SkyPilot 0.13 租不到 vast.ai 的機器（見 [skypilot](../skypilot/README_zh_hant.md)）。`vast_train.py` 直接用 vast.ai 的 REST API，讀 task yaml 的 `envs`、`setup`、`run` 原樣執行，所以訓練流程和 SkyPilot 上的相同；SkyPilot 的檔案不受影響。

## 設定

- vast.ai 的 API key 放在 `~/.config/vastai/vast_api_key`（`vastai set api-key` 會寫在這裡）。
- SSH 金鑰預設是 `~/.ssh/id_ed25519`，`VAST_SSH_KEY` 可以換。每台機器建立後，程式會把它的公鑰掛上去：只靠帳號上登記的金鑰（SkyPilot 產生的 RSA 金鑰）連線會被拒絕。
- task 的 secrets 和 `skypilot/launch.sh` 一樣，依序從 shell、repository 根目錄的 `.env`、`~/.netrc`（只用於 `WANDB_API_KEY`）取值。

## 用法

```bash
uv run python vast/vast_train.py offers          # 符合條件的機器
uv run python vast/vast_train.py launch --commit <sha> \
  --env DATASET=... --env TRAIN_ARGS="..."       # 只印出會租的機器，腳本寫到 outputs/vast/preview_*
uv run python vast/vast_train.py launch --commit <sha> --env ... --yes   # 租機器並開始
uv run python vast/vast_train.py finish --repo <Hub 上的 model repo>     # 等跑完、確認權重，刪機器
uv run python vast/vast_train.py status | logs [N] | destroy
```

- `--env` 和 `sky launch --env` 一樣覆蓋 task 的 `envs`，task 沒有的 key 會被拒絕。
- 程式碼是 `git archive` 指定的 commit，未 commit 的修改不會帶上去。
- 機器條件：一張 RTX PRO 6000（96 GB）、資料中心、verified、可靠度 0.98 以上、driver 580.65 以上、每小時 $2.1 以內，選最便宜的。image 是 `vastai/base-image:cuda-12.8.1-auto`，硬碟 220 GB。
- 租到機器的同時，本機會起一個看門狗，`--max-hours`（預設 2.5）一到，不論狀況如何都刪除機器。
- `finish` 在訓練成功、Hub 的 `main` 有權重之後才刪機器；訓練失敗時留著機器讓你看，看門狗仍會在時間到時刪除。修好後 commit，用 `launch --resume --commit <新的 sha>` 在同一台機器重跑，模型和資料已經下載過，setup 只要幾秒。
- 狀態、看門狗的 log、訓練 log 的結尾存在 `outputs/vast/`。

## 紀錄

2026-10-13：pi0.5 加 state 雜訊的訓練，RTX PRO 6000 Server（德州），$1.736/小時加硬碟 $0.08/小時，5,000 步 55 分鐘，連開機和兩次問題約 $2.7。見 [pi0.5 DART 接著訓練](../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)。
