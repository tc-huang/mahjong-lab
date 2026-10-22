# mahjong

[English](README.md) | 繁體中文

SO-101 麻將專案：Isaac Lab 任務、scripted 示範、從示範錄成的 LeRobot 資料集、用這些資料訓練的 policy，以及實機測試。[最上層的 README](../README_zh_hant.md) 整理了結果；產生這些結果的東西都在這個資料夾裡。

## 執行指令

這個資料夾是獨立的 uv 專案。除非另外註明，指令都在這裡執行：

```sh
cd mahjong
uv sync
uv run pytest
```

2026-10-22 以前寫的紀錄與 README 說「在 repository 根目錄執行」，指的就是現在這個資料夾。Python 的模組路徑沒有變，所以 `python -m env.mahjong.tools.serve` 這類指令照原樣在這裡執行即可。

## 目錄

| 目錄                                          | 內容                                                                                                                |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `src/env/mahjong/`                            | v1 麻將任務、scripted policy 與錄製，給 Isaac Lab 用                                                                |
| `src/env/lightbox/`                           | v0，第一版燈箱環境，跑在 Newton 與 Isaac Lab 上，之後會移除                                                         |
| `src/env/remote/`、`src/data/`、`src/models/` | LeRobot 這一側：透過 WebSocket 評估、資料集轉換、policy                                                             |
| `src/*_probe.py`、`src/reach_eval_summary.py` | 訓練好的 policy 的離線 probe，以及評估結果的整理                                                                    |
| `experiments/`                                | 實驗紀錄：設定、結果、費用與出過的問題                                                                              |
| `assets/`                                     | 手臂、牌、托盤、牌架與場景的 USD 與 STL                                                                             |
| `scripts/`                                    | 素材建置、實機校正與 rollout、訓練的包裝腳本                                                                        |
| `skypilot/`、`vast/`、`runpod/`               | 雲端 GPU 上的訓練、錄製與評估                                                                                       |
| `tests/`                                      | pytest；需要 Isaac Lab 的測試在 Isaac Lab 以外會自動跳過                                                            |
| `third_party/`                                | [lerobot-policy-robomimic](https://github.com/tc-huang/lerobot-policy-robomimic)，LeRobot plugin，以 submodule 引入 |

courses 共用的 Isaac Lab 映像檔，以及 RunPod 上的 Isaac Lab task，留在外面的 [`../docker`](../docker) 與 [`../skypilot/isaac`](../skypilot/isaac)。

## Isaac Lab

在這個資料夾把專案安裝進 Isaac Lab 的環境，做法見 [src/env/mahjong](src/env/mahjong/README_zh_hant.md)。`isaaclab list_envs` 會讀最近的 `pyproject.toml`，所以在這裡執行時只列出麻將任務；在 repository 根目錄執行會列出 Isaac Lab 所有的任務，可以加 `--keyword Mahjong` 篩選。

## 搬移以前的 branch

2026-10-22 起，repository 根目錄裡屬於這個專案的東西，都以相同的相對路徑搬到這裡；從頭實作的 PushT 實驗搬到 [`../scratch`](../scratch)。合併還是舊結構的 branch 時，原本就有的目錄裡的檔案會跟著搬過來，但 branch 自己新建的目錄裡的檔案會留在舊路徑。這時 pre-commit 的 `check-layout` hook 會讓 merge commit 失敗並列出這些檔案；用 `git mv` 把它們逐一搬到 `mahjong/` 底下即可。
