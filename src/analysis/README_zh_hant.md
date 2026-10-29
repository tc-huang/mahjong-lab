# 分析

[English](README.md) | 繁體中文

訓練好的 policy 與評估結果的離線分析。這裡的程式都不跑模擬器，只讀評估、資料集或 checkpoint 裡已經有的東西。

## 執行

在 `mahjong/` 底下，用 repo 的 uv 環境：

```sh
uv run python -m analysis.<name> ...
```

editable install 會把 `src/` 加進 import path，所以 `analysis` 可以當成 package import。每支程式的 module docstring 寫了它量什麼、數字怎麼讀、怎麼執行；選項用 `--help` 查。

## 程式

| 程式                                             | 回答的問題                                                                                                                       | 讀什麼                            | 適用任務                                         | 輸出                                              |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------------ | ------------------------------------------------- |
| [`reach_eval_summary.py`](reach_eval_summary.py) | reach 評估的回合怎麼結束、time-out 停在哪裡、policy 有沒有去找目標牌                                                             | `episodes.jsonl`                  | Reach                                            | stdout                                            |
| [`analyze_tray.py`](analyze_tray.py)             | 托盤評估的回合對目標牌做到哪一步；加 `--faces` 時再依目標牌的遠近分組                                                            | `episodes.jsonl`                  | 托盤                                             | stdout                                            |
| [`instruction_probe.py`](instruction_probe.py)   | 有語言條件的 policy 有沒有讀指令：和換掉指令、換掉相機畫面比較                                                                   | checkpoint、本機資料集            | 有多個指令的資料集                               | stdout，`--out` JSON                              |
| [`grasp_probe.py`](grasp_probe.py)               | 開迴路下 policy 重現訓練資料的程度，以夾取前後分段；加 `--ablate` 時看它是靠畫面還是靠 state                                     | checkpoint、資料集，本機或 Hub    | 有夾取的任務，夾取時刻由錄下的夾爪動作判斷       | stdout，`--out` 寫 `rows.jsonl` 與 `summary.json` |
| [`hold_probe.py`](hold_probe.py)                 | 開迴路下 policy 能不能在示範停住的地方停住                                                                                       | checkpoint、資料集                | Reach：最後 30 幀停住與速度門檻都是 reach 任務的 | stdout                                            |
| [`face_probe.py`](face_probe.py)                 | pi0.5 的 vision encoder 在 `front_cam` 裡分不分得出 42 種牌面；`--finetune` 連 encoder 一起訓練，`--cnn` 改用小 CNN 訓練牌的裁切 | `front_cam.npz`、pi0.5 checkpoint | 無關任務：看的是 `front_cam` 裡的牌面            | `--out` JSON                                      |

立牌與牌架在這裡還沒有自己的評估分析；`instruction_probe`、`grasp_probe`、`face_probe` 和其他任務一樣可以吃它們的資料集。要把 StandRack 評估的結果依路線拆開，用 `mahjong_lab.scripts.eval_routes`；它需要 Newton，所以放在套件裡。

## 輸入從哪裡來

| 輸入             | 來源                                                                                                          |
| ---------------- | ------------------------------------------------------------------------------------------------------------- |
| `episodes.jsonl` | `mahjong_lab.scripts.serve`，在 `outputs/eval/<run>/`；見[在模擬中評估](../../README_zh_hant.md#在模擬中評估) |
| checkpoint       | lerobot-train 的 `outputs/lerobot/<run>/checkpoints/<step>/pretrained_model`，或程式接受時用 Hub repo         |
| 資料集           | `dataset/` 底下的目錄，或程式接受時用 Hub repo                                                                |
| `front_cam.npz`  | [`mahjong_lab.scripts.capture_faces`](../mahjong_lab/scripts/capture_faces.py)，在 Isaac Lab 的環境裡執行     |

## 測試

各程式的純函式在 `tests/` 裡有測試；`hold_probe` 和 `face_probe` 沒有。

```sh
uv run pytest tests/test_reach_eval_summary.py tests/test_analyze_tray.py \
  tests/test_instruction_probe.py tests/test_grasp_probe.py
```
