# 分析

[English](README.md) | 繁體中文

訓練好的 policy、評估結果與各引擎 render 的離線分析。這裡的程式都不跑模擬器，只讀評估、資料集、checkpoint 或擷取檔裡已經有的東西。

## 執行

在 repo 根目錄，用 repo 的 uv 環境：

```sh
uv run python scripts/analysis/<name>.py ...
```

這些程式在同一個資料夾，彼此直接用模組名稱 import（`grasp_probe` import `instruction_probe`）；`mahjong_lab` 由 editable install 提供。每支程式的 module docstring 寫了它量什麼、數字怎麼讀、怎麼執行；選項用 `--help` 查。

## 程式

| 程式                                             | 回答的問題                                                                                                                       | 讀什麼                            | 適用任務                                   | 輸出                                              |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- | --------------------------------- | ------------------------------------------ | ------------------------------------------------- |
| [`reach_eval_summary.py`](reach_eval_summary.py) | reach 評估的回合怎麼結束、time-out 停在哪裡、policy 有沒有去找目標牌                                                             | `episodes.jsonl`                  | Reach                                      | stdout                                            |
| [`analyze_tray.py`](analyze_tray.py)             | 托盤評估的回合對目標牌做到哪一步；加 `--faces` 時再依目標牌的遠近分組                                                            | `episodes.jsonl`                  | 托盤                                       | stdout                                            |
| [`instruction_probe.py`](instruction_probe.py)   | 有語言條件的 policy 有沒有讀指令：和換掉指令、換掉相機畫面比較                                                                   | checkpoint、本機資料集            | 有多個指令的資料集                         | stdout，`--out` JSON                              |
| [`grasp_probe.py`](grasp_probe.py)               | 開迴路下 policy 重現訓練資料的程度，以夾取前後分段；加 `--ablate` 時看它是靠畫面還是靠 state                                     | checkpoint、資料集，本機或 Hub    | 有夾取的任務，夾取時刻由錄下的夾爪動作判斷 | stdout，`--out` 寫 `rows.jsonl` 與 `summary.json` |
| [`face_probe.py`](face_probe.py)                 | pi0.5 的 vision encoder 在 `front_cam` 裡分不分得出 42 種牌面；`--finetune` 連 encoder 一起訓練，`--cnn` 改用小 CNN 訓練牌的裁切 | `front_cam.npz`、pi0.5 checkpoint | 無關任務：看的是 `front_cam` 裡的牌面      | `--out` JSON                                      |
| [`compare_renders.py`](compare_renders.py)       | 兩個引擎擷取同一批場景的差異：每支相機的像素，以及關節與牌停下來的位置                                                           | 兩個場景 `.npz`                   | 無關任務：比的是引擎的 render，不含 policy | stdout，`--out` 寫 `summary.json` 與 PNG          |

立牌與牌架在這裡還沒有自己的評估分析；`instruction_probe`、`grasp_probe`、`face_probe` 和其他任務一樣可以吃它們的資料集。要把 StandRack 評估的結果依路線拆開，用 `mahjong_lab.scripts.eval_routes`；它需要 Newton，所以放在套件裡。

## 指令

**`reach_eval_summary`**: 整理 Reach 評估；可以給多個檔案。

```sh
uv run python scripts/analysis/reach_eval_summary.py outputs/eval/<run>/episodes.jsonl
```

**`analyze_tray`**: 分類托盤評估的回合；可以給多個檔案。

```sh
uv run python scripts/analysis/analyze_tray.py outputs/eval/<run>/episodes.jsonl --faces twos
```

`--faces` 是回合擺牌用的牌面組；不需要依遠近分組就省略。

**`instruction_probe`**: 檢查有語言條件的 policy；可以給多個 checkpoint。

```sh
uv run python scripts/analysis/instruction_probe.py \
  outputs/lerobot/<run>/checkpoints/<step>/pretrained_model \
  --dataset dataset/<dataset> --out outputs/offline/<run>/instruction.json
```

資料集必須在本機。如果資料集和 policy 的相機名稱不同，加上 `--rename_map '{"observation.images.<資料集的相機>": "observation.images.<policy 的相機>"}'`。

**`grasp_probe`**: 開迴路重現訓練資料；checkpoint 和資料集都可以用本機路徑。

```sh
uv run python scripts/analysis/grasp_probe.py <owner>/<model> --revision step-030000 \
  --dataset <owner>/<dataset> --ablate --out outputs/offline/<run>
```

本機 checkpoint 不用 `--revision`。pi0.5 要加 `--dtype bfloat16`。

**`face_probe`**: 測凍結的 encoder。

```sh
uv run python scripts/analysis/face_probe.py outputs/faces/front_cam.npz \
  --policy ~/pi05_base --out outputs/faces/probe.json
```

加 `--finetune` 連 encoder 一起訓練；把 `--policy` 換成 `--cnn` 則改用小 CNN 訓練牌的裁切。

**`compare_renders`**: 比較同一批場景的兩份擷取。

```sh
uv run python scripts/analysis/compare_renders.py a.npz b.npz --out outputs/scenes/cmp
```

`a.npz`、`b.npz` 的來源見[輸入從哪裡來](#輸入從哪裡來)。

## 輸入從哪裡來

| 輸入             | 來源                                                                                                                                                                                          |
| ---------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `episodes.jsonl` | `mahjong_lab.scripts.serve`，在 `outputs/eval/<run>/`；見[在模擬中評估](../../README_zh_hant.md#在模擬中評估)                                                                                 |
| checkpoint       | lerobot-train 的 `outputs/lerobot/<run>/checkpoints/<step>/pretrained_model`，或程式接受時用 Hub repo                                                                                         |
| 資料集           | `dataset/` 底下的目錄，或程式接受時用 Hub repo                                                                                                                                                |
| `front_cam.npz`  | [`mahjong_lab.scripts.capture_faces`](../mahjong_lab/scripts/capture_faces.py)，在 Isaac Lab 的環境裡執行                                                                                     |
| 場景 `.npz`      | [`mahjong_lab.scripts.capture_scene`](../mahjong_lab/scripts/capture_scene.py), [`rerender`](../mahjong_lab/scripts/rerender.py)；資料集的回合用 [`export_scene.py`](../data/export_scene.py) |

## 測試

各程式的純函式在 `tests/` 裡有測試；`face_probe` 沒有。

```sh
uv run pytest tests/test_reach_eval_summary.py tests/test_analyze_tray.py \
  tests/test_instruction_probe.py tests/test_grasp_probe.py \
  tests/test_compare_renders.py
```
