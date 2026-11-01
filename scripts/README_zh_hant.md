# scripts

[English](README.md) | 繁體中文

獨立工具，一律在 repo 根目錄執行，各自使用不同的 interpreter。有兩個會從 `src/` import：

- `train/lerobot_train_mahjong.py` import `models.split_camera`。它透過 `train/train_lerobot.sh` 在專案本身的環境執行，所以專案裝得到的套件都能用。
- `real/rollout_sim_lens.py` 在自己的 PEP 723 標頭下 import `models.split_camera`、`data.lerobot_format` 和 `mahjong_lab.assets`，所以這幾個模組只能用到標頭會安裝的套件。`tests/test_script_pins.py` 會檢查它和 `pyproject.toml` 都鎖定的套件版本一致。

interpreter 有這幾種：

- **uv**：有 PEP 723 標頭（`# /// script`）的檔案，以
  `uv run scripts/<資料夾>/<name>.py` 執行，Python 3.13。uv 會安裝標頭列出的套件。
- **Blender**：`blender --background --factory-startup --python scripts/<資料夾>/<name>.py`。
- **mahjong env**：既有的隔離 Python 3.13 環境，套件依 `mahjong/requirements-mahjong.txt`。
- **`pxr` Python**：含 OpenUSD `pxr` 的 Python，例如 Blender 內建的 Python。
- **Isaac Sim**：在 Isaac Sim container 內的 `/isaac-sim/python.sh`。
- **專案環境**：在 repo 自己的環境執行 `uv run python scripts/<資料夾>/<name>.py`，給會 import `mahjong_lab` 或 LeRobot 的腳本。
- **host**：shell script，在 host 上用 Docker 或 ffmpeg 執行。

每一節的腳本都在標題寫的資料夾裡。
何時執行、怎麼執行，請看每張表標示的說明文件。

## SO follower 機械手臂

產生和檢查手臂的腳本放在手臂旁邊的 `assets/robots/so_follower/`，列表和用法見[它的說明文件](../assets/robots/so_follower/README_zh_hant.md)。

## 燈箱裡的物件：`lightbox/`

說明文件：[放置托盤](../assets/objects/tray/README_zh_hant.md)、[麻將牌架](../assets/objects/rack/README_zh_hant.md)。

| 腳本                        | 執行環境 | 用途                                                                                |
| --------------------------- | -------- | ----------------------------------------------------------------------------------- |
| `fetch_bambu_pla_colors.py` | uv       | 下載挑渲染顏色時查的 Bambu Lab PLA 色票；因為是 AGPL-3.0，放在不進版控的 `outputs/` |
| `build_trays.py`            | uv       | 產生放置托盤的 STL 與 USD                                                           |
| `build_rack.py`             | uv       | 產生麻將牌架的 STL 與 USD                                                           |
| `build_c920.py`             | uv       | 繪製 front_cam 用的 Logitech C920 攝影機                                            |

## 麻將牌：`mahjong/`

說明文件：[assets/objects/mahjong](../assets/objects/mahjong/README_zh_hant.md)
的「重建與檢查」。`rebuild_mahjong.py` 會跑完整個流程，其他腳本是其中的步驟。

| 腳本                        | 執行環境     | 用途                                                                |
| --------------------------- | ------------ | ------------------------------------------------------------------- |
| `rebuild_mahjong.py`        | mahjong env  | 離線重建並檢查全部麻將資產                                          |
| `extract_mahjong_faces.py`  | mahjong env  | 從原始照片擷取 42 種牌面，產生貼圖                                  |
| `prepare_mahjong_recess.py` | mahjong env  | 產生凹刻字形網格                                                    |
| `build_mahjong_set.py`      | Blender      | 寫出各牌面的 USD 與 144 張牌的場景                                  |
| `build_mahjong.py`          | Blender      | 建立單張牌；也是其他 Blender 腳本 import 的模組                     |
| `render_mahjong_gloss.py`   | Blender      | 算出字漆光澤特寫                                                    |
| `check_mahjong.py`          | `pxr` Python | 檢查單張牌的 USD                                                    |
| `check_mahjong_set.py`      | `pxr` Python | 檢查牌數、貼圖引用與 USD 組合                                       |
| `check_mahjong_recess.py`   | `pxr` Python | 檢查 42 種凹刻網格與碰撞體                                          |
| `check_mahjong_textures.py` | mahjong env  | 用核准輪廓檢查貼圖                                                  |
| `check_mahjong_rebuild.py`  | `pxr` Python | 比對兩次建置結果，不在重建流程內                                    |
| `mahjong_config.py`         | （模組）     | 色票、牌組清單與裁切座標                                            |
| `mahjong_recess_mesh.py`    | （模組）     | 在 Blender 中把凹刻面片接到牌身                                     |
| `requirements-mahjong.txt`  |              | mahjong env 的套件版本                                              |
| `view_tiles.sh`             | host         | 在 Newton CPU image 中啟動麻將牌 viewer，開在 http://localhost:8080 |

## 麻將模擬環境 v1：`mahjong/`

說明文件：[src/mahjong_lab](../src/mahjong_lab/README_zh_hant.md)。

| 腳本             | 執行環境 | 用途                                                                         |
| ---------------- | -------- | ---------------------------------------------------------------------------- |
| `build_scene.py` | uv       | 產生 `assets/scenes/mahjong/`：燈箱場景、手臂包裝層、42 種牌與 `layout.json` |
| `check_scene.py` | uv       | 檢查 `build_scene.py` 的輸出                                                 |
| `scene/`         | （模組） | 場景各部件，由 `build_scene.py` 組裝                                         |

## v0

v0 的 Newton viewer 與 benchmark（`newton/`）、回放（`replay/`）、`lightbox/build_lightbox.py`、`lightbox/render_lightbox_blender.py` 和 `media/record_newton_view.sh`，已經和 v0 一起封存在 [archive/v0/scripts](../archive/v0/README_zh_hant.md)。

## 訓練：`train/`

| 腳本                       | 執行環境                                    | 用途                                                                                                | 說明文件                                                                        |
| -------------------------- | ------------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `train_lerobot.sh`         | host                                        | 在 `DATASET_ROOT` 指定的本機資料集上訓練 LeRobot policy：ACT、PI0、PI0.5、SmolVLA 或 Multi-Task DiT | [skypilot](../archive/cloud/skypilot/README_zh_hant.md#訓練-lerobot-act-或-pi0) |
| `lerobot_train_mahjong.py` | host，分切相機 checkpoint 或 MPS 訓練時呼叫 | 註冊分切相機 processor，並處理 MPS 梯度裁剪與存檔記憶體                                             | [skypilot](../archive/cloud/skypilot/README_zh_hant.md#訓練-pi05)               |

`train_lerobot.sh` 會把它要跑的 `lerobot-train` 指令印到 log，一行一個參數；同一個 `--key=value` 給兩次時顯示最後一個。`PRINT_COMMAND=1` 只印指令、什麼都不跑，`TRAIN_UNAME=Linux` 讓它在 Mac 上照 GPU 主機的條件解析。`RESUME_FROM=<train_config.json 或 Hub repo>` 接續一次訓練，用 checkpoint 的 config 取代 preset。

## 離線分析：`analysis/`

在專案環境執行。每支 probe 與整理程式讀什麼、數字怎麼讀，見[分析說明](analysis/README_zh_hant.md)。

## 在 Newton CPU 上評估：`eval/`

說明文件：腳本的 docstring。

| 腳本                 | 執行環境              | 用途                                                                                                       |
| -------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------- |
| `newton_parallel.py` | uv，有 Docker 的 host | 平行開多個各跑一個環境的 CPU image container，各配一個 lerobot-eval 評估 policy，最後合併 `episodes.jsonl` |

## 實機手臂與相機：`real/`

| 腳本                       | 執行環境 | 用途                                                                                     | 說明文件                                                                                |
| -------------------------- | -------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `so_follower_zero_pose.py` | uv       | 印出模擬手臂的零點姿勢與各關節的正方向                                                   | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正)         |
| `so_follower_home.py`      | uv       | 校正實體 SO 手臂（follower 或 leader），讓讀到的角度和模擬一致；取代 `lerobot-calibrate` | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正)         |
| `so_follower_read.py`      | uv       | 關閉扭力，印出實體 SO follower 的關節角度，用來檢查校正                                  | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正)         |
| `calibrate_camera.py`      | uv       | 在 640 × 480 下校正 webcam 的內參                                                        | [real](real/README_zh_hant.md#對照實機相機)                                             |
| `compare_camera.py`        | uv       | 透過場景的鏡頭，把 webcam 即時畫面疊在資料集中它的畫面上                                 | [real](real/README_zh_hant.md#對照實機相機)                                             |
| `locate_front_cam.py`      | uv       | 用墊子上的 A4 棋盤算出實機 v1 `front_cam` 的位置與朝向，和模擬比較                       | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照)         |
| `rollout_sim_lens.py`      | uv       | 執行 lerobot-rollout，並把每台相機的畫面換算到模擬的鏡頭                                 | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#44-實機評估尚未實作) |
| `touch_pad.py`             | uv       | 用手把固定側夾爪的尖點碰到棋盤角點，算出實機手臂相對於墊子的位置                         | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照)         |
| `hold_pose.py`             | uv       | 讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位             | [real](real/README_zh_hant.md#對照實機相機)                                             |

## README 中的 GIF：`media/`

說明文件：[docker/isaaclab-newton-cpu](https://github.com/tc-huang/isaac-lab-notes/blob/main/docker/isaaclab-newton-cpu/README_zh_hant.md#錄製-gif)。

| 腳本             | 執行環境             | 用途                                                  |
| ---------------- | -------------------- | ----------------------------------------------------- |
| `record_page.py` | Playwright container | 把 web viewer 頁面錄成 `.webm`                        |
| `to_gif.sh`      | host、ffmpeg         | 把影片片段轉成 1 MB 以內的 GIF，可加速                |
| `to_webp.py`     | uv、ffmpeg           | 把影片片段轉成 animated WebP，檔案只有 GIF 的幾分之一 |

## VLABench：`vlabench/`

說明文件：[experiments/vlabench](../experiments/vlabench/dataset_zh_hant.md#瀏覽官方資料集的麻將回合)。

| 腳本                  | 執行環境 | 用途                                                                                                                                               |
| --------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mahjong_episodes.py` | uv       | 列出 VLABench LeRobot 資料集的麻將回合、viewer 連結與合計，下載指定回合的影片，並把一個回合做成 WebP                                               |
| `finetune_dataset.py` | uv       | 把指令含 `--task` 的回合建成本機 LeRobot 資料集：改成 LeRobot 的名稱、修正 frame 範圍、換上作者 pi0.5 的 stats，給 `cloud/jobs/train_pi05.yaml` 用 |
| `roll_wrap.py`        | uv       | 依任務統計 action chunk 的 euler 角 delta 跨過 π 的比例，產生 `experiments/vlabench/results/roll_wrap.md`                                          |
| `compare_runs.py`     | uv       | 依 track 比較幾次評估的結果，並把同一回合的影片並排成圖                                                                                            |
