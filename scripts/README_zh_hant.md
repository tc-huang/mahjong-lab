# scripts

[English](README.md) | 繁體中文

獨立工具，一律在 repository 根目錄執行。它們不和 `src/` 共用任何 import，
而且各自使用不同的 interpreter：

- **uv**：有 PEP 723 標頭（`# /// script`）的檔案，以
  `uv run scripts/<資料夾>/<name>.py` 執行，Python 3.13。uv 會安裝標頭列出的套件。
- **Blender**：`blender --background --factory-startup --python scripts/<資料夾>/<name>.py`。
- **mahjong env**：既有的隔離 Python 3.13 環境，套件依 `mahjong/requirements-mahjong.txt`。
- **`pxr` Python**：含 OpenUSD `pxr` 的 Python，例如 Blender 內建的 Python。
- **Isaac Sim**：在 Isaac Sim container 內的 `/isaac-sim/python.sh`。
- **host**：shell script，在 host 上用 Docker 或 ffmpeg 執行。

每一節的腳本都在標題寫的資料夾裡，只有 `train_lerobot.sh` 直接放在 `scripts/`。
何時執行、怎麼執行，請看每張表標示的說明文件。

## SO follower 機械手臂

產生和檢查手臂的腳本放在手臂旁邊的 `assets/robots/so_follower/`，列表和用法見[它的說明文件](../assets/robots/so_follower/README_zh_hant.md)。

## 燈箱場景與其中物件：`lightbox/`

說明文件：[assets/scenes/lightbox](../assets/scenes/lightbox/README_zh_hant.md)。

| 腳本                         | 執行環境 | 用途                                               |
| ---------------------------- | -------- | -------------------------------------------------- |
| `fetch_bambu_pla_colors.py`  | uv       | 下載 Bambu Lab PLA 色票；因為是 AGPL-3.0，不進版控 |
| `build_trays.py`             | uv       | 產生放置托盤的 STL 與 USD                          |
| `build_rack.py`              | uv       | 產生麻將牌架的 STL 與 USD                          |
| `build_c920.py`              | uv       | 繪製側邊的 Logitech C920 攝影機                    |
| `build_lightbox.py`          | uv       | 產生燈箱、泡棉墊，以及使用它們的場景與預覽         |
| `render_lightbox_blender.py` | Blender  | 用 Cycles 算出色彩準確的場景預覽                   |

## 麻將牌：`mahjong/`

說明文件：[assets/objects/mahjong](../assets/objects/mahjong/README_zh_hant.md)
的「重建與檢查」。`rebuild_mahjong.py` 會跑完整個流程，其他腳本是其中的步驟。

| 腳本                        | 執行環境     | 用途                                            |
| --------------------------- | ------------ | ----------------------------------------------- |
| `rebuild_mahjong.py`        | mahjong env  | 離線重建並檢查全部麻將資產                      |
| `extract_mahjong_faces.py`  | mahjong env  | 從原始照片擷取 42 種牌面，產生貼圖              |
| `prepare_mahjong_recess.py` | mahjong env  | 產生凹刻字形網格                                |
| `build_mahjong_set.py`      | Blender      | 寫出各牌面的 USD 與 144 張牌的場景              |
| `build_mahjong.py`          | Blender      | 建立單張牌；也是其他 Blender 腳本 import 的模組 |
| `render_mahjong_gloss.py`   | Blender      | 算出字漆光澤特寫                                |
| `check_mahjong.py`          | `pxr` Python | 檢查單張牌的 USD                                |
| `check_mahjong_set.py`      | `pxr` Python | 檢查牌數、貼圖引用與 USD 組合                   |
| `check_mahjong_recess.py`   | `pxr` Python | 檢查 42 種凹刻網格與碰撞體                      |
| `check_mahjong_textures.py` | mahjong env  | 用核准輪廓檢查貼圖                              |
| `check_mahjong_rebuild.py`  | `pxr` Python | 比對兩次建置結果，不在重建流程內                |
| `mahjong_config.py`         | （模組）     | 色票、牌組清單與裁切座標                        |
| `mahjong_recess_mesh.py`    | （模組）     | 在 Blender 中把凹刻面片接到牌身                 |
| `requirements-mahjong.txt`  |              | mahjong env 的套件版本                          |

## 麻將模擬環境 v1：`mahjong/`

說明文件：[src/env/mahjong](../src/env/mahjong/README_zh_hant.md)。

| 腳本             | 執行環境 | 用途                                                                         |
| ---------------- | -------- | ---------------------------------------------------------------------------- |
| `build_scene.py` | uv       | 產生 `assets/scenes/mahjong/`：燈箱場景、手臂包裝層、42 種牌與 `layout.json` |
| `check_scene.py` | uv       | 檢查 `build_scene.py` 的輸出                                                 |
| `scene/`         | （模組） | 場景各部件，由 `build_scene.py` 組裝                                         |

## Newton viewer 與 benchmark：`newton/`

| 腳本                        | 執行環境 | 用途                                                        | 說明文件                                                                     |
| --------------------------- | -------- | ----------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `newton_view.sh`            | host     | 在 Newton CPU image 中啟動燈箱或麻將 viewer                 | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md)                    |
| `record_pick_place.sh`      | host     | 在 Newton CPU image 中錄製腳本化的夾取放置 episode          | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md)                    |
| `record_reach.sh`           | host     | 在 Newton CPU image 中錄製腳本化的 reach episode            | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md)                    |
| `benchmark_newton_tasks.sh` | host     | headless 跑擱置以外每個 task 的 scripted policy，印出成功率 | [紀錄](../src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)           |
| `plot_tray_place.py`        | uv       | 畫出 TrayRect 一個回合在 MuJoCo C 與 MuJoCo-Warp 上牌的高度 | [紀錄](../src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)           |
| `repro_newton_bvh_frame.py` | uv       | 重現 Newton SolverMuJoCo 因 BVH 座標系過時而漏掉接觸        | [紀錄](../src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md) |

## 回放：`replay/`

| 腳本                         | 執行環境  | 用途                                    | 說明文件                                                                             |
| ---------------------------- | --------- | --------------------------------------- | ------------------------------------------------------------------------------------ |
| `build_replay_stage.py`      | uv        | 把錄好的 episode 打包成一個帶動畫的 USD | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md)                            |
| `render_replay_isaac_sim.py` | Isaac Sim | 用 RTX 算出上述打包的畫面               | [cloud/skypilot/render_replay.yaml](../cloud/skypilot/render_replay.yaml)            |
| `replay_to_usdz.py`          | uv        | 把上述打包轉成 AR Quick Look 用的 USDZ  | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#43-ar-預覽實驗中) |

## 訓練

| 腳本               | 執行環境 | 用途                                       | 說明文件                                                                |
| ------------------ | -------- | ------------------------------------------ | ----------------------------------------------------------------------- |
| `train_lerobot.sh` | host     | 用本機資料集訓練 LeRobot ACT 或 PI0 policy | [skypilot](../cloud/skypilot/README_zh_hant.md#訓練-lerobot-act-或-pi0) |

## 實機手臂與相機：`real/`

| 腳本                       | 執行環境 | 用途                                                                                     | 說明文件                                                                                |
| -------------------------- | -------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `so_follower_zero_pose.py` | uv       | 印出模擬手臂的零點姿勢與各關節的正方向                                                   | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正)         |
| `so_follower_home.py`      | uv       | 校正實體 SO 手臂（follower 或 leader），讓讀到的角度和模擬一致；取代 `lerobot-calibrate` | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正)         |
| `so_follower_read.py`      | uv       | 關閉扭力，印出實體 SO follower 的關節角度，用來檢查校正                                  | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#41-關節校正)         |
| `calibrate_camera.py`      | uv       | 在 640 × 480 下校正 webcam 的內參                                                        | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md#對照實機相機)                  |
| `compare_camera.py`        | uv       | 透過場景的鏡頭，把 webcam 即時畫面疊在資料集中它的畫面上                                 | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md#對照實機相機)                  |
| `locate_front_cam.py`      | uv       | 用墊子上的 A4 棋盤算出實機 v1 `front_cam` 的位置與朝向，和模擬比較                       | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照)         |
| `rollout_sim_lens.py`      | uv       | 執行 lerobot-rollout，並把每台相機的畫面換算到模擬的鏡頭                                 | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#44-實機評估尚未實作) |
| `touch_pad.py`             | uv       | 用手把固定側夾爪的尖點碰到棋盤角點，算出實機手臂相對於墊子的位置                         | [experiments/mahjong](../experiments/mahjong/real_robot_zh_hant.md#42-相機對照)         |
| `hold_pose.py`             | uv       | 讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位             | [src/env/lightbox](../src/env/lightbox/README_zh_hant.md#對照實機相機)                  |

## README 中的 GIF：`media/`

說明文件：[docker/isaaclab-newton-cpu](../../docker/isaaclab-newton-cpu/README_zh_hant.md#錄製-gif)。

| 腳本                    | 執行環境                   | 用途                                                  |
| ----------------------- | -------------------------- | ----------------------------------------------------- |
| `record_page.py`        | Playwright container       | 把 web viewer 頁面錄成 `.webm`                        |
| `record_newton_view.sh` | host、Playwright container | 用 Newton viewer 的其中一個視角錄影                   |
| `to_gif.sh`             | host、ffmpeg               | 把影片片段轉成 1 MB 以內的 GIF，可加速                |
| `to_webp.py`            | uv、ffmpeg                 | 把影片片段轉成 animated WebP，檔案只有 GIF 的幾分之一 |

## VLABench：`vlabench/`

說明文件：[experiments/vlabench](../experiments/vlabench/README_zh_hant.md#瀏覽官方資料集的麻將回合)。

| 腳本                  | 執行環境 | 用途                                                                                                                                                   |
| --------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mahjong_episodes.py` | uv       | 列出 VLABench LeRobot 資料集的麻將回合與 viewer 連結，下載指定回合的影片                                                                               |
| `finetune_dataset.py` | uv       | 把指令含 `--task` 的回合建成本機 LeRobot 資料集：改成 LeRobot 的名稱、修正 frame 範圍、換上作者 pi0.5 的 stats，給 `cloud/skypilot/train_pi05.yaml` 用 |
| `roll_wrap.py`        | uv       | 依任務統計 action chunk 的 euler 角 delta 跨過 π 的比例，產生 `experiments/vlabench/results/roll_wrap.md`                                              |
| `compare_runs.py`     | uv       | 依 track 比較幾次評估的結果，並把同一回合的影片並排成圖                                                                                                |
