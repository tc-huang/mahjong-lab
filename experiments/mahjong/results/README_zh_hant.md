# 實機結果

[English](README.md) | 繁體中文

實體 SO-100 實驗留下的小型檔案，從本機不進版控的 `outputs/` 複製過來，乾淨的 checkout 也拿得到。紀錄裡寫的是當時的 `outputs/` 路徑；這裡每個目錄都保留來源 `outputs/` 目錄的結構。

| 這裡                                   | 原本                                      | 內容                                                                            | 紀錄                                                                       |
| -------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `camera_calib/<相機>/`                 | `outputs/camera_calib/<相機>/`            | `scripts/real/calibrate_camera.py` 算出的 `intrinsics.json`，與計算用的棋盤照片 | [real_robot](../real_robot_zh_hant.md)                                     |
| `camera_calib/calib.io_*.pdf`          | `outputs/camera_calib/`                   | 印出來的棋盤（A4；8 × 11、20 mm 與 7 × 10、24 mm）                              | [v0_reachsingle_runbook](../v0_reachsingle_runbook_zh_hant.md)             |
| `compare_camera/`、`locate_front_cam/` | `outputs/` 下的同名目錄                   | `scripts/real/compare_camera.py` 與 `locate_front_cam.py` 存下的畫面            | [real_robot](../real_robot_zh_hant.md)                                     |
| `touch_pad/`                           | `outputs/touch_pad/`                      | `scripts/real/touch_pad.py` 比對用的墊子角點                                    | [real_robot](../real_robot_zh_hant.md)                                     |
| `captured_images/<日期>/`              | `outputs/captured_images/`                | `lerobot-find-cameras` 每台相機各拍一張，用來分辨相機 index                     | [v0_reachsingle_runbook](../v0_reachsingle_runbook_zh_hant.md)             |
| `real_eval/reach07_v0/diag/`           | `outputs/real_eval/reach07_v0/diag/`      | 離線診斷的圖                                                                    | [v1_pi05_real_first_test](../v1_pi05_real_first_test_zh_hant.md)           |
| `real_eval/tray07_detour30k/`          | `outputs/real_eval/tray07_detour30k/`     | 開跑前的相機檢查與各回合的畫面                                                  | [detour_30k](../v1_pi05_tray07_twos_detour_30k_zh_hant.md)                 |
| `real_eval/tray07_split_dagger1/`      | `outputs/real_eval/tray07_split_dagger1/` | 各回合的畫面；`sim_hold_*.jpg` 與 `hold_sim_vs_real.png` 含模擬畫面             | [split_dagger1_real](../v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) |
| `real_eval/tray07_vary_nodr/`          | `outputs/real_eval/tray07_vary_nodr/`     | 相機檢查與各回合的畫面                                                          | [vary_nodr](../v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                   |

`front_cam` 沒有另外校正：`camera_calib/front_cam/intrinsics.json` 的數值和 `side_cam` 相同，讓 `front_cam` 的指令可以寫自己的檔名。

只收了圖片。`outputs/real_eval/` 錄下的回合（LeRobot 資料集，影片約 570 MB）、旁邊的分析程式與 log 都留在本機；拍到人的畫面也沒有收。

超過 repository 單檔 1 MiB 上限的 PNG 在這裡改成 WebP：`real_eval/reach07_v0/diag/` 的 8 張用無損壓縮，`captured_images/` 的 2 張用品質 90。`captured_images/20261002/` 與 `20261010/` 是兩次 `lerobot-find-cameras` 存下的畫面，原檔名都是 `opencv_0.png`。
