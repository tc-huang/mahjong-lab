# Real-robot results

English | [繁體中文](README_zh_hant.md)

Small files from the real SO-100 sessions, copied out of the local, untracked
`outputs/` so they survive a clean checkout. The records cite them at their
`outputs/` paths, as written on the day; each directory here keeps the layout
of the `outputs/` directory it came from.

| Here                                   | Was                                       | What                                                                                                        | Record                                                                     |
| -------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `camera_calib/<camera>/`               | `outputs/camera_calib/<camera>/`          | `intrinsics.json` from `scripts/real/calibrate_camera.py`, and the checkerboard photos it was computed from | [real_robot](../real_robot_zh_hant.md)                                     |
| `camera_calib/calib.io_*.pdf`          | `outputs/camera_calib/`                   | the printed checkerboards (A4; 8 × 11 at 20 mm, 7 × 10 at 24 mm)                                            | [v0_reachsingle_runbook](../v0_reachsingle_runbook_zh_hant.md)             |
| `compare_camera/`, `locate_front_cam/` | same name under `outputs/`                | snapshots from `scripts/real/compare_camera.py` and `locate_front_cam.py`                                   | [real_robot](../real_robot_zh_hant.md)                                     |
| `touch_pad/`                           | `outputs/touch_pad/`                      | the pad corners `scripts/real/touch_pad.py` compares against                                                | [real_robot](../real_robot_zh_hant.md)                                     |
| `captured_images/<date>/`              | `outputs/captured_images/`                | one frame per camera from `lerobot-find-cameras`, to tell the camera indices apart                          | [v0_reachsingle_runbook](../v0_reachsingle_runbook_zh_hant.md)             |
| `real_eval/reach07_v0/diag/`           | `outputs/real_eval/reach07_v0/diag/`      | the offline diagnosis figures                                                                               | [v1_pi05_real_first_test](../v1_pi05_real_first_test_zh_hant.md)           |
| `real_eval/tray07_detour30k/`          | `outputs/real_eval/tray07_detour30k/`     | camera checks before the runs, and frames of the episodes                                                   | [detour_30k](../v1_pi05_tray07_twos_detour_30k_zh_hant.md)                 |
| `real_eval/tray07_split_dagger1/`      | `outputs/real_eval/tray07_split_dagger1/` | frames of the episodes; `sim_hold_*.jpg` and `hold_sim_vs_real.png` hold simulated frames                   | [split_dagger1_real](../v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) |
| `real_eval/tray07_vary_nodr/`          | `outputs/real_eval/tray07_vary_nodr/`     | camera checks and frames of the episodes                                                                    | [vary_nodr](../v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                   |

`front_cam` was not calibrated on its own: `camera_calib/front_cam/intrinsics.json`
holds the same values as `side_cam`'s, so the commands for `front_cam` can name
its own file.

Only images came along. The episodes recorded under `outputs/real_eval/`
(LeRobot datasets, about 570 MB of video) and the analysis scripts and logs
next to them stay local. So do the frames that show a person.

PNG files over the repository's 1 MiB limit are WebP here: the eight in
`real_eval/reach07_v0/diag/` losslessly, the two in `captured_images/` at
quality 90. `captured_images/20261002/` and `20261010/` keep the frames of two
separate `lerobot-find-cameras` runs, both written as `opencv_0.png`.
