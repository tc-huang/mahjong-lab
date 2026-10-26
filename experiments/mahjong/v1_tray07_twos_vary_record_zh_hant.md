# v1 Tray7TwosFaces：有變化的示範（vary）與錄製（2026-10-18）

接續 [DAgger 模型的實機測試](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) 的「示範資料的問題」：實機上 policy 在牌上方懸停、固定夾爪壓到牌面、夾住又放開。依使用者同意的修法改了腳本示範，在 vast 上驗收後錄了 1,000 回合。

## 結論

1. **錄好了：** [`tc-huang/mahjong_v1_tray07_twos_vary`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary)，1,000 回合、198,479 幀，40 段共 1,002 回合成功、1 回合失敗（不進資料集），資料集檢查通過，Hub 上的回合數、兩台相機的影片與說明都核對過。
2. **示範本身穩定：** PhysX 驗收三次都是 128/128（只變化示範；加上底座移動；錄製前再一次）。回合比 detour 示範短約 1.5 到 2.5 s（5.6 到 8.6 s），因為移動之間不再停下。
3. **底座的 domain randomization 有作用：** 錄下的回合裡，底座位移 x、y、z 約 ±5 mm、轉角約 ±2.9°，夾取位置、懸停高度、下降速度都落在設定的範圍內。

## 改了什麼

| 項目         | detour 資料                | vary 資料                                                                                        | 程式                                              |
| ------------ | -------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------- |
| 牌離固定夾爪 | 固定 4 mm                  | 每次夾取 5 到 10 mm                                                                              | `scripted/grasp.py` 的 `TILE_OFF_FIXED_JAW_RANGE` |
| 懸停高度     | 固定 40 mm                 | 25 到 55 mm                                                                                      | `tray_policy.py` 的 `PICK_HOVER_RANGE`            |
| 下降平均速度 | 0.05 m/s                   | 0.035 到 0.07 m/s                                                                                | `APPROACH_SPEED_RANGE`                            |
| 移動之間     | 每段從靜止開始、到靜止結束 | 下一段在上一段結束前就開始（`Moves.blend`），合爪後立刻抬起                                      | `--vary`                                          |
| DAgger 接手  | 抬起後停下再夾取           | 抬起直接接上夾取                                                                                 | `takeover.py`                                     |
| 手臂底座     | 固定                       | 每回合 ±5 mm、繞垂直軸 ±3°（Isaac Lab `reset_root_state_uniform`），墊子、牌、托盤、正面相機不動 | `--arm-shift-mm 5 --arm-turn-deg 3`               |
| 牌之間的空間 | 依 4 mm 的夾法             | 沿牌的 x 多留 6 mm                                                                               | `TraySpec.grasp_spread_m`                         |

示範規劃從每個環境底座實際的位置計算（`tray_bridge.arm_frames`、`TrayPolicy.set_frame`、`Clear.set_frame`）。每個回合的底座位移與轉角、抽到的夾取位置、懸停高度和速度記在錄製檔的 `plan/` 底下。預設行為不變，舊資料集仍能重現。

沒有做的：墊子相對正面相機的移動（墊子是場景 USD 裡的靜態物件，Isaac Lab 的 domain randomization 只移動剛體與關節機構），夾爪讀值的落差（[待辦：夾爪讀值](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#待辦夾爪讀值)）。

## 驗收

`cloud/vast/accept_tray.py` 經 `cloud/vast/eval_tray.sh`，`run_tray.py --faces twos --envs 16 --episodes 8 --start-offset-deg 5 --detour --vary [--arm-shift-mm 5 --arm-turn-deg 3] --physics isaacsim_physx`：

| 項目                       | vary                         | vary 加底座移動              | detour（2026-10-13）         |
| -------------------------- | ---------------------------- | ---------------------------- | ---------------------------- |
| 成功                       | 128/128                      | 128/128                      | 128/128                      |
| 每回合秒數                 | 5.6 到 8.5 s                 | 5.7 到 8.6 s                 | 7.0 到 10.9 s                |
| 抬起高度                   | 35.9 到 39.5 mm              | 36.1 到 39.6 mm              | 35.4 到 39.6 mm              |
| 牌在手中，相對規劃的 x     | −9.5 到 −4.4 mm              | −9.6 到 −4.4 mm              | −3.9 到 −2.4 mm              |
| 牌在手中，相對規劃的 y / z | −2.9 到 0.6 / −2.6 到 0.9 mm | −0.9 到 0.8 / −1.1 到 0.9 mm | −0.8 到 0.8 / −1.2 到 0.6 mm |

x 偏差就是合爪把牌推向固定夾爪的距離。第一次跑底座移動時，`reset_root_state_uniform` 在這版 Isaac Lab 是 event term 類別，直接呼叫會出錯；改成設定裡的 event term 後通過（`205679b`）。

## 錄製

`cloud/vast/record_tray.sh`，`record.py --task tray --faces twos --detour --vary --arm-shift-mm 5 --arm-turn-deg 3 --episodes 1000 --chunk 25 --seed 300 --envs 16 --parallel 2 --start-offset-deg 5 --skip-frames 10`，seed 300 到 339，不和舊資料（0 到 239）、DAgger（2,000,000 起）、評估（1,000,000 起）重疊。

- 每段約 25 回合：開程式約 11 s（第一段編譯 shader 約 280 s）、規劃 70 到 120 s、模擬 70 到 100 s；轉成 LeRobot 一次只轉一段，每段等 0 到 140 s，所以兩段同時錄，整體約每 2.5 到 4 分鐘完成一段。01:09 開始，02:32 錄完。
- 第 22 段（seed 321）有 1 回合失敗，該段仍有 25 回合成功；其他段都沒有失敗。
- 第一次啟動時，錄製腳本寫死 `~/.local/bin/uv`，vast 的基本 image 把 uv 放在 `/usr/local/bin`，驗收通過後停在找 Hub 上既有錄製那步；修好（`0eb4328`）後在同一台機器續跑，驗收沒有重跑。
- 主機上只放能寫這個資料集的 fine-grained token；錄完由本機的 `outputs/vast/after_vary.sh` 核對 Hub 上的資料集後刪除機器。

## 機器與費用

| 機器                                                       | 用途                                  | 時間           | 費用     |
| ---------------------------------------------------------- | ------------------------------------- | -------------- | -------- |
| vast.ai，加拿大 RTX 3090                                   | 驗收，ssh 一直拒絕金鑰，18 分鐘後刪除 | 23:31 到 23:50 | 約 $0.1  |
| vast.ai，美國加州 RTX 6000 Ada                             | 驗收（vary 通過、底座移動出錯）       | 23:51 到 00:12 | 約 $0.25 |
| vast.ai，美國加州 RTX 6000 Ada                             | 驗收（底座移動通過）                  | 00:13 到 00:33 | 約 $0.25 |
| vast.ai，美國加州 RTX 6000 Ada（$0.646/h 加硬碟 $0.146/h） | 錄前驗收、錄製 1,000 回合、檢查、推送 | 00:47 到 02:35 | 約 $1.4  |

## 下一步

- 用這份資料訓練 pi0.5（front_cam 分切），之後在模擬評估、實機測試。2026-10-18 練了 30K，閉迴路幾乎全部推牌，見 [vary 30K 的診斷](v1_pi05_tray07_twos_vary_zh_hant.md)；拿掉底座移動重錄、重練後成功 57/84，見 [vary 不加 DR](v1_pi05_tray07_twos_vary_nodr_zh_hant.md)。
- 夾爪讀值的落差：實機夾爪零點用 2 mm 墊片重做，或模擬夾爪的柔順度。
