# 主機

[English](HOSTS.md) | 繁體中文

vast.ai 主機的實際狀況，以及各 [job](README_zh_hant.md) 花的時間與費用。啟動器的各項檢查都來自這裡。

## 挑主機

- **GPU**：Isaac Sim 渲染要有 RT core 的 GPU（A40、L40、RTX 4090、RTX 5090、RTX PRO 系列；A100、H100 不行），driver 580.95 以上。
- **offer 編號會變**：有些主機的 offer 每分鐘換一個編號，所以用 machine id 租（`--machine`），會在租之前才查它當下的 offer。
- **開不成的主機**：GPU 掛不進容器（`failed to inject CDI devices`，機器停在 created），或 ssh 一直拒絕金鑰。看 `status_msg`，確定開不成就刪掉、換一台，不要等 `BOOT_MINUTES`（30）。2026-10-23 有三台 ssh 被拒 12 到 20 分鐘、一台 20 分鐘沒有狀態，開得起來的都在 1 分鐘內連上；現在 `launch` 會自己刪掉這些機器（見[安全機制](README_zh_hant.md#安全機制)）。
- **網路**：要上傳程式碼、下載模型與 Isaac Sim。太慢的主機會被 `--min-down-mbps` 刪掉：曾有一台下載 setup 的套件只有 1 MB/s，offer 標示的頻寬並不可靠。本機上傳若只有約 1 MB/s，程式碼上傳就要幾分鐘。

### 同時跑幾個環境

`ENVS` 決定一次同時跑幾個環境（評估、DAgger 收集都是），要是 7 的倍數（每種牌一樣多），回合數要是它的倍數。2026-10-17 DAgger 收集時量的：

| GPU（顯示記憶體）                        | 環境數 | 顯示記憶體 | 每秒步數   | 每分鐘完成的回合 |
| ---------------------------------------- | ------ | ---------- | ---------- | ---------------- |
| RTX PRO 6000 WS（96 GB）                 | 14     | 30.3 GB    | 3.7        | 約 3.5           |
| RTX PRO 6000 WS（96 GB）                 | 28     | 37.8 GB    | 2.5        | 約 5.1           |
| A40、RTX 6000 Ada、RTX PRO 5000（48 GB） | 14     | 未量       | 1.5 到 3.2 | 約 1.6 到 3.5    |

**長時間收集用 14 個。** 28 個環境不穩：跑到第 6 輪（約 140 回合、25 分鐘）Isaac Sim 的 Kit 當掉（crash reporter 寫下 CUDA dump），lerobot-eval 隨之結束；14 個環境在 A40、RTX 6000 Ada、RTX PRO 5000、RTX PRO 6000 上都跑完過。

RTX PRO 6000 那台的 CPU 是 24 核心的 Core Ultra 9 285K。28 個環境比 14 個多用約 7.5 GB（每個環境約 0.54 GB，其餘約 23 GB 是 pi0.5 和 Isaac Sim），96 GB 以記憶體算可以放到 100 個以上，但沒試過。GPU 利用率在兩種環境數下都在 1% 到 100% 間跳動：模擬、渲染、推論一步接一步，瓶頸在 CPU 和這個流程，環境數加倍只快約 1.45 倍。

### CPU 配額比容器看到的核心少

有些主機讓容器看到整台機器的核心，卻只給其中幾個的配額。OpenMP 依看到的核心數開 thread pool，閒著的 thread 空轉吃掉配額，真正在做事的 thread 只分到一小部分。`launch` 在 ssh 連上後會印出看到的核心數與配額，`cloud/jobs/run_lab.sh` 預設 `OMP_NUM_THREADS=4`。要手動確認，比對 `nproc` 和 `/sys/fs/cgroup/cpu.max`（cgroup v1 是 `cpu/cpu.cfs_quota_us` 除以 `cpu/cpu.cfs_period_us`），看 `cpu.stat` 的 `nr_throttled` 是否跟著 `nr_periods` 一起增加。

2026-10-23 在 RTX 4090 主機（荷蘭，AMD EPYC 7742）錄 StandRack7TwosFaces 時遇到：看到 255 核、配額 30.6 核，每個錄製 process 625 個 thread，容器每個週期都被 throttle，每個 process 的 main thread 只拿到約四分之一個核心。加上 `--env OMP_NUM_THREADS=4` 後每個 process 降到 362 個 thread，不再被 throttle，main thread 拿到整個核心。不開相機的驗收速度不受影響，一樣 76 分鐘。

| 一批 25 回合 | 被 throttle 時   | 加上 `OMP_NUM_THREADS=4` | StandRack1RedFaces（對照） |
| ------------ | ---------------- | ------------------------ | -------------------------- |
| Kit 啟動     | 425 到 476 s     |                          | 16 到 22 s                 |
| 規劃         | 2,170 到 2,683 s | 856 到 958 s             | 884 到 1,018 s             |
| Stepping     | 3,972 到 4,067 s | 293 到 316 s             | 277 到 392 s               |
| 總計         | 約 1 小時 55 分  |                          | 約 23 分                   |

## 時間與費用

下面是 2026 年 10 月在 community 主機上的紀錄，價格隨主機不同。`launch` 租之前會印出 `--max-hours` 的費用上限。

| Job  | 規模                                              | 時間                                                                                | 費用                                                               |
| ---- | ------------------------------------------------- | ----------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 驗收 | StandRack，預設的 128 個回合（`isaacsim_physx`）  | 約 76 分鐘                                                                          | 沒有單獨記錄；其他任務也沒有量過                                   |
| 錄製 | 1,000 個回合（RTX 4090，3 個 worker × 16 個環境） | Reach 約 0.4 小時、托盤 0.7、Rack 0.8、Stand 2.3、StandRack 3.2                     | 主機 $0.74 每小時，約 $0.3、0.5、0.6、1.7、2.4（由量測的速度推算） |
| 訓練 | pi0.5，30K 步（RTX PRO 6000，96 GB）              | 約 6 小時                                                                           | 約 $9                                                              |
| 評估 | 托盤 84 個回合                                    | 開機到第一個回合 15 到 25 分鐘，84 回合在 RTX PRO 5000 上 20 分鐘、A40 上約 40 分鐘 | $0.6 到 $0.9                                                       |

錄製的速度見[量測](../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)，訓練見[托盤 pi0.5 的紀錄](../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)。評估結果主要是 trace，約 320 MB，傳回本機的這段時間機器還在計費。

### 執行紀錄

- **2026-10-16**：pi0.5 帶 front_cam 分切從 `pi05_base` 訓練 3 萬步，community RTX PRO 6000（南韓），$1.399/小時，batch 12，每秒 1.47 步，5 小時 57 分約 $8.9，checkpoint 用只能寫該 repo 的 token 推上 Hub；之前三台開不成或太慢的機器約 $1.4。同一天在 community 主機上評估：RTX PRO 5000（加拿大）約 $0.83（含兩次修正重跑）、A40（英國）約 $0.93（含一次中途停掉）。見 [front_cam 分切，在 vast 上從 base 訓練 30K](../experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)。
- **2026-10-13**：pi0.5 加 state 雜訊的訓練，RTX PRO 6000 Server（德州），$1.736/小時加硬碟 $0.08/小時，5,000 步 55 分鐘，連開機和兩次問題約 $2.7。見 [pi0.5 DART 接著訓練](../experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)。
