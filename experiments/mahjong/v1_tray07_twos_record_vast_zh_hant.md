# v1 Tray7TwosFaces：vast community 錄製 1,000 回合的資源、速度與耗時（2026-11-01）

在 vast.ai community 的一台 RTX 4090 上，用 `cloud/jobs/record.yaml` 錄托盤七張二筒系列（`--detour --vary`）的 1,000 回合，記下主機、各段耗時、資源與費用。事前的估算是 1,000 回合約 0.7 小時（[`cloud/README.md`](../../cloud/README.md) 的 Time and cost），實際錄製花了 2 小時 19 分，這裡把差在哪裡寫下來。時間都是本地時間（UTC+8）；`meta/recording.json` 用 UTC。

## 結論

1. **錄好了：** [`tc-huang-mahjong/mahjong_v1_tray07_twos_physx_detour_vary_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_physx_detour_vary_off5)，1,000 回合、198,243 幀（平均 198.2 幀，6.6 s，30 fps）、Hub 上 2.31 GB（167 個檔、80 個 mp4）。4 段共錄到 1,005 個成功回合，0 個失敗；Hub 上 `meta/info.json` 是 1,000 回合。
2. **從租機到停機約 2.55 小時，約 $1.35；錄製本身 139.4 分鐘。** 每小時約 430 回合（只算錄製），含開機與收尾約 390。
3. **比估算慢約三倍，原因不是只有 worker 數：** 估算是約 1,400 回合/小時（0.7 小時錄 1,000）。這次指令沒有 `--workers`，預設是 1，而估算的量測用 3 個 worker，起初推測這是主因。[隔天用 ovphysx 加 3 個 worker 重錄](v1_tray07_twos_record_vast_ovphysx_zh_hant.md)，整體仍只有約 450 到 550 回合/小時，所以 worker 數不是全部的解釋，那個推測不成立。
4. **速度很穩定：** 4 段各 250 回合，34.1 到 36.1 分鐘，416 到 445 回合/小時；40 個 chunk 的規劃 78 到 145 s、step 82 到 97 s，等轉換都是 0 s。
5. **沒有 crash、沒有重跑：** 每段 `record` 都以 0 結束，每段推送前的檢查都通過（見[沒有量到的](#沒有量到的)）。
6. **另有一次失敗的租用：** 第一台（日本）ssh 被拒滿 5 分鐘，自動銷毀，約 $0.2，沒有錄到資料。

## 主機與環境

| 項目        | 值                                                                                                                   |
| ----------- | -------------------------------------------------------------------------------------------------------------------- |
| 主機        | vast.ai community，美國賓州（machine 10447，offer 55917102），instance 58648358，可靠度 0.992                         |
| GPU         | NVIDIA GeForce RTX 4090，23.5 GB，driver 595.91.07，CUDA 13.0                                                        |
| CPU、記憶體 | AMD EPYC 7V13 64-Core，看到 256 核、cgroup 配額 30.7 核；RAM 看到 1,007.6 GB（主機整體，cgroup 上限沒有查）           |
| 硬碟        | 租 150 GB                                                                                                            |
| 價格        | 主機 $0.495/h 加硬碟 $0.032/h，共 $0.527/h；上傳、下載各 $0.0039/GB                                                 |
| 網路        | 啟動時測得下載 240.6 MB/s                                                                                            |
| 軟體        | Ubuntu 24.04.5，image `vastai/base-image:cuda-12.8.1-auto`，Python 3.12.15，Isaac Sim 6.2.0.0，Isaac Lab 28.0.0，torch 2.11.0+cu130，LeRobot 0.6.2 |
| 程式        | commit `1fada79`，`PHYSICS=isaacsim_physx`，1 個 worker、16 個環境、chunk 25、`--skip-frames 10`                    |

指令（`--max-hours 4`、`--follow`；`RECORD_ARGS` 沒有 `--workers`，所以是 1 個 worker）：

```sh
uv run python cloud/vast/vast.py --state rec2 launch --commit 1fada79d3b1ab67f291b8ae1f3f92cad8faa6452 --community --machine 10447 \
  --gpus "RTX 4090" --max-hours 4 --task cloud/jobs/record.yaml --env ACCEPT_EULA=Y \
  --env RECORD_ARGS="--task tray --faces twos --detour --vary --start-offset-deg 5 --episodes 1000 --chunk 25 --envs 16 --skip-frames 10 --root dataset" \
  --env HUB_DATASET=tc-huang-mahjong --follow --yes
```

## 時間線

| 時間     | 事件                                                                                                       |
| -------- | ---------------------------------------------------------------------------------------------------------- |
| 18:16    | 第一台（日本，machine 8199，instance 58645940）租下，拉 image 約 14 分鐘                                    |
| 18:35    | 該台 ssh 被拒滿 5 分鐘，launcher 銷毀（共約 0.42 小時）                                                    |
| 18:44:05 | 第二台（machine 10447）租下，開始拉 image                                                                  |
| 18:44:27 | ssh 可連（拉 image 不到 1 分鐘）                                                                           |
| 18:45:38 | setup 開始                                                                                                 |
| 18:47:43 | job 開始（setup 約 2 分鐘）                                                                                |
| 18:49:55 | 第 1 段開始錄（job 開始後 2 分 12 秒；環境建置 29.1 s）                                                    |
| 21:11:44 | 第 4 段結束；Hub 上的最後更新是 21:12:31                                                                   |
| 約 21:14 | 寫入 `DONE`（推算）                                                                                        |
| 約 21:17 | 實例自己停機（`exited`，運行 2.55 小時）                                                                   |
| 20:52 後 | 本機的 `--follow` 因 DNS 解析失敗退出（Mac 網路短暫斷線），不影響主機                                      |
| 21:28:46 | 手動 `destroy`（`{'success': True}`）                                                                      |

「寫入 `DONE`」與「自己停機」的時間是從 `--self-stop-minutes`（3 分鐘）和運行時數推算的，主機已刪除，沒有直接讀 `~/self_stop.log`。

## 各段速度

每 250 回合檢查並推送一次（`PUSHES` 預設 4），所以 1,000 回合是 4 段。

| 段 | 本地時間             | 時間    | 成功回合 | 回合/小時 | 建環境 | chunk 平均（規劃 / step / 等轉換，秒） |
| -- | -------------------- | ------- | -------- | --------- | ------ | -------------------------------------- |
| 1  | 18:49:55 到 19:24:01 | 34.1 分 | 253      | 445       | 29.1 s | 101 / 90 / 0                           |
| 2  | 19:24:45 到 19:59:21 | 34.6 分 | 251      | 435       | 6.8 s  | 107 / 90 / 0                           |
| 3  | 20:00:16 到 20:36:24 | 36.1 分 | 250      | 416       | 6.9 s  | 118 / 88 / 0                           |
| 4  | 20:37:11 到 21:11:44 | 34.5 分 | 251      | 437       | 7.4 s  | 104 / 91 / 0                           |

- 錄製合計 139.4 分鐘；兩段之間（檢查加推送）是 44、55、47 秒，三次合計 2.4 分鐘。
- 40 個 chunk 全部合起來：規劃平均 107 s（78 到 145 s），step 平均 90 s（82 到 97 s）。每段 10 個 chunk 依序錄（1 個 worker），chunk 時間約 1,910 到 1,970 s，整段 2,046 到 2,166 s，其餘約 100 到 200 s 是建環境、轉換與合併，沒有分開計時。
- 第一段的建環境 29.1 s，之後 6.8 到 7.4 s，沒有 OVRTX 那種第一次要編譯 shader 的十幾分鐘。
- 每個 chunk（25 回合）的 HDF5 是 9.5 到 9.9 GB，轉成 LeRobot 後整份資料集在 Hub 上 2.31 GB。

## 資源使用

**這次沒有取樣**：沒有量 GPU 利用率、VRAM、CPU 使用或記憶體。記錄的只有主機規格與 CPU 配額（30.7 核，看到 256 核），和 `OMP_NUM_THREADS` 用 `run_lab.sh` 的預設 4。1 個 worker 的 CPU 與 VRAM 用量沒有數字，不能說瓶頸在 GPU 還是 CPU。

## 和估算的差距

| 項目     | 估算（[量測](v1_ovphysx_record_bench_zh_hant.md)、`cloud/README.md`） | 這次                                  |
| -------- | --------------------------------------------------------------------- | ------------------------------------- |
| 物理     | ovphysx                                                               | isaacsim_physx                        |
| worker   | 3 個，各 16 個環境                                                    | 1 個，16 個環境                       |
| 1,000 回合 | 約 0.7 小時（約 1,400/h）                                           | 錄製 2.32 小時（約 430/h）            |

- 差約三倍。起初懷疑是 worker 數（1 對 3），但[用 ovphysx 加 3 個 worker 的重錄](v1_tray07_twos_record_vast_ovphysx_zh_hant.md)也只有約 450 到 550 回合/小時，所以這個懷疑不成立：估算本身偏樂觀。
- 24 GB 的卡放 3 個 worker 的前提（每個約 7.5 GB）是 ovphysx 量到的；isaacsim_physx 每個 worker 用多少 VRAM 沒有量，不能直接套用。
- 所以 `cloud/HOSTS.md` 的「tray 0.7 小時」連 ovphysx 加 3 個 worker 也不成立（實測約 2 小時錄製）；已在那裡更正。這份紀錄的實測是：`isaacsim_physx` 加 1 個 worker 約 2.3 小時。

## 費用

| 項目                        | 值                                                                  |
| --------------------------- | ------------------------------------------------------------------- |
| 錄製的主機                  | 2.55 h × $0.527/h，約 **$1.34**；停機到銷毀約 11 分鐘只剩硬碟，不到 $0.01 |
| 失敗的第一台（日本）        | 0.42 h × $0.509/h（$0.481 加硬碟 $0.028），約 **$0.21**             |
| 合計                        | 約 **$1.56**                                                        |
| 流量                        | 沒有單獨算；資料集 2.31 GB，另有 image 與套件下載                   |
| `--max-hours 4` 的上限      | $2.11，租用前餘額 $17.33                                            |

用 `hourly_usd` 乘上時間得到的是估計，沒有和 vast.ai 的帳單核對。同一個帳號上同時有別的 instance 在跑，餘額的變化不能全算在這次。

## 沒有量到的

- 資源的使用率與峰值（GPU、VRAM、CPU、RAM）。
- 每段內部的時間分解（Kit 啟動、轉換、合併）。
- 最後一段（第 750 到 1,000 回合）的 `hover_dwell --check` 與 `check_dataset` 輸出：log 顯示到 750 回合那段通過，最後一段我沒有看到主機的輸出就刪了；Hub 上的回合數是對的，但沒有在本機重跑檢查。
- `--workers 3` 在 isaacsim_physx 上的速度與 VRAM（隔天的重錄改用 ovphysx，沒有補這項）。
- 實際的流量費與帳單。

## 下一步

- 下一個 tray 資料集：已用 ovphysx 加 3 個 worker 重錄，見[那份紀錄](v1_tray07_twos_record_vast_ovphysx_zh_hant.md)；`--max-hours` 至少設 3。
- 在本機下載資料集，跑 `src/data/check_dataset.py` 補驗最後一段。
