# v1 錄製：ovphysx 加 OVRTX 的 worker 與環境數量測（2026-10-30）

正式用 ovphysx（不需要 Kit 的 PhysX，相機用 OVRTX）錄 10 個資料集（Reach、托盤、Rack、Stand、StandRack 各一張與七張牌）之前，先在一台主機上量每個 task 適合開幾個 worker、每個 worker 幾個環境，以及轉換會不會拖慢錄製。過程中把轉換改成 streaming（`6620abd5`），所以後面的數字分成改之前與之後。

## 結論

1. **24 GB 的卡最多 3 個 16 環境的 worker。** VRAM 夠時每個 worker 用到約 7.5 GB，三個的峰值都在 22.6 GB 左右，跟 task 無關；托盤 6 個、Stand 4 個都在建 env 或錄製時 VRAM 用完，白跑。
2. **ovphysx 上的 scripted policy 全部成功。** 量測錄下的 464 個回合（托盤 240、Reach 96、Rack 16、Stand 48、StandRack 64）沒有一個失敗；還沒照 accept job 正式驗收。
3. **OVRTX 在這台主機（driver 595.91.07）會 segfault。** 13 次執行（不算一次被手動中斷的）裡有 4 次至少一個 process 當掉，都在 NVIDIA driver 編譯 shader 的地方（`libnvidia-gpucomp`、`libnvidia-glvkspirv`）。3 次在啟動後 1 分鐘內，1 次在跑了 280 s 時；跑得下去的執行最長 13 分鐘都沒有再當。正式錄製要在 worker 當掉時自動重跑同一個指令，`record.py` 會從下一個 chunk 接著錄。
4. **轉換曾經是托盤與 Reach 的瓶頸，streaming 之後不是了。** 寫 PNG 再讀回來的轉換，托盤一個 16 回合的 chunk 要 71 s；streaming 降到 35 s，兩種轉法的影片解碼後每台相機 3,302 個 frame 逐一相同。換 encoder 沒有用：`h264`、`libsvtav1`、`h264_nvenc` 的 streaming 轉換都是 34 到 35 s。
5. **估計的穩定速度（RTX 4090，3 workers × 16 環境，streaming）**：Reach 約每小時 2,300 回合、托盤 1,400、Rack 1,300、Stand 430、StandRack 310。10 個資料集（一張牌 500 回合、七張牌 1,000 回合）錄製本身約 13 小時，三台主機同時錄約 7 小時、約 $16，見[正式錄製的估算](#正式錄製的估算)。

   **更正（2026-11-02）：托盤的估計偏樂觀約 2.7 倍。** 在 vast.ai 的 RTX 4090 上用 ovphysx、3 個 worker 實錄 1,000 回合，整體約 450 回合/小時，穩定各段約 520 到 550，不是 1,400（見[實錄](v1_tray07_twos_record_vast_ovphysx_zh_hant.md)）。每回合的 chunk 時間也慢了約 1.4 倍（10.6 s 對 7.6 s），另有每段約三分之一的固定成本。其他 task 的估計沒有實錄驗證過，以及這份估算得到的「10 個資料集約 13 小時、約 $16」，都要照這個比例當作偏樂觀。
6. **費用 $1.58**：一台 vast.ai community 主機 2.03 小時。

## 設定

| 項目       | 值                                                                                                                                                                                                                         |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 主機       | vast.ai community，羅馬尼亞（machine 152363），RTX 4090 24 GB，driver 595.91.07；AMD Threadripper PRO 3975WX，看到 64 核、CPU 配額 61.4 核；252 GB RAM；250 GB 硬碟；$0.669/h 加硬碟 $0.068/h                              |
| 程式       | `5ab24d33`，量測途中在主機上換成 `9dae0d2e`、`6620abd5` 的 `isaaclab_to_lerobot.py` 與 `record.py`；streaming 從 `t7_w3_e16s` 起                                                                                           |
| 物理與相機 | `--physics ovphysx --device cuda:0`，相機用 OVRTX；`front_cam`、`gripper_cam` 640 × 480，30 fps；`OMP_NUM_THREADS=4`                                                                                                       |
| Task 選項  | 托盤、Rack、Stand、StandRack：`--faces twos --detour --vary --start-still --start-offset-deg 5 --skip-frames 10`；Reach：`--num-tiles 7 --faces twos --perturb --start-offset-deg 5 --skip-frames 10`；每組都從 `--seed 0` |
| 做法       | 每組 `record.py --workers W --envs 16 --chunk 16 --episodes N --root <暫存>`，每個 worker 錄 1 到 2 個 chunk，記下牆鐘時間與每個 chunk 的規劃、step、等轉換；錄完刪掉資料                                                  |
| 啟動       | `vast.py launch --community` 跑 `cloud/jobs/record.yaml` 的 community 版，`PHYSICS=ovphysx`、`SKIP_ACCEPTANCE=1`，`--run` 換成量測腳本，主機上不放 token。ovphysx 不裝 Isaac Sim，setup 約 1 分鐘（`76998f80`）            |

## 各組結果

牆鐘時間包含建 env、暖機與最後一個 chunk 的轉換，回合少時偏低；穩定速度用每個 chunk 的「規劃 + step + 等轉換」算：worker 數 × 16 回合 ÷ 平均每個 chunk 的時間。

| 執行         | Task、設定                       | 結果                                                              | 牆鐘                     | 每 chunk（規劃 / step / 等轉換）                 | 峰值 GPU、RAM   |
| ------------ | -------------------------------- | ----------------------------------------------------------------- | ------------------------ | ------------------------------------------------ | --------------- |
| `t7_w1_e16`  | 托盤，1 worker                   | chunk 0 16/16 後，第 280 s OVRTX segfault                         |                          | 55 / 44 / 0 s                                    | 7.8 GB、32 GB   |
| `t7_w3_e16`  | 托盤，3 workers                  | 啟動 11 s 一個 worker segfault，0 回合                            |                          |                                                  |                 |
| `t7_w6_e16`  | 托盤，6 workers                  | VRAM 用完（`Out of GPU memory`），只有 1 個 chunk 16/16，手動停掉 |                          | 68 / 67 / 0 s                                    | 24.1 GB、90 GB  |
| `t7_w1_e16b` | 托盤，1 worker，重跑             | 啟動 59 s segfault                                                |                          |                                                  |                 |
| `t7_w3_e16b` | 托盤，3 workers，重跑，PNG 轉換  | 96/96                                                             | 604 s，每小時 572 回合   | 39 到 53 / 42 到 77 / **56 到 76 s**             | 22.6 GB、55 GB  |
| `rk7_w4_e16` | Rack，4 workers                  | 一個 worker 啟動時 segfault（-11），只有 1 個 chunk 16/16         |                          | 32 / 99 / 0 s                                    | 22.6 GB、50 GB  |
| `t7_w3_e16s` | 托盤，3 workers，**streaming**   | 96/96                                                             | 401 s，每小時 862 回合   | 39 到 53 / 47 到 80 / 0 到 37 s，後三個 0 到 2 s | 22.5 GB、56 GB  |
| `r7_w3_e16`  | Reach 7 張，3 workers，streaming | 96/96（chunk 0 成功 17 個）                                       | 278 s，每小時 1,243 回合 | 25 到 45 / 26 到 46 / 0 到 26 s                  | 22.6 GB、49 GB  |
| `st7_w4_e16` | Stand，4 workers，streaming      | VRAM 用完，9 分鐘 0 回合，手動停掉                                |                          |                                                  | 24.1 GB、33 GB  |
| `st7_w3_e16` | Stand，3 workers，streaming      | 48/48                                                             | 561 s，每小時 308 回合   | 67 到 73 / 298 到 311 / 0 到 49 s                | 22.6 GB、79 GB  |
| `sr7_w1_e16` | StandRack，1 worker，streaming   | 16/16                                                             | 547 s，每小時 105 回合   | 71 / 376 / 0 s                                   | 7.6 GB、49 GB   |
| `sr7_w3_e16` | StandRack，3 workers，streaming  | 48/48                                                             | 789 s，每小時 219 回合   | 65 到 73 / 394 到 480 / 0 到 75 s                | 22.6 GB、100 GB |

另有一次為轉換量測錄的托盤 chunk（1 worker，16/16，規劃 44 s、step 41 s），沒有當掉。

穩定速度：

| Task      | 每 chunk 平均 | 3 workers 穩定速度  | 依據                                       |
| --------- | ------------- | ------------------- | ------------------------------------------ |
| Reach     | 75 s          | 每小時約 2,300 回合 | `r7_w3_e16` 的 6 個 chunk                  |
| 托盤      | 121 s         | 每小時約 1,400 回合 | `t7_w3_e16s` 的 6 個 chunk                 |
| Rack      | 131 s         | 每小時約 1,300 回合 | `rk7_w4_e16` 唯一錄完的 1 個 chunk，樣本少 |
| Stand     | 405 s         | 每小時約 430 回合   | `st7_w3_e16` 的 3 個 chunk                 |
| StandRack | 563 s         | 每小時約 310 回合   | `sr7_w3_e16` 的 3 個 chunk                 |

- 托盤的 1,400 回合/小時由這張表的 chunk 時間推出，實錄 1,000 回合只有約 450 到 550（見上面第 5 點的更正）；Reach 與其他 task 沒有以整段錄製驗證。
- 托盤與 Reach 的前幾個 chunk 比後面慢（托盤 step 77 到 80 s 對 42 到 51 s），三個 worker 同時暖機；chunk 越多，平均越接近後面的數字。
- Stand 與 StandRack 的時間大多在 step（模擬加 OVRTX 渲染），規劃只佔一成多；PhysX 加 RTX 上的 StandRack 則是 77 % 在 CPU 規劃（[rack](../../src/mahjong_lab/docs/rack_zh_hant.md#physx-驗收與資料集)）。StandRack 一個 worker 每小時約 130 回合，和 PhysX 加 RTX 的 120 相近。
- 1 個 worker 換到 3 個，StandRack 從每小時約 130 到約 310 回合（2.4 倍），GPU 平均利用率仍只有 37 %。限制 worker 數的是 VRAM，不是 CPU 或 GPU 算力。
- 每個 chunk 等轉換的時間，在 Stand 與 StandRack 上是三個 worker 同時錄完、排隊轉換造成的（StandRack 一個 chunk 約 20 GB）；平均攤下來不多。

## 轉換

同一個托盤 chunk（16 回合、6.0 GB HDF5、每台相機 3,302 個 frame），閒置主機上轉換：

| Encoder                     | 寫 PNG 再讀回 | streaming | 影片  |
| --------------------------- | ------------- | --------- | ----- |
| `libsvtav1`（LeRobot 預設） | 71 s          | **35 s**  | 83 MB |
| `h264`（libx264）           | 75 s          | 34 s      | 51 MB |
| `h264_nvenc`                | 88 s          | 35 s      | 81 MB |
| `hevc_nvenc`                | 89 s          |           | 77 MB |

- 只看編碼，640 × 480 的 frame 上 `h264_nvenc` 每秒 752 個、`hevc_nvenc` 607、`libsvtav1` 166、`libx264` 126。但轉換的時間大多在 LeRobot 寫 PNG 再讀回來，換成 NVENC 反而比較慢：NVENC 要依序編兩台相機（見下），少了平行。
- NVENC 要兩個修正才開得起來：LeRobot 一律設 GOP 2，開著 B-frame 時 NVENC 拒絕（`8d15ab45`）；LeRobot 在每個回合 fork 出來的編碼 process 裡開不了 NVENC，在這個 process 或 spawn 的 process 裡可以（`9dae0d2e`）。
- **streaming**：以前因為佇列滿了會丟 frame 而放棄（[錄製](../../src/mahjong_lab/docs/recording_zh_hant.md)）。LeRobot main 仍然是佇列滿了等 0.1 s 就丟，但佇列大小可以設；`6620abd5` 設成 2,000 個 frame，比任何回合都長，不會滿。三種 encoder 都沒有丟 frame 的警告，PNG 與 streaming 轉出的 `libsvtav1` 影片解碼後逐 frame 相同（兩台相機最大差 0）。轉換結束時仍檢查每台相機每個回合的影片長度。
- 結論：維持 `libsvtav1`，保持和現有資料集相同的 codec。`h264` 的檔案小四成，訓練讀影片的速度沒量。

## OVRTX 當掉

- 當掉的位置都在 NVIDIA driver 的 shader 編譯器，crash reporter 的 `ProductName` 是 `Omniverse.ovrtx`：兩次在 `libnvidia-gpucomp.so.595.91.07`，一次在 `libnvidia-glvkspirv.so.595.91.07`；Rack 那次是 worker 以 signal 11 結束，沒有留下 backtrace。不是 VRAM 不夠：第一次當掉時只用了 7.3 GB。
- 同一個設定可能當也可能不當：托盤 3 workers 第一次 11 s 就當，重跑兩次（PNG、streaming）都完整跑完。推測和 shader cache 是否已經編好、幾個 process 同時編譯有關，沒有驗證。
- 其他主機沒試過。之前在 RTX 5090（driver 590.48.01）上錄 4 個 Reach 回合沒有當，樣本太少，不能說和 driver 版本有關。
- 對正式錄製的影響：`record.py` 的 worker 當掉時，其他 worker 也會停下，已轉換的 chunk 留在資料集裡；重跑同一個指令會跳過中斷的 chunk 與它的 seed，從下一個接著錄（[錄製](../../src/mahjong_lab/docs/recording_zh_hant.md)）。所以只要失敗時自動重跑，代價是每次多一次建 env（約 20 s）和中斷的那幾個 chunk。`cloud/jobs/record.py` 目前不會自動重跑。

## 正式錄製的估算

假設：RTX 4090 這類 24 GB 的卡、3 workers × 16 環境、streaming；一張牌與七張牌的速度相同（PhysX 上牌數只差幾個百分點）；再打 85 折，涵蓋當掉重跑、建 env 與最後一個 chunk 的轉換。

| Task      | 回合（一張 + 七張） | 預估速度（回合/小時） | 錄製時間  |
| --------- | ------------------- | --------------------- | --------- |
| Reach     | 500 + 1,000         | 約 1,950              | 0.8 h     |
| 托盤      | 500 + 1,000         | 約 1,200              | 1.3 h     |
| Rack      | 500 + 1,000         | 約 1,100              | 1.4 h     |
| Stand     | 500 + 1,000         | 約 360                | 4.2 h     |
| StandRack | 500 + 1,000         | 約 260                | 5.8 h     |
| 合計      | 7,500               |                       | 約 13.5 h |

- 加上每個資料集的驗收（accept job，128 回合、不開相機；PhysX 上托盤約 20 分、Stand 與 StandRack 約 80 分，ovphysx 上沒量）約 7 小時，以及開機、setup、檢查與上傳約 2 小時，一台主機依序做約 22 小時、約 $16。
- 三台主機同時做（Stand、StandRack、其餘各一台）約 7 小時，費用差不多。
- 同樣 10 個資料集用 PhysX 加 RTX 錄，依之前的錄製紀錄推估約 $25 到 30、三台主機 10 到 15 小時：托盤 1,000 回合約 $1.4（[vary](v1_tray07_twos_vary_record_zh_hant.md)），StandRack 一張牌 500 回合約 $4.1、七張牌 1,000 回合約 $6（[rack](../../src/mahjong_lab/docs/rack_zh_hant.md#physx-驗收與資料集)），Stand 沒錄過，照 StandRack 估。ovphysx 主要快在 Stand 與 StandRack。
- 48 GB 的卡（A40、RTX 6000 Ada）可以放 6 個 worker，Stand 與 StandRack 可能再快近一倍，但 CPU 會不會跟著變成瓶頸沒量。

## 費用

| 項目                                                                                    | 費用  |
| --------------------------------------------------------------------------------------- | ----- |
| vast.ai community，羅馬尼亞 RTX 4090，22:02 到 00:04（台灣時間）約 2.03 小時 × $0.737/h | $1.58 |
| 丹麥 RTX 5090（machine 46427）兩次租的當下被別人拿走，沒有扣款                          | $0    |

金額是帳戶餘額的變化（$13.33 → $11.75）。

## 重現

量測腳本沒有放進 repository：它在主機上依序執行一個佇列，每一行是一組 `record.py` 參數，加上 `--root <暫存> --out <暫存> --physics ovphysx --device cuda:0`，每組有時限，並每 10 秒記下 GPU、RAM 與負載。要重跑一組，在有 Isaac Lab 的 GPU 主機上（`PHYSICS=ovphysx` 的 `setup_lab.sh`）：

```bash
# 托盤，3 workers × 16 環境，96 回合
OMP_NUM_THREADS=4 PYTHONPATH=src ~/IsaacLab/.venv/bin/python -m mahjong_lab.scripts.record \
  --task tray --faces twos --detour --vary --start-still --start-offset-deg 5 --skip-frames 10 \
  --workers 3 --envs 16 --chunk 16 --episodes 96 --root /tmp/bench --physics ovphysx --device cuda:0
uv run python src/data/recording_speed.py /tmp/bench/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5
```

其他 task 換成上面[設定](#設定)的選項；StandRack、Stand 用 `--episodes 48`。轉換的比較是把 `record.py` 不加 `--root` 錄下的 HDF5，用 `python -m data.isaaclab_to_lerobot <檔案> --vcodec <encoder> [--streaming]` 各轉一次並計時。
