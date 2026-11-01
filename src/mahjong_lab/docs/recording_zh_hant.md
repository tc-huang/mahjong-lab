# 錄製

[English](recording.md) | 繁體中文 · [麻將模擬環境 v1](../README_zh_hant.md)

用 scripted policy 錄示範資料：Reach 每個牌面組一個 LeRobot 資料集，托盤、立牌與牌架 task 每個牌面組一個。目前釘住的 LeRobot 要求 `numpy<2.3.0`，Isaac Lab 的環境是 numpy 2.5.1，兩者裝不進同一個環境（見[依賴衝突](../../../README_zh_hant.md#為什麼要兩個環境)），所以分兩段：Isaac Lab 的 recorder 寫 HDF5，repository 的 uv 環境用 `src/data/isaaclab_to_lerobot.py` 轉成 LeRobot。

一次執行錄一個資料集；Reach 的牌數由 `--faces` 決定（red 一張，twos 七張）；要錄多個牌面組就每組跑一次：

```bash
for faces in red twos; do
  python -m mahjong_lab.scripts.record --faces "$faces" --episodes 1000 --chunk 100 \
    --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
done
```

起始偏移與懸停擾動預設關閉，用 `--start-offset-deg` 和 `--perturb` 打開，例如 twos 牌面：

```bash
python -m mahjong_lab.scripts.record --faces twos --episodes 1000 \
  --start-offset-deg 5 --perturb --envs 20 --root dataset \
  --physics isaacsim_physx --device cuda:0
```

托盤 task 用 `--task tray`，錄 Tray7TwosFaces，下面的指令錄到 `mahjong_v1_tray07_twos_physx_off5`，分檔、續錄與轉換都和 Reach 相同，指令用托盤 task 的句子。MuJoCo-Warp 上放不進托盤、沒有回合成功，所以只在 PhysX 上錄。第一批資料用 5° 起始偏移，不加擾動、不加重試（擁有者決定）：Reach 裡擾動讓走向目標的片段少了一半；用它訓練 20K 的模型，休息姿勢起始時認共同牌面比舊版差（76 % 對 90 %），再訓練 10K 後差距已不顯著（[pi0.5 reach07 DART](../../../experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md#五種共同牌面的比較)）。

```bash
python -m mahjong_lab.scripts.record --task tray --episodes 1000 --start-offset-deg 5 \
  --envs 20 --root dataset --physics isaacsim_physx --device cuda:0
```

2026-10-11 在 RunPod 的 A40 上端到端驗證：`--episodes 20 --chunk 20 --envs 20 --start-offset-deg 5`，目標擺滿整塊墊子，20 個回合全部成功；建 env 13 s、規劃 115 s、step 131 s，HDF5 8.7 GB（每回合約 240 個 frame，約是 Reach 的 3 倍），轉換約 3.6 分鐘，資料集 115 MB。LeRobot 讀回 20 個回合、4,745 個 frame，7 種指令句都對。規劃每回合約 5.8 s，本機只要 0.1 到 1.2 s（pod 的 CPU 和別人共用），佔一半時間。

托盤 task 用 `--faces` 選：`twos` 是 Tray7TwosFaces（預設），`red` 是只擺一張紅中的 Tray1RedFaces，給 policy 先學夾放的動作、不必認牌。兩個資料集都公開在 HF Hub（CC BY-SA 4.0），都在 2026-10-12 重錄過：

| 資料集                                                                                               | 回合、frame    | 錄製                                                           | 每 100 回合 |
| ---------------------------------------------------------------------------------------------------- | -------------- | -------------------------------------------------------------- | ----------- |
| [`tc-huang/mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos) | 1,000、230,373 | RTX 3090，`--parallel 1 --envs 16 --chunk 50 --skip-frames 10` | 約 19 分鐘  |
| [`tc-huang/mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)   | 500、114,451   | A40，`--parallel 2 --envs 20 --chunk 25 --skip-frames 10`      | 約 21 分鐘  |

- 兩者都是整塊墊子、5° 起始偏移、不加擾動與重試，每回合丟掉開頭 10 個 frame；1,000 與 500 個回合都沒有失敗的。轉換後每支影片的長度都和資料一致。RTX 記憶體不夠時畫面會停在舊的一幀、回合卻照樣成功（[twos DART 的錄製紀錄](../../../experiments/mahjong/v1_reach07_twos_dart_record_zh_hant.md)），所以另外檢查了兩件事：錄製的 log 沒有 `Out of GPU memory`（紅中的 log 中途斷線，缺約 10 分鐘）；抽每回合第一、中間、最後一幀算亮度統計，tray07_twos 沒有回合偏離，紅中有 6 個回合偏離超過 4 個標準差，逐一看過都是牌擺在靠近手臂處的正常畫面。
- 加[懸停擾動](tray_zh_hant.md#托盤的懸停擾動)的 [`tc-huang/mahjong_v1_tray07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart)：1,000 回合、318,191 個 frame，2026-10-12 兩台 RTX PRO 4500 各錄 500 回合（`--perturb --parallel 1 --envs 16 --chunk 25 --skip-frames 10`）後合併，兩半也各自公開；seed、驗收、合併檢查見[錄製紀錄](../../../experiments/mahjong/v1_tray07_twos_dart_record_zh_hant.md)。
- 之後的托盤資料集（detour、DAgger、[變化示範](tray_zh_hant.md#托盤的變化示範vary)）和對應的模型列在[各 task 的資料集與模型](../../../experiments/mahjong/README_zh_hant.md#各-task-的資料集與模型)。
- 第一版（2026-10-11）：tray07_twos 沒有丟開頭的 frame；紅中用 streaming 轉換，22 支回合影片少了 1 到 4 個 frame，見下面的轉換。兩個都已覆蓋。
- **GPU 記憶體**：同一個 Kit session 連錄第二個 40 env 的 chunk 時，A40 的 44 GB 用完，因為前一個 env 關掉後記憶體沒有還回來。`record.py` 原本因此讓每個 chunk 在自己的 process 錄；現在所有 chunk 都在同一個 env 裡錄，chunk 之間只換 recorder 和 seed，所以一次執行只錄一個資料集。2026-10-25 在 vast.ai 的 RTX 3090 上驗證（24 GB、PhysX、16 個托盤 env、每個 chunk 8 回合）：同一個 process 裡每個 chunk 重建 env，每個關掉的 env 約有 11 GB 沒還，第二個 chunk 就 OOM；同一個 env 則每個 chunk 結束時都是 16 GB。前提是 chunk 之間要清掉舊 recorder 暫存的回合：recorder 會把每一步的影像留在 GPU 上直到回合匯出，chunk 結束時還在跑的回合（這裡約 6 GB）要等 recorder 被回收才釋放，晚了一個 chunk，讓第二個 chunk 漲到 23 GB。
- **磁碟**：托盤 task 50 回合的 chunk 約 22 GB。轉換完的檔案原本要等下一個 chunk 錄完才刪，現在一轉完就刪，磁碟上同時只有一個錄製中、一個轉換中的檔案。已移除的 `--parallel 2` 當時會有兩個錄製中、一個錄好在等、一個轉換中的檔案；Isaac Lab 與 uv cache 先佔了 57 GB，50 回合的 chunk 會塞滿 150 GB，所以紅中用 25 回合。開機後先 `uv cache clean` 可以再空出約 37 GB。
- **`--parallel 2`**（已移除）：一個 process 規劃時另一個在模擬。A40 上兩個 process 各 20 個 env，GPU 記憶體用到 45 / 46 GB，再多會 OOM。改回 PNG 轉換後，轉換變成瓶頸（每 25 回合 4 到 5 分鐘），整體和 RTX 3090 上一個 process 差不多。它隨著每個 chunk 一個 process 的設計一起移除。
- **轉換**：把 frame 直接送進影片編碼器（LeRobot 的 `streaming_encoding`），不經過 PNG。第一次這樣做時，佇列滿了就丟 frame（給實機相機用，相機不能等），預設佇列只有 30 個 frame，錄製時 CPU 一忙就掉了，ACT 訓練到 11,000 步讀影片超出檔尾才發現，所以一度改回寫 PNG。2026-10-30 改回 streaming，佇列加大到 2,000 個 frame（`isaaclab_to_lerobot.py` 的 `STREAM_QUEUE`），比任何一個回合都長，永遠不會滿：托盤 16 回合的 chunk 從 71 s 降到 35 s，兩種轉法的影片解碼後每台相機 3,302 個 frame 逐一相同，沒有丟 frame（[ovphysx 錄製設定的量測](../../../experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)）。轉換結束時仍會檢查每台相機每個回合的影片長度，不一致就失敗。
- **開頭的殘影**：RTX 在 reset 後幾個 frame 還留著上一回合的牌，約 10 個 frame 才淡掉。在 A40 上手臂不動時量過：reset 後重新渲染 10 次和 3 次的畫面完全一樣；DLAA 和預設差不多；FXAA 不留歷史，但每個 frame 都是雜訊，和收斂的畫面差 12.5，預設最多差 1.0。所以改在轉換時用 `--skip-frames 10` 丟掉每回合開頭 10 個 frame（0.33 s）。紅中只有一張牌，殘影會標出上一回合目標的位置，所以先修再錄。

| 項目     | 決定                                                                                                                                                                                                                                                                                                                                                      |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 中間格式 | Isaac Lab recorder 的 HDF5：保留每步的場景狀態，手臂在 `states`、牌在 `tile_pose`，可以重轉、重現或之後補渲染（2026-10-29 以前錄的檔案沒有 `tile_pose`：Isaac Lab 的 `get_state` 不含牌）；v0 實測匯出只佔每批約 6 %，主要時間在渲染                                                                                                                      |
| 壓縮     | 關閉：Isaac Lab 的 gzip 只用一個核心，比模擬還慢；轉完就刪                                                                                                                                                                                                                                                                                                |
| 轉換器   | 沿用 `isaaclab_to_lerobot.py`，不另寫：v1 的檔案照它讀的格式寫，30 Hz 控制時 stride 為 1，每個回合的指令由 `target` 查 `instructions`                                                                                                                                                                                                                     |
| 資料集   | `<root>/<名稱>`，名稱依參數產生（`dataset_names`），例如上面的 Reach 指令是 `mahjong_v1_reach07_twos_physx_perturb_off5`；Hub repo 用同一個名稱；DAgger 收集和評估錄下的回合用模型 repo 的名稱，`<模型>_dagger` 或 `<模型>_eval`；repo id `local/<名稱>`                                                                                                  |
| 分檔     | 每 `--chunk` 個成功回合一個檔案（預設 100，約 15 GB），全部在同一個 env 裡錄；每個 chunk 從 `--seed` 加 chunk 編號的 seed 抽回合，和用這個 seed 新建的 env 抽到的一樣（擺法、場景位移和規劃相同；PhysX 上動作和新建的 env 略有差異，RTX 的影像每次都不同）；轉換和下一個 chunk 的錄製同時進行，磁碟上同時有一個錄製中、一個轉換中的 chunk（見上面的磁碟） |
| 續錄     | 重跑同一個指令：從 `ceil(資料集回合數 / chunk)` 號的 chunk 接著錄；中斷在一半的 chunk 整個跳過，不重錄同一個 seed，避免重複的回合；出錯停止前會先等轉換中的 chunk 轉完，它會進資料集，檔案也會刪掉                                                                                                                                                        |
| 失敗回合 | 寫進旁邊的 `<name>_failed.hdf5` 供除錯，不轉換；沒有失敗時刪掉空檔。一個 chunk 失敗超過 10 % 就停止，驗收時 policy 全部成功，超過代表有東西壞了                                                                                                                                                                                                           |
| 共用種子 | 每個 N 用同一組 seed，同一個 seed 的目標牌與兩個高度不隨 N 改變；各 N 是不同的資料集，所以不影響；要合併時再換 seed                                                                                                                                                                                                                                       |

每個回合在 HDF5 裡的內容（`recorder.py`）：

| 欄位                               | 每步或每回合 | 內容                                                                                                                                 |
| ---------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `obs/joint_pos`                    | 每步         | 送出 action 時的六個關節角度，`SO101_JOINTS` 的順序                                                                                  |
| `obs/front_cam`、`obs/gripper_cam` | 每步         | RGB，uint8                                                                                                                           |
| `actions`                          | 每步         | 送出的伺服目標，含前饋補償，和實機要送的一致；懸停擾動時含擾動                                                                       |
| `intended_actions`                 | 每步         | 示範原本的目標，也就是訓練的標籤；沒有擾動時和 `actions` 相同                                                                        |
| `states`、`initial_state`          | 每步、每回合 | Isaac Lab 的場景狀態：手臂，以及會移動時的托盤；不含牌                                                                               |
| `tile_pose`、`initial_tile_pose`   | 每步、每回合 | 每張牌相對 env 原點的位置與四元數，(牌數, 7)，`states` 沒有的部分                                                                    |
| `laid_tiles`                       | 每回合       | 擺在墊子上的牌在 collection 的索引，目標牌在前                                                                                       |
| `target`                           | 每回合       | 目標牌面在 `faces()` 的編號，也是 `env_args["instructions"]` 的索引                                                                  |
| `episode`                          | 每回合       | `(seed, env, 回合)`，擺牌亂數流的編號                                                                                                |
| `plan/...`                         | 每回合       | policy 抽到的值：Reach 的兩個高度，托盤 task 的夾取傾斜、detour、夾取點、懸停、速度與場景移動；完整清單見 `recorder.py` 的 docstring |
| attr `success`                     | 每回合       | 取自 task 的 `success` termination                                                                                                   |

檔案的 `env_args` 記 `sim_args`、`fps`、`joint_names`、`joint_range`（夾爪換算成 LeRobot 0 到 100 用）、`cameras`、`tile_faces`（每張牌的牌面，照 collection 的順序）、`instructions`、`num_tiles`、`seed`、`physics`，以及 `start_offset_deg`、`perturb`；托盤 task 另記目標範圍、`detour`、`vary`、場景移動的範圍與 `start_still_steps`（`record.py` 的 `tray_file_args`）。

檔案有 `tile_pose` 時，`src/data/isaaclab_to_lerobot.py` 也會讓資料集的每一幀記下它拍到的場景，放在 `scene.*` 欄位；LeRobot 的 policy 只讀 `observation.*` 和 `action`，不會把它當成輸入。內容有弧度的關節角度、手臂底座、擺出的牌的位姿與牌面、會移動時的托盤位姿、回合的 (seed, env, 回合)，以及 `plan/` 抽到的值。每一幀在該步的動作之前拍下，所以它的場景是前一步之後的狀態。四元數照 Isaac Lab 給的順序，`v3.0.0` 是 x、y、z、w。

`src/data/export_scene.py` 匯出一個回合的場景與畫面，`mahjong_lab.scripts.rerender` 用任一個引擎的 renderer 重新渲染，例如用 OVRTX 渲染 PhysX 錄的回合；`scripts/analysis/compare_renders.py` 比較兩者。2026-10-29 把 Newton 錄的 reach 回合在 Newton 上重新渲染：和 HDF5 的畫面平均每像素差 0.001 以內，和資料集的差 1.9（PSNR 38.5 dB），是影片壓縮造成的。手臂、`front_cam` 或托盤移動過的回合還不能重新渲染。

`record.py` 先印一次建 env 的時間，再為每個 chunk 印出耗時分配：規劃、step（模擬、渲染、匯出）、等上一個轉換。2026-10-07 在 RunPod 的 A40 上（PhysX、RTX），每個 chunk 20 回合，當時每個 chunk 各自建 env：

| 設定                                 | 建 env     | 規劃         | step       | 等轉換 |
| ------------------------------------ | ---------- | ------------ | ---------- | ------ |
| N = 1、17，20 個 env，逐點解下降路徑 | 15 到 25 s | 471 到 496 s | 37 到 44 s | 0 s    |
| N = 17，40 個 env，逐點解下降路徑    | 30 到 34 s | 642 到 656 s | 54 到 55 s | 0 s    |
| N = 1、17，20 個 env，批次解下降路徑 | 17 s       | 41 到 50 s   | 42 到 48 s | 0 s    |

- 逐點解時規劃佔約 88 %；改成批次解後規劃少了約 11 倍，和 step 差不多，一個 chunk 從約 530 s 降到約 100 s。
- env 加倍，step 只多約 1.3 倍，多開 env 比較划算；規劃一回合接一回合做，時間和回合數成正比。
- 轉換在下一個 chunk 錄完前就做完，不是瓶頸。
- 牌從 1 張到 17 張，規劃與 step 都只多幾個百分點。
- 一個 chunk 湊滿成功回合就結束，其他 env 已經規劃好的回合會丟掉；chunk 越大，丟掉的比例越小。

本機 Docker（Newton，CPU）只用來驗證流程：CPU 上相機算圖佔大部分，數字不能套到 GPU。
