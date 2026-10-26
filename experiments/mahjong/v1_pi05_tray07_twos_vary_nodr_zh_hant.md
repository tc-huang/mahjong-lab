# v1 Tray7TwosFaces：vary 示範不加 domain randomization，錄製、訓練 30K、評估與實機測試（2026-10-18 到 10-19）

接續 [vary 30K 的診斷](v1_pi05_tray07_twos_vary_zh_hant.md)：vary 模型能擬合自己的資料，閉迴路卻幾乎全部推牌，殘影、起始姿勢、重新規劃頻率都排除了。這一輪保留 vary 的示範變化，拿掉手臂底座的移動，重錄 1,000 回合，從 `pi05_base` 照同樣的設定練 3 萬步，在第 15,000 步先和 vary 比一次，再評估 84 回合。

## 結論

1. **成功 57/84（67.9%），推牌 2，是只用腳本示範訓練的模型裡最好的。** split_cont 30K 是 25/84（推牌 11），用規則重夾 32/84；detour 30K 22/84（推牌 33）。模擬裡整體最好的仍是 split_cont 加一輪 DAgger 再練 10K 的模型：每次執行 10 步 62/84、20 步 70/84（[DAgger 模型的實機測試](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#模擬裡的執行步數)，沒有 settle）；但它在實機上懸停、夾住又放開，根源之一是示範在移動之間的停頓，vary 示範沒有這種停頓，實機上確實比較好（第 7 點）。前 42 個擺法、同樣 settle 10 的條件下，nodr 25、split_cont 10。nodr 在 38 個 split_cont 失敗的擺法上成功，split_cont 成功、nodr 失敗的只有 6 個。
2. **推牌是底座 DR 造成的。** 第 15,000 步、同樣的步數、資料量與評估設定：nodr 成功 6/42、推牌 4，vary 成功 2/42、推牌 19；vary 從 15K 練到 30K，推牌從 19 增加到 35，越練越固定在推牌的動作上。兩份資料的差別是底座有沒有移動，以及 nodr 多了 `--start-still`；`--start-still` 沒有單獨測過，但它要解決的起始不一致，在 vary 上用評估端的 settle 測過，沒有改善，所以不太可能是主因。
3. **上一輪的主要失敗「夾轉了 90°」幾乎消失：** 夾到牌時夾爪和牌的短邊差 45° 以上，split_cont 是 24/60 回合（0 成功），nodr 只有 1/73。成功回合夾爪偏差的中位數 1.9°。各牌、左右半張都進步：目標只在右半張 22/33（split_cont 10/33），重疊處 10/12（2/12），最差的紅中也有 6/12。
4. **動作比較快：** 第一次把牌夾在手中的中位數在第 58 步（split_cont 116），成功回合的中位數 208 步（292）。vary 示範的移動之間不停頓，模型也學到了。
5. **剩下的失敗多半在最後放進槽那一步：** 27 個失敗裡，13 個已經把牌抬起來帶到槽口，卻在離槽中心 4 到 12 mm 的位置鬆手（夾爪 0.13 rad），牌斜 16 到 25° 架在槽緣上，比放好的高度高 4 到 5 mm（時間到 5、掉落 8）。另外 11 個沒把牌夾起來就時間到，推牌 2。
6. **這不代表不需要 DR。** 實機的底座、相機、托盤每次架設都會有誤差；這一輪只說明把 DR 直接加在腳本示範上會讓模型學壞。DR 要等量出實機的誤差範圍，再搭配會示範修正的資料（例如 DAgger）一起加。
7. **實機上 13 回合成功 10。** 同樣用同步推論、每 10 步重新規劃，DAgger 模型在實機上懸停、夾住又放開，約 25 回合只成功 1 次；nodr 找到二筒的回合全部成功，多半約 3 s 夾住、6 到 9 s 放進托盤，不懸停，也不會夾住又放開。夾著牌時實機夾爪讀值約 11、模擬 14，這個落差對 nodr 沒有造成問題。3 次失敗都是沒有走向二筒，其中 2 次走到墊子外。

## 錄製

`cloud/vast/record_tray.sh`（`3628025`），`record.py --task tray --faces twos --detour --vary --start-still --episodes 1000 --chunk 25 --seed 400 --envs 16 --parallel 2 --start-offset-deg 5 --skip-frames 10`，seed 400 到 439，不和 vary（300 到 339）、評估（1,000,000 起）重疊。

- **和 vary 的差別：** 沒有 `--arm-shift-mm`、`--arm-turn-deg`，相機、托盤也不動；vary 的示範變化都保留（夾取位置 5 到 10 mm、懸停 25 到 55 mm、下降 0.035 到 0.07 m/s、移動之間不停頓）。`--start-still` 讓示範先靜止 10 步，正好是轉檔丟掉的 10 幀，資料的第 0 幀是靜止、沒有殘影的起始姿勢。起始關節仍有 ±5° 偏移。
- **驗收：** PhysX 128/128，每回合 6.0 到 8.9 s（比 vary 多 0.33 s，就是靜止的那段）。
- **結果：** [`tc-huang/mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary_nodr)，1,000 回合、208,631 幀，沒有失敗的回合；比 vary 多 10,152 幀，正好每回合多 10 幀。Hub 上的回合數、兩台相機的影片與說明在刪除機器前核對過。22:21 開始錄，23:45 錄完。
- **途中的問題：**
  - 第一台（日本）的下載只有約 1 MB/s，setup 下載套件 22 分鐘還沒完成，刪除（約 $0.4）。之後 `vast_train.py` 在 ssh 通了以後先測下載速度，低於 20 MB/s 就刪除（`84a2568`）；這一輪後面又擋掉了 12.2 MB/s 和 10.4 MB/s 的主機。
  - 第二台（加州）的 setup 在 `fetch_so_arm.py` 遇到 GitHub API 的 403 rate limit：匿名額度一小時 60 次、以 IP 計，共用 IP 的主機已經用完。當下從本機上傳手臂的 mesh 繼續；之後 `vast_train.py` 會把本機抓好的 mesh 和程式碼一起上傳（`3e7463f`）。
  - 加州那台的上架期限在 02:03 結束，錄製來得及，但訓練就不夠了。之後 `launch` 只選上架期限比 `--max-hours` 多 1 小時以上的主機（`e8b6a7d`）。

## 訓練

和 vary 30K 完全相同，只換資料和模型 repo：`lerobot/pi05_base` 起，front_cam 分切，3 萬步，batch 12，峰值學習率 2.5e-5，warmup 1,000 步，cosine 在 3 萬步降到 2.5e-6，每 5,000 步存一次並上傳。

| 項目 | 內容                                                                                                                                                                       |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 機器 | vast.ai community，加拿大安大略，RTX PRO 6000，$1.388/h（含硬碟），功率上限 600 W                                                                                          |
| 速度 | 每秒 1.41 到 1.42 步；00:28 開始訓練，03:27 到 15K，06:28 到 30K，06:32 上傳完成後刪除機器                                                                                 |
| 模型 | [`tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)（公開）的 `step-005000` 到 `step-030000`，`main` |

loss 和 vary 在同樣的步數幾乎一樣，分不出兩個模型的好壞，只能看閉迴路：

| 步數 | 2,000 | 5,000 | 10,000 | 15,000 |
| ---- | ----- | ----- | ------ | ------ |
| nodr | 0.024 | 0.016 | 0.012  | 0.008  |
| vary | 0.023 | 0.016 | 0.013  | 0.008  |

第 15,000 步以後的 loss 沒有記下來；這一輪沒有在本機保存 loss 記錄。

- 第一台（內華達）20 分鐘內沒有完成開機與上傳，刪除（約 $0.4），原因不明。
- 15K 時餘額降到 $5.94，估計 04:30 到 05:00 會用完；使用者儲值到 $15.76 後繼續。

## 第 15,000 步的檢查

決定練到 30K 前先看 15K 有沒有希望：`cloud/vast/eval_tray_many.py`（`771e883`）在同一台評估機上依序評估 nodr 和 vary 的 `step-015000`，前 42 個擺法，settle 10。事先定的標準：nodr 約 8/42 以上、vary 0 到 2 就繼續；兩個都低就停。vast.ai community，美國馬里蘭 RTX PRO 5000，$0.733/h（含硬碟）。

| 模型（前 42 個擺法，settle 10） | 成功 | 推牌 | 時間到 | 掉落 | 夾取點到過 15 mm 內 | 抬起超過 20 mm |
| ------------------------------- | ---- | ---- | ------ | ---- | ------------------- | -------------- |
| **nodr 15K**                    | 6    | 4    | 31     | 1    | 22                  | 18             |
| vary 15K                        | 2    | 19   | 21     | 0    | 4                   | 2              |
| vary 30K                        | 2    | 35   | 4      | 1    | 6                   | 4              |
| split_cont 30K                  | 10   | 5    | 26     | 1    | 32                  | 23             |

6/42 略低於事先定的標準，但方向明確：推牌少、會抬起牌，失敗的樣子和 split_cont 相似，主要是時間到。訓練繼續練到 30K。

## 評估

同 [分切 30K](v1_pi05_tray07_twos_split_vast_zh_hant.md#評估)：14 個 env，起始偏移 5°，`n_action_steps=10`，每回合最多 600 步，同樣的 84 個擺法（目標牌逐回合核對過），加上 `--settle-steps 10`。vast.ai community，美國德州 RTX PRO 5000，$0.67/h（含硬碟），06:50 到 07:25。之前的模型評估時沒有 settle；在 split_cont 和 vary 上測過，有沒有 settle 結果差不多。

| 結果（84 回合）      | detour 30K | split_cont 30K | split_cont 30K 加規則重夾 | **nodr 30K** | DAgger 模型（10 步） |
| -------------------- | ---------- | -------------- | ------------------------- | ------------ | -------------------- |
| 成功                 | 22         | 25             | 32                        | **57**       | 62                   |
| 推牌                 | 33         | 11             | 16                        | **2**        | 0                    |
| 時間到               | 26         | 42             | 34                        | 16           | 20                   |
| 掉落                 | 3          | 6              | 2                         | 9            | 2                    |
| 成功回合的步數中位數 | 287        | 292            |                           | **208**      |                      |

- 前 42 個擺法成功 25、後 42 個成功 32；84 回合的成功率大約在 57% 到 77% 之間。
- 跑評估的是工作目錄裡還沒 commit 的 `vast_train.py`，所以上面兩個 vast 的修改在這台機器上實際用過：mesh 跟著程式碼上傳，主機上的 `fetch_so_arm.py` 顯示 up to date，沒有呼叫 GitHub API。

各牌的成功（每種 12 回合）：

| 牌   | split_cont 30K | nodr 30K |
| ---- | -------------- | -------- |
| 白板 | 2              | **11**   |
| 二筒 | 5              | **10**   |
| 二條 | 4              | **9**    |
| 二萬 | 5              | **7**    |
| 青發 | 2              | **7**    |
| 東風 | 3              | **7**    |
| 紅中 | 4              | **6**    |

依目標在 front_cam 的哪一半：

| 目標的位置 | 回合 | 成功（split_cont / nodr） | 推牌  | 時間到 |
| ---------- | ---- | ------------------------- | ----- | ------ |
| 只在左半張 | 39   | 13 / **25**               | 8 / 0 | 16 / 9 |
| 重疊處     | 12   | 2 / **10**                | 0 / 1 | 9 / 1  |
| 只在右半張 | 33   | 10 / **22**               | 3 / 1 | 17 / 6 |

時間到卡在哪裡（`outputs/v1_tray07/mac_split/timeouts.py`）：

| 時間到卡在哪裡          | split_cont 30K | nodr 30K |
| ----------------------- | -------------- | -------- |
| 夾取點沒到目標 15 mm 內 | 7              | 3        |
| 到了 15 mm 內，沒夾到   | 7              | 6        |
| 夾到，沒抬起            | 10             | 2        |
| 抬起，沒到槽口 10 mm 內 | 1              | 0        |
| 到了槽口，沒放平        | 17             | 5        |

**夾取的方向**（`outputs/v1_tray07/split_vast/analysis/grasp_yaw.py`）：nodr 73 回合把牌夾在手中，夾爪和牌的短邊差 0 到 10° 的 66 回合成功 53，差 45° 以上的只有 1 回合。夾到牌前 30 步偏差的中位數 12.5°，夾到時 2.1°，下降途中就轉正了。夾得寬（夾爪讀值大於 17）的 0 回合；split_cont 卡在槽口的 17 回合有 11 回合夾得寬。

**最後放進槽那一步**（`unplaced.py`、`relaxed.py`）：時間到的 5 回合與 9 回合掉落中的 8 回合，牌最後都在槽口附近，離槽中心 4 到 12 mm、斜 16 到 25°、比放好的高度高 4 到 5 mm，夾爪已經張開（0.13 rad）；另 1 回合掉在離槽 72 mm 處。也就是在偏了幾 mm 的位置就鬆手，牌一邊落進槽、一邊架在槽緣。把「抬起後停在槽口 10 mm 內」也算成功的話是 67/84。

結果在 `outputs/eval/pi05_vary_nodr_30k/` 與 `outputs/eval/check15k/`（不進版控）；分析的輸出在 `outputs/v1_tray07/vary_nodr/`，`run_all.sh` 重跑全部。

## 實機測試

設定同 [DAgger 模型的實機測試](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#設定)，只換模型：

| 項目 | 值                                                                                                                                                                                                                                                                                                                                               |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 模型 | `tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr` `step-030000`（下載到 `outputs/hub/`，`model.safetensors` 的 sha256 和 Hub 上的相同）                                                                                                                                                                                                           |
| 推論 | MacBook Pro（M5 Max）MPS，bf16，`scripts/real/rollout_sim_lens.py`，`--inference.type=sync`、`--policy.n_action_steps=10`、`--sim-start`                                                                                                                                                                                                         |
| 手臂 | SO-100 follower，`--robot.max_relative_target=15`，`use_degrees=true`                                                                                                                                                                                                                                                                            |
| 相機 | front_cam index 0（C920）、gripper_cam index 1（`rotation: 180`），兩者都換算到模擬的鏡頭；開始前各拍一張確認對應，沒有和之前的畫面疊圖檢查位置                                                                                                                                                                                                  |
| 指令 | "Pick up the Two Dots tile and place it in the tray."                                                                                                                                                                                                                                                                                            |
| 回合 | 45 s；第一次 3 回合、回合間 45 s 重擺，第二次 10 回合、回合間 25 s 重擺；每回合由使用者重擺七張牌，二筒的位置每回合不同                                                                                                                                                                                                                          |
| 資料 | 公開在 Hub：[`eval_real_mahjong_v1_tray07_twos_vary_nodr_n10`](https://huggingface.co/datasets/tc-huang/eval_real_mahjong_v1_tray07_twos_vary_nodr_n10)（Apache-2.0，13 回合：第 0 到 2 回合是 `dots2_n10`、3 到 12 是 `dots2_n10_x10`），說明頁有逐回合結果；本機原始資料在 `outputs/real_eval/tray07_vary_nodr/`，畫面在 `analysis/`，不進版控 |

每回合第一幀，各關節離模擬的起始姿勢都在 0.3° 內。結果由關節讀值（`grasp_events.py`、`height_timeline.py`，以正向運動學算夾取點）和每回合開始、夾著牌、結束的畫面判斷：

| 次  | 回合            | 結果                                                                                                                                                                   |
| --- | --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | 1               | 沒找到：二筒在右上角、托盤旁；手臂走到墊子右緣外，夾爪張開在 20 到 33 mm 高徘徊，0 次合爪                                                                              |
| 1   | 2               | 選錯牌：夾爪相機先看到二條、之後在東風附近徘徊，0 次合爪                                                                                                               |
| 1   | 3               | **成功**：約第 3.2 s 夾住二筒，抬到 35 mm，第 8.1 s 在托盤的槽上鬆手，牌留在槽裡                                                                                       |
| 2   | 1 到 5、7 到 10 | **9 回合成功**：第 2.7 到 4.8 s 夾住，抬到 33 到 43 mm，夾住 3.1 到 4.3 s 後在槽上 −1 到 6 mm 鬆手；第 4 回合第 10.7 s 才夾住，放下後在槽上又短暫合爪 3 次，牌仍進了槽 |
| 2   | 6               | 0 次合爪：走到二條附近，之後走到墊子外                                                                                                                                 |

- **懸停沒有了：** DAgger 模型同樣設定時在牌上方約 40 mm 停住、0 次合爪；nodr 找到二筒後直接下去。符合[示範資料的問題](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#示範資料的問題)的判斷：懸停來自示範在移動之間的停頓。
- **夾住後不放開：** 每次夾住都帶到托盤才鬆手；第一次成功那回合，鬆手後夾爪停在約 16，和腳本示範的 `POCKET_RELEASE`（15.7）一致。
- **剩下的問題是找牌：** 3 次失敗都沒走向二筒。第一次的 3 回合裡失敗 2 次，第二次 10 回合只失敗 1 次，回合數太少，看不出是不是和二筒的位置有關。
- 沒有逐回合確認牌在槽裡是否完全放平；結束畫面上牌都在槽內。

## 重現

程式碼用 tag `mahjong-tray07-nodr-2026-10-19`（或之後的 main）；從錄製到實機，用到的程式都和錄這份資料的 `3628025` 相同。資料集和模型都公開在 Hub，只想重現評估或實機，可以從第 3、4 步開始。指令都在 repository 根目錄執行；vast.ai 的用法、金鑰與主機檢查見 [`vast`](../../cloud/vast/README_zh_hant.md)。

1. **錄製**（約 1.5 小時，約 $1）：task 是 `outputs/vast/lab_community.yaml`，由 `cloud/vast/eval_tray.sh` 開頭從 `cloud/skypilot/isaaclab/lab.yaml` 寫出（community 主機沒有 registry 的 token，改用公開映像檔並先裝 Kit 需要的系統函式庫）；`REPO=- REV=- NAME=- cloud/vast/eval_tray.sh` 寫出檔案後，因為沒有 `OFFER` 就停下，不會租機器。`HF_TOKEN_REC` 換成只能寫目標資料集的 fine-grained token 在 `.env` 裡的名稱：

   ```bash
   uv run python cloud/vast/vast_train.py --state rec launch --commit mahjong-tray07-nodr-2026-10-19 \
     --task outputs/vast/lab_community.yaml --run cloud/vast/record_tray.sh \
     --community --gpus "RTX 6000Ada" --max-dph 0.8 --disk 200 --min-driver 580.95 \
     --max-hours 6 --label tray-rec --secret HF_TOKEN=HF_TOKEN_REC \
     --env ACCEPT_EULA=Y --env HUB_DATASET=<user>/mahjong_v1_tray07_twos_vary_nodr \
     --env "CMD=--task tray --faces twos --detour --vary --start-still --episodes 1000 --chunk 25 --seed 400 --envs 16 --parallel 2 --start-offset-deg 5 --skip-frames 10 --root dataset/mahjong_v1_vary_nodr" \
     --yes
   ```

2. **訓練**（約 6 小時，約 $9）：community 的 RTX PRO 6000（96 GB）。主機上沒有能讀 gated 模型的 token，先用 `--hold` 租好，把本機 Hub 快取裡的 PaliGemma tokenizer（`models--google--paligemma-3b-pt-224`）放進主機的 `~/.cache/huggingface/hub`，再 `--resume` 開始；也先看 `nvidia-smi` 的功率上限，300 W 的主機一步要 1.1 s（這兩步在本機的 `outputs/vast/vary_nodr_train/auto_launch.sh`，不在版控）：

   ```bash
   uv run python cloud/vast/vast_train.py --state train launch --commit mahjong-tray07-nodr-2026-10-19 \
     --community --gpus "RTX PRO 6000 S" "RTX PRO 6000 WS" --max-dph 1.6 --disk 300 --ram 64 --cpus 8 \
     --no-secret WANDB_API_KEY --no-secret HF_TOKEN --secret HF_TOKEN=HF_TOKEN_MODEL \
     --label vary-nodr-train --max-hours 8 \
     --env DATASET=mahjong_v1_tray07_twos_vary_nodr --env DATASET_REPO=tc-huang/mahjong_v1_tray07_twos_vary_nodr \
     --env BASE_REPO=lerobot/pi05_base --env BASE_REVISION=main \
     --env CROP_SIDE_CAM=0 --env AMP=bf16 --env GLOBAL_QUANTILES=1 --env SPLIT_FRONT_CAM=1 \
     --env HUB_REPO=<user>/pi05_mahjong_v1_tray07_twos_vary_nodr \
     --env TRAIN_ARGS="--steps=30000 --batch_size=12 --policy.scheduler_decay_steps=30000 --save_freq=5000 --log_freq=200 --policy.freeze_vision_encoder=false --policy.gradient_checkpointing=false --wandb.enable=false" \
     --hold --yes
   # tokenizer into the host's Hub cache, then:
   uv run python cloud/vast/vast_train.py --state train launch --commit mahjong-tray07-nodr-2026-10-19 <the same arguments> --resume
   uv run python cloud/vast/vast_train.py --state train finish --repo <user>/pi05_mahjong_v1_tray07_twos_vary_nodr
   ```

3. **模擬評估**（約 40 分鐘，約 $0.5）：同樣的 84 個擺法，結果應在 57/84 附近；pi0.5 的取樣是隨機的，同一個模型兩次評估可以差 3 到 4 回合。

   ```bash
   REPO=tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr REV=step-030000 NAME=pi05_vary_nodr_30k \
     GPUS="RTX PRO 5000" MAX_DPH=0.9 MAX_HOURS=2 MACHINE=<machine id> \
     SERVE_ARGS="--settle-steps 10" cloud/vast/eval_tray.sh
   ```

4. **實機**：SO-100 follower，相機與手臂的校正見 [實機](real_robot_zh_hant.md)。模型先下載到本機（`HF_HUB_DISABLE_XET=1` 時斷線可以續傳），再以同步推論、每 10 步重新規劃執行：

   ```bash
   HF_HUB_OFFLINE=1 OPENCV_OPENCL_RUNTIME=disabled uv run scripts/real/rollout_sim_lens.py \
     --lens front_cam=<side_cam intrinsics.json> --lens gripper_cam=<gripper_cam intrinsics.json>,rotate180 \
     --inference.type=sync --policy.n_action_steps=10 --sim-start \
     --policy.path=outputs/hub/pi05_mahjong_v1_tray07_twos_vary_nodr/step-030000 \
     --policy.compile_model=false --policy.dtype=bfloat16 \
     --robot.type=so100_follower --robot.port=<port> --robot.id=so100_sim \
     --robot.use_degrees=true --robot.max_relative_target=15 \
     --robot.cameras='{front_cam: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, gripper_cam: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30, rotation: 180}}' \
     --strategy.type=episodic --task="Pick up the Two Dots tile and place it in the tray." \
     --dataset.repo_id=local/rollout_tray07_vary_nodr --dataset.root=<output dir> --dataset.push_to_hub=false \
     --dataset.num_episodes=10 --dataset.episode_time_s=45 --dataset.reset_time_s=25
   ```

## vast 的修改

這一輪遇到的主機問題，都改成租機器時自動處理：

| commit    | 問題                                                      | 處理                                                                                       |
| --------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `84a2568` | 主機標示 481 Mbps，實際下載約 1 MB/s                      | ssh 通了以後從 Hub 和 PyTorch 下載測速，低於 `--min-down-mbps`（20 MB/s）就刪除            |
| `e8b6a7d` | 主機的上架期限比訓練時間短，vast.ai 到期會收回機器        | 只選上架期限比 `--max-hours` 多 1 小時以上的 offer，列出 offer 時顯示剩餘時數              |
| `3e7463f` | 共用 IP 的主機 GitHub API 匿名額度用完，setup 抓不到 mesh | 本機抓好的 mesh（約 11 MB）跟著程式碼上傳，主機上的 `fetch_so_arm.py` 看到已是最新就不下載 |

GPU 功率上限的檢查目前只在本機的 `outputs/vast/*/auto_launch.sh`，還沒放進 `vast_train.py`。

## 機器與費用

| 機器                               | 用途                                         | 時間                 | 費用    |
| ---------------------------------- | -------------------------------------------- | -------------------- | ------- |
| vast.ai，日本 RTX 6000 Ada         | 錄製，下載太慢，刪除                         | 10-18 21:39 起       | 約 $0.4 |
| vast.ai，美國加州 RTX 6000 Ada     | 驗收、錄製 1,000 回合、檢查、推送            | 22:03 到 23:47       | 約 $0.9 |
| vast.ai，美國內華達 RTX PRO 6000   | 訓練，20 分鐘沒開好，刪除                    | 10-19 00:02 到 00:22 | 約 $0.4 |
| vast.ai，加拿大安大略 RTX PRO 6000 | 訓練 3 萬步、上傳                            | 00:22 到 06:32       | 約 $8.5 |
| vast.ai，英國 A40                  | 15K 檢查，下載 12.2 MB/s，刪除               | 03:32 到 03:33       | 很少    |
| vast.ai，美國馬里蘭 RTX PRO 5000   | 15K 檢查：nodr 與 vary 各 42 回合            | 03:33 到 04:20       | 約 $0.6 |
| vast.ai，新加坡 RTX PRO 5000       | 30K 評估，開機 13 分鐘、下載 10.4 MB/s，刪除 | 06:32 到 06:45       | 約 $0.1 |
| vast.ai，美國德州 RTX PRO 5000     | 30K 評估 84 回合                             | 06:45 到 07:25       | 約 $0.4 |

依餘額的變化，錄製加訓練、評估合計約 $12.3；表中各項不含上傳流量，加總較少。

## 下一步

- **實機多測幾回合：** 13 回合成功 10，失敗都在找牌；有系統地把二筒放在不同位置（靠近托盤、墊子邊緣、左右兩半），看找錯牌和位置的關係。
- **量實機的誤差：** 底座、相機、托盤每次架設差多少，決定 DR 的範圍。
- **在 nodr 上做 DAgger：** split_cont 做一輪 DAgger、再練 10K，成功從 25 到 62；nodr 的起點高得多，同樣做一輪可能更好。
- **加 DR 的方式：** 在這個模型上用 DAgger 收集會修正的資料，DR 的範圍依實機量到的誤差，不再直接把大範圍的 DR 加進腳本示範。
- **放進槽的精度：** 剩下的失敗多半是偏幾 mm 就鬆手；可以先看這些回合的示範在鬆手前是否有對準的停頓，或用 DAgger 在槽口附近補資料。
- **夾爪讀值的落差**（[待辦：夾爪讀值](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#待辦夾爪讀值)）仍未處理；nodr 在實機上不受影響，但重錄資料或做 DAgger 時仍要處理。
