# v1 Tray7TwosFaces：凍結 Gemma 語言模型、有效 batch 32（2026-11-11 到 11-12）

[ovphysx 上的 Tray 30K](v1_pi05_tray07_ovphysx_zh_hant.md) 是 53/84，訓練約 $11。這次想用更少的錢練到同樣的成績：凍結 Gemma 語言模型（`FREEZE_LANGUAGE_MODEL=1`，`4ddc71d`），用 gradient accumulation 把有效 batch 加到 32，總樣本數和原本相近（384K 對 360K）。另外量了幾種 GPU 的速度。

## 結論

1. **24K（`main`）是 44/84（52 %），沒有達到驗收線 47/84；原本 30K 是 53/84。** 差 9 回合，比同一模型兩次評估的雜訊（3 到 4 回合）大。16K 是 35/84（42 %）。
2. **失敗集中在放進托盤的最後一步。** 24K 掉落 24 個，其中 23 個在牌已經到托盤上方（離托盤最近的中位數 3.3 mm）後掉落；原本 30K 掉落 17、時間到 14，這次 24、16。16K 則以時間到為主（37 個）。
3. **前段不差，後段沒有追上。** 看過的樣本相近時，這次 16K（約 256K 樣本）42 %，原本 20K（約 240K 樣本，28 回合）32 %；原本 20K 到 30K 升到 63 %，這次 16K 到 24K 只到 52 %。最可能的原因是更新次數從 30,000 降到 12,000，峰值學習率卻沒有縮放；凍結和 batch 一起改，分不開。
4. **速度比原本快 52 %，費用卻沒有省下。** RTX PRO 6000 WS 每秒約 20.5 個樣本（原本 13.5），照預估約 $7.8 能練完；但第一台主機中途重啟，續練又遇到 optimizer 狀態載入失敗，實際約 $12.7，比原本的 $10.33 貴。
5. **原本的訓練其實沒有用到 fused AdamW。** pi0.5 用 policy 自己的 optimizer 預設（`optimizer_fused=None`），會蓋掉 `train_lerobot.sh` 加的 `--optimizer.fused=true`；checkpoint 裡的 `fused` 是 `None`。續練時 CLI 的 `true` 生效，型別不合而失敗（見下）。

## 訓練

| 項目                       | 原本 30K（`split_full`）                                                                                                                                          | 這次（`split_freeze_b32`）                                                                                  |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 資料                       | [`mahjong_v1_tray07_twos_ovphysx_detour_vary_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5)，208,317 幀 | 同左                                                                                                        |
| 訓練的參數                 | 全部 41.4 億                                                                                                                                                      | 11.1 億；Gemma 語言模型、token embeddings、`lm_head` 共 30.35 億凍結，SigLIP、projector、action expert 照練 |
| micro-batch × accumulation | 12 × 1                                                                                                                                                            | 16 × 2                                                                                                      |
| 有效 batch                 | 12                                                                                                                                                                | 32                                                                                                          |
| 更新次數                   | 30,000                                                                                                                                                            | 12,000                                                                                                      |
| `--steps`（micro-step）    | 30,000                                                                                                                                                            | 24,000                                                                                                      |
| 樣本                       | 360K（1.73 遍）                                                                                                                                                   | 384K（1.84 遍）                                                                                             |
| 學習率                     | 峰值 2.5e-5，warmup 1,000，cosine 到 2.5e-6                                                                                                                       | 同樣的峰值與終值，warmup 750、decay 24,000 個 micro-step                                                    |
| 其他                       | `SPLIT_FRONT_CAM=1`，SigLIP 解凍，gradient checkpointing 關，bf16 autocast、float32 權重，torch.compile                                                           | 同左；每 8,000 個 micro-step 存一次                                                                         |

- **學習率排程照 micro-step 走：** warmup 的學習率在 step 800 到 1K 之間到峰值，所以 warmup 與 decay 要用 micro-step 算。
- **loss：** 1K 0.026、4K 0.014、8K 0.010、14K 0.007、20K 0.005、24K 0.005。原本那次沒有 loss 曲線，不能直接比。
- **模型：** [`tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_freeze_b32`](https://huggingface.co/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_freeze_b32) 的 `step-008000`、`step-016000`、`step-024000`，`main` 同 `step-024000`（`model.safetensors` 的 sha256 相同）；完整狀態在 `..._split_freeze_b32_resume`。

### 經過

| 段  | 機器                                                                   | 結果                                                                                                                                                                                                                                                                                                                                                                           |
| --- | ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | community，台灣 RTX PRO 6000 WS（machine 155367，rel 0.983），$1.418/h | 21:42 開始，每步 0.779 s（每秒 20.5 個樣本），GPU 94 到 100 %、600 W、81 GB。step 8,000 上傳。約 01:04 主機的 container 被重啟，訓練停在 step 14,707，沒有錯誤訊息；之後到 02:42 主機閒置仍計費，沒有被發現                                                                                                                                                                    |
| 2   | community，日本 RTX PRO 6000 S（machine 152668，rel 0.994），$1.418/h  | `RESUME=1` 從 step 8,000 續練。第一次載入 optimizer 狀態失敗：`TypeError: Type mismatch: expected <class 'bool'>, got <class 'NoneType'>`。把 resume repo 裡 `checkpoints/008000/training_state/optimizer_param_groups.json` 的 `fused` 改成 `true` 後續練成功（原本的檔案在本機 `outputs/vast/freeze_r/optimizer_param_groups.orig.json`）。每步 0.733 到 0.748 s，06:31 練完 |

- **`--follow` 沒有發現主機重啟：** container 重啟後訓練程序消失，但 follow 只等訓練結束，一直等著。第 2 段在 03:38 的 ssh 短暫中斷，也讓 follow 提早放棄，最後的刪機是手動做的。
- **續練的 step 14K 前後 loss 與第 1 段相同**（221K 樣本時都是 0.007），續練接回了原本的軌跡。

## 速度探測

正式訓練前，在不同機器上量凍結後的速度（都是 bf16 autocast、float32 權重、compile、三張 224 影像）。

| 機器                                                                                         | 設定                            | 結果                                                                                                                      |
| -------------------------------------------------------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| secure，南韓 RTX 5090 32 GB（machine 148906，Ryzen 7 7800X3D，容器上限 29.24 GiB），$0.597/h | m=4、accum 8、checkpointing 開  | 每秒 8.97 個樣本，峰值 28.30 GiB；host RAM 峰值 18.8 GB，cgroup 24.3 GiB；`data_s` 0.001                                  |
| 同上                                                                                         | m=4、accum 8、checkpointing 關  | out of memory（PyTorch 已配 30.29 GiB，卡 31.36 GiB）                                                                     |
| 同上                                                                                         | m=2、accum 16、checkpointing 關 | 前 15 步正常，第 16 步（第一次 `optimizer.step()`，AdamW 狀態才配置）out of memory                                        |
| community，Texas RTX PRO 6000 Max-Q（machine 155660），$1.262/h                              | m=16、accum 2、checkpointing 關 | 每秒 16.0 個樣本，峰值 73.71 GiB（`nvidia-smi` 81.2 GB），GPU 100 %、298 W、SM 1,528 MHz 平均，step 從 0.981 慢到 1.016 s |
| 同上                                                                                         | m=20、accum 2                   | step 20 到 60 每秒 16.29 個樣本，同區段 m=16 是 16.18；峰值 85.10 GiB（`nvidia-smi` 93.6 GB）                             |
| community，台灣 RTX PRO 6000 WS                                                              | m=16、accum 2（正式訓練）       | 每秒 20.5 個樣本，600 W、2,452 到 2,610 MHz                                                                               |

- **Max-Q 被 300 W 卡住：** GPU 已經 100 %，加大 batch 只多 0.7 %，600 W 的 WS 快約 28 %。
- **32 GB 的 5090 上，不把凍結的權重轉成 bf16 就關不掉 checkpointing。**
- 澳洲的 community 主機（machine 142021、148961、105688）和 Colorado 的 139994 開機後 ssh 被拒滿 5 分鐘，launcher 自動銷毀。

## 評估

`cloud/jobs/eval.yaml`，`PHYSICS=ovphysx`，`TASK=tray`，14 個環境、84 回合，seed 1,000,000 起，`N_ACTION_STEPS=10`，`--settle-steps 10`，`commit b9a5ebe`；和原本 30K 的評估條件相同（那次是 `4fea833`，兩者之間沒有改到評估的程式）。vast.ai community，Maryland RTX PRO 5000（machine 155045），$0.722/h。

| 結果（84 回合） | 原本 30K | 16K | 24K（`main`） |
| --------------- | -------- | --- | ------------- |
| 成功            | **53**   | 35  | 44            |
| 掉落            | 17       | 10  | 24            |
| 時間到          | 14       | 37  | 16            |
| 推牌            | 0        | 2   | 0             |
| 夾在手上        | 74       | 66  | 65            |

24K 各批（每批 14 回合）成功 8、9、10、5、8、4；16K 是 5、4、6、8、7、5。

| 牌（每種 12 回合） | 原本 30K | 16K | 24K |
| ------------------ | -------- | --- | --- |
| 發                 | 10       | 9   | 8   |
| 二筒               | 10       | 6   | 7   |
| 白板               | 8        | 2   | 7   |
| 中                 | 7        | 7   | 4   |
| 二條               | 6        | 4   | 6   |
| 二萬               | 6        | 4   | 5   |
| 東                 | 6        | 3   | 7   |

結果在本機的 `outputs/eval/tray_split_freeze_b32/`（兩個 checkpoint 各一個資料夾），訓練記錄在 `outputs/vast/freeze_s/`、`outputs/vast/freeze_r/`，速度探測的記錄在 `outputs/vast/probekr/`、`outputs/vast/probe6000/`，都不在版控。

## 沒驗證的

- 變差是凍結造成的，還是更新次數少、學習率沒有縮放造成的：要分開練，例如凍結但 batch 12、30,000 次更新。
- fused AdamW 對速度的影響：第 2 段（fused）每步 0.733 s，第 1 段（非 fused）0.779 s，但兩台主機不同，分不出來。

## 費用

| 項目                                                         | 費用     |
| ------------------------------------------------------------ | -------- |
| 訓練第 1 段（台灣，約 5.1 小時，含閒置約 1.3 小時）          | 約 $7.2  |
| 訓練第 2 段（日本，約 3.9 小時，含兩次失敗的續練約 25 分鐘） | 約 $5.5  |
| 評估兩個 checkpoint                                          | 約 $0.9  |
| 流量                                                         | 約 $0.3  |
| 5090 的探測                                                  | 約 $0.45 |
| PRO 6000 的探測（含開不起來的主機）                          | 約 $0.97 |

訓練與評估合計約 $13.9，其中約 $4.5 本來可以省下：重啟丟掉的 6,700 步約 $2.0，重啟後閒置約 $1.9，續練出錯約 $0.6。

## 下一步

1. 修續練：`fused` 在 checkpoint 與 CLI 不一致時不要失敗，並加續練的測試。
2. follow 要能發現訓練程序消失或 log 太久沒更新，停機並通知。
3. 要再試凍結，先單獨改一個變數：凍結但 batch 12、30,000 次更新，或 batch 32 但學習率照 √(32/12) 縮放。
