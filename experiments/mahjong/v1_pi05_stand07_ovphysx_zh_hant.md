# v1 Stand7TwosFaces：ovphysx 資料上的 pi0.5 30K 與評估（2026-11-04 到 11-12）

`Mahjong-Stand7TwosFaces-SO101-v1`：依指令從墊子上的 7 張 twos 牌裡夾起指定的一張，立在墊子 +y 側外的立牌點上，短邊著地、字面朝向手臂，字頭朝上或朝下都算。task 的定義見 [`src/mahjong_lab/docs/stand_zh_hant.md`](../../src/mahjong_lab/docs/stand_zh_hant.md)。模型在 11-04 練完，當時沒有評估也沒有留下紀錄；這份紀錄是 11-12 評估後補寫的，訓練那一段只能從 Hub 上的 model card 與 commit 還原。

## 結論

1. **30K 是 14/84（17 %）。** 95 % 信賴區間 10 % 到 26 %（`eval_info.json`）。各批（每批 14 回合）成功 4、1、0、2、4、3。
2. **失敗主要在最後立牌那一步，不在靠近或夾取。** 84 回合有 61 回合夾起過牌，41 回合把牌帶到立牌點 30 mm 以內；53 個時間到裡，27 個已經到過立牌點 30 mm 以內（最近 2 mm），結束時牌幾乎都平躺（49/53 傾斜 90°），只有 2 個時間到的回合牌曾經立起過。
3. **推牌 12 個，其中 7 個還沒夾到牌就碰到別的牌。** 和 [StandRack](v1_pi05_standrack07_ovphysx_zh_hant.md) 失敗在靠近、離目標中位數約 100 mm 不同，這裡離目標最近的中位數是 5.2 mm，只有 7 個時間到始終沒靠近目標 15 mm 以內。
4. **各牌差很多：** 二筒 5、東 4、白板 2、發 2、二萬 1、二條 0、中 0（每種 12 回合）。每種只有 12 回合，個別牌的差距大多在雜訊內。
5. **只看過資料 0.94 遍。** 360K 樣本對 382,532 幀；[Tray 30K](v1_pi05_tray07_ovphysx_zh_hant.md) 看過約 1.7 遍是 53/84。練得不夠是候選原因，還沒有實驗驗證。

## 資料與訓練

| 項目 | 內容                                                                                                                                                                                                                                                                                 |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 資料 | [`tc-huang-mahjong/mahjong_v1_stand07_twos_ovphysx_detour_vary_off5`](https://huggingface.co/datasets/tc-huang-mahjong/mahjong_v1_stand07_twos_ovphysx_detour_vary_off5)，1,000 回合、382,532 幀，30 fps；Hub 上最後更新 11-02。錄製沒有另外的紀錄                                   |
| 起點 | `lerobot/pi05_base`，`SPLIT_FRONT_CAM=1`（`front_cam` 切成 `front_cam` 與 `front_cam_right` 兩張 224 × 224 方形）                                                                                                                                                                    |
| 設定 | 30K 步，batch 12，沒有 gradient accumulation；峰值學習率 2.5e-5，warmup 1,000 步，cosine 在 30K 降到 2.5e-6；SigLIP 解凍，gradient checkpointing 關，bf16 autocast、float32 權重；每 5,000 步存一次                                                                                  |
| 程式 | run `pi05_20261104_145136`，commit `bcc92d7`，LeRobot main `38b975c5`                                                                                                                                                                                                                |
| 時間 | 11-04 22:51 開始（Hub 記錄 14:51 UTC），11-05 06:21 最後一次上傳，約 7.5 小時                                                                                                                                                                                                        |
| 模型 | [`tc-huang-mahjong/pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full`](https://huggingface.co/tc-huang-mahjong/pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full) 的 `step-005000` 到 `step-030000`，`main` 是 30K；完整狀態在 `..._split_full_resume` |

- **沒有記錄的：** 訓練用的機器與費用、loss 曲線。訓練記錄隨機器銷毀，本機的 launcher 狀態檔也找不到這次 run。

### 從 30K 續練

30K 練完後，同一天又從 `step-030000` 續練了一次，也沒有評估和紀錄，同樣從 Hub 還原：

| 項目 | 內容                                                                                                                                                                                                                                                                    |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 起點 | 上面 30K 的 `step-030000`                                                                                                                                                                                                                                               |
| 設定 | 新 run 原定 20K 步，batch 12，峰值學習率 1e-5，warmup 500 步，cosine 在 20K 降到 2.5e-6；每 10,000 步存一次                                                                                                                                                             |
| 程式 | run `pi05_20261105_054431`，commit `7fa45d4`（「stop after uploaded training checkpoint」）                                                                                                                                                                             |
| 時間 | 11-05 13:44 開始（Hub 記錄 05:44 UTC），16:22 上傳 step 10,000 後停止                                                                                                                                                                                                   |
| 模型 | [`tc-huang-mahjong/pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full_from30k`](https://huggingface.co/tc-huang-mahjong/pi05_mahjong_v1_stand07_twos_ovphysx_detour_vary_off5_split_full_from30k) 的 `step-010000` 與 `main`；Hub 上有這次的 Trackio 記錄 |

- 只練到原定的一半就停，最可能是用了 `7fa45d4` 加的 `STOP_AFTER_CHECKPOINT`，在 step 10,000 上傳完後停止；啟動的參數沒有留下，無法確認。學習率排程照 20K 排，停在 10K 時學習率還在半途（約 6.4e-6，終值是 2.5e-6）。
- 總共約 40K 步、480K 樣本（約 1.25 遍），還沒有評估。

## 評估

`cloud/jobs/eval.yaml`，`PHYSICS=ovphysx`，`TASK=stand`，14 個環境、84 回合，seed 1,000,000 起，起始偏移 5°，`N_ACTION_STEPS=10`，`--settle-steps 10`，每回合最多 1,350 步（45 s），`commit b9a5ebe`。vast.ai community，Maryland RTX PRO 5000（machine 155045），$0.715/h（含硬碟）；`eval_s` 2,854，每回合約 34 s。

| 結果   | 回合數 |
| ------ | ------ |
| 成功   | 14     |
| 時間到 | 53     |
| 推牌   | 12     |
| 掉落   | 5      |

| 量                     | 數值                              |
| ---------------------- | --------------------------------- |
| 夾起過牌的回合         | 61                                |
| 抬起超過 20 mm         | 45                                |
| 帶到立牌點 30 mm 以內  | 41                                |
| 離目標最近的中位數     | 5.2 mm                            |
| 成功回合的步數         | 256 到 533，中位數 308（約 10 s） |
| 成功回合結束時離立牌點 | 中位數 6.8 mm                     |

各牌（每種 12 回合）：二筒 5、東 4、白板 2、發 2、二萬 1、二條 0、中 0。

結果在本機的 `outputs/eval/stand_split_30k`（`episodes.jsonl`、`eval_info.json`、`run.json`、評估 log、1 支影片），不在版控。

## 失敗的回合

- **時間到 53 個：** 38 個夾起過牌，27 個到過立牌點 30 mm 以內，其中 18 個在立牌點範圍內停留過；結束時離立牌點中位數 30.7 mm，牌平躺。也就是牌送到了，但放手後沒有立住，或還沒放就倒下。只有 7 個始終沒靠近目標 15 mm 以內。
- **推牌 12 個：** 7 個還沒夾到牌，就在靠近時碰到旁邊的牌。
- **掉落 5 個：** 抬起後、離立牌點還遠（中位數 203 mm）時掉落。

規劃器在 PhysX 上，放手後約 1/4 的牌會靠在固定爪上，要沿夾爪的 -x 移開 1.5 mm（`SIDE_STEP`）才倒回直立（[stand 文件](../../src/mahjong_lab/docs/stand_zh_hant.md)）。立牌點附近的時間到，最可能是模型沒學好放手與側移這一段；這是從每回合統計的推測，評估沒有留下逐步的 trace，影片也只有 1 支。

## 沒驗證的

- 立牌點附近的失敗，是放手的寬度、側移，還是放下前的姿勢不對：要用 trace 分開。
- 多看資料（約 1.9 遍）、加大有效 batch 並縮放學習率，哪一個有幫助：都還沒練。
- 84 回合的誤差約 ±3 到 4 回合，各牌只有 12 回合，個別牌的比較不可靠。

## 費用

評估的機器約 1.4 小時在跑，約 $1；評估結束後主機自己停機，到抓回結果前硬碟仍計費，連同這段，帳上共少了約 $2.0。訓練的費用沒有記錄。

## 下一步

1. 用 gradient accumulation 加大有效 batch 到 24，峰值學習率照 √2 縮放到 3.5e-5，維持 30,000 次更新（60,000 個 micro-step，資料看過約 1.9 遍），和這個 30K 比較。
2. 讓 stand 的評估留下 trace，分清立牌點附近的失敗出在哪一段。
3. 評估續練的 `step-010000`（約 $1），看多看約 0.3 遍資料有沒有改善。
