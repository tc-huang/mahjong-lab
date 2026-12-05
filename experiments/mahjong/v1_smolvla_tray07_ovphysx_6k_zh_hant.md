# v1 Tray7TwosFaces：ovphysx 資料上的 SmolVLA 6K（2026-11-11）

接續 [ovphysx 上的 pi0.5 Tray 30K](v1_pi05_tray07_ovphysx_zh_hant.md)。目標：確認比 pi0.5 小很多的 SmolVLA，解凍 VLM 之後，能不能在同一份 Tray 資料上學會從七張牌裡選對的那張。這是一次 6,000 步的試探性訓練，不是完整的 30K。

## 結論

1. **6K 是 0/84。** 推牌 44、時間到 40，沒有掉落；同一套評估下，pi0.5 30K 是 55/84（11-22 錄影重評）。
2. **手臂沒有靠近目標牌。** 夾爪離目標牌最近距離的中位數是 94.3 mm，pi0.5 30K 是 3.45 mm。84 回合裡只有 1 回合讓目標牌進到夾爪裡，沒有一回合抬高超過 10 mm。
3. **推牌發生得很早。** 推牌回合中位數在第 67.5 步結束，夾爪離目標牌的最近距離中位數 103.3 mm，表示手臂在靠近目標之前就碰倒了別的牌。
4. **這個結果不能代表 SmolVLA 練到 30K 的表現。** 只練了 6K 步；而且訓練設定已經無法完整確認（見[限制](#限制)）。
5. **程式上的收穫保留下來了。** 解凍 VLM 的 preset、SmolVLA 的雲端訓練 job、評估時把 checkpoint 自己的相機對照傳回 `lerobot-eval`，以及把權重維持在 float32，都已經 commit 在 `smolvla` branch。

## 資料與訓練

| 項目 | 內容                                                                                                                                                                   |
| ---- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 資料 | 依模型名稱，是 `tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5`，和 pi0.5 30K 相同                                                                   |
| 起點 | `lerobot/smolvla_base`                                                                                                                                                 |
| 設定 | `cloud/jobs/train_smolvla.yaml`：`freeze_vision_encoder=false`、`train_expert_only=false`，bf16 autocast；`front_cam`、`gripper_cam` 對到預訓練的 `camera1`、`camera2` |
| 步數 | 6,000（模型名稱 `..._full_6k`、評估的 revision `step-006000`）                                                                                                         |
| 模型 | `tc-huang-mahjong/smolvla_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_full_6k`，**已從 Hub 刪除**（2026-12-04 查詢時不存在）                                       |

## 評估

`mahjong_lab.scripts.serve`，`--physics ovphysx`，`--task tray`，14 個環境，84 回合，`--start-offset-deg 5`，`n_action_steps=10`，`--settle-steps 10`，seed 1,000,000 起，commit `4bd599e`。和 pi0.5 30K 的評估設定相同；pi0.5 那列取自 11-22 在 commit `87e4c19` 錄影的重評 [`…_split_full_eval_step-030000`](https://huggingface.co/datasets/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full_eval_step-030000)。

| 模型       | 成功          | 掉落 | 時間到 | 推牌 | 離目標最近的中位數 |
| ---------- | ------------- | ---- | ------ | ---- | ------------------ |
| SmolVLA 6K | **0/84**      | 0    | 40     | 44   | 94.3 mm            |
| pi0.5 30K  | 55/84（65 %） | 18   | 11     | 0    | 3.45 mm            |

| 結果   | 回合 | 步數中位數 | 離目標最近的中位數 |
| ------ | ---- | ---------- | ------------------ |
| 推牌   | 44   | 67.5       | 103.3 mm           |
| 時間到 | 40   | 600        | 75.1 mm            |

離目標最近的一回合是 7.1 mm，也是唯一讓目標牌進到夾爪裡的回合：牌在夾爪裡停了 348 步，沒有抬起，最後推倒了牌。

## 限制

- **訓練設定只能部分確認。** 模型已從 Hub 刪除，本機只留下評估的 log。batch、學習率排程，以及訓練時用的 commit 是否已包含 float32 權重的修正，都無法確認；preset 的預設是 batch 64、30K 步，這次的 6K 應該是啟動時另外指定的。
- **只有一個 checkpoint。** 沒有 2K、4K 的對照，不知道 6K 時是否還在進步。
- **pi0.5 練了 5 倍的步數。** 兩者步數與 batch 不同，這份紀錄只能說 SmolVLA 6K 沒有學會靠近目標，不能說 SmolVLA 比 pi0.5 差多少。

## 留下的檔案

評估的 `episodes.jsonl`、`eval_info.json`、`run.json`、每 60 步的影格 trace（263 MB）和 log 留在本機的 `~/mahjong-data/smolvla/`，沒有進 repository。
