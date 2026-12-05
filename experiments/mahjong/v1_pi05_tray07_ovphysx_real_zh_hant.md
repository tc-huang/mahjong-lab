# v1 Tray7TwosFaces：ovphysx 30K 的實機 70 回合（2026-11-16 錄製，11-22 標註）

[ovphysx 上的 Tray 30K](v1_pi05_tray07_ovphysx_zh_hant.md) 在模擬是 55/84（11-22 錄影重評，`n_action_steps=10`，和這裡的實機設定相同）。這份記錄同一個模型在實體 SO-100 上的 70 回合：7 種牌面各 10 回合。回合在 11-16 錄好、上傳到 Hub，但當時沒有標成功與失敗；11-22 逐回合看最後一格畫面補標。

## 結論

1. **實機 45/70（64.3 %，Wilson 95 % 區間 52.6 到 74.5 %）。** 模擬是 55/84（65.5 %，54.8 到 74.8 %），兩邊幾乎一樣。
2. **各牌面：** 青發 9、二條 7、二萬 6、二筒 6、東 6、紅中 6、白板 5（每種 10 回合）。
3. **兩個回合不確定，都記為失敗：** 第 16 回合（二筒）牌轉了方向架在托盤邊；第 64 回合（白板）牌側躺進槽口。若都算成功是 47/70。
4. **失敗的樣子：** 多半是時間到時牌還在墊子上，其中幾回合夾爪走向別張牌（例如第 25 回合目標二條，夾爪走向青發）。
5. **實機回合都用了 `--sim-start`：** 每回合開始前先把手臂帶回模擬的起始姿勢，所以這裡沒有測實機自然起始姿勢下的表現。

## 設定

| 項目 | 內容                                                                                                                                                                                                                                   |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 模型 | [`tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full`](https://huggingface.co/tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full)，`main`（與 `step-030000` 相同）         |
| 推論 | Mac，同步推論，`n_action_steps=10`，`--sim-start`，每回合最多 45 s，回合間 15 s 重擺                                                                                                                                                   |
| 程式 | `real-eval` worktree 的 `outputs/real_eval/run.sh`（不在版控），群組 `pi05_tray_30k`                                                                                                                                                   |
| 錄影 | [`tc-huang-mahjong/rollout_real_mahjong_v1_pi05_tray07_30k`](https://huggingface.co/datasets/tc-huang-mahjong/rollout_real_mahjong_v1_pi05_tray07_30k)，70 回合、29,646 幀；錄製中途因少擺一張牌、錄到一半或空回合而捨棄的輪次不在裡面 |

## 標註方法

從每回合 `front_cam` 與 `gripper_cam` 的最後 0.25 s 各取一格，看目標牌是否已放進托盤的槽裡。逐回合結果在 [`results/real_eval/tray07_ovphysx_30k/labels.jsonl`](results/real_eval/tray07_ovphysx_30k/labels.jsonl)（`success`；不確定的回合在 `note` 說明）。

回合長度可以當旁證：成功的回合多半在 200 到 400 幀就由操作者結束，時間到的約 810 幀；但第 16 回合只有 369 幀卻沒有放好，所以不能只看長度判斷。

## 下一步

- 不加 `--sim-start` 重測，看起始姿勢偏移的修正在實機上是否有效。
- 失敗回合逐一分類（夾錯牌、沒夾起、掉落、放偏），和模擬的失敗分布對照。
