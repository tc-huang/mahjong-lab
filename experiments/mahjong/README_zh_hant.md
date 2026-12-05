# 麻將實驗

[English](README.md) | 繁體中文

讓 SO-101 手臂（實體是 SO-100）在燈箱裡依指令操作麻將牌：停在指定的牌上方（Reach）、把牌夾起放進托盤（Tray）、把牌立起來再放進牌架（Stand、Rack）。這裡的紀錄回答兩個問題：現成的 policy（ACT、SmolVLA、pi0.5、robomimic BC-RNN）用模擬錄的示範學得會嗎？學不會的話，問題出在哪裡？

- **v0**（2026-10-01 到 10-05）：燈箱場景 [`archive/v0/src/env/lightbox`](../../archive/v0/src/env/lightbox/README_zh_hant.md)，8 個 task，用到的牌面限於 7 種。
- **v1**（2026-10-07 起）：重寫的環境 [`src/mahjong_lab`](../../src/mahjong_lab/README_zh_hant.md)，目標可以是 42 種牌面的任何一種，相機改成正對手臂的 `front_cam`，加上托盤、立牌與牌架 task。

除非另外註明，評估都在 Isaac Lab 上、用訓練沒看過的 seed 跑閉環，結果寫成「成功回合 / 總回合」。早期的實驗用 PhysX 加 RTX 渲染，2026-11-02 起改用 ovphysx 重錄資料與評估；兩者的成績不能直接比較，[結果總覽](#結果總覽)分開列。同一組 seed 的擺法相同，不同模型可以逐回合配對比較。訓練與評估機器用 SkyPilot、vast.ai 或 RunPod 租，每份紀錄都附上費用，單次實驗大多在 1 到 20 美元。

紀錄裡的指令和路徑是寫下當時的樣子，之後程式碼可能搬動過，例如 probe 移到 `scripts/analysis/`、v0 移到 `archive/v0/`。要照著重跑，請 checkout 紀錄裡寫的 commit，就像[重現](#重現)一節用 tag 固定版本那樣。

## 結果總覽

### ovphysx（2026-11-02 起）

這一區的資料集用 ovphysx 錄製，評估也指定 `PHYSICS=ovphysx`；`cloud/jobs/eval.yaml` 的預設仍是 `isaacsim_physx`，重跑時要另外指定。這裡只列每回合都錄成公開資料集的評估：資料集的 `meta/outcomes.jsonl` 記每回合的結局，`meta/run.json` 記 commit、checkpoint 與完整指令，可以照著重跑；資料集連結在各列的紀錄裡。實機那一列的成功與否是人看最後一格畫面標的，標註在 [`results/real_eval/tray07_ovphysx_30k/labels.jsonl`](results/real_eval/tray07_ovphysx_30k/labels.jsonl)。

| Task                                          | Policy、資料                                                     | 結果                                                                   | 紀錄                                                                    |
| --------------------------------------------- | ---------------------------------------------------------------- | ---------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| v1 Tray7TwosFaces，ovphysx 重錄的 1,000 回合  | pi0.5，`front_cam` 方形分切，30K，`n_action_steps` 10 與 25      | 10 步 55/84（65 %），25 步 53/84（63 %）                               | [v1_pi05_tray07_ovphysx](v1_pi05_tray07_ovphysx_zh_hant.md)             |
| 實機 SO-100，Tray7TwosFaces                   | 同一個 30K，`--sim-start`，每種牌 10 回合                        | **45/70（64 %）**，Wilson 95 %：53 到 75 %                             | [v1_pi05_tray07_ovphysx_real](v1_pi05_tray07_ovphysx_real_zh_hant.md)   |
| v1 Reach7TwosFaces，ovphysx 重錄的 1,000 回合 | pi0.5，20K 續練到 30K，`n_action_steps` 10 與 25                 | 30K：10 步 20/84、25 步 28/84；多半停在別張牌上                        | [v1_pi05_reach07_ovphysx](v1_pi05_reach07_ovphysx_zh_hant.md)           |
| v1 StandRack7TwosFaces，ovphysx               | pi0.5 續練到 50K，`n_action_steps` 10 與 25                      | 10 步、25 步都是 0/84；沒有一回合把牌抬起超過 20 mm                    | [v1_pi05_standrack07_ovphysx](v1_pi05_standrack07_ovphysx_zh_hant.md)   |
| v1 Stand7TwosFaces，ovphysx                   | pi0.5，`front_cam` 分切，30K，`n_action_steps` 10 與 25          | 10 步 21/84（25 %），25 步 32/84（38 %）                               | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |
| v1 Rack7TwosFaces，ovphysx                    | pi0.5，`front_cam` 分切，30K，`n_action_steps` 10 與 25          | 10 步 63/84（75 %），25 步 74/84（88 %）；失敗都是時間到               | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |
| v1 Tray7TwosFaces，ovphysx                    | pi0.5，不切 `front_cam`，30K，`n_action_steps` 10 與 25          | 10 步 36/84（43 %），25 步 44/84（52 %）                               | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |
| v1 單張紅中五個 task，ovphysx                 | ACT，200K，每步推論加 temporal ensembling；Mac 上 mirabilis 渲染 | Reach1 80/84、Tray1 52/84、Rack1 84/84、Stand1 38/84、StandRack1 18/84 | [v1_ovphysx_rollouts_1122_zh_hant](v1_ovphysx_rollouts_1122_zh_hant.md) |

### PhysX 與 v0（改用 ovphysx 之前）

改用 ovphysx 之前的評估，引擎是 Isaac Lab 的 PhysX 加 RTX 渲染（v0 是另一個燈箱場景）。這些結果大多沒有公開逐回合結果，這些 checkpoint 也沒有在 ovphysx 上重評過，不能和上一區直接比較。

| Task                                                     | Policy、資料                                      | 結果                                                                                           | 紀錄                                                                                                               |
| -------------------------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| v0 ReachSingle：墊子上只有二筒                           | ACT，100 個示範                                   | 10K 步 49/50（98 %）                                                                           | [v0 評估：ACT 與 SmolVLA](v0_eval_act_smolvla_zh_hant.md)                                                          |
| v0 ReachRandom：7 張牌中依指令選一張                     | SmolVLA，100 個示範                               | 2/50（4 %）；同一擺法配兩個目標後 4/50（8 %），模型不讀指令                                    | [v0 評估：ACT 與 SmolVLA](v0_eval_act_smolvla_zh_hant.md)                                                          |
| v0 ReachRandom                                           | pi0.5，1,000 個示範                               | 26/50（52 %）；萬子最差                                                                        | [v0 評估：ReachRandom 1,000 回合](v0_eval_reach_random_1k_zh_hant.md)                                              |
| v1 Reach7：目標從 42 種牌面抽                            | pi0.5，1,000 個示範，8K 步                        | 0/42                                                                                           | [v1_pi05_reach07](v1_pi05_reach07_zh_hant.md)                                                                      |
| v1 Reach7V0Faces：目標限 v0 的 7 種                      | robomimic BC-RNN，40K 步                          | 0/42，閉環發散                                                                                 | [v1_robomimic_reach07_v0](v1_robomimic_reach07_v0_zh_hant.md)                                                      |
| v1 Reach7V0Faces                                         | pi0.5，解凍 SigLIP 再練 10K 步                    | 29/42（69 %）                                                                                  | [v1_pi05_reach07_v0faces](v1_pi05_reach07_v0faces_zh_hant.md)                                                      |
| 實機 SO-100，Reach 二筒                                  | 同上的 checkpoint，Mac 上 bf16 推論               | 加上 `--sim-start` 後 3/3 先去二筒；萬子數字只選對 2/9                                         | [v1_pi05_real_first_test](v1_pi05_real_first_test_zh_hant.md)                                                      |
| v1 Reach7TwosFaces：起始偏移加懸停擾動的資料             | pi0.5，1,000 個示範，30K 步                       | 60/84（71 %）；起始偏移 5° 時共同牌面 69/90，舊模型 19/90                                      | [v1_pi05_reach07_twos_dart](v1_pi05_reach07_twos_dart_zh_hant.md)                                                  |
| v1 Tray1RedFaces：只有一張紅中                           | ACT，500 個示範，200K 步                          | 31/50（62 %）                                                                                  | [v1_act_tray01_red](v1_act_tray01_red_zh_hant.md)                                                                  |
| v1 Tray7TwosFaces：7 張牌中夾起指定的牌                  | pi0.5，1,000 個示範，30K 步                       | 4/84（5 %）                                                                                    | [v1_pi05_tray07_twos](v1_pi05_tray07_twos_zh_hant.md)                                                              |
| v1 Tray7TwosFaces                                        | pi0.5，加懸停推動（DART）的資料                   | 四個模型都是 0：停在牌上方不往下夾                                                             | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                                                    |
| v1 Tray7TwosFaces                                        | pi0.5，不停頓的修正示範（detour），從 base 練     | 15K 10/84（12 %），30K 22/84（26 %）                                                           | [detour_base](v1_pi05_tray07_twos_detour_base_zh_hant.md)、[detour_30k](v1_pi05_tray07_twos_detour_30k_zh_hant.md) |
| v1 Tray7TwosFaces                                        | pi0.5，`front_cam` 切成兩半，在 Mac 上續練 15K    | 18/84（21 %）；夾錯牌從 30 降到 5，換成右半張定位不準                                          | [v1_pi05_tray07_twos_split_mac](v1_pi05_tray07_twos_split_mac_zh_hant.md)                                          |
| v1 Tray7TwosFaces                                        | pi0.5，`front_cam` 分切，在 vast 上從 base 練 30K | 25/84（30 %）；新的主要失敗是夾轉 90°                                                          | [v1_pi05_tray07_twos_split_vast](v1_pi05_tray07_twos_split_vast_zh_hant.md)                                        |
| v1 Tray7TwosFaces                                        | 上一列加一輪 DAgger，再練 10K                     | 62/84（74 %），每次執行 20 步 70/84；實機約 25 回合成功 1，懸停、夾住又放開                    | [split_dagger1_real](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md)                                            |
| v1 Tray7TwosFaces                                        | pi0.5，有變化、不停頓的示範加底座 DR，30K         | 前 42 個擺法 2/42，幾乎全部推牌                                                                | [v1_pi05_tray07_twos_vary](v1_pi05_tray07_twos_vary_zh_hant.md)                                                    |
| v1 Tray7TwosFaces                                        | pi0.5，同樣的示範、不加 DR，30K                   | 57/84（68 %）；**實機 13 回合成功 10**（Wilson 95 %：50 到 92 %）                              | [v1_pi05_tray07_twos_vary_nodr](v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                                          |
| v1 Rack1RedFaces：立著的紅中放進牌架                     | pi0.5，500 個示範，15K                            | 48/84（57 %）；失敗都在最後放進槽：不放手、放手後倒下、沒推到底                                | [v1_pi05_rack01_red](v1_pi05_rack01_red_zh_hant.md)                                                                |
| v1 Rack1RedFaces                                         | ACT，500 個示範，200K，在 Mac 上訓練              | **84/84（100 %）**；每回合都在槽口放手、滑到停止面                                             | [v1_act_rack01_red](v1_act_rack01_red_zh_hant.md)                                                                  |
| v1 StandRack1RedFaces：平放的紅中立起再放進牌架          | ACT，500 個示範，400K                             | 200K 22/48（46 %），100K 25 %、400K 38 %；越練越常夾起牌，但更常在後面弄倒                     | [v1_act_standrack01_red](v1_act_standrack01_red_zh_hant.md)                                                        |
| v1 StandRack7TwosFaces：7 張牌中指定的一張立起再放進牌架 | pi0.5，1,000 個示範，20K                          | 19 回合成功 0：多半在第一步就推到旁邊的牌，或靠不近目標；只看過資料 0.36 遍                    | [v1_pi05_standrack07_twos](v1_pi05_standrack07_twos_zh_hant.md)                                                    |
| v1 StandRack7TwosFaces，只用直接立起的 500 回合          | pi0.5，從托盤模型只練 action expert，Mac 上 30K   | 14 回合成功 0（訓練範圍內 6 回合也是 0）：看不出牌的字頭朝哪邊，腕轉一半轉錯；4 種牌面上下難分 | [v1_pi05_standrack07_direct500_expert](v1_pi05_standrack07_direct500_expert_zh_hant.md)                            |

### 別人的 benchmark

| Task                                          | Policy、資料                                   | 結果                                                                         | 紀錄                                                          |
| --------------------------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------- |
| VLABench `select_mahjong`（別人的 benchmark） | 官方 pi0.5 checkpoint，不重新訓練              | 五格合計 38/221（17.2 %），model card 21.6 %，差異不顯著（p = 0.25）         | [experiments/vlabench](../vlabench/pi05_reproduce_zh_hant.md) |
| VLABench `select_mahjong`                     | 在這裡只用官方麻將回合、照作者設定訓練的 pi0.5 | track 1 為 1/43（2 %），官方模型是 13/45；手腕翻轉，原因是 action 的 ±π 交界 | [vlabench 微調](../vlabench/pi05_mahjong_finetune_zh_hant.md) |

產生示範的 scripted policy 在 v1 上：Reach 17 種牌數、136/136（Newton 與 PhysX）；托盤 128/128（PhysX，目標擺滿整塊墊子）；立牌 78/80（Newton）。見 [`src/mahjong_lab`](../../src/mahjong_lab/README_zh_hant.md)。

## 各 task 的資料集與模型

這張表是改用 ovphysx 之前、在 PhysX 上錄的資料集與訓練的模型；ovphysx 的資料集、模型與評估錄影在 `tc-huang-mahjong/` 底下，見[結果總覽](#ovphysx2026-11-02-起)各列的紀錄。在 v1 各個 task 上錄的資料集，以及用它們訓練的模型，都在 Hugging Face Hub 的 `tc-huang/` 底下，除非標明私有，都是公開的。結果是模擬裡的「成功回合 / 總回合」，和[結果總覽](#結果總覽)一樣，步數是紀錄評估的那一個；空著的格子是目前還沒有東西可以填。

| Task ID                                | 資料集                                                                                                                                                                                                                     | 模型                                                                                                                               | 模擬結果                      | 紀錄                                                                                        |
| -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ------------------------------------------------------------------------------------------- |
| `Mahjong-Reach7-SO101-v1`              | [`mahjong_v1_reach07_1k`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_1k)                                                                                                                                  | [`pi05_mahjong_v1_reach07`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07)                                               | 0/42                          | [v1_pi05_reach07](v1_pi05_reach07_zh_hant.md)                                               |
| `Mahjong-Reach7V0Faces-SO101-v1`       | [`mahjong_v1_reach07_v0_1k`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_v0_1k)                                                                                                                            | [`pi05_mahjong_v1_reach07_v0faces`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces)                               | 19/42                         | [v1_pi05_reach07_v0faces](v1_pi05_reach07_v0faces_zh_hant.md)                               |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_reach07_v0faces_vision`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces_vision)                 | 29/42，解凍 SigLIP            | [v1_pi05_reach07_v0faces](v1_pi05_reach07_v0faces_zh_hant.md)                               |
|                                        |                                                                                                                                                                                                                            | [`robomimic_bc_rnn_film_mahjong_reach07_v0`](https://huggingface.co/tc-huang/robomimic_bc_rnn_film_mahjong_reach07_v0)（私有）     | 0/42                          | [v1_robomimic_reach07_v0](v1_robomimic_reach07_v0_zh_hant.md)                               |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | [`mahjong_v1_reach07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_twos_dart)                                                                                                                    | [`pi05_mahjong_v1_reach07_twos_dart`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart)                           | 20K 46/84                     | [v1_pi05_reach07_twos_dart](v1_pi05_reach07_twos_dart_zh_hant.md)                           |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_reach07_twos_dart_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart_30k)                   | 30K 60/84                     | [v1_pi05_reach07_twos_dart](v1_pi05_reach07_twos_dart_zh_hant.md)                           |
| `Mahjong-Tray1RedFaces-SO101-v1`       | [`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)                                                                                                                                  | [`act_mahjong_v1_tray01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red)                                           | 50K 3/50                      | [v1_act_tray01_red](v1_act_tray01_red_zh_hant.md)                                           |
|                                        |                                                                                                                                                                                                                            | [`act_mahjong_v1_tray01_red_200k`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red_200k)                                 | 200K 31/50                    | [v1_act_tray01_red](v1_act_tray01_red_zh_hant.md)                                           |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos)                                                                                                                                | [`pi05_mahjong_v1_tray07_twos_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_30k)                               | 4/84                          | [v1_pi05_tray07_twos](v1_pi05_tray07_twos_zh_hant.md)                                       |
|                                        | [`mahjong_v1_tray07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart)，以及 `_part1`、`_part2`                                                                                             | [`pi05_mahjong_v1_tray07_twos_dart`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart)                             | 0/84                          | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_tray07_twos_dart_nodwell`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_nodwell)             | 0/28                          | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_tray07_twos_dart_nodwell_whole`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_nodwell_whole) | 0/28                          | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_tray07_twos_dart_noise`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_noise)                 | 0/28                          | [v1_pi05_tray07_twos_dart](v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                                                                                            | [`multi_task_dit_mahjong_v1_tray07_twos_dart`](https://huggingface.co/tc-huang/multi_task_dit_mahjong_v1_tray07_twos_dart)         | 0/14                          | [v1_pi05_tray07_twos_detour_base](v1_pi05_tray07_twos_detour_base_zh_hant.md)               |
|                                        | [`mahjong_v1_tray07_twos_detour`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_detour)                                                                                                                  | [`pi05_mahjong_v1_tray07_twos_detour`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_detour)                         | 15K 10/84                     | [v1_pi05_tray07_twos_detour_base](v1_pi05_tray07_twos_detour_base_zh_hant.md)               |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_tray07_twos_detour_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_detour_30k)                 | 30K 22/84                     | [v1_pi05_tray07_twos_detour_30k](v1_pi05_tray07_twos_detour_30k_zh_hant.md)                 |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_tray07_twos_split_mac`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_mac)                   | 18/84                         | [v1_pi05_tray07_twos_split_mac](v1_pi05_tray07_twos_split_mac_zh_hant.md)                   |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_tray07_twos_split_cont`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_cont)                 | 25/84                         | [v1_pi05_tray07_twos_split_vast](v1_pi05_tray07_twos_split_vast_zh_hant.md)                 |
|                                        | [`mahjong_v1_tray07_twos_dagger1`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dagger1)，加上 detour 的資料                                                                                            | [`pi05_mahjong_v1_tray07_twos_split_dagger1`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_dagger1)           | 62/84；每次執行 20 步時 70/84 | [v1_pi05_tray07_twos_split_dagger1_real](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) |
|                                        | [`mahjong_v1_tray07_twos_split_dagger1_eval`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_split_dagger1_eval)，評估錄下的回合                                                                          |                                                                                                                                    |                               | [v1_pi05_tray07_twos_split_vast](v1_pi05_tray07_twos_split_vast_zh_hant.md)                 |
|                                        | [`mahjong_v1_tray07_twos_vary`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary)                                                                                                                      | [`pi05_mahjong_v1_tray07_twos_vary`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary)                             | 2/42                          | [v1_pi05_tray07_twos_vary](v1_pi05_tray07_twos_vary_zh_hant.md)                             |
|                                        | [`mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary_nodr)                                                                                                            | [`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)                   | 57/84；實機 10/13             | [v1_pi05_tray07_twos_vary_nodr](v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                   |
| `Mahjong-Stand7TwosFaces-SO101-v1`     |                                                                                                                                                                                                                            |                                                                                                                                    |                               |                                                                                             |
| `Mahjong-Stand1RedFaces-SO101-v1`      | 還沒有；Hub 上的 `mahjong_v1_stand01_red` 是空的，錄製在驗收就停了（[立牌的限制](../../src/mahjong_lab/docs/stand_zh_hant.md#立牌的限制)）；ovphysx 版的資料集與 ACT 模型見[錄影評估](v1_ovphysx_rollouts_1122_zh_hant.md) |                                                                                                                                    |                               |                                                                                             |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | [`mahjong_v1_standrack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack01_red)                                                                                                                        | [`act_mahjong_v1_standrack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_standrack01_red)                                 | 200K 22/48                    | [v1_act_standrack01_red](v1_act_standrack01_red_zh_hant.md)                                 |
| `Mahjong-Rack1RedFaces-SO101-v1`       | [`mahjong_v1_rack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack01_red)                                                                                                                                  | [`act_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_rack01_red)                                           | 200K 84/84                    | [v1_act_rack01_red](v1_act_rack01_red_zh_hant.md)                                           |
|                                        |                                                                                                                                                                                                                            | [`pi05_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/pi05_mahjong_v1_rack01_red)                                         | 15K 48/84                     | [v1_pi05_rack01_red](v1_pi05_rack01_red_zh_hant.md)                                         |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | [`mahjong_v1_rack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack07_twos)                                                                                                                                |                                                                                                                                    |                               |                                                                                             |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | [`mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos)                                                                                                                      | [`pi05_mahjong_v1_standrack07_twos`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_twos)                             | 20K 0/19                      | [v1_pi05_standrack07_twos](v1_pi05_standrack07_twos_zh_hant.md)                             |
|                                        | 其中直接立起的 500 回合，沒有上傳                                                                                                                                                                                          | [`pi05_mahjong_v1_standrack07_direct500_expert`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_direct500_expert)     | 30K 0/14                      | [v1_pi05_standrack07_direct500_expert](v1_pi05_standrack07_direct500_expert_zh_hant.md)     |

實機（SO-100）上跑 policy 的錄影另外公開在 `tc-huang/eval_real_mahjong_v1_*`（17 個資料集，Apache-2.0，含失敗的回合），各資料集對應的輪次與結果見[第一次實機測試](v1_pi05_real_first_test_zh_hant.md#檔案)、[DAgger 模型的實機測試](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#資料集)、[detour 30K](v1_pi05_tray07_twos_detour_30k_zh_hant.md#實機錄影10-14)與[vary 不加 DR](v1_pi05_tray07_twos_vary_nodr_zh_hant.md#實機測試)。

## 主要發現

1. **認牌是主要瓶頸，而且卡在細節。** pi0.5 的 224 × 224 輸入裡一張牌約 18 像素寬。萬子的數字最難：模擬裡第一次停下就選對的只有 29 % 到 42 %，實機 2/9，和三選一亂猜差不多；VLABench 官方模型也是萬子最差。凍結的 SigLIP 加線性分類器分萬子 57 % 到 78 %，解凍後 87 % 到 95 %。把 `front_cam` 切成兩半各一張 224，離線認牌的上限從 81 % 升到 93 % 到 98 %，閉環夾錯牌從 30 回合降到 5 回合。
2. **起始姿勢一偏，模型就不看指令。** pi0.5 把關節狀態切成 256 格寫進 prompt，模擬每回合都從同一個姿勢開始，實機差 0.3 到 4.2° 就讓 7 句指令的預測終點擠在同一處。錄製時加入 5° 的起始偏移和懸停擾動之後，起始偏移 5° 的共同牌面從 19/90 升到 69/90。
3. **修正示範不能有停頓。** DART 式的推開在 Reach 有效，用在夾取卻讓模型學會停在牌上方：閉環追蹤顯示「要不要往下夾」幾乎只看關節狀態，畫面換成全黑也不變。改成不停頓的繞路示範（detour）之後，第一次有成功的回合，30K 到 22/84。
4. **環境和工具的錯誤看起來就像 policy 不好。** 這些實驗裡查到的包括：RTX 的第一幀殘留上一回合的畫面、LeRobot 0.6.1 的分位數統計是各回合的平均（上游已修，0.6.1 還沒有）、streaming 影片編碼在 CPU 忙時丟幀、評估 server 第二批的 reset 問題。每一個都在紀錄裡附上查證的過程。
5. **結論用配對比較，不只看平均。** 同一組擺法逐回合比較（符號檢定、Fisher 檢定），主要結果附 Wilson 95 % 信賴區間（[README](../../README_zh_hant.md#結果)）；分不出差異時就寫分不出。

## 和公開結果的對照

這裡的成功率看起來比論文低，主要因為 task 的難處不同：多數公開 benchmark 的物體大、外觀差異明顯，評估時的初始條件也和訓練一樣；這裡要從 7 張外觀相近、在輸入影像裡只有約 18 像素寬的牌裡選對一張（例如紅中和二萬常被認錯），托盤凹槽每邊只比牌寬約 3 mm。下表列出能對照的公開數字，設定差異大，只能當量級參考。

| 對照                      | 設定                                                  | 公開的結果                                                                                                 | 和這裡的關係                                                                                 |
| ------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| ACT 原論文（ALOHA）       | 雙臂，每個 task 50 個真人示範（Thread Velcro 100 個） | 6 個實機 task：4 個 84 % 到 96 %，Prep Tape 64 %，Thread Velcro 20 %                                       | 單一物體、不需要認牌；這裡的 ACT 在單張紅中的托盤 task（500 個示範）是 62 %                  |
| SmolVLA 論文，SO-100 實機 | 每個資料集 50 個示範，每個 task 評 10 次              | Pick-Place：ACT 70 %、pi0 100 %、SmolVLA 75 %；Sorting：ACT 25 %、pi0 45 %、SmolVLA 70 %                   | 同一款手臂；物體大、樣本只有 10 次。這裡的 Tray7TwosFaces 多了「從 7 張相似的牌裡選一張」    |
| openpi，LIBERO            | pi0.5 在 LIBERO 上微調 30K 步                         | 四個 suite 平均 96.85 %                                                                                    | 模擬 benchmark，物體彼此差異大；這裡的 v1 Reach 30K 是 71 %                                  |
| VLABench `select_mahjong` | 作者微調的 pi0.5                                      | track 1 為 38 %（model card），這個 repo 復現 28.9 %；萬子最差                                             | 最接近的公開麻將辨識任務，同樣卡在萬子                                                       |
| LIBERO-Plus、LIBERO-PRO   | 在 LIBERO 上加擾動                                    | 相機視角或機器人初始姿勢小幅改變，從 95 % 掉到 30 % 以下；模型常忽略指令；一般化設定下從 90 % 以上掉到 0 % | 對應這裡的兩個現象：起始姿勢一偏就不讀指令（發現 2）、SmolVLA 在少量擺法上背下位置而不讀指令 |

- 來源：[Zhao 等人，ACT，RSS 2023（arXiv 2304.13705）](https://arxiv.org/abs/2304.13705)，可靠度第 1 級，同儕審查論文；限制：雙臂、真人示範，task 和這裡不同。
- 來源：[Shukor 等人，SmolVLA（arXiv 2506.01844）](https://arxiv.org/abs/2506.01844) 的 Table 3，可靠度第 2 級，Hugging Face 團隊發表；限制：每個 task 只評 10 次，訓練資料混了社群資料集。
- 來源：[openpi 的 LIBERO README](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md)，可靠度第 2 級，Physical Intelligence 發布；限制：模擬 benchmark，沒有附信賴區間。
- 來源：[VLABench/pi05-primitive-10task 的 model card](https://huggingface.co/VLABench/pi05-primitive-10task)，可靠度第 2 級，benchmark 作者發布；限制：沒寫每格計入幾回合，復現的細節見 [experiments/vlabench](../vlabench/pi05_reproduce_zh_hant.md)。
- 來源：[LIBERO-Plus（arXiv 2510.13626）](https://arxiv.org/abs/2510.13626)、[LIBERO-PRO（arXiv 2510.03827）](https://arxiv.org/abs/2510.03827)，可靠度第 3 級，未經同儕審查的預印本；限制：結論來自 LIBERO 上的模型，不一定適用於 pi0.5 在這裡的設定。
- 查閱日期：2026-10-16。

## 紀錄索引

紀錄依時間排列，每份開頭先寫結論。

**v0（燈箱，`archive/v0/src/env/lightbox`）**

| 紀錄                                                                        | 內容                                                                                    |
| --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| [v0 燈箱的英文摘要](v0_lightbox.md)                                         | 2026-10-05 時的 task、兩種模擬上的 scripted 成功率、資料集錄製、ACT 訓練與評估（英文）  |
| [場景、任務與流程](v0_setup_zh_hant.md)                                     | 8 個 task、牌面在 policy 輸入裡看不看得清楚、從資料蒐集到實機的流程圖                   |
| [資料蒐集、訓練與評估的做法](v0_pipeline_zh_hant.md)                        | scripted policy 在三種模擬上的成功率、domain randomization、錄製、ACT 訓練、評估 server |
| [評估：ACT 與 SmolVLA（10-02 到 10-04）](v0_eval_act_smolvla_zh_hant.md)    | TrayRound、ReachSingle、ReachFixed 的 ACT；SmolVLA 為什麼不讀指令                       |
| [評估：ReachRandom 1,000 回合（10-05）](v0_eval_reach_random_1k_zh_hant.md) | pi0.5 52 %、解凍視覺編碼器、SmolVLA 對照                                                |
| [實作：ReachSingle 的操作手冊](v0_reachsingle_runbook_zh_hant.md)           | 從實體擺設、校正、疊圖對齊到實機評估的逐步指令                                          |

**v1 Reach（`src/mahjong_lab`）**

| 紀錄                                                                                 | 內容                                              |
| ------------------------------------------------------------------------------------ | ------------------------------------------------- |
| [pi0.5 做不做得起來（10-08）](v1_pi05_reach07_zh_hant.md)                            | 42 種牌面，0/42，判讀規則與下一步                 |
| [robomimic BC-RNN（10-08）](v1_robomimic_reach07_v0_zh_hant.md)                      | 開迴路誤差小、閉環卻發散                          |
| [七種牌面的對照與 SigLIP 解凍（10-08 到 10-09）](v1_pi05_reach07_v0faces_zh_hant.md) | 規則變更、萬子是瓶頸、解凍後 68 %                 |
| [Mac 上的推論速度（10-09）](v1_pi05_mac_inference_zh_hant.md)                        | MPS bf16 每個 chunk 約 189 ms，和 CUDA 的輸出一致 |
| [第一次實機測試（10-10）](v1_pi05_real_first_test_zh_hant.md)                        | state token 造成的失敗、`--sim-start`、撞牌與漂移 |
| [twos 資料集的錄製（10-11）](v1_reach07_twos_dart_record_zh_hant.md)                 | 起始偏移加懸停擾動；RTX 記憶體不足時畫面凍結      |
| [twos 資料上的 pi0.5（10-11）](v1_pi05_reach07_twos_dart_zh_hant.md)                 | bf16 訓練快 1.93 倍、學習曲線、對起始偏移的穩健   |

**v1 托盤**

| 紀錄                                                                                         | 內容                                               |
| -------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| [ACT，單張紅中（10-12）](v1_act_tray01_red_zh_hant.md)                                       | 50K 到 200K、牌在夾爪裡轉動                        |
| [pi0.5，七張牌（10-12）](v1_pi05_tray07_twos_zh_hant.md)                                     | 離線學得準、閉環做不到；偏離後不會修正             |
| [懸停擾動資料的錄製（10-12）](v1_tray07_twos_dart_record_zh_hant.md)                         | 1,000 回合、兩台機器合併                           |
| [LeRobot 0.6.1 的分位數統計（10-13）](v1_lerobot_quantile_stats_zh_hant.md)                  | state 有兩到三成被截在邊緣；上游的 bug 與修正      |
| [懸停擾動資料上的 pi0.5（10-13）](v1_pi05_tray07_twos_dart_zh_hant.md)                       | 停在牌上方不往下夾；閉環追蹤與資料的檢討           |
| [修正示範，第一輪（10-13）](v1_pi05_tray07_twos_detour_zh_hant.md)                           | 模型與資料在交接時遺失的經過                       |
| [修正示範，從 base 訓練（10-14）](v1_pi05_tray07_twos_detour_base_zh_hant.md)                | 第一次成功，10/84                                  |
| [修正示範，續練到 30K（10-14）](v1_pi05_tray07_twos_detour_30k_zh_hant.md)                   | 22/84；碰牌幾乎都是認錯牌；認牌的離線檢查          |
| [front_cam 分切，在 Mac 上續練（10-15）](v1_pi05_tray07_twos_split_mac_zh_hant.md)           | 認牌大致解決，右半張的定位沒學好                   |
| [front_cam 分切，在 vast 上從 base 訓練（10-16）](v1_pi05_tray07_twos_split_vast_zh_hant.md) | 25/84；夾轉 90° 是新的主要失敗                     |
| [DAgger 模型的實機測試（10-17）](v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md)          | 模擬 62/84；實機懸停、夾住又放開，根源在示範的停頓 |
| [有變化的示範與錄製（10-18）](v1_tray07_twos_vary_record_zh_hant.md)                         | 不停頓、夾法與懸停有變化、底座 DR；1,000 回合      |
| [vary 30K 與診斷（10-18）](v1_pi05_tray07_twos_vary_zh_hant.md)                              | 幾乎全部推牌、離線擬合正常；排除的原因與收回的說法 |
| [vary 不加 DR，模擬與實機（10-18 到 10-19）](v1_pi05_tray07_twos_vary_nodr_zh_hant.md)       | 57/84、實機 10/13；推牌來自底座 DR；重現步驟       |

**v1 立牌與牌架**

| 紀錄                                                                                                        | 內容                                                                                           |
| ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| [牌架，單張紅中 15K（10-20）](v1_pi05_rack01_red_zh_hant.md)                                                | 48/84；失敗都在放進槽那一步；HF 空間用完的經過                                                 |
| [牌架，ACT 在 Mac 上 200K（10-22）](v1_act_rack01_red_zh_hant.md)                                           | 84/84；MPS 上用 bf16 練 ACT；bf16 記錄錯的 KL                                                  |
| [立牌加牌架，ACT 400K（10-22 到 10-23）](v1_act_standrack01_red_zh_hant.md)                                 | 200K 46 % 最好，200K 後持平；失敗往後段移                                                      |
| [立牌加牌架，pi0.5 練到 20K（10-23 到 10-24）](v1_pi05_standrack07_twos_zh_hant.md)                         | 19 回合成功 0，失敗在第一次靠近；只看過資料 0.36 遍                                            |
| [只用直接立起的回合，只練 action expert（10-25 到 10-26）](v1_pi05_standrack07_direct500_expert_zh_hant.md) | 14 回合成功 0；凍結的特徵看得出牌的位置，看不出字頭方向；之後改成不分上下                      |
| [ovphysx 上的 StandRack 與失敗分析（11-02 到 11-22）](v1_pi05_standrack07_ovphysx_zh_hant.md)               | 四組 28 回合都是 0；11-22 錄影重評 84 回合，10 步、25 步都是 0/84；失敗在靠近，靠近幀只佔 13 % |
| [ovphysx 上的 Tray 30K（11-03 到 11-22）](v1_pi05_tray07_ovphysx_zh_hant.md)                                | 11-22 錄影重評：10 步 55/84、25 步 53/84；11-03 首評 53/84 沒有逐回合資料                      |
| [ovphysx 上的 SmolVLA 6K（11-11）](v1_smolvla_tray07_ovphysx_6k_zh_hant.md)                                 | 0/84，推牌 44、時間到 40；手臂沒靠近目標牌，模型已從 Hub 刪除                                  |
| [ovphysx Tray 30K 的實機 70 回合（11-16 錄、11-22 標）](v1_pi05_tray07_ovphysx_real_zh_hant.md)             | 45/70，模擬 55/84；兩個不確定的回合記為失敗                                                    |
| [ovphysx 上的 Reach 30K（11-16 到 11-22）](v1_pi05_reach07_ovphysx_zh_hant.md)                              | 20K 續練到 30K；25 步 28/84，多半指錯牌；續練的 `fused` 修正                                   |
| [ovphysx 上 8 個模型的錄影評估（11-22 到 11-23）](v1_ovphysx_rollouts_1122_zh_hant.md)                      | pi0.5 Stand7、Rack7、Tray7 nosplit 與 ACT 單張紅中五個 task；只有評估，沒有失敗分析            |

**其他**

| 紀錄                                                                                                  | 內容                                                                                                                   |
| ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| [ovphysx 錄製設定的量測（10-30）](v1_ovphysx_record_bench_zh_hant.md)                                 | 各 task 的 worker 與環境數、OVRTX 當掉、streaming 轉換快一倍；10 個資料集的估算                                        |
| [Reach 七張在 vast 上錄 1,000 回合（11-01）](v1_reach07_twos_record_vast_zh_hant.md)                  | community 4090 主機的資源、各段速度與費用；首段建置後約 920 到 970 回合/小時，低於先前估算                             |
| [Tray 七張在 vast 上錄 1,000 回合（11-01）](v1_tray07_twos_record_vast_zh_hant.md)                    | 4090 community 主機的資源、各段速度與費用；isaacsim_physx 加 1 個 worker 約 430 回合/小時，錄製 2.3 小時，約 $1.56     |
| [Tray 七張用 ovphysx 在 vast 上錄 1,000 回合（11-02）](v1_tray07_twos_record_vast_ovphysx_zh_hant.md) | community 4090 加 3 個 worker；約 450 到 550 回合/小時，錄製 2.1 小時，含失敗的主機約 $1.6；量測的 1,400 偏樂觀 2.7 倍 |
| [H200 與 PRO 6000 的 tray 訓練比較（11-04）](v1_pi05_h200_benchmark_zh_hant.md)                       | H200 batch16 為21.62 samples/s；吞吐量高60%、每樣本費用低13.2%；相同36萬samples約省2小時46分、US$1.37                  |
| [本機 VLM 認牌與答麻將題（12-05）](v1_vlm_omlx_qwen4_mahjong_zh_hant.md)                              | oMLX 上的 Qwen4-35B-A3B，開 thinking：裁切單張 56/56、整張畫面列牌 29/40、判斷胡牌 40/40；整張畫面裡的東與二萬會認錯   |
| [實機（SO-100）](real_robot_zh_hant.md)                                                               | 關節校正、相機對照、實機評估的做法、夾爪摩擦；AR 預覽已移到 archive/v0                                                 |
| [VLABench](../vlabench/README_zh_hant.md)                                                             | 別人的 benchmark：復現官方 pi0.5 的麻將成功率、它的資料集、只用其中麻將資料微調的 pi0.5                                |
| [模擬裡的摩擦](../../docs/friction_zh_hant.md)                                                        | 每個接觸用的摩擦值、模擬器怎麼合併它們，以及背後已發表的數據，放在 `docs/`                                             |

## 重現

- 環境、task 與 scripted policy：[`src/mahjong_lab`](../../src/mahjong_lab/README_zh_hant.md)。
- 雲端訓練與評估：[`skypilot`](../../archive/cloud/skypilot/README_zh_hant.md)、[`vast`](../../cloud/README_zh_hant.md)、[`runpod`](../../archive/cloud/skypilot/README_zh_hant.md#runpod-community-cloud)。
- ovphysx 上的評估（[結果總覽](#ovphysx2026-11-02-起)的各列）：每個錄影資料集的 card 與 `meta/run.json` 都有 commit、checkpoint 與完整指令，例如托盤 30K 是 commit `87e4c19`；`PHYSICS=ovphysx` 要另外指定。
- PhysX 上的托盤模型 `vary_nodr`（模擬 57/84、實機 10/13）：tag `mahjong-tray07-nodr-2026-10-19`，從錄製、訓練、評估到實機的指令見 [vary 不加 DR 的重現](v1_pi05_tray07_twos_vary_nodr_zh_hant.md#重現)。
- 資料集與模型：紀錄裡的 `tc-huang/mahjong_v1_*` 資料集都公開在 Hugging Face Hub（CC BY-SA 4.0，牌面圖案的授權見 [ARTWORK_NOTICE.md](../../assets/objects/mahjong/ARTWORK_NOTICE.md)）。
