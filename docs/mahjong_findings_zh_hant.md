# 麻將 policy 實驗的結論

[English](mahjong_findings.md) | 繁體中文

> **這一頁是 2026-11-01 的快照，只涵蓋改用 ovphysx 之前、在 PhysX 上的實驗。** 之後在 ovphysx 上重錄資料與評估，每回合都錄成公開資料集，例如托盤 30K 模擬 10 步 55/84、實機 45/70，Reach 30K 10 步 20/84；這些結果見[實驗紀錄的結果總覽](../experiments/mahjong/README_zh_hant.md#ovphysx2026-11-02-起)。下面寫「目前最好」的地方，指的是 2026-11-01 時 PhysX 上的結果。

原始的實驗紀錄是照時間寫的，指令與路徑停在當時；這一頁留下程式碼改動之後仍然有用的部分：學到什麼、證據多強、數字適用到哪裡。逐次的細節見[原始紀錄](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/README_zh_hant.md)（固定在 commit `6486db7`，紀錄的連結也都指向那裡），每個數字仍以它們為準。除錯經驗與工具的問題另外寫在[麻將實驗的陷阱](mahjong_pitfalls_zh_hant.md)。

提到現行程式的地方，是 2026-11-01 對 commit `6486db7` 查過的狀態。證據強度分三級：**證實**有實驗或配對比較直接支持；**推論**由證實的結果推得，沒有單獨驗證；**未知**是還分不開或沒量過。

## 結論

只用模擬示範，可以訓練出在實機上把指定的牌放進托盤的 pi0.5（二筒，13 回合成功 10），但走到這一步靠的主要不是多練，而是改示範資料。最有用的三件事：示範的移動之間不停頓、讓夾法與懸停有變化；訓練與實機的起始姿勢不能依賴精確值；把 `front_cam` 切成兩半放大牌面。最大的反例是：把底座的 domain randomization 直接加在 scripted 示範上，模擬裡幾乎全部推牌。認牌與放進槽的最後幾 mm 還沒解決，立牌加七張牌還沒有成功過。

## 各 task 在 PhysX 上最好的結果（2026-11-01）

括號是由成功數算出的 Wilson 95 % 信賴區間。

| Task                | 模型與步數                       | 模擬                     | 實機                | 紀錄                                                                                                                                                                                                                                                                    |
| ------------------- | -------------------------------- | ------------------------ | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reach7TwosFaces     | pi0.5，30K                       | 60/84（61 到 80 %）      | 沒有測這個模型      | [reach07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                                                                                                                                      |
| Tray1RedFaces       | ACT，200K                        | 31/50（48 到 74 %）      | 沒有測              | [act_tray01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_tray01_red_zh_hant.md)                                                                                                                                                 |
| Tray7TwosFaces      | pi0.5，`vary_nodr`，30K          | 57/84（57 到 77 %）      | 10/13（50 到 92 %） | [vary_nodr](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                                                                                                                                          |
| Tray7TwosFaces      | pi0.5，`split_dagger1`，再練 10K | 62/84（64 到 82 %）      | 約 25 回合成功 1    | [split_dagger1_real](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md)                                                                                                                        |
| Rack1RedFaces       | ACT，200K                        | 84/84（95.6 到 100 %）   | 沒有測              | [act_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_rack01_red_zh_hant.md)                                                                                                                                                 |
| StandRack1RedFaces  | ACT，200K                        | 22/48（33 到 60 %）      | 沒有測              | [act_standrack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_standrack01_red_zh_hant.md)                                                                                                                                       |
| StandRack7TwosFaces | pi0.5                            | 0/19（20K）、0/14（30K） | 沒有測              | [standrack07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md)、[direct500](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md) |

Rack7TwosFaces 有資料集，沒有訓練過模型。各 task 的資料集與模型連結見[下面的表](#各-task-的資料集與模型)，全部實驗一列一個見[結果總覽](#結果總覽)。

## 這些數字適用到哪裡

- **引擎換過。** 上面的評估都在 `isaacsim_physx` 加 RTX 上跑；雲端的 job 已經改用 ovphysx 加 OVRTX。遷移檢查 `ovphysx_gates.py` 有兩關正是回答這件事（G3 比對兩邊的畫面，G4 在 ovphysx 上重評舊模型），但 repo 裡沒有留下它們的結果。所以**舊 checkpoint 在現行引擎上的成績是未知的**，不能拿上表當新實驗的基準線，要先重評。
- **評分規則改過。** Reach 在 10-08 改成只看尖點（同一個模型從 0/42 變 19/42）；托盤的「放手」後來加上「夾爪張開到 0.12 rad 以上也算」，「掉落」改用 20 mm 的 `held_m`；立牌從 10-26 起牌立在哪一端都算（`either_end_up`）。StandRack 的三個結果都是舊規則下的，換規則後沒有重新訓練；其中 `direct500` 的 0/14，主要失敗原因就是看不出字頭方向。
- **實機 10/13 的範圍很窄。** 只測二筒，每回合由人重擺牌，用 `--sim-start` 讓起始姿勢各關節在 0.3° 內。它沒有測到其他牌面，也沒有測到不靠 `--sim-start` 的起始偏移。3 次失敗都是沒走向二筒。
- **評估本身的雜訊不小。** 同一個模型、前 42 個擺法，A40 上成功 10、RTX PRO 5000 上成功 13，只有 25 回合結局相同；單一 checkpoint 評 48 回合誤差約 ±7 個百分點。差幾回合不能當成進步。
- **同列的條件不完全相同。** `split_dagger1` 的 62/84 沒有 settle，`vary_nodr` 的 57/84 有 `--settle-steps 10`。兩者都有 settle 的直接比較只有前 42 個擺法的 `vary_nodr` 25 對 `split_cont` 10，模型不同；`split_dagger1` 和 `vary_nodr` 沒有在相同條件下比過。

## 托盤這條線

Tray7TwosFaces 是實驗最多的 task，它的順序本身就是結論：幾乎每一步的進展都來自資料，而每次修好一個問題，下一個失敗才看得到。

| 模型                | 這一步改了什麼                         | 模擬              | 主要失敗                               | 學到的                                           |
| ------------------- | -------------------------------------- | ----------------- | -------------------------------------- | ------------------------------------------------ |
| `tray07_twos` 30K   | 原始示範                               | 4/84              | 定位不準、推牌                         | 離線誤差 0.44° 比 ACT 200K 小，閉環卻做不到      |
| DART 10K 與三次修正 | 懸停時推開手臂；訓練端排除等待、加雜訊 | 0/84、三個 0/28   | 停在牌上方不往下夾                     | 要不要下降幾乎只看 state；訓練端補不完，要修資料 |
| `detour` 15K、30K   | 不推動，繞路經過懸停點，標籤等於指令   | 10/84、22/84      | 夾錯牌（30K 有 30 回合）               | 懸停不下的問題消失，認牌變成主因                 |
| `split_mac` 15K     | `front_cam` 切兩半，從 30K 續練        | 18/84             | 右半張手停在牌旁                       | 夾錯牌從 30 降到 5；右半張是練不夠，不是本來就難 |
| `split_cont` 30K    | 同樣分切，從 base 練                   | 25/84             | 夾轉 90°（24 回合，0 成功）            | 手停牌旁消失；夾轉是下降前就決定的               |
| `split_dagger1`     | 加一輪 DAgger，再練 10K                | 62/84             | 猶豫、不合爪；**實機懸停、夾住又放開** | 模擬最好，實機最差：接手示範帶進新的停頓         |
| `vary` 30K          | 不停頓、夾法懸停有變化、加底座 DR      | 2/42              | 幾乎全部推牌                           | 一次改 7 項，分不出原因                          |
| `vary_nodr` 30K     | 同上，拿掉底座 DR                      | 57/84，實機 10/13 | 放進槽的最後幾 mm                      | 推牌來自底座 DR；不停頓的示範上實機有效          |

## 發現

### 1. 認牌是主要瓶頸，而且卡在細節（證實）

pi0.5 的 224 × 224 輸入裡，一張牌約 18 像素寬。萬子的數字最難：模擬裡第一次停下選對的只有 29 % 到 42 %，實機 2/9，和三選一亂猜差不多。常認錯的是外觀相近的牌（紅中與二萬、白板與二條或二筒、東與二筒）。解析度本身不是硬上限：同樣的畫面上小 CNN 能分 98 % 以上，凍結的 SigLIP 只有 57 到 78 %，解凍後 87 到 95 %。把 `front_cam` 切成兩半後，離線認牌上限從 81 % 升到 93 到 98 %，閉環夾錯牌從 30 回合降到 5 回合。

**未知：** 解凍和多練的功勞分不開（29/42 對 19/42 沒有「凍結練到 22K」的對照）；`split_cont` 和 `detour` 30K 也差在學習率排程與 batch。

### 2. pi0.5 容易只看關節 state（證實）

pi0.5 把 state 切成 256 格寫進 prompt，對 state 的解析度很高。兩個現象都來自這裡：

- **起始姿勢一偏就不讀指令。** 實機差 0.3 到 4.2°，7 句指令的預測終點就擠在同一處（相差約 5 mm）；同樣的實機畫面，只把 state 換成精確值，模型就又會讀指令。起始偏移 5° 時，舊模型共同牌面 19/90，加入起始偏移與懸停擾動重錄後 30K 是 69/90。代價是休息姿勢起始時認牌略差（72/90 對 81/90，p = 0.09，分不出來）。
- **要不要往下夾只看 state。** 閉環停住那一刻，兩個相機各自換成全黑、或換別張牌的指令，預測幾乎不變；只把 state 換成最近的下降起點，8 個回合都會往下並合爪。訓練時對 state 加 4° 雜訊也沒有解決。

### 3. 示範的形狀比訓練技巧重要（證實）

- **停頓會傳染給 policy。** 每段移動從靜止開始、到靜止結束時，狀態看不出已經停了多久，50 步的 chunk 就把下降排在第 10 步之後，每 10 步重新規劃一次又往後延。實機上 DAgger 模型下降排在 chunk 的第 14 到 32 步。
- **「不停頓」要做到底。** `detour` 只去掉懸停點的長停留（最長 9 幀），移動之間仍是靜止接靜止，所以 DAgger 的接手示範（懸停附近幾乎不動的幀數中位數 36）把問題帶回來；`vary` 用 `Moves.blend` 讓下一段在上一段結束前開始，模型第一次夾到牌的中位數從第 116 步降到第 58 步，實機也不再懸停。
- **標籤要是實際送出的目標。** DART 推動時標籤固定在懸停姿勢，手臂卻在往外移動，chunk 和實際動作對不上。
- **修在訓練端補不完。** 排除等待、整段排除、加 state 雜訊都沒有改變閉環結果；每排除一種等待，就有另一種從別處漏進來。

**推論：** `vary` 的 7 項變化裡，哪幾項帶來進步沒有逐項測過。

### 4. 不要把 DR 直接加在 scripted 示範上（證實，範圍有限）

同樣第 15K 步，有底座 DR 成功 2/42、推牌 19，沒有的成功 6/42、推牌 4；有 DR 的從 15K 練到 30K，推牌增加到 35。這不代表不需要 DR：實機每次架設都有誤差。紀錄的建議是先量出實機的誤差範圍，再搭配會示範修正的資料（例如 DAgger）一起加，這個做法**還沒試過**。另外兩份資料還差 `--start-still`，沒有單獨測，但它要解決的問題在 `vary` 上用 settle 測過，沒有改善。

### 5. 離線誤差不能預測閉環（證實）

這是最常重複出現的模式：BC-RNN 開迴路誤差約 1°，閉環 0/42 且發散；pi0.5 夾取姿勢誤差 0.44°，閉環 4/84；`vary` 離線誤差和 `split_cont` 差不多（1.96° 對 1.57°），閉環幾乎全部推牌。`vary` 的 loss 也從 0.119 正常降到 0.003。離線檢查的用處是排除「學不起來」和找機制，不是預估成功率。

### 6. 模擬最好不等於實機最好（證實）

`split_dagger1` 模擬 62/84，實機約 25 回合成功 1；`vary_nodr` 模擬 57/84，實機 10/13。兩者差在示範的動作連不連續，不是模擬分數。實機的落差也不都是視覺：第一次實機的主因是第 0 幀的 state，懸停漂移來自關節，夾爪讀值實機 10.6 到 11.0、模擬 14.0。

### 7. 單張牌上 ACT 比 pi0.5 好，原因未知（結果證實，原因未知）

Rack1RedFaces 同樣 84 個擺法，ACT 200K 84/84，pi0.5 15K 48/84，後者 36 個失敗全卡在放進槽那一步。兩者步數差很多，pi0.5 只練 15K，不是公平的上限比較。托盤單張紅中上，ACT 200K 31/50，pi0.5（只看過七張牌的資料）2/50。v1 裡七張牌要依指令選牌的 task 都只用 pi0.5，沒有 ACT 的對照。

### 8. 長時間的 task 不能只看訓練步數（證實）

StandRack 上 pi0.5 20K 只看過資料 0.36 遍；步數在 task 之間不能直接比。學習曲線也不一定單調：Reach 5K 到 20K 持續上升（12、26、41、46/84），ACT StandRack 則在 200K 後持平。立牌的失敗另外有資訊問題：牌的字頭方向在凍結特徵下接近亂猜（39 % 反向），4 種牌從前鏡頭幾乎分不出上下，所以後來改成不分上下，而不是繼續訓練。

### 外部對照

官方 pi0.5 在 VLABench 麻將任務上也是 17 %（五格合計），一樣是萬子最差，見 [VLABench 麻將任務](vlabench_mahjong_zh_hant.md)。公開結果的對照表與來源見[和公開結果的對照](#和公開結果的對照)。

## 被推翻的判斷與假設

紀錄裡曾經寫過或懷疑過、後來被實驗推翻的。讀舊紀錄時要留意：

| 說法                                              | 後來怎麼了                                                       |
| ------------------------------------------------- | ---------------------------------------------------------------- |
| v1 環境有問題（Reach 0/42）                       | 0 來自舊規則的關節轉速門檻；換規則同模型 19/42，接近 v0 的 26/50 |
| 解析度是認牌的硬上限                              | 小 CNN 在 224 上分得出，限制在凍結的特徵                         |
| 「state 差一點就不往下」不成立（3° 偏移測試）     | 測試範圍太小：閉環實際差 2.7 到 11°                              |
| 「閉環的畫面像被推開的幀」造成停住                | 那一刻畫面幾乎沒有作用                                           |
| 碰牌可能是路徑太低                                | 15K 有 45/46 回合對準另一張牌，是認錯牌                          |
| `vary` 失敗因為示範一開始太快、提早一倍合爪       | 前 30 幀幾乎一樣；只早 0.34 s。真正原因是底座 DR                 |
| 實機懸停是「推開再帶回」造成的                    | 那是 DART 的設計，`detour` 不推動；原因是移動之間的停頓          |
| 要讓 policy 看清字頭方向才能立牌（下一步第 2 項） | 10-26 改成不分上下後就不需要了                                   |

## 目前證據支持的做法

以托盤為例。旗標在現行的 `record.py` 與 `cloud/jobs/train_pi05.yaml` 都還在，但這個組合只在舊引擎上驗證過（見[適用範圍](#這些數字適用到哪裡)）。

- **錄製：** `--detour --vary --start-still --start-offset-deg 5 --skip-frames 10`，先不加底座、相機、托盤的移動。
- **訓練 pi0.5：** 從 `lerobot/pi05_base`，解凍 SigLIP，`SPLIT_FRONT_CAM=1`，LeRobot 0.6.1 錄的資料集用 `GLOBAL_QUANTILES=1`，這是驗證過的設定（pin 版錄的用預設的 0，還沒有對照比較），bf16 autocast（`AMP=bf16`，不是 `policy.dtype=bfloat16`），30K。
- **評估：** `--settle-steps 10`，同一組 seed 逐回合配對，5K 就先評一次（`vary` 晚發現多花約 $8 與 5 小時）。
- **實機：** 同步推論，每 10 步重新規劃，`--sim-start`。

要完整重現 57/84 與 10/13，用 tag `mahjong-tray07-nodr-2026-10-19`。紀錄裡「或之後的 main」已經不成立：之後有數百個 commit，其中有多個破壞性的重構，用到的 `cloud/vast/record_tray.sh` 這類腳本也已移到 `archive/`。

## 還沒回答的問題

- 舊模型在 ovphysx 加 OVRTX 上成績如何？要先有這個數字，新舊實驗才能比。
- DR 怎麼加才不會學壞？實機的底座、相機、托盤誤差範圍還沒量。
- `vary_nodr` 上做一輪 DAgger 會更好，還是會把停頓帶回來？`split_cont` 從 25 到 62，但實機變差。
- 其他牌面在實機上的成績，尤其是萬子；有系統地把二筒放在不同位置時，找錯牌和位置的關係。
- 夾爪讀值的實機與模擬落差怎麼處理？`vary_nodr` 不受影響，DAgger 模型受影響。
- 放進槽的最後幾 mm：鬆手前的示範是否有對準的動作，或用 DAgger 在槽口補資料。
- ACT 和 pi0.5 的差別來自哪裡（temporal ensembling、解析度、state 寫進 prompt）？沒有分開測過。
- 不分上下的規則下，重錄的 StandRack7TwosFaces 能不能成功？紀錄停在 128/128 的驗收與 16 回合的測試資料。

## 結果總覽

| Task                                                     | Policy、資料                                      | 結果                                                                                           | 紀錄                                                                                                                                                                                                                                                                 |
| -------------------------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| v0 ReachSingle：墊子上只有二筒                           | ACT，100 個示範                                   | 10K 步 49/50（98 %）                                                                           | [v0 評估：ACT 與 SmolVLA](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_eval_act_smolvla_zh_hant.md)                                                                                                                                   |
| v0 ReachRandom：7 張牌中依指令選一張                     | SmolVLA，100 個示範                               | 2/50（4 %）；同一擺法配兩個目標後 4/50（8 %），模型不讀指令                                    | [v0 評估：ACT 與 SmolVLA](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_eval_act_smolvla_zh_hant.md)                                                                                                                                   |
| v0 ReachRandom                                           | pi0.5，1,000 個示範                               | 26/50（52 %）；萬子最差                                                                        | [v0 評估：ReachRandom 1,000 回合](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_eval_reach_random_1k_zh_hant.md)                                                                                                                       |
| v1 Reach7：目標從 42 種牌面抽                            | pi0.5，1,000 個示範，8K 步                        | 0/42                                                                                           | [v1_pi05_reach07](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_zh_hant.md)                                                                                                                                               |
| v1 Reach7V0Faces：目標限 v0 的 7 種                      | robomimic BC-RNN，40K 步                          | 0/42，閉環發散                                                                                 | [v1_robomimic_reach07_v0](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_robomimic_reach07_v0_zh_hant.md)                                                                                                                               |
| v1 Reach7V0Faces                                         | pi0.5，解凍 SigLIP 再練 10K 步                    | 29/42（69 %）                                                                                  | [v1_pi05_reach07_v0faces](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_v0faces_zh_hant.md)                                                                                                                               |
| 實機 SO-100，Reach 二筒                                  | 同上的 checkpoint，Mac 上 bf16 推論               | 加上 `--sim-start` 後 3/3 先去二筒；萬子數字只選對 2/9                                         | [v1_pi05_real_first_test](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_real_first_test_zh_hant.md)                                                                                                                               |
| v1 Reach7TwosFaces：起始偏移加懸停擾動的資料             | pi0.5，1,000 個示範，30K 步                       | 60/84（71 %）；起始偏移 5° 時共同牌面 69/90，舊模型 19/90                                      | [v1_pi05_reach07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                                                                                                                           |
| v1 Tray1RedFaces：只有一張紅中                           | ACT，500 個示範，200K 步                          | 31/50（62 %）                                                                                  | [v1_act_tray01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_tray01_red_zh_hant.md)                                                                                                                                           |
| v1 Tray7TwosFaces：7 張牌中夾起指定的牌                  | pi0.5，1,000 個示範，30K 步                       | 4/84（5 %）                                                                                    | [v1_pi05_tray07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_zh_hant.md)                                                                                                                                       |
| v1 Tray7TwosFaces                                        | pi0.5，加懸停推動（DART）的資料                   | 四個模型都是 0：停在牌上方不往下夾                                                             | [v1_pi05_tray07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)                                                                                                                             |
| v1 Tray7TwosFaces                                        | pi0.5，不停頓的修正示範（detour），從 base 練     | 15K 10/84（12 %），30K 22/84（26 %）                                                           | [detour_base](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_base_zh_hant.md)、[detour_30k](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md) |
| v1 Tray7TwosFaces                                        | pi0.5，`front_cam` 切成兩半，在 Mac 上續練 15K    | 18/84（21 %）；夾錯牌從 30 降到 5，換成右半張定位不準                                          | [v1_pi05_tray07_twos_split_mac](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_mac_zh_hant.md)                                                                                                                   |
| v1 Tray7TwosFaces                                        | pi0.5，`front_cam` 分切，在 vast 上從 base 練 30K | 25/84（30 %）；新的主要失敗是夾轉 90°                                                          | [v1_pi05_tray07_twos_split_vast](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)                                                                                                                 |
| v1 Tray7TwosFaces                                        | 上一列加一輪 DAgger，再練 10K                     | 62/84（74 %），每次執行 20 步 70/84；實機約 25 回合成功 1，懸停、夾住又放開                    | [split_dagger1_real](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md)                                                                                                                     |
| v1 Tray7TwosFaces                                        | pi0.5，有變化、不停頓的示範加底座 DR，30K         | 前 42 個擺法 2/42，幾乎全部推牌                                                                | [v1_pi05_tray07_twos_vary](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_zh_hant.md)                                                                                                                             |
| v1 Tray7TwosFaces                                        | pi0.5，同樣的示範、不加 DR，30K                   | 57/84（68 %）；**實機 13 回合成功 10**（Wilson 95 %：50 到 92 %）                              | [v1_pi05_tray07_twos_vary_nodr](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                                                                                                                   |
| v1 Rack1RedFaces：立著的紅中放進牌架                     | pi0.5，500 個示範，15K                            | 48/84（57 %）；失敗都在最後放進槽：不放手、放手後倒下、沒推到底                                | [v1_pi05_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_rack01_red_zh_hant.md)                                                                                                                                         |
| v1 Rack1RedFaces                                         | ACT，500 個示範，200K，在 Mac 上訓練              | **84/84（100 %）**；每回合都在槽口放手、滑到停止面                                             | [v1_act_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_rack01_red_zh_hant.md)                                                                                                                                           |
| v1 StandRack1RedFaces：平放的紅中立起再放進牌架          | ACT，500 個示範，400K                             | 200K 22/48（46 %），100K 25 %、400K 38 %；越練越常夾起牌，但更常在後面弄倒                     | [v1_act_standrack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_standrack01_red_zh_hant.md)                                                                                                                                 |
| v1 StandRack7TwosFaces：7 張牌中指定的一張立起再放進牌架 | pi0.5，1,000 個示範，20K                          | 19 回合成功 0：多半在第一步就推到旁邊的牌，或靠不近目標；只看過資料 0.36 遍                    | [v1_pi05_standrack07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md)                                                                                                                             |
| v1 StandRack7TwosFaces，只用直接立起的 500 回合          | pi0.5，從托盤模型只練 action expert，Mac 上 30K   | 14 回合成功 0（訓練範圍內 6 回合也是 0）：看不出牌的字頭朝哪邊，腕轉一半轉錯；4 種牌面上下難分 | [v1_pi05_standrack07_direct500_expert](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md)                                                                                                     |
| VLABench `select_mahjong`（別人的 benchmark）            | 官方 pi0.5 checkpoint，不重新訓練                 | 五格合計 38/221（17.2 %），model card 21.6 %，差異不顯著（p = 0.25）                           | [experiments/vlabench](../experiments/vlabench/pi05_reproduce_zh_hant.md)                                                                                                                                                                                            |
| VLABench `select_mahjong`                                | 在這裡只用官方麻將回合、照作者設定訓練的 pi0.5    | track 1 為 1/43（2 %），官方模型是 13/45；手腕翻轉，原因是 action 的 ±π 交界                   | [vlabench 微調](../experiments/vlabench/pi05_mahjong_finetune_zh_hant.md)                                                                                                                                                                                            |

產生示範的 scripted policy 在 v1 上：Reach 17 種牌數、136/136（Newton 與 PhysX）；托盤 128/128（PhysX，目標擺滿整塊墊子）；立牌 78/80（Newton）。見 [`src/mahjong_lab`](../src/mahjong_lab/README_zh_hant.md)。

## 各 task 的資料集與模型

在 v1 各個 task 上錄的資料集，以及用它們訓練的模型，都在 Hugging Face Hub 的 `tc-huang/` 底下，除非標明私有，都是公開的。結果是模擬裡的「成功回合 / 總回合」，和[結果總覽](#結果總覽)一樣，步數是紀錄評估的那一個；空著的格子是目前還沒有東西可以填。

| Task ID                                | 資料集                                                                                                                                            | 模型                                                                                                                               | 模擬結果                      | 紀錄                                                                                                                                                                 |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Mahjong-Reach7-SO101-v1`              | [`mahjong_v1_reach07_1k`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_1k)                                                         | [`pi05_mahjong_v1_reach07`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07)                                               | 0/42                          | [v1_pi05_reach07](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_zh_hant.md)                                               |
| `Mahjong-Reach7V0Faces-SO101-v1`       | [`mahjong_v1_reach07_v0_1k`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_v0_1k)                                                   | [`pi05_mahjong_v1_reach07_v0faces`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces)                               | 19/42                         | [v1_pi05_reach07_v0faces](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_v0faces_zh_hant.md)                               |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_reach07_v0faces_vision`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_v0faces_vision)                 | 29/42，解凍 SigLIP            | [v1_pi05_reach07_v0faces](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_v0faces_zh_hant.md)                               |
|                                        |                                                                                                                                                   | [`robomimic_bc_rnn_film_mahjong_reach07_v0`](https://huggingface.co/tc-huang/robomimic_bc_rnn_film_mahjong_reach07_v0)（私有）     | 0/42                          | [v1_robomimic_reach07_v0](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_robomimic_reach07_v0_zh_hant.md)                               |
| `Mahjong-Reach7TwosFaces-SO101-v1`     | [`mahjong_v1_reach07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_reach07_twos_dart)                                           | [`pi05_mahjong_v1_reach07_twos_dart`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart)                           | 20K 46/84                     | [v1_pi05_reach07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                           |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_reach07_twos_dart_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_reach07_twos_dart_30k)                   | 30K 60/84                     | [v1_pi05_reach07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                           |
| `Mahjong-Tray1RedFaces-SO101-v1`       | [`mahjong_v1_tray01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray01_red)                                                         | [`act_mahjong_v1_tray01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red)                                           | 50K 3/50                      | [v1_act_tray01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_tray01_red_zh_hant.md)                                           |
|                                        |                                                                                                                                                   | [`act_mahjong_v1_tray01_red_200k`](https://huggingface.co/tc-huang/act_mahjong_v1_tray01_red_200k)                                 | 200K 31/50                    | [v1_act_tray01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_tray01_red_zh_hant.md)                                           |
| `Mahjong-Tray7TwosFaces-SO101-v1`      | [`mahjong_v1_tray07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos)                                                       | [`pi05_mahjong_v1_tray07_twos_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_30k)                               | 4/84                          | [v1_pi05_tray07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_zh_hant.md)                                       |
|                                        | [`mahjong_v1_tray07_twos_dart`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dart)，以及 `_part1`、`_part2`                    | [`pi05_mahjong_v1_tray07_twos_dart`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart)                             | 0/84                          | [v1_pi05_tray07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_tray07_twos_dart_nodwell`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_nodwell)             | 0/28                          | [v1_pi05_tray07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_tray07_twos_dart_nodwell_whole`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_nodwell_whole) | 0/28                          | [v1_pi05_tray07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_tray07_twos_dart_noise`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_dart_noise)                 | 0/28                          | [v1_pi05_tray07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)                             |
|                                        |                                                                                                                                                   | [`multi_task_dit_mahjong_v1_tray07_twos_dart`](https://huggingface.co/tc-huang/multi_task_dit_mahjong_v1_tray07_twos_dart)         | 0/14                          | [v1_pi05_tray07_twos_detour_base](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_base_zh_hant.md)               |
|                                        | [`mahjong_v1_tray07_twos_detour`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_detour)                                         | [`pi05_mahjong_v1_tray07_twos_detour`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_detour)                         | 15K 10/84                     | [v1_pi05_tray07_twos_detour_base](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_base_zh_hant.md)               |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_tray07_twos_detour_30k`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_detour_30k)                 | 30K 22/84                     | [v1_pi05_tray07_twos_detour_30k](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md)                 |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_tray07_twos_split_mac`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_mac)                   | 18/84                         | [v1_pi05_tray07_twos_split_mac](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_mac_zh_hant.md)                   |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_tray07_twos_split_cont`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_cont)                 | 25/84                         | [v1_pi05_tray07_twos_split_vast](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)                 |
|                                        | [`mahjong_v1_tray07_twos_dagger1`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_dagger1)，加上 detour 的資料                   | [`pi05_mahjong_v1_tray07_twos_split_dagger1`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_split_dagger1)           | 62/84；每次執行 20 步時 70/84 | [v1_pi05_tray07_twos_split_dagger1_real](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) |
|                                        | [`mahjong_v1_tray07_twos_split_dagger1_eval`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_split_dagger1_eval)，評估錄下的回合 |                                                                                                                                    |                               | [v1_pi05_tray07_twos_split_vast](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)                 |
|                                        | [`mahjong_v1_tray07_twos_vary`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary)                                             | [`pi05_mahjong_v1_tray07_twos_vary`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary)                             | 2/42                          | [v1_pi05_tray07_twos_vary](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_zh_hant.md)                             |
|                                        | [`mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/datasets/tc-huang/mahjong_v1_tray07_twos_vary_nodr)                                   | [`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr)                   | 57/84；實機 10/13             | [v1_pi05_tray07_twos_vary_nodr](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                   |
| `Mahjong-Stand7TwosFaces-SO101-v1`     |                                                                                                                                                   |                                                                                                                                    |                               |                                                                                                                                                                      |
| `Mahjong-Stand1RedFaces-SO101-v1`      | 還沒有；Hub 上的 `mahjong_v1_stand01_red` 是空的，錄製在驗收就停了（[立牌的限制](../src/mahjong_lab/docs/stand_zh_hant.md#立牌的限制)）           |                                                                                                                                    |                               |                                                                                                                                                                      |
| `Mahjong-StandRack1RedFaces-SO101-v1`  | [`mahjong_v1_standrack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack01_red)                                               | [`act_mahjong_v1_standrack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_standrack01_red)                                 | 200K 22/48                    | [v1_act_standrack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_standrack01_red_zh_hant.md)                                 |
| `Mahjong-Rack1RedFaces-SO101-v1`       | [`mahjong_v1_rack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack01_red)                                                         | [`act_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_rack01_red)                                           | 200K 84/84                    | [v1_act_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_rack01_red_zh_hant.md)                                           |
|                                        |                                                                                                                                                   | [`pi05_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/pi05_mahjong_v1_rack01_red)                                         | 15K 48/84                     | [v1_pi05_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_rack01_red_zh_hant.md)                                         |
| `Mahjong-Rack7TwosFaces-SO101-v1`      | [`mahjong_v1_rack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack07_twos)                                                       |                                                                                                                                    |                               |                                                                                                                                                                      |
| `Mahjong-StandRack7TwosFaces-SO101-v1` | [`mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos)                                             | [`pi05_mahjong_v1_standrack07_twos`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_twos)                             | 20K 0/19                      | [v1_pi05_standrack07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md)                             |
|                                        | 其中直接立起的 500 回合，沒有上傳                                                                                                                 | [`pi05_mahjong_v1_standrack07_direct500_expert`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_direct500_expert)     | 30K 0/14                      | [v1_pi05_standrack07_direct500_expert](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md)     |

實機（SO-100）上跑 policy 的錄影另外公開在 `tc-huang/eval_real_mahjong_v1_*`（17 個資料集，Apache-2.0，含失敗的回合），各資料集對應的輪次與結果見[第一次實機測試](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_real_first_test_zh_hant.md#檔案)、[DAgger 模型的實機測試](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md#資料集)、[detour 30K](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md#實機錄影10-14)與[vary 不加 DR](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md#實機測試)。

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
- 來源：[VLABench/pi05-primitive-10task 的 model card](https://huggingface.co/VLABench/pi05-primitive-10task)，可靠度第 2 級，benchmark 作者發布；限制：沒寫每格計入幾回合，復現的細節見 [experiments/vlabench](../experiments/vlabench/pi05_reproduce_zh_hant.md)。
- 來源：[LIBERO-Plus（arXiv 2510.13626）](https://arxiv.org/abs/2510.13626)、[LIBERO-PRO（arXiv 2510.03827）](https://arxiv.org/abs/2510.03827)，可靠度第 3 級，未經同儕審查的預印本；限制：結論來自 LIBERO 上的模型，不一定適用於 pi0.5 在這裡的設定。
- 查閱日期：2026-10-16。

## 重現

- 環境、task 與 scripted policy：[`src/mahjong_lab`](../src/mahjong_lab/README_zh_hant.md)。
- 雲端訓練與評估：[`skypilot`](../archive/cloud/skypilot/README_zh_hant.md)、[`vast`](../cloud/README_zh_hant.md)、[`runpod`](../archive/cloud/skypilot/README_zh_hant.md#runpod-community-cloud)。
- 目前最好的模型（模擬 57/84、實機 10/13）：tag `mahjong-tray07-nodr-2026-10-19`，從錄製、訓練、評估到實機的指令見 [vary 不加 DR 的重現](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md#重現)。
- 資料集與模型：紀錄裡的 `tc-huang/mahjong_v1_*` 資料集都公開在 Hugging Face Hub（CC BY-SA 4.0，牌面圖案的授權見 [ARTWORK_NOTICE.md](../assets/objects/mahjong/ARTWORK_NOTICE.md)）。

## 紀錄與當時的 commit

要照舊紀錄的指令重跑，checkout 下表的 commit（該份紀錄第一次進 git 時），不要用現在的 main。v0 的紀錄是 10-16 整理時才移進來的，表上沒有列；當時的程式要找 10-05 前後的 commit，例如含 reset 修正的 `f4ec1e8`。

| 紀錄                                                                                                                                                                 | Commit    | 日期  |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ----- |
| [v1_pi05_reach07](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_zh_hant.md)                                               | `224880e` | 10-08 |
| [v1_robomimic_reach07_v0](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_robomimic_reach07_v0_zh_hant.md)                               | `9e80ec0` | 10-08 |
| [v1_pi05_reach07_v0faces](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_v0faces_zh_hant.md)                               | `16e7aad` | 10-10 |
| [v1_pi05_mac_inference](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_mac_inference_zh_hant.md)                                   | `22b9441` | 10-10 |
| [v1_pi05_real_first_test](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_real_first_test_zh_hant.md)                               | `fc7babe` | 10-10 |
| [v1_reach07_twos_dart_record](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_reach07_twos_dart_record_zh_hant.md)                       | `364d62a` | 10-11 |
| [v1_pi05_reach07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_reach07_twos_dart_zh_hant.md)                           | `a2544a6` | 10-11 |
| [v1_act_tray01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_tray01_red_zh_hant.md)                                           | `475b3bc` | 10-12 |
| [v1_pi05_tray07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_zh_hant.md)                                       | `1495496` | 10-12 |
| [v1_tray07_twos_dart_record](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_tray07_twos_dart_record_zh_hant.md)                         | `b5f33ac` | 10-13 |
| [v1_lerobot_quantile_stats](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_lerobot_quantile_stats_zh_hant.md)                           | `1ea058a` | 10-13 |
| [v1_pi05_tray07_twos_dart](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_dart_zh_hant.md)                             | `280be52` | 10-13 |
| [v1_pi05_tray07_twos_detour](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_zh_hant.md)                         | `bad98c0` | 10-13 |
| [v1_pi05_tray07_twos_detour_base](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_base_zh_hant.md)               | `188c3f0` | 10-14 |
| [v1_pi05_tray07_twos_detour_30k](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_detour_30k_zh_hant.md)                 | `c53f3f9` | 10-14 |
| [v1_pi05_tray07_twos_split_mac](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_mac_zh_hant.md)                   | `0445e1e` | 10-16 |
| [v1_pi05_tray07_twos_split_vast](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_vast_zh_hant.md)                 | `806ae17` | 10-16 |
| [v1_pi05_tray07_twos_split_dagger1_real](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_split_dagger1_real_zh_hant.md) | `8044c34` | 10-17 |
| [v1_tray07_twos_vary_record](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_tray07_twos_vary_record_zh_hant.md)                         | `932914c` | 10-18 |
| [v1_pi05_tray07_twos_vary](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_zh_hant.md)                             | `ae089f9` | 10-19 |
| [v1_pi05_tray07_twos_vary_nodr](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)                   | `ae089f9` | 10-19 |
| [v1_pi05_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_rack01_red_zh_hant.md)                                         | `5659c15` | 10-20 |
| [v1_act_rack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_rack01_red_zh_hant.md)                                           | `5a1f427` | 10-22 |
| [v1_act_standrack01_red](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_act_standrack01_red_zh_hant.md)                                 | `6c1b9a8` | 10-23 |
| [v1_pi05_standrack07_twos](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_twos_zh_hant.md)                             | `0c4c7e2` | 10-24 |
| [v1_pi05_standrack07_direct500_expert](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_pi05_standrack07_direct500_expert_zh_hant.md)     | `9b376c7` | 10-26 |
| [v1_ovphysx_record_bench](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v1_ovphysx_record_bench_zh_hant.md)                               | `d2372e7` | 10-31 |

這個 commit 是紀錄寫完的時間點，通常比實驗本身稍晚；紀錄裡若另外寫了錄製或訓練用的 commit（例如 `vary_nodr` 的 `3628025`），以紀錄為準。

v0 與實機設定的紀錄是 10-16 整理時才移進來的，沒有列在表上：[v0 摘要](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_lightbox.md)、[v0 場景與流程](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_setup_zh_hant.md)、[v0 做法](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_pipeline_zh_hant.md)、[v0 評估：ACT 與 SmolVLA](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_eval_act_smolvla_zh_hant.md)、[v0 評估：ReachRandom](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_eval_reach_random_1k_zh_hant.md)、[ReachSingle 操作手冊](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/v0_reachsingle_runbook_zh_hant.md)、[實機校正與相機對照](https://github.com/tc-huang/mahjong-lab/blob/6486db7/experiments/mahjong/real_robot_zh_hant.md)。
