# v1 StandRack1RedFaces：ACT 訓練 400K 與評估（2026-10-22 到 10-23）

`Mahjong-StandRack1RedFaces-SO101-v1` 是牌架 task 的完整版：一張平放在墊子上的紅中，先立在墊子 +y 側的立牌點，再從上面夾起、轉 180°，放進墊子 -y 側牌架的停止槽，牌面朝 `front_cam`。task 的定義見 [`src/env/mahjong/docs/rack_zh_hant.md`](../../src/env/mahjong/docs/rack_zh_hant.md)。這是這個 task 的第一個模型，用 LeRobot 的 ACT 預設設定，和 [Tray1RedFaces 的 ACT](v1_act_tray01_red_zh_hant.md) 相同，練到 400K 步，評估 100K、200K、400K。

## 結論

1. **200K 最好：48 回合成功 22（46 %）。** 100K 12（25 %），400K 18（38 %）。200K 和 400K 的差在雜訊內（Fisher p = 0.54），100K 到 200K 接近顯著（p = 0.054）。200K 以後大致持平，再練不一定有幫助。
2. **失敗從第一步往後移。** 沒把平放的牌夾起來：100K 21、200K 12、400K 7，第一次夾取越練越好。夾起來過、最後牌是平躺的：15、13、21，其中判定掉落的 5、3、10。也就是越練越常把牌夾起來，但在翻起、放手或搬到牌架的路上把牌弄倒或掉了。這個評估環境記錄的是牌架那段的夾法，立牌那段的夾法算不到「在手中」，所以沒辦法用紀錄再細分；要看影片。
3. **同一組擺法上，成功的回合換來換去。** 200K 和 400K 都成功的只有 11 回合，200K 成功、400K 失敗的 11 回合，反過來 7 回合。單一 checkpoint 在 48 回合上的成功率，誤差大約 ±7 個百分點。
4. **成功的回合和示範差不多長：** 中位數 533 到 555 步（約 18 s），示範是 17 到 34 s。

## 資料與訓練

| 項目   | 內容                                                                                                                                                                                    |
| ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 資料   | [`tc-huang/mahjong_v1_standrack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack01_red)（公開），500 回合、323,684 幀；示範的機制見 rack 文件的 PhysX 驗收與資料集 |
| Policy | LeRobot ACT 預設：ResNet-18、chunk 100、batch 8、lr 1e-5（固定，不衰減）；`front_cam`、`gripper_cam` 640 × 480                                                                          |
| 訓練   | `skypilot/train_act.yaml` 經 `vast_train.py launch --task skypilot/train_act.yaml`，`TRAIN_ARGS="--steps=400000 --save_freq=50000 --wandb.enable=false"`；400K 步約看過資料 10 遍       |
| 機器   | vast.ai community，美國華盛頓 RTX 4090，$0.574/h；每秒約 13.6 步，10-22 21:54 開始，10-23 06:13 練完                                                                                    |
| 模型   | [`tc-huang/act_mahjong_v1_standrack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_standrack01_red)（公開）的 `step-050000` 到 `step-400000`                                    |

- **找機器花了一些時間。** 第一台 RTX 3090 只有每秒 8 步，GPU 用到 94 %、功耗碰到上限，不是讀資料的問題；Tray1Red 那次的 3090 是每秒 22 步，原因沒查。換 4090 前後，有 3 台的 GPU 接不上容器（`failed to inject CDI devices`），1 台 ssh 13 分鐘沒通，都刪掉了。
- **評估 200K 時訓練還在跑。** ACT 的設定是練完才推 checkpoint，所以 100K、200K 是從訓練主機直接複製到評估主機（`vast_train.py copy`，198 MB，約 1 分鐘）。

## 評估

`vast/eval_tray.sh`（`fa8da99` 起支援 ACT），`serve.py --task stand_rack --faces red`，48 回合、16 個環境，評估 seed 從 1,000,000 起，起始關節偏移 5°，`--settle-steps 10`；照 Tray1Red 的 ACT，每步推論、temporal ensembling（`n_action_steps=1`、`temporal_ensemble_coeff=0.01`）。RTX PRO 5000 或 RTX 6000 Ada，48 回合約 20 到 40 分鐘。三個 checkpoint 用同一組擺法。

| Checkpoint | 成功          | 時間到 | 掉落 | 沒把平放的牌夾起來 | 夾起來過、最後牌平躺 |
| ---------- | ------------- | ------ | ---- | ------------------ | -------------------- |
| 100K       | 12/48（25 %） | 31     | 5    | 21                 | 15                   |
| 200K       | 22/48（46 %） | 23     | 3    | 12                 | 13                   |
| 400K       | 18/48（38 %） | 20     | 10   | 7                  | 21                   |

結果在本機的 `outputs/eval/act_standrack_{100k,200k,400k}/`（`episodes.jsonl`、`eval_info.json`、trace、影片；不在版控）。

## 機器與費用

依餘額的變化約 $7.4：訓練的 4090 約 $4.8，3090 與試過的主機約 $0.5，三次評估與失敗的評估主機約 $1.4，資料下載的流量費約 $0.2。

## 下一步

- **看影片**，確認「夾起來過、最後牌平躺」是在哪一步：翻起時、放手後、夾起立著的牌時，還是搬到牌架的路上。
- **同樣的資料練 pi0.5**，和 ACT 比較；Rack1RedFaces 的 pi0.5 15K 是 48/84。
- **評估的雜訊**：48 回合一個 checkpoint 誤差約 ±7 個百分點，要比較 checkpoint 時用更多回合，或同一個 checkpoint 評兩次。
