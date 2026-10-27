# v1 StandRack7TwosFaces：pi0.5 訓練 20K 與評估（2026-10-23 到 10-24）

`Mahjong-StandRack7TwosFaces-SO101-v1` 是牌架 task 的完整版加上辨識：墊子上平放 7 張 twos 牌面各一張，依指令把其中一張先立在立牌點，再夾起、轉 180°，放進牌架的停止槽。task 的定義見 [`src/env/mahjong/docs/rack_zh_hant.md`](../../src/mahjong_lab/docs/rack_zh_hant.md)。和 [StandRack1RedFaces 的 ACT](v1_act_standrack01_red_zh_hant.md) 不同，目標要由指令決定，ACT 不讀指令，所以用 pi0.5。

## 結論

1. **20K 在 19 回合裡成功 0。** 推牌 10、時間到 8、掉落 1。評估原定 84 回合，主機每秒不到 1 步，一批 14 回合要約 45 分鐘，餘額不夠跑完，第 2 批跑到一半就停下，把結果帶回本機。
2. **失敗在第一步，還沒走到立牌。** 推牌的 10 回合有 9 回合在開始後 2.6 到 6 s 內，夾爪離目標還有 13 到 63 mm 時，就直接往牌堆下降，撞到旁邊的牌（第 1 回合的影片：目標二萬，手臂下降到二萬和紅中之間）。時間到的 8 回合有 6 回合到 70 s 都沒靠近目標 15 mm 以內。只有 2 回合夾起牌：一張抬到 33 mm 後掉了，一張抬到 51 mm、拿了 901 步但沒有立起來。
3. **練得太少。** 20K 步、batch 12，只看過資料約 0.36 遍；Tray7TwosFaces 的 pi0.5 練 30K 時約 1.7 遍，也只有 26 % 到 68 %。續練到 30K 也才 0.55 遍，預期幫助不大。

## 資料與訓練

| 項目 | 內容                                                                                                                                                                                                                                                                    |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 資料 | [`tc-huang/mahjong_v1_standrack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_standrack07_twos)（公開），1,000 回合、660,390 幀，回合 487 到 1,044 幀（中位數 603），seed 800 起；錄製見 rack 文件的 PhysX 驗收與資料集                                  |
| 設定 | 照托盤 nodr 與 Rack1RedFaces：`lerobot/pi05_base` 起，`front_cam` 分切，batch 12，SigLIP 解凍，bf16 autocast，`GLOBAL_QUANTILES=1`，cosine 在 20K 降完，每 5,000 步存一次                                                                                               |
| 訓練 | `vast_train.py launch`（`skypilot/train_pi05.yaml`），`TRAIN_ARGS="--steps=20000 --batch_size=12 --policy.scheduler_decay_steps=20000 --save_freq=5000 --log_freq=200 --policy.freeze_vision_encoder=false --policy.gradient_checkpointing=false --wandb.enable=false"` |
| 機器 | vast.ai community，南韓 RTX PRO 6000 WS，$1.572/h（含硬碟），600 W；每秒 1.50 步，GPU 96 %、91.5 GB；10-24 09:27 租下，10:02 開始練，13:51 練完                                                                                                                         |
| 模型 | [`tc-huang/pi05_mahjong_v1_standrack07_twos`](https://huggingface.co/tc-huang/pi05_mahjong_v1_standrack07_twos)（公開）的 `step-005000` 到 `step-020000`，`main` 是 20K                                                                                                 |

## 評估

`vast/eval_tray.sh`，`serve.py --task stand_rack --faces twos --settle-steps 10`，14 個環境，評估 seed 從 1,000,000 起，起始關節偏移 5°，每 10 步重新推論一次（`n_action_steps=10`）。vast.ai community，比利時 A40，$0.577/h；每秒約 0.9 步。

| 結果           | 回合數 |
| -------------- | ------ |
| 成功           | 0      |
| 推牌           | 10     |
| 時間到（70 s） | 8      |
| 掉落           | 1      |

結果在本機的 `outputs/eval/pi05_standrack07_twos_20k/`（`episodes.jsonl`、trace、影片；不在版控）。

## 機器與費用

錄製、訓練、評估與試過的主機合計約 $14.3（加值 $15.52，剩 $1.21）：錄製的日本 RTX 4090 約 $4.9，訓練約 $7.5，評估約 $0.8，開不成、太慢或記憶體不夠而刪掉的主機約 $1.1。

## 下一步

- **一次多練，不只續到 30K**：例如從 20K 續練到 60K 到 80K（約看過 1.1 到 1.5 遍），約 8 到 11 小時、$13 到 18，加上評估。
- **或先練 Rack7TwosFaces**：[`tc-huang/mahjong_v1_rack07_twos`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack07_twos) 已錄好（500 回合，每回合 7 到 8 s），可以先看 pi0.5 能不能依指令挑對牌、放進牌架，不必一開始就面對立牌。
- **評估要能跑完**：StandRack 一批 14 回合約 45 分鐘，84 回合約 4.5 小時、$2.5；預算不夠時用 `EARLY_STOP`，或改成 KEEP=1 分段帶回結果。
