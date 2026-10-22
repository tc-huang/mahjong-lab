# v1 Rack1RedFaces：ACT 在 Mac 上訓練 200K 與評估（2026-10-22）

牌架 task 的第二個模型，第一個是 [pi0.5 15K](v1_pi05_rack01_red_zh_hant.md)。資料相同（`tc-huang/mahjong_v1_rack01_red`），換成 LeRobot 的 ACT，在本機 MacBook Pro（M5 Max）的 MPS 上用 bf16 autocast 練 200K 步，再到 vast.ai 上用和 pi0.5 相同的 84 個擺法評估。task 的定義見 [`src/env/mahjong/docs/rack_zh_hant.md`](../../src/env/mahjong/docs/rack_zh_hant.md)。

## 結論

1. **200K 成功 84/84（100 %，95 % 信賴區間 95.6 到 100 %），沒有推牌、掉落或時間到。** 同樣 84 個擺法，pi0.5 15K 是 48/84（57 %），36 個失敗全卡在最後放進槽那一步。
2. **pi0.5 失敗的那一步，ACT 每回合都做到。** 每回合都放手，牌最後離停止面中位數 0.3 mm（0.1 到 1.7 mm，門檻 2 mm），傾角都是槽的 10°，牌面朝向誤差 -1.1° 到 0.3°。
3. **回合很一致，長度和示範相近。** 209 到 232 步（7.0 到 7.7 s），中位數 217 步；資料集平均每回合 216 幀。第一次夾住牌在第 46 到 61 步。
4. **在 Mac 上練得起來：200K 步 11 小時 33 分，每秒約 39 個樣本，沒有雲端費用。** bf16 autocast 比 fp32 快約 1.5 倍；`torch.compile` 在 MPS 上不是編不起來就是更慢；batch 從 8 加到 64，每秒樣本數幾乎不變。
5. **W&B 上的 `loss` 與 `kld_loss` 失真，要看 `l1_loss`。** bf16 下 KL 公式的相減失去精度，記錄到 0.007；同一個 checkpoint 用 fp32 重算是約 5e-5 到 8e-5，和托盤 ACT 200K 的 3.6e-5 同一個量級。推論時 latent 為 0 的 L1 和用 posterior 時相同，模型沒有受影響。見[bf16 下的 KL](#bf16-下的-kl)。
6. **只評估了 200K。** 100K、150K 的權重在 Hub 上，沒有評估，所以不知道練到多少步就夠。

## 資料

和 pi0.5 15K 相同：[`tc-huang/mahjong_v1_rack01_red`](https://huggingface.co/datasets/tc-huang/mahjong_v1_rack01_red)（private），500 回合、107,921 幀，30 fps，`front_cam` 與 `gripper_cam` 兩台 640 × 480 相機，AV1 影片。錄製方式見 [pi0.5 15K 的資料](v1_pi05_rack01_red_zh_hant.md#資料)。下載到本機（601 MB）花了約 9 分鐘。

## 訓練

| 項目   | 內容                                                                                                                                                                                                                                                       |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Policy | LeRobot 0.6.1 ACT 預設：ImageNet 的 ResNet-18、chunk 100、lr 1e-5（固定，沒有排程）、batch 8；兩台相機都用原圖，`front_cam` 不分切                                                                                                                         |
| 精度   | `scripts/lerobot_train_amp.py`：bf16 autocast、權重與 AdamW 狀態維持 fp32、fused AdamW、MPS 上用 dot product 算梯度裁剪                                                                                                                                    |
| 步數   | 200,000 步，約 1.6M 個樣本、14.8 個 epoch，和[托盤 ACT 200K](v1_act_tray01_red_zh_hant.md) 相同；每 25,000 步存一次                                                                                                                                        |
| 機器   | MacBook Pro M5 Max，128 GB；專案的 `.venv`（torch 2.11.0）；`feat/mahjong-rack` 的 `6cc150f`                                                                                                                                                               |
| 速度   | 每秒約 4.9 步（39 個樣本），每步更新 0.20 s、讀資料 0.004 s；10-22 03:36 到 15:09（UTC+8），11 小時 33 分                                                                                                                                                  |
| 記憶體 | `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.85`、`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6`，外加 [pi0.5 Mac 那次](v1_pi05_tray07_twos_split_mac_zh_hant.md)的記憶體保護腳本；全程記憶體壓力 1（正常），swap 沒有增加                                                   |
| loss   | `l1_loss` 72K 0.023、120K 0.018、200K 0.014，還在下降；W&B [`team-tc-huang/lerobot/u2k9qd2p`](https://wandb.ai/team-tc-huang/lerobot/runs/u2k9qd2p)                                                                                                        |
| 模型   | [`tc-huang/act_mahjong_v1_rack01_red`](https://huggingface.co/tc-huang/act_mahjong_v1_rack01_red)（公開），branch `step-025000` 到 `step-200000`，`main` 是 200K；本機在 `outputs/lerobot/act_rack01_red_mps_bf16_20261021_193636/`（含 `training_state`） |

訓練指令（在 `feat/mahjong-rack`，`guarded.sh` 包著、`caffeinate -i` 防止閒置睡眠）：

```bash
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.85 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 \
caffeinate -i .venv/bin/python scripts/lerobot_train_amp.py \
  --dataset.repo_id=tc-huang/mahjong_v1_rack01_red \
  --dataset.root=$HOME/.cache/huggingface/lerobot/tc-huang/mahjong_v1_rack01_red \
  --output_dir=outputs/lerobot/act_rack01_red_mps_bf16_<時間> --job_name=act_rack01_red_mps_bf16_<時間> \
  --policy.type=act --policy.device=mps --policy.push_to_hub=false \
  --batch_size=8 --steps=200000 --save_freq=25000 --log_freq=200 --num_workers=14 \
  --wandb.enable=true --wandb.project=lerobot --wandb.disable_artifact=true
```

只設 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.85` 時，torch 2.11 會因為預設的 low watermark（1.4）比 high 大而報 `invalid low watermark ratio`，所以兩個要一起設。

### 在 MPS 上怎麼選設定

先用合成資料（rack01 的輸入形狀，ACT 預設設定，只量模型的 forward、backward 與 optimizer）比較，再用真的 `lerobot-train` 跑 150 步確認：

| 設定                                        | 每秒樣本數   | 備註                                                                  |
| ------------------------------------------- | ------------ | --------------------------------------------------------------------- |
| fp32，batch 8 / 32                          | 34 / 35      | 合成資料                                                              |
| bf16 autocast，batch 8 / 32 / 64            | 49 / 55 / 51 | 合成資料                                                              |
| bf16，batch 32，真的 `lerobot-train`        | 50 到 53     | 讀資料 0.004 s，不是瓶頸；torchcodec 在本機載入失敗，改用 pyav 解 AV1 |
| bf16，batch 8，真的 `lerobot-train`（正式） | 39           | 每步比合成資料多約 0.04 s，原因沒有細查                               |
| bf16 + 整個 model `torch.compile`           | 編不起來     | Inductor 產生的 Metal kernel 超過 31 個 buffer                        |
| bf16 + 只 compile backbone / transformer 層 | 22 / 49      | batch 32，都比不 compile 的 55 慢                                     |

- MPS 的運算量是瓶頸，batch 加大只減少步數，不增加每秒樣本數。batch 維持 8，是因為 ACT 的 lr 1e-5 配 batch 8，也才能和托盤 ACT 直接比。
- 之前紀錄的「每秒 2.2 步」（[v0 eval](v0_eval_act_smolvla_zh_hant.md#2026-10-04act-跑-reachfixed有-dr-與無-dr本機-mps)）是兩個訓練同時跑的速度；單獨跑 fp32 batch 8 是每秒 4.2 步（合成資料）。

### bf16 下的 KL

`kld_loss` 從約 72K 步起停在 0.007，比托盤 ACT 200K（W&B `2vettdfs`，fp32）的 3.6e-5 高約 200 倍，總 loss 因此停在 0.085。用 200K 的 checkpoint 在訓練資料上重算（30 個 batch 8，訓練模式、dropout 開著，和 `lerobot-train` 記錄的算法相同）：

| 怎麼算                                  | `kld_loss` | `l1_loss` |
| --------------------------------------- | ---------- | --------- |
| 訓練模式，bf16 autocast（和訓練時一樣） | 0.0073     | 0.0138    |
| 訓練模式，fp32                          | 0.000076   | 0.0135    |
| 推論模式，latent 為 0（實際推論時）     | 不適用     | 0.0135    |

- 在 autocast 下，`1 + log_sigma_x2 - mu² - exp(log_sigma_x2)` 這幾項都接近 1，相減時 bf16 的位數不夠，算出的 KL 是誤差。
- 模型本身的 KL 很小，latent 沒有帶動作的資訊，推論時的行為和訓練時一致。訓練中 KL 的梯度帶著這個誤差，但最後的 KL 仍然很小，評估也是 100 %。
- 下次用 bf16 練 ACT，可以在 `lerobot_train_amp.py` 把 KL 改用 fp32 算，W&B 上的總 loss 才是對的；這次沒改。

## 評估

`vast/eval_tray.sh`（`fix/eval-tray-act` 的 `fa6ff53`），`serve.py --task rack --faces red --settle-steps 10`，84 回合，14 個環境，評估 seed 從 1,000,000 起，起始關節偏移 5°，和 pi0.5 15K 相同。ACT 和托盤 ACT 一樣用 temporal ensembling（`n_action_steps=1`、`temporal_ensemble_coeff=0.01`），每一步都推論。設了提早停止（`EARLY_STOP="28 2"`：28 回合結束時成功不超過 2 回就停），沒有觸發。

vast.ai community，加拿大艾伯塔 RTX PRO 5000，$0.644/h，硬碟 $0.068/h。18:13 租下，18:22 開始 setup，18:39 第一批 14 回合結束，`lerobot-eval` 84 回合共 475 s；pi0.5 15K 在 RTX PRO 5000 上是 1,135 s。

```bash
# fix/eval-tray-act
REPO=tc-huang/act_mahjong_v1_rack01_red REV=step-200000 NAME=act_rack01_red_mps_200k \
  FACES=red ENVS=14 EPISODES=84 N_ACTION_STEPS=1 \
  SERVE_ARGS="--task rack --settle-steps 10 --eval-arg=--policy.temporal_ensemble_coeff=0.01" \
  EARLY_STOP="28 2" MACHINE=<machine id> GPUS="RTX PRO 5000" MAX_DPH=0.8 MAX_HOURS=3 \
  STATE=evalact vast/eval_tray.sh
```

| 結果       | 回合數 |
| ---------- | ------ |
| 成功       | 84     |
| 時間到     | 0      |
| 推牌、掉落 | 0      |

每回合的狀態（`episodes.jsonl`）：

| 指標                      | 中位數          | 範圍              |
| ------------------------- | --------------- | ----------------- |
| 回合長度                  | 217 步（7.2 s） | 209 到 232 步     |
| 第一次夾住牌              | 第 52 步        | 第 46 到 61 步    |
| 夾取點離牌中心最近        | 1.5 mm          | 0.4 到 2.3 mm     |
| 抬起的最高高度            | 39.2 mm         | 38.4 到 40.2 mm   |
| 抬起後離停止槽最近        | 4.7 mm          | 2.9 到 6.1 mm     |
| 最後離停止面（門檻 2 mm） | 0.3 mm          | 0.1 到 1.7 mm     |
| 最後傾角                  | 10.0°           | 84 回合都是 10.0° |
| 最後牌面朝向誤差          | -0.4°           | -1.1° 到 0.3°     |

- 離停止面超過 0.5 mm 的有 15 回合，超過 1 mm 的 2 回合，都在門檻內。
- 和 pi0.5 15K 的失敗比：pi0.5「拿著不放手」12 回合、「放手後牌倒下」9 回合、「坐進槽但沒推到底」8 回合；ACT 每回合都在槽口放手，牌都順著槽滑到停止面。

結果在 `fix/eval-tray-act` worktree 的 `outputs/eval/act_rack01_red_mps_200k/`（`episodes.jsonl`、`eval_info.json`、trace、影片，108 MB；不在版控）。

## 途中的問題

- **`eval_tray.py` 不能評估 ACT。** 它對每個 checkpoint 都傳 `--policy.compile_model=false`，但 ACT 的設定沒有這個欄位，`lerobot-eval`（draccus）遇到不認得的參數就結束。改成只有 checkpoint 的 `config.json` 不是 `act` 時才傳（`fa6ff53`）。
- **Claude Code 的 auto mode 擋下建立公開 HF repo 與租 vast 主機。** 兩步都改由擁有者自己執行。上傳 8 個 checkpoint（各 197 MB）約 30 分鐘，平均約 750 kB/s。
- **評估結束時 `eval_tray.sh` 印了 `instance still listed`。** 直接查帳號的 instance 清單，`57194221` 已經不在，確定已銷毀；vast 的清單有時會晚一點才更新。

## 機器與費用

| 機器                               | 用途                       | 時間                         | 費用     |
| ---------------------------------- | -------------------------- | ---------------------------- | -------- |
| MacBook Pro M5 Max（本機）         | 測速、訓練 200K、KL 的重算 | 10-22 03:36 到 15:09（訓練） | 電費     |
| vast.ai，加拿大艾伯塔 RTX PRO 5000 | 評估 200K，84 回合         | 18:13 到 18:51，約 0.64 h    | 約 $0.46 |

## 下一步

- **評估 100K、150K**：看 ACT 練到多少步就夠，下一個 task 可以少練。權重都在 Hub 上，兩個約 $0.5。
- **換更難的 task**：七張牌的 Rack7TwosFaces（要認牌），或立牌加牌架的 StandRack。
- **在實機上試 200K**：權重在 `main`。
