# v0 評估：ReachRandom 1,000 回合，pi0.5 與 SmolVLA（2026-10-05）

> [!NOTE]
> 這份是中文的實驗紀錄。各實驗的摘要與索引見 [麻將實驗](README_zh_hant.md)（[English](README.md)）。

## 2026-10-05：pi0.5 跑 ReachRandom（1,000 回合）

用 `dataset/mahjong_isaac/reach_random_1k`（1,000 回合、77,707 幀，每回合一種新擺法、隨機一個目標，無 DR）從 `lerobot/pi05_base` 微調 pi0.5，共 12,000 步。評估方式和前面相同（Isaac Lab、PhysX、RTX，headless，`--num_envs 25`、50 回合，seed 從 1000 開始），另外設 `n_action_steps=10`、關掉 compile：**19/50（38 %）**。同一組評估回合，SmolVLA 是 4 % 到 8 %。後來發現一次跑 50 回合時第二批會被評估流程壓低；兩批各自當成第一批重新評估是 **26/50（52 %）**，見[重新評估](#重新評估每批都放在第一批)。

| 設定        | 值                                                                                                                                                      |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 起點        | `lerobot/pi05_base`，以 `--policy.pretrained_path` 載入，權重與 processor 都從這裡讀                                                                    |
| 凍結        | `freeze_vision_encoder=true`：SigLIP（4.12 億）凍結，Gemma 2B 語言模型與 action expert 訓練；可訓練參數 37.3 億，總共 41.4 億                           |
| 精度        | `dtype=float32`（預設），權重、梯度與 AdamW 狀態都是 fp32；`compile_model=true` 時 LeRobot 讓 matmul 用 TF32                                            |
| 編譯        | `compile_mode=default`，不用預設的 `max-autotune`                                                                                                       |
| 相機        | `side_cam` 先裁到墊子（x 67 到 520、y 30 到 484，下緣超出畫面的 4 px 補黑），再由 pi0.5 自己縮到 224 × 224；`gripper_cam` 不變                          |
| prompt      | tokenizer 長度從 200 改成 80；指令加上離散化的關節狀態約 46 個 token                                                                                    |
| 步數、batch | 12,000 步、batch 16，共 19.2 萬個樣本，約 2.5 個 epoch；lr 峰值 2.5e-5、warmup 1,000 步、cosine 在 12,000 步衰減到 2.5e-6；每 4,000 步存一次 checkpoint |
| 機器        | RunPod 加拿大的 RTX PRO 6000 Blackwell Server Edition（96 GB），`cloud/jobs/train_pi05.yaml`                                                            |

**為什麼這樣設定**

- **不用 bf16。** LeRobot 0.6.1 的 `dtype=bfloat16` 會把 Gemma 與 action expert 的權重本身轉成 bf16（只有視覺部分與 norm 留在 fp32），沒有 fp32 的主權重，和 SmolVLA 解凍時遇到的是同一件事。用 HTTP range request 讀 `pi05_base` 第 9 層的 `q_proj`、`up_proj` 與視覺編碼器的權重，絕對值中位數 0.023 到 0.026；AdamW 每步的更新量要大於該處 bf16 間距的一半才保得住，峰值 lr 2.5e-5 時只有 8 到 9 % 的元素動得了，衰減到 2.5e-6 時剩約 1 %。`pi05_base` 本身存成 fp32。
- **用 LeRobot 內建的 processor 裁切。** 在 `pi05_base` 副本的 `policy_preprocessor.json` 插入 `image_crop_resize_processor`。訓練從 `pretrained_path` 讀 processor，checkpoint 存下同一份，`lerobot-eval` 與 `src/instruction_probe.py` 也從 checkpoint 讀，所以資料集與評估端都不用改。在本機用同一份 JSON 處理一幀，和 `src/data/policy_view.py --crop 67 30 520 484` 逐像素相同。用這份 RTX 資料集的畫面重做[牌面辨識的肉眼檢查](v0_setup_zh_hant.md#牌面辨識的肉眼檢查)：不裁切時，墊子遠端的一、二、三萬看不出筆畫數；裁切後大多看得出。先裁切再用有 antialias 的 Lanczos 縮放最清楚，但要改程式，這次沒做。
- **不加 `empty_cameras`。** pi0.5 會把空的相機槽位 mask 掉，加了結果一樣，只是每個樣本多算 256 個 token。
- **凍結視覺編碼器。** 224 × 224 的輸入限制了微調視覺能帶來的好處，模擬畫面也只有 1,000 回合；語言模型負責把指令對應到牌面，要訓練。

**batch 與編譯**

正式訓練前在同一台機器上各跑幾十步比較：

| 設定                                                             | 每步秒數                       | 每秒樣本 | PyTorch 峰值 | nvidia-smi | GPU 使用率 |
| ---------------------------------------------------------------- | ------------------------------ | -------- | ------------ | ---------- | ---------- |
| 編譯、batch 32                                                   | 第一步的 backward 就超出 96 GB |          |              |            |            |
| 編譯、batch 16                                                   | 1.22                           | 13.1     | 72.3 GB      | 85.4 GB    | 100 %      |
| 不編譯、batch 32，`TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` 打開 TF32 | 3.39                           | 9.4      | 58.0 GB      | 65.3 GB    | 100 %      |

- 編譯後整個 backward 是一張圖，gradient checkpointing 省不了多少：batch 32 在第一步、AdamW 狀態還沒配置時就用完記憶體。不編譯時 checkpointing 有效，但每秒樣本少約 30 %。
- batch 16 時 GPU 已經滿載，nvidia-smi 也已用到 85 GB，所以不再加大。
- 步數原本照 openpi `pi05_droid_finetune` 的 64 萬個樣本（batch 16 是 40,000 步，約 $30）規劃；LeRobot 文件的 LIBERO 範例是 30,000 步、batch 64，約 7 個 epoch（[pi0.5 文件](https://huggingface.co/docs/lerobot/pi05)，開發團隊自行發表，對應 LeRobot main）。預算是 $13，改成 12,000 步，cosine 跟著縮短。

**訓練過程**

W&B run `team-tc-huang/lerobot/4gb05r0n`：

| 步數   | loss  | lr     |
| ------ | ----- | ------ |
| 200    | 0.347 | 2.5e-6 |
| 1,000  | 0.160 | 2.3e-5 |
| 4,000  | 0.108 | 2.0e-5 |
| 8,000  | 0.060 | 8.4e-6 |
| 10,000 | 0.025 | 4.2e-6 |
| 12,000 | 0.022 | 2.5e-6 |

- lr 是每 200 步的平均，所以第 200 步顯示 warmup 前段的平均值。
- 平均每步 1.34 秒（每秒 12 個樣本），比短測試的 1.22 秒慢約 10 %，原因沒查；正式訓練有開 W&B，短測試沒有。讀資料每步 0.004 秒，GPU 記憶體 72.3 GB。
- W&B 從初始化到結束 16,319 秒（4.53 小時）：載入與編譯約 6 分鐘，每次存 checkpoint 約 2 分鐘。每個 checkpoint 約 42 GB，其中 `pretrained_model` 16.6 GB。

**probe**

方法同前，用 `reach_random_1k` 前 20 回合。4,000 步在本機 MPS 上跑，12,000 步在評估用的 pod 上跑（CUDA）：

| 項目                                 | 4,000 步 | 12,000 步 |
| ------------------------------------ | -------- | --------- |
| 和錄製的 action 的差距（open loop）  | 3.86°    | 0.61°     |
| 換指令，終點移動                     | 2.73°    | 13.48°    |
| 換畫面，終點移動                     | 1.59°    | 14.79°    |
| 換畫面後，離提供畫面的回合錄製的終點 | 12.14°   | 14.10°    |

對照組：這 20 回合錄製的終點兩兩平均相差 16.25°。

- 4,000 步時，輸出幾乎不隨輸入改變：20 回合中有 18 個，換指令或換畫面後終點都移動不到 5°，接近一條平均軌跡。
- 12,000 步時，換指令讓終點移動 13.5°，接近對照組，模型有讀指令。換畫面後，離提供畫面的回合錄製的終點 14.1°，不像只用 `reach_random` 訓練的 SmolVLA 只差 2.1°：模型不是背下「這種擺法對應這個終點」。資料仍是每種擺法只配一個目標，但擺法從 100 種增加到 1,000 種之後，pi0.5 不再背擺法。同一份資料訓練的 SmolVLA 仍然背擺法，見下方「SmolVLA 跑 ReachRandom（1,000 回合）」一節。

**閉環評估**

| 目標牌 | 評估回合 | 成功 | 成功的回合             |
| ------ | -------- | ---- | ---------------------- |
| 紅中   | 14       | 7    | 1、3、7、8、10、43、47 |
| 一萬   | 11       | 2    | 12、14                 |
| 二萬   | 9        | 2    | 4、48                  |
| 青發   | 5        | 2    | 17、24                 |
| 二索   | 4        | 3    | 0、6、39               |
| 三萬   | 4        | 2    | 13、21                 |
| 二筒   | 3        | 1    | 20                     |

- 目標牌同樣以 `ReachEpisode.sample()` 與 `np.random.default_rng(1000 + i)` 重算，在本機的 Newton CPU image 裡執行。
- 每種目標牌都至少成功一次，萬子也是。每種只有 3 到 14 個回合，各自的成功率只能當參考。
- **第一批（第 0 到 24 回合）15/25（60 %），第二批（第 25 到 49 回合）4/25（16 %）**，第 25 到 38 回合連續失敗。ACT 在 ReachSingle 20,000 步也是失敗集中在第二批（13 個裡 10 個）。兩個不同的 policy 都在第二批變差，比較像評估端的問題（例如第二批的 reset），還沒查；如果是，38 % 是低估。
- 前 10 回合的影片長度（幀）：174、56、450、47、44、103、47、54、57、450。成功的是第 0、1、3、4、6、7、8 回合；第 5 回合提早被判失敗，第 2、9 回合逾時。
- rollout 843.6 秒，每回合 16.9 秒。

**失敗的原因**

只有前 10 回合有錄影，以下只能當線索：

- **萬子比較常失敗。** 目標是萬子時 6/24，其他牌 13/26；只看第一批是 5/12 與 10/13。
- **有錄影的 3 個失敗，目標都是萬子：**
  - 第 5 回合要找近端的一萬，停在三萬上方，提早被判失敗。
  - 第 2 回合要找墊子遠端的二萬，往二萬的方向去，最後停在它左側、沒有對準，逾時。
  - 第 9 回合要找遠端的一萬，手臂卻伸向近端，逾時。
- 把這三回合的第 0 幀轉成 policy 收到的影像（`src/data/policy_view.py` 用的同一個 resize）來看：花色與三元牌在任何處理下都分得開，近端萬子的筆畫數也看得出；遠端萬子在不裁切時常常分不出（三萬的三橫糊成一團或像兩橫），裁切後大多數得出但有斷筆，先裁切再用 antialias 的 Lanczos 縮放最清楚。
- 所以三個失敗的原因不同：第 9 回合的目標是遠端的一萬，和遠端萬子不好認的情況吻合；第 2 回合方向對了但沒對準，比較像定位不準；第 5 回合的一萬在近端、一橫很清楚，卻停在三萬，不是解析度造成的，比較可能是指令與牌面的對應出錯。
- 要改善遠端萬子，可以試先裁切再用 antialias 縮放，或讓 policy 靠 `gripper_cam` 近看確認。
- **第二批的問題更大。** 31 個失敗中有 21 個在第二批，萬子與其他牌在第二批都變差（1/12、3/13），所以不只是認牌的問題。重新評估確認是評估流程的問題，見下一節。

### 重新評估：每批都放在第一批

同一個 checkpoint，在美國的 RTX 6000 Ada 上把兩批各自當成一次 25 回合的評估（`--eval_arg=--seed=1000` 與 `1025`，`--n_episodes 25`），checkpoint 用 `lab.sh eval hf:` 由 pod 直接從 Hub 下載：

| 回合（seed） | 一次跑 50 回合  | 各自跑 25 回合 | 兩次結果相同的回合 |
| ------------ | --------------- | -------------- | ------------------ |
| 1000 到 1024 | 15/25（第一批） | 13/25          | 23/25              |
| 1025 到 1049 | 4/25（第二批）  | 13/25          | 12/25              |
| 合計         | 19/50（38 %）   | 26/50（52 %）  |                    |

- seed 1000 起的回合兩次幾乎一樣（只有第 0、12 回合從成功變失敗），所以結果可以重現；seed 1025 起的回合從 4 個成功變成 13 個。第二批變差是評估流程造成的，不是擺法：前面量過，兩批目標牌的位置與周圍牌的間距都和訓練資料相同。
- **原因：第二批的牌被放回場景的預設位置。** `serve.py` 的 reset 先擺好新的牌、靜置 10 步，靜置之後才用 `begin_reach()` 記下這回合牌的起始位置。靜置期間 `tile_reached()` 拿新擺法的牌去比上一回合的起始位置，判定「牌被推動超過 5 mm」而失敗，Isaac Lab 就在 `step()` 裡自動 reset 環境：手臂設回剛好 0°，牌回到 `scene_reach.usda` 的預設位置，七張排成一直線。所以第二批的 25 回合都在訓練時從沒出現過的直線擺法上評估，指令卻是依抽到的擺法給的。第一次 reset 時還沒有起始位置，不受影響。只有會提早判失敗的 Reach task 受影響；ACT 在 ReachSingle 第二批仍有 24/25，是因為預設位置也只有那一張牌。錄資料的 `scripted.py` 關掉了成功與失敗判定，資料集不受影響。
- 在本機的 Newton CPU image 上重現與驗證：新啟動的 server 第二次 reset 時，靜置的 10 步每一步都以 `failure` 結束，手臂停在 0.000°、`side_cam` 裡的牌排成一直線，同一個 seed 第一次與第三次 reset 的畫面也不同。修正後（`serve.py` 在擺牌前以 `terminations.end_reach()` 清掉上一回合的起始位置，靜置期間若有環境結束就報錯），三次 reset 的手臂軌跡相同，同一個 seed 的畫面逐像素相同。之前一次跑 50 回合的 ReachRandom 評估（包括 SmolVLA 的三次），第二批的數字都不可信。
- 修正後在雲端驗證（美國的 RTX 6000 Ada，PhysX、RTX）：照 [2.3](v0_pipeline_zh_hant.md#23-pi05-的完整流程) 的指令一次跑 50 回合，第一批 14/25、第二批 12/25，共 26/50（52 %）；和兩次各跑一批的結果逐回合比對，兩批各有 24/25 回合相同，各目標牌的成功數也相同。開機 18 分鐘、評估 18 分鐘，約 $0.35。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_071951`。
- 依目標牌：紅中 11/14、一萬 2/11、二萬 2/9、青發 3/5、二索 2/4、三萬 3/4、二筒 3/3。萬子 7/24（29 %），其他牌 19/26（73 %）。排除評估流程的影響後，主要的失敗是一萬與二萬。
- 兩次評估共約 25 分鐘（開機後），rollout 383 與 416 秒；叢集約 25 分鐘，$0.84/小時，約 $0.35。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_060414`（seed 1000）與 `..._055335`（seed 1025）。

**上傳到 Hub**

每個 checkpoint 的 `pretrained_model` 存好後就推到私有 model repo [tc-huang/pi05_mahjong_reach_random_1k](https://huggingface.co/tc-huang/pi05_mahjong_reach_random_1k)，分別在 branch `step-004000`、`step-008000`、`step-012000`；`main` 是 12,000 步。卡片附上牌面圖案的原作者標示。`license` 還沒填：`pi05_base` 包含 PaliGemma，公開前要先確認適用的條款。

**遇到的問題**

- `hf` CLI（huggingface_hub 1.16.1）連 `hf version` 都以 1 結束，最後印出 `click.exceptions.Exit: 0`。第一次 smoke test 在上傳卡片後就因此退出，GPU 閒置約 10 分鐘；`train_pi05.yaml` 改用 Python API 下載與上傳。
- `.env` 裡有給 `lab.sh` 用的 `SKYPILOT_DOCKER_PASSWORD`，`--secret-file .env` 會要求另外兩個 Docker 登入變數，所以改成 `--secret HF_TOKEN`。
- 本機從 Hub 下載 16.6 GB 的 checkpoint 花了約 3.5 小時（第一次在 9.9 GB 時連線中斷），pod 上只要 39 秒。所以 12,000 步的 probe 在評估 pod 上跑；評估前也先讓 pod 從 Hub 下載 checkpoint 到同一個路徑，本機只放小檔案，`lab.sh eval` 推送時就不必上傳權重。
- 評估機：加拿大的 A40 三台都失敗，兩台驅動是 570.195.03，一台 25 分鐘內沒下載完 image；改開美國的 RTX 6000 Ada（`UP_GPUS=RTX6000-Ada:1`）才成功。RTX 3090 也在 `lab.yaml` 的清單裡，但只有 24 GB，放不下 fp32 的 pi0.5（16.6 GB）加上 25 個環境，所以要指定 GPU。

**指令**

```sh
# HF_TOKEN and WANDB_API_KEY in the shell; --secret passes each by name
sky launch -c pi05-reach --secret HF_TOKEN --secret WANDB_API_KEY -i 10 --down \
  cloud/jobs/train_pi05.yaml --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k

ACCEPT_EULA=Y UP_GPUS=RTX6000-Ada:1 archive/cloud/skypilot/isaaclab/lab.sh up
# First download the checkpoint from the Hub to the same path on the pod.
archive/v0/cloud/skypilot/isaaclab/lab.sh eval \
  outputs/lerobot/pi05_20261004_180354/checkpoints/012000/pretrained_model \
  Mahjong-ReachRandom-SO101-v0 --num_envs 25 --n_episodes 50 --viz none \
  --eval_arg=--policy.n_action_steps=10 --eval_arg=--policy.compile_model=false

uv run python src/instruction_probe.py <pretrained_model> \
  --dataset dataset/mahjong_isaac/reach_random_1k --episodes 20 --out <json>
```

模型在 Hub 上，本機的 `outputs/lerobot/pi05_20261004_180354/checkpoints/004000/pretrained_model` 是完整的 4,000 步，`012000/pretrained_model` 只有設定與 processor。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_002509`，probe 結果在 `outputs/probe/pi05_20261004_180354_004000_reach_random_1k.json` 與 `..._012000_reach_random_1k.json`。

耗時與成本，依各機器的每小時單價估算：

| 項目                     | 機器                             | 時間                                                                                                                                                                            | 成本         |
| ------------------------ | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------ |
| 訓練叢集（`pi05-reach`） | RTX PRO 6000，加拿大，$2.15/小時 | 共約 5.5 小時：開機與安裝約 5 分鐘；smoke test 與 batch、編譯的比較約 30 分鐘（含卡住的 10 分鐘）；取消的 40,000 步約 11 分鐘；12,000 步訓練約 4.6 小時；結束後閒置 10 分鐘關機 | 約 $11.8     |
| 開機失敗的評估機         | A40 三台，加拿大，$0.49/小時     | 約 13、15、25 分鐘；下載 image 期間是否計費不確定                                                                                                                               | 最多約 $0.43 |
| 評估（`isaaclab`）       | RTX 6000 Ada，美國，$0.84/小時   | 共約 41 分鐘：開機與安裝約 19 分鐘，下載 checkpoint 39 秒，評估約 18 分鐘（rollout 14.1 分鐘），probe 2.6 分鐘                                                                  | 約 $0.57     |
| 下載 checkpoint、probe   | 本機 MacBook Pro                 | 下載約 3.5 小時，4,000 步的 probe 2.5 分鐘                                                                                                                                      | 不另計       |
| 合計                     |                                  |                                                                                                                                                                                 | 約 $12.8     |

### 失敗型態與 n_action_steps

修正評估之後，把 50 回合拆成 5 次各 10 回合的評估（seed 1000、1010、…、1040 起），讓 `lerobot-eval` 錄下每個回合的 `side_cam` 影片（它只錄每次評估的前 10 回合）。結果同樣是 26/50。24 個失敗依影片長度與最後一幀分類：

| 類型     | 回合數 | 目標是萬子 | 影片裡看到的                                                    |
| -------- | ------ | ---------- | --------------------------------------------------------------- |
| 提早失敗 | 13     | 9          | 43 到 58 幀就結束（2 個較長），手臂很快停在一張不是目標的牌上方 |
| 逾時     | 11     | 7          | 跑滿 450 幀，手臂在墊子遠端附近徘徊，始終沒有停在任何一張牌上   |

- 一半是很快做了錯的決定，一半是做不了決定；兩者都指向「分不清目標是哪一張」，萬子佔了 16 個。
- 和目標牌的位置無關：成功、提早失敗、逾時三組的目標位置平均值與周圍牌的間距（51 到 53 mm）都相近。
- 影片只有 `side_cam`，手臂停在哪張牌上方，有些回合只能大致判斷。

同一次開機另外用 `--eval_arg=--policy.n_action_steps=5` 跑 50 回合：23/50（46 %），47 回合的結果和 `n_action_steps=10` 相同，沒有任何一回合因此變成成功。更頻繁地重新規劃救不回失敗，問題在選牌，不在動作的精度，所以維持 10。

兩項共開機約 50 分鐘（美國的 RTX 6000 Ada，$0.84/小時），約 $0.7。評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_080242` 到 `..._082317`（每次 10 回合）與 `..._082838`（`n_action_steps=5`）。

## 2026-10-05：pi0.5 解凍視覺編碼器，從 12,000 步接著練

想知道凍結的 SigLIP 是不是分不出萬子的原因，所以從上一節的 12,000 步接著練，只把視覺編碼器解凍，資料不變。預算約 $5，所以只練了 3,500 步。

| 設定        | 值                                                                                                                |
| ----------- | ----------------------------------------------------------------------------------------------------------------- |
| 起點        | `tc-huang/pi05_mahjong_reach_random_1k` 的 `step-012000`（`BASE_REPO`、`BASE_REVISION`）                          |
| 解凍        | `--policy.freeze_vision_encoder=false`，可訓練參數 41.4 億（凍結時 37.3 億）                                      |
| 步數、batch | 3,500 步、batch 16，約 0.7 個 epoch；lr 峰值 2.5e-5、warmup 200 步、cosine 在 3,500 步衰減；每 1,750 步存一次     |
| 機器        | RunPod 捷克的 RTX PRO 6000（96 GB）                                                                               |
| 模型        | 私有 repo `tc-huang/pi05_mahjong_reach_random_1k_vision`，branch `step-001750`、`step-003500`，`main` 是 3,500 步 |

- 速度與記憶體：穩定後每步 1.40 秒（凍結時 1.34 秒），PyTorch 峰值 75.4 GB，nvidia-smi 92.3 GB，batch 16 仍放得下。
- loss：從 12,000 步接著練，第 200 步 0.043，學習率升到峰值時到 0.083，之後降到第 3,000 步的 0.029；凍結時練到 12,000 步是 0.022。

評估方式同前（Isaac Lab、PhysX、RTX，headless，`--num_envs 25`、50 回合、seed 從 1000 起，修正後的 `serve.py`）：

| 目標牌 | 凍結（12,000 步） | 解凍再練 3,500 步 |
| ------ | ----------------- | ----------------- |
| 紅中   | 11/14             | 11/14             |
| 一萬   | 2/11              | 1/11              |
| 二萬   | 2/9               | 1/9               |
| 青發   | 3/5               | 4/5               |
| 二索   | 2/4               | 2/4               |
| 三萬   | 3/4               | 1/4               |
| 二筒   | 3/3               | 3/3               |
| 合計   | 26/50（52 %）     | 23/50（46 %）     |

- 39 回合的結果相同；4 回合變成成功，7 回合變成失敗。整體差 3 回合，在評估本身的波動範圍內；萬子從 7/24 降到 3/24，沒有改善。
- 只練了不到 1 個 epoch，loss 也還沒降回凍結時的水準，所以只能說「這麼少的訓練量解凍視覺沒有幫助」，不能斷定解凍沒有用。另一個可能是瓶頸在 224 × 224 的解析度：遠端萬子的筆畫在輸入裡已經斷掉，編碼器解不解凍都分不出來。原本想用 512 × 512 輸入的 SmolVLA 在同一份資料上的結果分辨這兩種情況，但它不讀指令，分辨不了，見下一節。
- 第一次啟動時，資料集從本機經 `file_mounts` 上傳到捷克的 pod，12 分鐘只傳了 136 MB。取消後讓 pod 從 Hub 下載同一份資料集只要 16 秒，再對同一個叢集重新啟動。之後 `train_pi05.yaml` 改成由 pod 從 Hub 下載資料集，`archive/cloud/skypilot/launch.sh` 也會擋下超過 200 MB 的上傳。

耗時與成本，依各機器的每小時單價估算：

| 項目                      | 機器                           | 時間                                                                                                 | 成本        |
| ------------------------- | ------------------------------ | ---------------------------------------------------------------------------------------------------- | ----------- |
| 訓練叢集（`pi05-vision`） | RTX PRO 6000，捷克，$2.15/小時 | 共約 1.7 小時：上傳資料集與重新啟動約 15 分鐘，安裝與下載 checkpoint 約 3 分鐘，編譯與訓練約 85 分鐘 | 約 $3.7     |
| 評估（`isaaclab`）        | RTX 6000 Ada，美國，$0.84/小時 | 開機約 19 分鐘（含找空機），評估約 18 分鐘                                                           | 最多約 $0.5 |
| 合計                      |                                |                                                                                                      | 約 $4.2     |

評估結果在 `outputs/eval/Mahjong-ReachRandom-SO101-v0_20261005_110254`。

```sh
archive/cloud/skypilot/launch.sh -c pi05-vision -i 5 --down cloud/jobs/train_pi05.yaml \
  --env BASE_REPO=tc-huang/pi05_mahjong_reach_random_1k --env BASE_REVISION=step-012000 \
  --env HUB_REPO=tc-huang/pi05_mahjong_reach_random_1k_vision \
  --env TRAIN_ARGS="--policy.freeze_vision_encoder=false --steps=3500 --save_freq=1750 \
--policy.scheduler_warmup_steps=200 --policy.scheduler_decay_steps=3500"
```

**相關檔案**

- `outputs/eval/<task>_<UTC 時間>/eval_info.json`：`lerobot-eval` 的統計，`overall.pc_success` 是成功率。
- `outputs/eval/<task>_<UTC 時間>/videos/`：`lerobot-eval` 錄的前 10 個回合，`side_cam` 畫面。
- `outputs/eval/<task>_<UTC 時間>/viewport/`：開 Kit 時錄的 viewport，每段 20 秒、30 fps、1280 × 720，跟著 `env_0`。

**指令**

`lab.sh eval` 結束時會自動拉回結果並印出成功率。按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行，這時拉回的結果可能不完整；job 結束後再拉一次，並讀出成功率：

```sh
archive/cloud/skypilot/isaaclab/lab.sh pull outputs/eval/<dir> outputs/eval/<dir>
uv run python -c "import json, sys; o = json.load(open(sys.argv[1]))['overall']; \
print(f\"success {o['pc_success']:.1f}% of {o['n_episodes']} episodes\")" \
  outputs/eval/<dir>/eval_info.json
```

## 2026-10-05：SmolVLA 跑 ReachRandom（1,000 回合）

想知道 pi0.5 分不出萬子，是不是 224 × 224 的解析度造成的。SmolVLA 的輸入是 512 × 512，用同一份資料訓練，如果它的萬子明顯比較好，就指向解析度。訓練在本機跑，不花錢。

| 設定        | 值                                                                                                                                |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------- |
| 起點        | `lerobot/smolvla_base`                                                                                                            |
| 資料        | `dataset/mahjong_isaac/reach_random_1k`，和 pi0.5 相同；`side_cam` 不裁切，由 SmolVLA 縮放並補邊到 512 × 512，`--rename_map` 同前 |
| 凍結        | LeRobot 預設：凍結 VLM，只訓練 action expert；可訓練參數 1.00 億，總共 4.50 億                                                    |
| 步數、batch | 10,000 步、batch 64，共 64 萬個樣本，約 8.2 個 epoch；lr 1e-4，chunk 50；沒有 compile；每 2,500 步存一次                          |
| 機器        | 本機 MacBook Pro（M5 Max，MPS）                                                                                                   |
| 模型        | 私有 repo `tc-huang/smolvla_mahjong_reach_random_1k`，branch `step-002500` 到 `step-010000`，`main` 是 10,000 步                  |

- 速度：平均每步 3.72 秒（每秒 17 個樣本），共 10 小時 20 分。W&B run `team-tc-huang/lerobot/kh2eb4os`。
- loss：第 200 步 0.468、4,000 步 0.115、8,000 步 0.028、10,000 步 0.025。
- 上傳：每個 checkpoint 的 `model.safetensors` 907 MB，Hub 只傳和已上傳內容不同的部分，每個約 134 MB；本機上傳約 0.3 到 0.9 MB/秒，4 個 checkpoint 共約 29 分鐘。

**probe：同一份資料，SmolVLA 仍然背擺法**

方法同前，`reach_random_1k` 前 20 回合，10,000 步，本機 MPS：

| 項目                                 | SmolVLA，`reach_random`，20,000 步 | SmolVLA，`reach_random_1k`，10,000 步 | pi0.5，`reach_random_1k`，12,000 步 |
| ------------------------------------ | ---------------------------------- | ------------------------------------- | ----------------------------------- |
| 和錄製的 action 的差距（open loop）  | 0.25°                              | 0.93°                                 | 0.61°                               |
| 換指令，終點移動                     | 2.38°                              | 5.42°                                 | 13.48°                              |
| 換畫面，終點移動                     | 13.78°                             | 14.01°                                | 14.79°                              |
| 換畫面後，離提供畫面的回合錄製的終點 | 2.06°                              | 5.63°                                 | 14.10°                              |
| 對照：錄製的終點兩兩相差             | 15.1°                              | 16.25°                                | 16.25°                              |

- 換指令，終點只移動 5.4°，約是對照組的三分之一，pi0.5 是 13.5°。
- 換畫面後，離提供畫面的回合錄製的終點只差 5.6°：多半照擺法，去那個擺法在訓練資料裡的目標牌，不是指令說的那張。比只用 100 回合時（2.1°）鬆一些，但仍以背擺法為主。
- 所以「擺法增加到 1,000 種，背擺法就不再是捷徑」只對 pi0.5 成立。兩者最明顯的差別是 SmolVLA 凍結 VLM、只訓練 action expert，指令與牌面的對應只能靠預訓練的 VLM，pi0.5 則有訓練 Gemma 語言模型。練多久應該不是主因：100 回合時 5,000 步與 20,000 步對指令的反應相同。這次沒有拆開驗證。

**閉環評估：沒有做**

- 原本要看萬子的成功率，但模型不讀指令，萬子成功或失敗都反映不出解析度，回答不了這節的問題。
- 評估的擺法都沒在訓練裡出現過，背下的擺法派不上用場，預期接近只用 100 回合時的 4 % 到 8 %。結果不會改變 pi0.5 的下一步，所以取消。
- pi0.5 的萬子是不是解析度問題，仍然沒有答案。要回答，得直接改 pi0.5 的輸入重練，例如只裁出牌所在的區域，或先裁切再用 antialias 的 Lanczos 縮放。

取消前已經在開評估機：RTX 6000 Ada 各區幾乎都沒有空機，新加坡開到的一台驅動是 570.x，約 16 分鐘後才在安裝時檢查出來並換機，之後兩次各區都沒有空機，`lab.sh up` 試滿 3 次放棄。改用 `lab.yaml` 預設的 `any_of`（不設 `UP_GPUS`）後，很快在日本開到 A40，在安裝途中關機。

模型在 `outputs/lerobot/smolvla_20261005_053447/checkpoints/<步數>/pretrained_model`（2,500 到 10,000 步）與 Hub；probe 結果在 `outputs/probe/smolvla_20261005_053447_010000_reach_random_1k.json`。

耗時與成本：

| 項目                   | 機器                                        | 時間                  | 成本         |
| ---------------------- | ------------------------------------------- | --------------------- | ------------ |
| 訓練與上傳 Hub         | 本機 MacBook Pro（MPS）                     | 約 10 小時 50 分      | 不另計       |
| probe                  | 本機 MacBook Pro（MPS）                     | 幾分鐘                | 不另計       |
| 開機失敗與取消的評估機 | RTX 6000 Ada，新加坡，$0.84/小時；A40，日本 | 約 16 分鐘、約 2 分鐘 | 最多約 $0.24 |
| 合計                   |                                             |                       | 最多約 $0.24 |

```sh
DATASET_ROOT=dataset/mahjong_isaac/reach_random_1k \
  scripts/train_lerobot.sh smolvla --steps=10000 --save_freq=2500 \
  --policy.device=mps --num_workers=8 --wandb.enable=true --wandb.disable_artifact=true
uv run python src/instruction_probe.py \
  outputs/lerobot/<run>/checkpoints/010000/pretrained_model \
  --dataset dataset/mahjong_isaac/reach_random_1k --episodes 20 \
  --rename_map '{"observation.images.side_cam": "observation.images.camera1", "observation.images.gripper_cam": "observation.images.camera2"}' \
  --out outputs/probe/<run>_010000_reach_random_1k.json
```
