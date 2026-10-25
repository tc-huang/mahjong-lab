# VLABench 麻將任務：復現官方 pi0.5 的成功率（2026-10-09）

[English](README.md) | 繁體中文

目標：用作者自己的評測流程，重跑 [`VLABench/pi05-primitive-10task`](https://huggingface.co/VLABench/pi05-primitive-10task) 在五格麻將任務上的成功率，對照 model card 的 Reference Results。不重新訓練。流程是 [`cloud/skypilot/vlabench_eval.yaml`](../../cloud/skypilot/vlabench_eval.yaml)，用法見 [skypilot](../../cloud/skypilot/README_zh_hant.md#vlabench-評測作者的流程)。

另外，官方 LeRobot 資料集裡的麻將示範可以逐回合瀏覽，見[瀏覽官方資料集的麻將回合](#瀏覽官方資料集的麻將回合)；只用麻將資料、照作者設定以 LeRobot 微調 pi0.5，見[2026-10-09：只用麻將資料微調 pi0.5](#2026-10-09只用麻將資料微調-pi05lerobot)。

## 結論

**五格都在抽樣誤差內復現。** 沒有一格和 model card 有顯著差異（Fisher exact test，p 從 0.19 到 1.00），合併五格是 0.172 對 0.216（p = 0.25）。不過有 3 格偏低，以每格約 45 回合的樣本數，分不出這是系統性差異還是運氣。

| Track                          | Task                         | 這次 SR（成功 / 計入） | Wilson 95%     | Crash | Model card | Fisher p |
| ------------------------------ | ---------------------------- | ---------------------- | -------------- | ----- | ---------- | -------- |
| `track_1_in_distribution`      | `select_mahjong`             | 0.289（13 / 45）       | 0.177 到 0.434 | 5     | 0.38       | 0.39     |
| `track_2_cross_category`       | `select_mahjong`             | 0.261（12 / 46）       | 0.156 到 0.403 | 4     | 0.27       | 1.00     |
| `track_3_common_sense`         | `select_unique_type_mahjong` | 0.051（2 / 39）        | 0.014 到 0.169 | 11    | 0          | 0.19     |
| `track_4_semantic_instruction` | `select_mahjong`             | 0.111（5 / 45）        | 0.048 到 0.235 | 5     | 0.205      | 0.27     |
| `track_6_unseen_texture`       | `select_mahjong`             | 0.130（6 / 46）        | 0.061 到 0.257 | 4     | 0.217      | 0.29     |
| 合併                           |                              | 0.172（38 / 221）      |                | 29    | 0.216      | 0.25     |

- Model card 沒寫每格實際計入幾回合；Fisher test 假設每格 50 回合，成功數取 SR × 50 四捨五入。
- Model card 的 track 3 欄位標成 `select_mahjong`，但 `track_3_common_sense.json` 裡只有 `select_unique_type_mahjong`，所以拿它對照。這是依 track 設定推論的，作者沒有寫明。
- 每格另有 intention score 與 progress score（見 [results](results/pi05-primitive-10task_20261009_050502/)）；model card 只列成功率，無從對照。

偏低的可能原因，都還沒驗證：硬體不同（作者 8 張 H100，這次 1 張 A40，flow matching 的取樣與數值都可能不同）；評測端套件版本不同（見[和作者流程的差異](#和作者流程的差異)）；或只是抽樣誤差。要分辨，需要同一份設定重跑幾次，或每格跑超過 50 回合；但 track 設定每格只有 50 個 episode。

## 失敗分析

以下用 `detail_info.json` 的 intention score 與 progress score，加上本機的評測影片。都是看到結果後才決定的切法，只能當線索，不是預先登記的檢定。

### 兩個指標的定義與出處

- **Progress score**：程式碼（`PrimitiveTask.get_task_progress`）是「夾到目標牌」與「目標牌進容器」各占一半，所以 0、0.5、1 分別是沒夾到目標牌、夾到但沒放進容器、成功。論文（repo 附的 `docs/pdf/paper.pdf`，arXiv 2412.18194 v1）的定義不同：`PS = α · n_correct / N + (1 − α) · m_done / M`，α 預設 0.2。這次拿到的是程式碼的版本。
- **Intention score**：夾爪末端曾經進到目標牌 body 位置的門檻以內就是 1。論文沒有這個指標，門檻也不是論文設定：`Evaluator` 的預設是 `intention_score_threshold = 0.1`（公尺）；fork 的 `eval.py` 宣告了 0.2，但傳給 `Evaluator` 的那一行被註解掉，所以實際是 10 cm。Model card 也只列成功率。
- **牌距與牌的大小**：track json 裡每個 episode 的牌排成一列，相鄰中心都剛好 0.07 m（`track_1`、`track_4` 全部 episode 檢查過；產生器是 `start_point + i * 0.07`），論文沒有提到。牌的 mesh 範圍 1.8 × 1.45 × 1.2，`mahjong.xml` 的 `scale="0.05 0.01 0.05"`，加上 body 的 `euler="0 1.57 3.14"`，推算是直立、約 6 cm 寬、9 cm 高、1.45 cm 厚（從檔案推算，沒在模擬器裡量）。所以相鄰兩張牌只隔約 1 cm，10 cm 的門檻同時涵蓋目標牌與左右鄰牌：intention score 為 1 不代表選對了牌。

### 失敗卡在哪一段

| Track                          | 計入 | 靠近目標牌（10 cm 內） | 靠近後成功   | 靠近後夾到目標牌 | 夾到後放進容器 |
| ------------------------------ | ---- | ---------------------- | ------------ | ---------------- | -------------- |
| `track_1_in_distribution`      | 45   | 32（0.71）             | 13/32 = 0.41 | 20/32 = 0.62     | 13/20 = 0.65   |
| `track_2_cross_category`       | 46   | 32（0.70）             | 12/32 = 0.38 | 16/32 = 0.50     | 12/16 = 0.75   |
| `track_3_common_sense`         | 39   | 21（0.54）             | 2/21 = 0.10  | 9/21 = 0.43      | 2/9 = 0.22     |
| `track_4_semantic_instruction` | 45   | 29（0.64）             | 5/29 = 0.17  | 14/29 = 0.48     | 5/14 = 0.36    |
| `track_6_unseen_texture`       | 46   | 29（0.63）             | 6/29 = 0.21  | 13/29 = 0.45     | 6/13 = 0.46    |

Track 1 的 0.29 大致是三段相乘：0.71 靠近目標、其中 0.62 夾到、其中 0.65 放進容器。任務不是只有辨識與夾取：要夾起再放進容器，200 步（20 秒）內完成；作者的原始碼也註明 scripted expert 的成功率不是 100 %。

Track 1 失敗回合的影片（俯視相機，也就是 policy 的 `observation/image`）看到四種情況：把一張筒子搬到墊子上但沒被記為夾到目標（看起來拿了鄰牌，episode 1）；把整排牌撞翻成背面朝上（episode 7、8）；沒夾任何牌就移到容器上方（episode 6）。

### 依目標牌的花色

`select_mahjong` 的四個 track（1、2、4、6）合計。沒有直接記錄「選了哪張牌」，所以辨識正確率只能夾在兩欄之間：夾到目標牌是下限（夾到就一定選對），靠近目標牌偏高（含鄰牌）。

| 花色 | 回合 | 靠近目標牌   | 夾到目標牌（Wilson 95 %）    | 成功         |
| ---- | ---- | ------------ | ---------------------------- | ------------ |
| 萬子 | 65   | 31/65 = 0.48 | 16/65 = 0.25（0.16 到 0.36） | 7/65 = 0.11  |
| 筒子 | 70   | 53/70 = 0.76 | 22/70 = 0.31（0.22 到 0.43） | 16/70 = 0.23 |
| 索子 | 47   | 38/47 = 0.81 | 25/47 = 0.53（0.39 到 0.67） | 13/47 = 0.28 |

萬子對筒子加索子，Fisher p：靠近 < 0.001、夾到 0.036、成功 0.032。桌上 6 到 7 張牌，隨便去一張時，目標牌與左右鄰牌都在 10 cm 內，約 3 / 6.5 ≈ 0.46 的機率算「靠近」；萬子的 0.48 和這個水準差不多，筒子、索子明顯高出。

和畫面一致：把俯視相機縮到 pi0.5 的 224 × 224，每張牌約 13 px 寬，筒子、索子的圖案還分得出來，萬子的國字數字（訓練的 14 種牌裡有一、三、五、七、九萬）已經糊了。每張牌的樣本只有 2 到 24 回合，只看大方向：夾到目標的比例，1 筒 12/20、6 索 9/11 較高，3 筒 3/17、9 筒 4/18、9 萬 2/11、3 萬 3/15 較低。

要直接量辨識正確率，得在 `Evaluator` 外包一層，記下每回合夾爪第一次夾住或停留最久的是哪張牌，再重跑；還沒做。

## 和其他模型的麻將成功率

各模型 model card 自行回報的麻將成功率，都是官方 track、每格 50 個 episode；只有 pi0.5 經過這次復現。2026-10-09 在 Hugging Face 與 AllenAI 的 [VLA leaderboard](https://github.com/allenai/vla-evaluation-harness) 找得到的範圍。

| 模型                                                                                                             | 訓練                                      | T1                                | T2    | T3    | T4    | T6    |
| ---------------------------------------------------------------------------------------------------------------- | ----------------------------------------- | --------------------------------- | ----- | ----- | ----- | ----- |
| [Xiaomi-Robotics-1-VLABench](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-VLABench)                   | 自家預訓練（10 萬小時以上真實資料）後微調 | 五個 track 平均 0.704，未分 track |       |       |       |       |
| [pi0-fast，delta chunk，two bridges](https://huggingface.co/VLABench/pi0-fast-primitive-deltachunk-w-two-bridge) | 10 個 primitive 任務加 ETC 資料，100k 步  | 0.72                              | 0.51  | 未列  | 未列  | 未列  |
| [pi0-fast，delta chunk](https://huggingface.co/VLABench/pi0-fast-ft-primitive-10task-deltachunk)                 | 10 個 primitive 任務，30k 步              | 0.52                              | 0.25  | 0.02  | 0.50  | 0.36  |
| [pi0.5](https://huggingface.co/VLABench/pi05-primitive-10task)                                                   | 10 個 primitive 任務，30k 步              | 0.38                              | 0.27  | 0     | 0.205 | 0.217 |
| [pi0，5 個任務](https://huggingface.co/VLABench/pi0-base-primitive)                                              | 5 個 select 任務                          | 0.326                             | 0.049 | 0.091 | 0.021 | 0.306 |
| [pi0](https://huggingface.co/VLABench/pi0-primitive-10task)                                                      | 10 個 primitive 任務，30k 步              | 0.25                              | 0.02  | 0.125 | 0.12  | 0.02  |
| [pi0-fast，5 個任務](https://huggingface.co/VLABench/pi0-fast-primitive)                                         | 5 個 select 任務                          | 0.25                              | 0.143 | 0.064 | 0.146 | 0.319 |
| [pi0-fast，relative chunk](https://huggingface.co/VLABench/pi0-fast-primitive-10task)                            | 10 個 primitive 任務，30k 步              | 0.24                              | 0.10  | 0.02  | 0.12  | 0.18  |
| 這次復現的 pi0.5                                                                                                 |                                           | 0.289                             | 0.261 | 0.051 | 0.111 | 0.130 |

T1 到 T6 是 `track_1_in_distribution`、`track_2_cross_category`、`track_3_common_sense`（任務是 `select_unique_type_mahjong`）、`track_4_semantic_instruction`、`track_6_unseen_texture`；`track_5_cross_task` 沒有固定 episode。

- **pi0.5 不是麻將最好的**，連作者自己發布的模型裡都不是：pi0-fast 從 relative chunk 換成 delta chunk，track 1 從 0.24 到 0.52，再加 two bridges 的共同訓練到 0.72，呼應作者 README 的 "Action representation matters"。
- Xiaomi 只給各 track 平均，track 3 怎麼算進 `select_mahjong` 沒寫；它的 intention score 有異常值（`select_chemistry_tube` 0.4 %、`select_toy` 10 %，成功率卻是 80 %、63 %），指標的算法看來和 VLABench 不同，要保守看。
- 訓練資料與訓練量不同（Xiaomi 有大量預訓練；two bridges 版多了 ETC 資料、100k 步），不是單純比架構。
- AllenAI 的 leaderboard 只有各 track 的彙總，沒有分任務；X-VLA 只公布總分 51.1。

### Relative chunk、delta chunk、two bridges

動作是末端的位置（3）、Euler 角（3）、夾爪（1）。一個 chunk 預測未來幾步，前 6 維怎麼表示，作者的 fork（`src/openpi/transforms.py`）有兩種，夾爪都維持絕對值：

| 名稱                          | Transform                                  | 第 k 步的前 6 維                                      | 用在                                                                     |
| ----------------------------- | ------------------------------------------ | ----------------------------------------------------- | ------------------------------------------------------------------------ |
| Relative chunk（作者稱官方）  | `DeltaActions` / `AbsoluteActions`         | `a_k − s`：每一步都相對 chunk 開始時的 state          | `pi05_ft_vlabench_primitive`（這次復現的 pi0.5）、pi0、pi0-fast relative |
| Delta chunk（作者稱 aligned） | `RLDSDeltaActions` / `RLDSAbsoluteActions` | 第 0 步 `a_0 − s`，之後 `a_k − a_(k−1)`：相鄰步的增量 | `*_aligned` 的 config、pi0-fast delta chunk、two bridges                 |

推論時 delta chunk 用累加加回 state 還原成絕對動作，Euler 角的差都折回 [−π, π]。兩者只差在 chunk 內後面幾步的表示：relative 的數值隨步數變大，delta 的每一步都是小增量，分布比較集中。

**Two bridges** 不是外部資料集，而是作者另一篇論文的訓練法：[Two Bridges, One Pathway（arXiv 2606.08520）](https://arxiv.org/abs/2606.08520)。它從同一批機器人軌跡產生視覺語言的監督資料（embodied trajectory-coupled，ETC），分階段把 VLM 帶到 VLA：先 Distribution Bridging 適應機器人場景的視覺語義，再 Objective Bridging 逐步轉到動作預測，最後 Retentive Adaptation。Checkpoint 卡片說它用兩條 ETC 共同訓練的資料流。它的 config `pifast_w_vlabench_delta_cotrain_eb` 不在 fork 公開的 `main`、`pi05`、`rl` 分支裡，所以目前無法照卡片的指令重訓，連 serve 都要先找到這個 config。

同一條流程上最值得接著驗證的是 pi0-fast 的 delta chunk 版：同作者、同 fork 與評測流程，換 `CKPT_REPO` 與 `POLICY_CONFIG` 即可。但它的卡片指定 `pi0_ft_vlabench_primitive_aligned`，而 fork 裡這個 config 的模型是 pi0（`pi0.Pi0Config`），pi0-fast 的是 `pifast_ft_vlabench_primitive_aligned`；要先確認哪個 config 對得上 checkpoint 的參數，卡片也指定 fork 的 `main` 分支。

## 設定

| 項目         | 值                                                                                                                                                    |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Checkpoint   | `VLABench/pi05-primitive-10task@f658a8b`，config `pi05_ft_vlabench_primitive`，只下載 `params/` 與 `assets/`                                          |
| Policy 端    | [Shiduo-zh/openpi](https://github.com/Shiduo-zh/openpi) `pi05` 分支 `788ef1f`，fork 自己的 `uv.lock`，Python 3.11，`jax[cuda12]`                      |
| 評測端       | [OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) `cf588fe`，fork 的 `examples/vlabench/eval.py`，Python 3.10；套件版本見 `client-freeze.txt` |
| Episode      | 各 track 的 `configs/evaluation/tracks/<track>.json`，每格前 50 個，`replan_steps=5`，每回合最多 200 步                                               |
| 算圖         | MuJoCo 3.2.2，EGL                                                                                                                                     |
| 機器         | RunPod A40（48 GB），9 vCPU，NVIDIA driver 570.195.03，加拿大                                                                                         |
| 同時跑的格數 | 5（`PARALLEL=5`），共用一個 policy server；每一步都等 policy 回應，不影響結果                                                                         |

## 和作者流程的差異

作者的說明照做跑不起來的地方，才偏離；每項都寫在 task 的註解裡。

| 差異                                                                        | 原因                                                                                                                                            |
| --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| 不拉 fork 的 submodule                                                      | `third_party/libero` 指到的 commit 已經不在 GitHub 上（`not our ref 46f03ef`）；aloha、libero 只有那兩個範例用得到                              |
| 評測端用 `uv pip install -r`，不用 README 的 `uv pip sync`                  | `sync` 不裝檔案沒列出的相依套件，`gdown` 缺 `beautifulsoup4`                                                                                    |
| 評測端沒鎖版本的套件，用 `UV_EXCLUDE_NEWER=2025-11-11` 解析                 | 解析到最新版會裝到 transformers 5，它拿掉了 VLABench import 的 `AutoModelForVision2Seq`；2025-11-11 是這幾個 checkpoint 發布的日子              |
| 不照 VLABench Dockerfile 降到 `PyOpenGL==3.1.0`，維持 requirements 的 3.1.7 | 3.1.0 沒有 `EGLDeviceEXT`，MuJoCo 不能用 EGL                                                                                                    |
| 第一回合之前，先送兩次不帶 keepalive 的推論請求暖機                         | Server 第一次推論要 JIT 編譯，A40 上 47 到 51 秒，超過 `eval.py` 的 websockets client 20 秒的 keepalive 逾時，第一回合會斷線；暖機後每次 0.2 秒 |

Crash 的處理沿用 VLABench：`Evaluator` 把丟出例外的回合從成功率拿掉。這次 29 個 crash 全是 `PhysicsError: mjWARN_BADQACC`（MuJoCo 的加速度發散），`Evaluator` 原始碼也註明 "some episodes are unstable and lead to crash"；model card 的 SR 有 0.25、0.217 這類不是 k / 50 的值，應該是同一件事。Crash 的回合（episode 編號，0 起算）：

| Track                          | Crash 的回合                             |
| ------------------------------ | ---------------------------------------- |
| `track_1_in_distribution`      | 13、14、26、33、40                       |
| `track_2_cross_category`       | 9、11、18、33                            |
| `track_3_common_sense`         | 2、4、14、15、17、27、29、30、31、35、39 |
| `track_4_semantic_instruction` | 7、27、33、36、39                        |
| `track_6_unseen_texture`       | 5、20、27、37                            |

## 做了什麼

| 時間（UTC+8）  | 項目                   | 結果                                                                                          |
| -------------- | ---------------------- | --------------------------------------------------------------------------------------------- |
| 12:40 到 12:42 | 開叢集                 | 澳洲沒有 GPU，SkyPilot 自動換到加拿大的 A40，$0.49/小時                                       |
| 12:44          | setup                  | 失敗：fork 的 libero submodule 指到不存在的 commit                                            |
| 12:46          | setup                  | 失敗：PyOpenGL 3.1.0 沒有 `EGLDeviceEXT`；主機其實有 `libEGL_nvidia`                          |
| 12:50          | setup                  | 失敗：`gdown` 缺 `bs4`                                                                        |
| 12:55          | 2 回合 smoke           | 失敗：transformers 5 沒有 `AutoModelForVision2Seq`                                            |
| 12:59          | 2 回合 smoke           | 失敗：第一次推論的 JIT 編譯超過 keepalive 逾時，兩回合都斷線                                  |
| 13:03          | 2 回合 smoke           | 通過：1 回合跑完（失敗），1 回合 `PhysicsError`；影片看得出手臂去夾牌、往盤子移、最後把牌撞散 |
| 13:05 到 13:58 | 五格各 50 回合         | 每回合約 1 分鐘，五格同時跑                                                                   |
| 14:00          | rsync 結果、`sky down` | 完成                                                                                          |

## 費用

| 項目 | 機器                   | 時間                        | 費用     |
| ---- | ---------------------- | --------------------------- | -------- |
| 合計 | RunPod A40，$0.49/小時 | 12:42 到 14:00，約 1.3 小時 | 約 $0.65 |

## 重現

```sh
# set up, then a 2-episode smoke run of one cell
cloud/skypilot/launch.sh -c vlabench -i 15 --down cloud/skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# all five mahjong cells, 50 episodes each; skips setup
sky exec vlabench cloud/skypilot/vlabench_eval.yaml --env PARALLEL=5
rsync -a vlabench:sky_workdir/outputs/vlabench/ outputs/vlabench/
sky down vlabench
```

結果寫在 `outputs/vlabench/<checkpoint>_<UTC 時間>/`。這次的小檔案（`run.json`、`summary.md`、`client-freeze.txt`、每格的 `metrics.json` 與 `detail_info.json`）複製在 [results/pi05-primitive-10task_20261009_050502](results/pi05-primitive-10task_20261009_050502/)；server 與每格的 log、每回合的影片（222 支，354 MB，4 個相機拼成 2 × 2、960 × 960、10 fps）只留在本機的 `outputs/`，沒進版控。

## 瀏覽官方資料集的麻將回合

[`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video) 是作者用來 fine-tune 上面 checkpoint 的資料集：5,000 回合、10 fps、3 個相機（`image`、`second_image`、`wrist_image`），LeRobot v3.0 格式。其中 500 回合是麻將，指令都是 "Pick up the mahjong of <數字> <man / pin / sou>"，共 14 種牌，每種 24 到 42 回合；回合編號散在 0 到 4,994 之間，不連續。

**[mahjong_episodes.md](mahjong_episodes.md)** 依指令列出這 500 回合，每個編號都連到 LeRobot 的線上 dataset visualizer，點開就是那一回合的三個相機畫面、state 與 action 曲線。這份清單由腳本產生，資料集固定在 revision `9846a2f`：

```sh
uv run scripts/vlabench/mahjong_episodes.py
```

- 線上 visualizer 可用：回合列表、指令、三個相機的影片、state 與 action 曲線都正常（2026-10-09 在瀏覽器前景分頁確認；自動化用的背景分頁不會載入影片）。
- 本機的備用做法：`--episodes` 另外下載那幾回合的影片，再用 LeRobot 的 `lerobot-dataset-viz` 開。資料集在 Hub 上沒有 LeRobot 要的 codebase-version tag，不能直接用 `--repo-id` 從 Hub 載入，要用 `--root` 指到下載的資料夾。Episode 0 已確認可以開。

  ```sh
  uv run scripts/vlabench/mahjong_episodes.py --episodes 32 55
  uv run lerobot-dataset-viz --repo-id VLABench/vlabench_primitive_ft_lerobot_video \
    --root outputs/vlabench/dataset --episode-index 32
  ```

  第一次會下載 metadata 與 frame 表格（約 65 MB，沒有影像），之後每回合只下載它在的 3 個影片檔（各約 1 MB）。`lerobot-dataset-viz` 會開 Rerun viewer；加 `--save 1 --output-dir <資料夾>` 則改存 `.rrd` 檔（每回合約 75 MB）。

### 為什麼只有 14 種牌

`select_mahjong` 每回合在桌上排一列 6 或 7 張牌（`num_objects=[6, 7]`，隨機選一個）：1 張目標加上不重複的干擾牌，任務是把目標牌夾到地墊上。五個評測 track 的 50 個 episode 裡，6 張與 7 張大約各半（track 1：6 張 29 個、7 張 21 個）。牌只有萬（`man`）、筒（`pin`）、條（`sou`）三種花色的數字牌，沒有字牌，而且只用到 27 種裡的 14 種：

| 用到的 14 種（`MAHJONGS[::2]`） | 從沒出現的 13 種（`MAHJONGS[1::2]`） |
| ------------------------------- | ------------------------------------ |
| 1、3、5、7、9 萬                | 2、4、6、8 萬                        |
| 1、3、5、7、9 筒                | 2、4、6、8 筒                        |
| 2、4、6、8 條                   | 1、3、5、7、9 條                     |

這不是依麻將本身挑的，是 VLABench 切 seen 與 unseen 的通用寫法剛好產生的（VLABench `cf588fe`，`VLABench/tasks/hierarchical_tasks/primitive/select_mahjong_series.py`）：

```python
MAHJONGS = [(value, type) for value in VALUES for type in ["man", "sou", "pin"]]
...
super().__init__(task_name, num_objects, seen_object=MAHJONGS[::2], unseen_object=MAHJONGS[::2], **kwargs)
```

- 清單外層是數字、內層是花色（1 萬、1 條、1 筒、2 萬……），第 v 個數字的三張在第 3(v-1)、3(v-1)+1、3(v-1)+2 個。`[::2]` 取偶數位置：v 為奇數時 3(v-1) 是偶數，取到萬（+0）與筒（+2）；v 為偶數時只有 +1 是偶數，取到條。
- 其他任務都是 seen 取 `[::2]`、unseen 取 `[1::2]`（`select_painting`、`select_billiards`、snooker、`take_chemistry_experiment`、`play_math_game`、`cluster_series`）。只有麻將的 unseen 也寫成 `[::2]`，所以 seen 與 unseen 是同一組 14 種。
- 素材不是原因：`Mahjong`（`VLABench/tasks/components/specific_entities/mul_texture_entities.py`）列出全部 27 種的材質。這行從第一個公開版本（`4a55985`，2024-12-25）就是這樣，git 紀錄沒有說明；比較像複製時沒改到，但這是推論，作者沒有寫明。

影響：

- 另外 13 種牌在官方訓練資料與五個評測 track 裡都沒出現。五個 track 的 json 都檢查過，用到的牌和訓練完全相同。
- `track_2_cross_category` 對麻將並沒有測到沒看過的牌；它和 track 1 的差別只在 episode 的擺法。
- `select_unique_type_mahjong`（track 3）也從這 14 種抽：1 張目標花色的牌，其餘來自另外兩種花色。指令固定是 "Put the unique type mahjong on the placemat"，訓練資料裡沒有這個任務。
- 這次的模型與官方 checkpoint 都只學過這 14 種，換成 2 萬、1 條這類牌能不能認出，現有評測測不到。

重現（VLABench 鎖在 `cf588fe`）：

```sh
git clone https://github.com/OpenMOSS/VLABench.git && git -C VLABench checkout cf588fe
python3 - <<'PY'
import collections, json
tracks = {"track_1_in_distribution": "select_mahjong", "track_2_cross_category": "select_mahjong",
          "track_3_common_sense": "select_unique_type_mahjong",
          "track_4_semantic_instruction": "select_mahjong", "track_6_unseen_texture": "select_mahjong"}
for track, task in tracks.items():
    episodes = json.load(open(f"VLABench/VLABench/configs/evaluation/tracks/{track}.json"))[task]
    tiles = [[f"{c['value']} {c['suite']}" for c in e["task"]["components"] if "suite" in c] for e in episodes]
    print(track, dict(collections.Counter(map(len, tiles))), len({t for ts in tiles for t in ts}), "kinds")
PY
```

### 組合任務 `play_mahjong` 沒有官方資料

官方公開的資料集裡，麻將只有 primitive 的 `select_mahjong`：

| 資料集                                                                                                                         | Revision  | 回合 / 指令  | 麻將                                  |
| ------------------------------------------------------------------------------------------------------------------------------ | --------- | ------------ | ------------------------------------- |
| [`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video) | `9846a2f` | 5,000 / 128  | 14 種 `select_mahjong` 指令，500 回合 |
| [`VLABench/vlabench_composite_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_composite_ft_lerobot_video) | `8ceba7d` | 5,977 / 167  | 無                                    |
| [`lerobot/vlabench_unified`](https://huggingface.co/datasets/lerobot/vlabench_unified)（上面兩份合併）                         | `f61ad89` | 10,977 / 295 | 同上的 14 種 primitive 指令           |

組合任務 `play_mahjong`（`VLABench/tasks/hierarchical_tasks/composite/play_mahjong.py`）在 VLABench 裡有定義：桌上一手聽牌，加 3 張候選牌，指令固定是 "Please select the winning hand."，夾住能胡的那張就算成功。但它：

- 沒有資料：這句指令不在組合任務資料集的 167 種指令裡，以 tile、hand、pung、chow、game 等字搜尋也沒有麻將相關的指令（查的是上表各 revision 的 `meta/tasks.parquet`）。
- 沒有評測 track：五個 track 的 json 都沒有它，所以也沒有官方成功率。
- 沒有 scripted expert：它沒有覆寫 `get_expert_skill_sequence`；組合任務預設的那個是給 `cls_1`、`cls_2` 分類整理用的，套不上，官方的軌跡產生腳本無法直接錄它。

LeRobot 的 `--env.type=vlabench` 有列出 `play_mahjong`，可以用隨機擺放跑 `lerobot-eval`，但沒有訓練資料，也沒有參考數字。要它的示範，得先替它寫 scripted expert（找出胡的那張、用 `SkillLib.pick` 夾起），再用 VLABench 的 `convert_to_lerobot.py` 轉換；這還沒做。

## 2026-10-09：只用麻將資料微調 pi0.5（LeRobot）

目標：從 `pi05_base` 出發，**只用官方資料集的麻將回合**訓練 pi0.5，訓練設定盡量和作者 openpi 的 `pi05_ft_vlabench_primitive` 一樣，之後只在麻將任務上評測。和作者的差別刻意只留一個：資料從十個任務換成只有麻將。所以結果不該期待和 model card 一樣；它回答的是「同一套訓練方法，只給麻將資料，會怎樣」。

訓練用 LeRobot 0.6.1，不用作者的 openpi fork：之後要接 repo 裡 LeRobot 的評測與分析工具。流程是 [`cloud/skypilot/vlabench_train.yaml`](../../cloud/skypilot/vlabench_train.yaml) 加上 `VLABENCH_TASK=mahjong`，用法見 [skypilot](../../cloud/skypilot/README_zh_hant.md#用-vlabench-的資料訓練-pi05)。這次訓練當時用的是 `cloud/skypilot/train_pi05.yaml` 的 `VLABENCH_TASK`，步驟相同，之後才拆成獨立的 task。

### 設定與理由

作者的設定來自 fork（`788ef1f`）的 `src/openpi/training/config.py`、`transforms.py`、`models/model.py`、`policies/vlabench_policy.py`，以及 checkpoint `VLABench/pi05-primitive-10task@f658a8b` 的 model card 與 `norm_stats.json`。

| 項目          | 作者（openpi）                                                                                                                  | 這次（LeRobot）                                                                                                                                                                     | 理由與驗證                                                                                                                                                                                                                                                                                       |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 起始權重      | openpi 的 `pi05_base`（JAX）                                                                                                    | `lerobot/pi05_base`                                                                                                                                                                 | LeRobot 官方轉成 PyTorch 的同一份權重                                                                                                                                                                                                                                                            |
| 資料          | `vlabench/vlabench_ft_primitive`：十個任務、5,000 回合                                                                          | [`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video)@`9846a2f` 的麻將回合：500 回合、55,706 幀、14 種指令 | 作者上傳的同一份資料，480 × 480、原始指令。不用 `lerobot/vlabench_unified`：它把影像縮成 224，又在指令前加了 `primitive: `，和作者的輸入不同                                                                                                                                                     |
| 相機          | `image`、`second_image`、`wrist_image` 依序放進 `base_0_rgb`、`left_wrist_0_rgb`、`right_wrist_0_rgb`，`resize_with_pad` 到 224 | 同樣三個相機、同樣順序，PI05 內部 `resize_with_pad` 到 224                                                                                                                          |                                                                                                                                                                                                                                                                                                  |
| Prompt        | `discrete_state_input=False`：只有指令，`<bos>` + 指令 + `\n`                                                                   | 自訂的 `OpenpiPromptProcessorStep`，取代 LeRobot 把離散化 state 寫進 prompt 的那一步                                                                                                | LeRobot 的 pi05 一律把 state 寫進 prompt，不能關。Token ids 和 openpi 的 sentencepiece 逐一比對相同                                                                                                                                                                                              |
| State         | 不輸入模型（pi0.5 沒有 state token，prompt 也不放），只用來換算 delta action                                                    | 同                                                                                                                                                                                  |                                                                                                                                                                                                                                                                                                  |
| Action        | 7 維；前 6 維減掉當下 state 變成 delta，gripper 維持絕對值；一次預測 10 步（`action_horizon=10`）                               | `use_relative_actions=true`，`relative_exclude_joints=[gripper]`；`chunk_size=10`                                                                                                   | 用原始資料自己算的 delta 加 normalization，和模型收到的 batch 比對，最大差 5e-6                                                                                                                                                                                                                  |
| Normalization | Quantile（q01、q99），stats 是十個任務、delta action 的                                                                         | 直接用 checkpoint 的 `norm_stats.json`                                                                                                                                              | 資料集自帶的 stats 沒有 quantile；LeRobot 開 relative action 時也不會重算 action 的 stats，會拿絕對值的 stats 去 normalize delta                                                                                                                                                                 |
| 影像增強      | augmax：前鏡頭隨機裁 95% 再縮回、旋轉 ±5°；三個相機都做 `ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5)`             | 自訂的 `OpenpiAugmentProcessorStep`，照 augmax 0.4.1 原始碼重寫                                                                                                                     | 照實際行為而不是參數名：ColorJitter 預設只有 50% 機率套用、色相預設 ±0.1；augmax 0.4.1 算了飽和度卻沒寫回去，所以飽和度其實不變。`second_image` 放在 `left_wrist` 這格，key 含 wrist，只做顏色。和 augmax 比對：亮度、對比、HSV 誤差 3e-7 內，旋轉 6e-6 內。只在帶 action 的 batch（訓練）上套用 |
| 凍結          | `--use-stop-gradient`（model card 寫 stop-gradient enabled）：prefix 的 embedding 不回傳梯度，SigLIP 與詞嵌入都不更新           | `freeze_vision_encoder=true`                                                                                                                                                        | 詞嵌入在這裡仍會更新，見下方差異。Stop-gradient 是 CLI 參數開的，鎖定 commit 的 config 沒寫，這是依 model card 推論                                                                                                                                                                              |
| 優化器        | AdamW，β = (0.9, 0.95)，eps 1e-8，weight decay 1e-10，梯度裁到 1.0                                                              | 同；weight decay 從 LeRobot 預設的 0.01 改成 1e-10                                                                                                                                  |                                                                                                                                                                                                                                                                                                  |
| 學習率        | 峰值 2.5e-5；warmup 1,000 步；cosine 在 30,000 步降到 2.5e-6                                                                    | 同樣的參數；步數少於 30,000 時，LeRobot 會把 warmup 與 decay 等比縮放（5,800 步時 warmup 193）                                                                                      | 縮放後曲線形狀相同                                                                                                                                                                                                                                                                               |
| Batch 與步數  | 32 × 30,000 步 = 96 萬個樣本（8 張 H100）；麻將佔 9.7%，約 9.3 萬個                                                             | 16 × 5,800 步 = 9.28 萬個樣本（1 張 RTX PRO 6000）                                                                                                                                  | 對齊**麻將樣本數**（約 1.7 個 epoch）。照搬 30,000 步會把 500 回合看 17 次，容易 overfit。單卡放不下 batch 32（之前試過 compile 後的 backward 會 OOM），兩張卡的方案沒採用                                                                                                                       |
| 精度          | `Pi0Config.dtype="bfloat16"`                                                                                                    | float32                                                                                                                                                                             | 這個 repo 先前發現 LeRobot 0.6.1 用 bf16 時，Gemma 與 action expert 的權重存成 bf16，會吃掉大部分 AdamW 更新（[experiments/mahjong](../mahjong/v0_eval_reach_random_1k_zh_hant.md#2026-10-05pi05-跑-reachrandom1000-回合)）                                                                      |
| EMA           | `ema_decay=0.99`                                                                                                                | 無                                                                                                                                                                                  | LeRobot 0.6.1 沒有 EMA                                                                                                                                                                                                                                                                           |
| Prompt 長度   | 補到 200 個 token                                                                                                               | 補到 80                                                                                                                                                                             | 補的部分被 mask 掉，不影響輸出；只省計算                                                                                                                                                                                                                                                         |
| 推論          | `replan_steps=5`                                                                                                                | `n_action_steps=5`                                                                                                                                                                  | 只影響評測                                                                                                                                                                                                                                                                                       |

### 和作者設定仍有的差異

依影響大小排列，都還沒量過影響：

1. **只用麻將資料**：實驗本身的設計。作者十個任務一起練，其他任務的資料對麻將可能有幫助，也可能有干擾。
2. **Batch 16 對 32**：樣本數對齊，但更新次數多一倍、每步梯度的雜訊較大。
3. **精度**：openpi 用 bf16 計算（參數精度沒有確認），這裡全程 fp32。
4. **沒有 EMA**：步數不多、最後學習率很低，影響應該不大。
5. **詞嵌入會更新**：作者的 stop-gradient 也擋住詞嵌入，LeRobot 的 `freeze_vision_encoder` 只凍結 SigLIP。
6. **Cosine 的起點**：optax 從 warmup 結束後才開始衰減，LeRobot 從第 0 步算起，曲線略有不同。
7. **影像格式**：作者實際訓練讀的是影片還是圖片不確定；這次是資料集裡的 AV1 影片。

### 官方資料集的 episode 表有錯

`VLABench/vlabench_primitive_ft_lerobot_video`@`9846a2f` 的 `meta/episodes` 裡，`dataset_from_index`、`dataset_to_index` 與 `data/chunk_index`、`data/file_index`，5,000 回合中只有 episode 0 和 frame 表格對得上（data 檔案位置只有 21% 對）。每回合的長度是對的；影片也是對的：抽查 24 回合 × 3 個相機共 72 支，影片幀數都等於該回合在 frame 表格裡的幀數。

LeRobot 的 sampler 依 episode 表的範圍取幀，所以直接拿這份資料訓練，會讀到別的回合的 state 與 action。`scripts/vlabench/finetune_dataset.py` 從 frame 表格重建這四欄。線上 visualizer 是否受影響（上方 [mahjong_episodes.md](mahjong_episodes.md) 的連結）還沒確認。

### 驗證

- `tests/test_openpi_processors.py`：prompt、影像增強只在訓練時套用、只有指定相機做幾何變換、HSV 來回轉換、亮度與對比公式、存檔後依 class path 載回。
- 和 augmax 0.4.1（openpi `uv.lock` 鎖的版本，wheel 的 sha256 相同）實際比對，見上表。
- 本機 smoke test：本機沒有 `pi05_base` 的權重（16.6 GB），改用同樣大小、隨機權重的 pi05 存成 checkpoint 當替身，套上 yaml 裡同一段 processor 修改，經 `scripts/train_lerobot.sh` 在 MPS 上跑 `lerobot-train` 2 步：通過。再掛 hook 存下模型收到的 batch，逐項核對 prompt、delta action、normalization、gripper、影像增強。

### 執行紀錄

| 時間（UTC+8）  | 項目                         | 結果                                                                                                                                                   |
| -------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 15:10 到 15:12 | 開叢集                       | 澳洲沒有 RTX PRO 6000，SkyPilot 換到加拿大                                                                                                             |
| 15:12 到 15:19 | setup                        | 建好資料集：500 回合、55,706 幀；processor 依序為 rename、batch、relative、normalize、openpi prompt、tokenizer、device、openpi augment                 |
| 15:21 到 15:25 | 50 步 smoke test             | 通過。第一步含 compile 約 2 分鐘，之後 1.68 秒/步；存 checkpoint 正常                                                                                  |
| 15:25          | 推卡片                       | [tc-huang/pi05_vlabench_mahjong](https://huggingface.co/tc-huang/pi05_vlabench_mahjong) 建立為公開 repo，有 `README.md`（`license: gemma`）與 `NOTICE` |
| 15:28 到 15:30 | 正式訓練開始（`--no-setup`） | 跳過 setup；compile 約 2 分鐘                                                                                                                          |
| 15:30 到 18:17 | 5,800 步                     | 2 小時 47 分 8 秒，平均 1.73 秒/步（含 compile 與存 checkpoint）；loss 從 1.83 降到 0.31                                                               |
| 16:52 到 16:55 | `step-002900` 上傳           | 訓練中背景上傳，16.6 GB 的權重約 3 分鐘                                                                                                                |
| 18:17 到 18:20 | `step-005800` 與 `main` 上傳 | 完成；`main` 是第 5,800 步                                                                                                                             |
| 18:32          | 叢集自動關機                 | 閒置 10 分鐘後 `down`；18:26 用 ssh 抓紀錄，讓閒置計時重新開始                                                                                         |

### 機器與資源需求

| 項目                | 值                                                                                                                                                                            |
| ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 機器                | RunPod `1x_RTXPRO6000_SECURE`，加拿大（CA-MTL），$2.49/小時                                                                                                                   |
| GPU                 | NVIDIA RTX PRO 6000 Blackwell Server Edition，97,887 MiB，driver 595.91.07                                                                                                    |
| 分到的 CPU 與記憶體 | 14 vCPU、125 GB（SkyPilot 列出的規格；容器裡 `nproc` 與 `free` 顯示的是整台主機的 224 核、1.7 TB）                                                                            |
| GPU 記憶體          | 訓練全程穩定在 95.0 到 95.7 GB（峰值 95,744 MiB），只剩約 2 GB。ReachRandom 同樣 batch 16 是 72 GB：這次多一個相機，每個樣本多 256 個影像 token。輸入形狀固定，峰值不會再往上 |
| GPU 使用率          | 每 30 秒取樣的平均 93%（含開頭載入與結尾上傳）                                                                                                                                |
| 每步時間            | 1.66 到 1.69 秒（`updt_s`）；讀資料 0.02 秒（`data_s`），480 × 480 的 AV1 影片解碼與影像增強都不是瓶頸。第 3,600 步那段 2.2 秒，時間上對應 `step-002900` 的背景上傳           |
| 磁碟                | 400 GB 中用了 144 GB：資料集 1.3 GB、`pi05_base` 14 GB、每個 checkpoint 37 GB（權重加 fp32 的 AdamW 狀態；smoke test、2,900、5,800 各一個），其餘是 uv 環境                   |
| 主機記憶體          | 沒有記錄峰值；結束時用了 158 GB（主機總用量，不只這個 pod）                                                                                                                   |

### Loss

每 200 步的平均（LeRobot 的 log，`lr` 也是這 200 步的平均，所以第 200 步因 warmup 是 1.3e-5）：

| 步數  | loss  | grad norm | lr     |     | 步數  | loss  | grad norm | lr     |
| ----- | ----- | --------- | ------ | --- | ----- | ----- | --------- | ------ |
| 200   | 1.834 | 10.14     | 1.3e-5 |     | 3,000 | 0.444 | 3.05      | 1.4e-5 |
| 400   | 0.767 | 5.45      | 2.5e-5 |     | 3,200 | 0.390 | 2.94      | 1.3e-5 |
| 600   | 0.740 | 5.43      | 2.5e-5 |     | 3,400 | 0.418 | 3.11      | 1.1e-5 |
| 800   | 0.653 | 5.93      | 2.4e-5 |     | 3,600 | 0.391 | 2.78      | 1.0e-5 |
| 1,000 | 0.722 | 5.12      | 2.4e-5 |     | 3,800 | 0.381 | 2.91      | 9.0e-6 |
| 1,200 | 0.577 | 3.40      | 2.3e-5 |     | 4,000 | 0.351 | 2.80      | 8.0e-6 |
| 1,400 | 0.529 | 4.30      | 2.2e-5 |     | 4,200 | 0.336 | 2.71      | 6.9e-6 |
| 1,600 | 0.484 | 3.30      | 2.1e-5 |     | 4,400 | 0.353 | 2.67      | 6.0e-6 |
| 1,800 | 0.455 | 4.09      | 2.1e-5 |     | 4,600 | 0.385 | 2.97      | 5.2e-6 |
| 2,000 | 0.463 | 2.98      | 2.0e-5 |     | 4,800 | 0.318 | 3.01      | 4.4e-6 |
| 2,200 | 0.487 | 3.62      | 1.8e-5 |     | 5,000 | 0.318 | 3.06      | 3.8e-6 |
| 2,400 | 0.448 | 2.78      | 1.7e-5 |     | 5,200 | 0.320 | 3.01      | 3.3e-6 |
| 2,600 | 0.406 | 3.08      | 1.6e-5 |     | 5,400 | 0.302 | 2.86      | 2.9e-6 |
| 2,800 | 0.387 | 3.23      | 1.5e-5 |     | 5,600 | 0.310 | 2.78      | 2.7e-6 |
|       |       |           |        |     | 5,800 | 0.314 | 3.14      | 2.5e-6 |

最後 1,000 步大致持平在 0.30 到 0.32。Loss 是 flow matching 在 normalize 後 delta action 上的誤差，和其他資料或其他 normalization 的 loss 不能直接比；好壞要看評測。

### 評估

用作者的 evaluator 與官方固定 episodes 評估 `main`（`2f4e82f`），和上午官方 checkpoint 用的是同一套：`cloud/skypilot/vlabench_eval.yaml` 加上 `LEROBOT_POLICY`，由 `src/vlabench/openpi_server.py` 以 openpi 的 websocket 協定服務 LeRobot checkpoint，`eval.py`、`Evaluator`、episode 都不變，所以數字可以直接比。依指示只跑前三格，track 4、6 沒跑。

| Track                     | Task                         | 這次 SR（成功 / 計入） | Wilson 95%     | Crash | 官方 checkpoint（上午重跑） |
| ------------------------- | ---------------------------- | ---------------------- | -------------- | ----- | --------------------------- |
| `track_1_in_distribution` | `select_mahjong`             | 0.023（1 / 43）        | 0.004 到 0.121 | 7     | 0.289（13 / 45）            |
| `track_2_cross_category`  | `select_mahjong`             | 0.020（1 / 49）        | 0.004 到 0.107 | 1     | 0.261（12 / 46）            |
| `track_3_common_sense`    | `select_unique_type_mahjong` | 0.020（1 / 49）        | 0.004 到 0.107 | 1     | 0.051（2 / 39）             |

| Track   | 模型 | intention score 平均 | progress ≥ 0.5 的回合 | 平均步數 |
| ------- | ---- | -------------------- | --------------------- | -------- |
| track 1 | 官方 | 0.71                 | 20 / 45               | 170      |
| track 1 | 這次 | 0.30                 | 4 / 43                | 198      |
| track 2 | 官方 | 0.70                 | 16 / 46               | 175      |
| track 2 | 這次 | 0.37                 | 3 / 49                | 197      |
| track 3 | 官方 | 0.54                 | 9 / 39                | 193      |
| track 3 | 這次 | 0.29                 | 4 / 49                | 200      |

**結論：只用麻將資料、照作者設定訓練的模型，成功率約 2%，遠低於官方十個任務一起練的 26% 到 29%。** 多數回合連夾起牌都沒做到（progress 0），靠近正確目標的比例（intention）也只有官方的一半左右。結果檔複製在 [results/pi05_vlabench_mahjong_20261009_110847](results/pi05_vlabench_mahjong_20261009_110847/)；影片只留在本機 `outputs/`。

#### 先排除 pipeline 的錯

- 開評估前，在 pod 上拿一個訓練回合（episode 474，「Pick up the mahjong of 4 sou」，每 10 幀一次，共 10 個 chunk）的畫面餵 server，和示範的 action 比：10 步 chunk 的位置平均誤差 1.12 cm（原地不動是 2.76 cm），gripper 開合 100% 一致。Server 端的前後處理和訓練一致。這也是臨時腳本量的，邏輯已併入 `src/vlabench/open_loop.py`。
- Client 端（state、相機、prompt、action 怎麼執行）是作者自己的 `eval.py`，和官方 checkpoint 用的完全相同。
- 作者 config 用的 `AbsoluteActions` 不把 euler 角包回 [-π, π)（會包的是另一個 `RLDSAbsoluteActions`），和 LeRobot 的 `AbsoluteActionsProcessorStep` 相同。

#### 失敗的樣子：手腕突然翻轉

同一個 episode 並排看（track 1 的 episode 0 與 12，官方成功、這次失敗）：前段兩者幾乎一樣，手臂下到牌列、對準目標；約第 60 步之後，這次的手臂突然大幅翻轉、手肘反折、甩到一旁，回不來。

#### 原因：roll 的 delta 是雙峰的

一步一步看：

1. **角度的表示法。** VLABench 的 state 與 action 用 extrinsic xyz euler 角，每個角限制在 (-π, π]。±π 是圓上同一個位置，數字卻在那裡從 +3.14 跳到 -3.14。夾麻將時夾爪朝下，roll 正好在這條接縫上：麻將回合 100% 的 state，roll 都在 ±π 的 0.3 rad 內。
2. **Delta 讓同一個動作有兩種答案。** 作者的 `DeltaActions` 把訓練目標定成 action 的角度減掉當下 state 的角度，沒處理接縫。state 的 roll 是 +3.12、下一步 +3.13 時，目標是 +0.01；state 是 +3.13、下一步 -3.12（只轉了 0.03 rad，但跨過接縫）時，目標是 -6.25。兩者的手腕幾乎一樣，答案卻一個是 0、一個是 -2π。
3. **模型無從分辨。** 是哪一種，取決於 state 落在接縫的哪一邊，差別只有百分之幾 rad。這個設定的 pi0.5 又不吃 state（`discrete_state_input=False`，state 只用來換算 delta），所以對模型來說這是真正的隨機，只能學成「約 68% 是 0、32% 是 ±2π」的分布。
4. **Normalization 讓目標變成分開的尖峰。** 作者的 stats 裡 roll delta 的 q01、q99 是 ±6.28，正規化後 0 對到 0、±2π 對到 ±1，中間沒有任何資料。真正有意義的小轉動（0.03 rad）正規化後只剩 0.005，解析度也被吃掉了。
5. **Flow matching 的取樣會掉在峰和峰之間。** pi0.5 的 action head 從高斯雜訊出發，沿著學到的速度場走 10 步到目標分布。速度場若完美，每個樣本會落在某個峰上；落在哪個峰都沒關係，因為 0 與 ±2π 加回 state 後是同一個姿態。但學到的速度場是平滑的近似，分界附近的樣本會停在中間，例如 delta = -3.1：加回 state 是 0.03，等於叫手腕繞 x 軸轉半圈。
6. **一次就可能翻轉，而且翻了回不來。** 作者的 client 把 euler 角轉成 quaternion 交給 IK；姿態差半圈時，IK 算出的關節角度大幅跳動，手臂整個翻過去，常把牌撞散。評估每 5 步重新規劃，一回合約 40 個 chunk，碰到一次就可能失敗；翻過去之後是訓練資料沒有的姿態，之後的預測更不可靠。

**資料裡有多少跳號**（`scripts/vlabench/roll_wrap.py`，全文見 [results/roll_wrap.md](results/roll_wrap.md)）：10 步 chunk 中，有角度的 delta 超過 π 的比例：

| 任務                  | Roll      | Pitch | Yaw       | State 的 roll 在 ±π 的 0.3 rad 內 |
| --------------------- | --------- | ----- | --------- | --------------------------------- |
| select_poker          | 58.8%     | 0%    | 0%        | 100%                              |
| **select_mahjong**    | **46.1%** | 0%    | **22.2%** | 100%                              |
| select_painting       | 42.1%     | 0%    | 0%        | 100%                              |
| select_chemistry_tube | 36.3%     | 0%    | 12.8%     | 100%                              |
| select_book           | 36.3%     | 0%    | 0.4%      | 69.2%                             |
| select_fruit          | 33.3%     | 0%    | 14.6%     | 100%                              |
| select_toy            | 32.0%     | 0%    | 0%        | 100%                              |
| select_drink          | 26.8%     | 0%    | 1.8%      | 58.1%                             |
| insert_flower         | 17.2%     | 0%    | 6.0%      | 70.1%                             |
| add_condiment         | 3.6%      | 0%    | 1.0%      | 19.7%                             |
| 全部                  | 29.7%     | 0%    | 6.1%      | 78.5%                             |

麻將的 yaw 也有 22.2% 的 chunk 跨過接縫，是第二個雙峰的角度；pitch 不受影響。

**模型的 roll 落在哪裡**（評估結束後在同一台 pod 上量，24 個「Pick up the mahjong of 4 sou」訓練回合，每 5 幀推論一次，共 502 個 chunk）：

|      | 接近 0（< 0.5 rad） | 接近 ±2π（同一姿態） | 介於中間（另一個姿態） | 至少一步介於中間的 chunk |
| ---- | ------------------- | -------------------- | ---------------------- | ------------------------ |
| 示範 | 68.1%               | 31.9%                | 0%                     | 0%                       |
| 模型 | 66.5%               | 29.8%                | 3.6%                   | 11.6%                    |

模型抓到了兩個峰的比例，但有 3.6% 的步、11.6% 的 chunk 落在中間，而示範從不落在中間；這還是訓練過的畫面。Roll 是乾淨的指標：示範的 roll 在一個 chunk 內從不轉超過 0.5 rad，所以落在中間一定是另一個姿態。Yaw 不行：示範的 yaw 在一個 chunk 內本來就可能轉超過 0.5 rad（對齊牌），落在中間未必是錯。

這組數字是評估結束後用一支臨時腳本量的；同樣的邏輯整理成 `src/vlabench/open_loop.py`（另加 pitch、yaw 與以圓周距離算的角度誤差），但**這支整理後的腳本還沒在真正的 checkpoint 上跑過**，見[問題與未解的疑問](#問題與未解的疑問)。

官方 checkpoint 吃同樣的雙峰資料卻沒這麼嚴重；可能是訓練量（30,000 步、batch 32，十個任務都有這種跳號可學）與 EMA，還沒驗證。

**可能的修法**（還沒做）：訓練時把 roll、pitch、yaw 的 delta 包回 (-π, π]。推論時加回 state 後是同一個姿態，IK 不受影響；但這偏離作者的設定。作者自己的 fork 在另一條資料路線（`RLDSDeltaActions`、`RLDSAbsoluteActions`）有做這件事，`pi05_ft_vlabench_primitive` 用的 `DeltaActions` 沒有。

#### 評估過程的問題與修正

| 問題                                                                     | 原因                                                                                                                                                          | 修正                                                                                                                                    |
| ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| setup 失敗：`FileNotFoundError: .../assets/obj/meshes/containers/basket` | `vlabench_eval.yaml` 在下載 assets 之前就 import `VLABench.tasks`，而它 import 時會列出 assets 的目錄；上午的叢集應是先下載過 assets 才加這個檢查，所以沒遇到 | 把 import 檢查移到下載 assets 之後                                                                                                      |
| server 啟動失敗：PaliGemma tokenizer 401                                 | LeRobot 的 pi0.5 要載入 gated 的 `google/paligemma-3b-pt-224` tokenizer；評估 task 原本不需要 secret                                                          | 用 LeRobot checkpoint 時另外傳 `--secret HF_TOKEN`                                                                                      |
| 第一次正式評估被 Ray 以記憶體不足殺掉                                    | 我同時在 pod 上跑檢查程式，又載入一份模型；pod 上限 50 GB                                                                                                     | 檢查與評估分開跑                                                                                                                        |
| 第二次（5 格同時）又被殺：45.8 / 46.6 GB                                 | Server 6.4 GB、5 個 `eval.py` 各 3.5 到 4.7 GB，加上 16.6 GB 權重檔的 page cache（Ray 會算進去）                                                              | 改成 3 格同時；跑起來後用 `posix_fadvise(DONTNEED)` 清掉權重檔的快取，40 GB 降到 24 GB。`vlabench_eval.yaml` 之後在 server 起來後自動清 |
| 跳過 track 4、6                                                          | 依指示                                                                                                                                                        | 在 pod 上用一個 loop 在它們的 `eval.py` 一啟動就結束它；job 因此標 `FAILED`，前三格的結果不受影響                                       |

#### 評估的機器與時間

| 項目   | 值                                                                                        |
| ------ | ----------------------------------------------------------------------------------------- |
| 機器   | RunPod A40（48 GB），加拿大，$0.49/小時；pod 記憶體上限 50 GB                             |
| Server | GPU 記憶體約 16.3 GB（fp32）；每次推論約 0.5 秒（暖機第一次 0.8 到 1.0 秒，不必 compile） |
| 每回合 | 3 格同時跑時約 73 秒                                                                      |
| 時間   | 18:28 開機；19:08 到 20:11 前三格；20:21 跑完 roll 檢查後 `sky down`                      |

### 費用

| 項目                           | 時間                                                                                                | 費用    |
| ------------------------------ | --------------------------------------------------------------------------------------------------- | ------- |
| 訓練：RTX PRO 6000，$2.49/小時 | 15:12 到 18:32，約 3.3 小時（setup 7 分鐘、smoke test 4 分鐘、訓練 2.8 小時、上傳與閒置約 20 分鐘） | 約 $8.3 |
| 評估：A40，$0.49/小時          | 18:28 到 20:21，約 1.9 小時（含兩次 setup 與兩次記憶體不足）                                        | 約 $0.9 |
| 合計                           |                                                                                                     | 約 $9.2 |

### 重現

全部在 repository 根目錄執行。`launch.sh` 要 `WANDB_API_KEY` 與 `HF_TOKEN`（帳號要接受 PaliGemma 的授權；訓練要能寫 `HUB_REPO`）。

**1. 訓練**（RTX PRO 6000，約 3 小時，約 $8）

```sh
# smoke test: 50 steps, push only the card
cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=50 --save_freq=50" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0 --env HUB_UPLOAD_CKPTS=0
# full run on the same cluster, skipping setup
cloud/skypilot/launch.sh -c pi05-vlabench -i 10 --down --no-setup cloud/skypilot/vlabench_train.yaml \
  --env VLABENCH_TASK=mahjong --env DATASET=vlabench_mahjong \
  --env TRAIN_ARGS="--steps=5800 --save_freq=2900" \
  --env HUB_REPO=tc-huang/pi05_vlabench_mahjong --env HUB_PRIVATE=0
```

模型公開在 [tc-huang/pi05_vlabench_mahjong](https://huggingface.co/tc-huang/pi05_vlabench_mahjong)。`pi05_base` 基於 PaliGemma，是 Gemma 的 Model Derivative；依 [Gemma Terms of Use](https://ai.google.dev/gemma/terms) 3.1，每次推送都附上 `NOTICE` 檔，卡片標 `license: gemma` 並連到條款與 Prohibited Use Policy。評估的是 `main` 的 commit `2f4e82f930f6348c4f96879c6c3f510f39a60cad`。

**2. 評估前三格**（A40，約 1.5 小時，約 $1）

```sh
HF_TOKEN=... cloud/skypilot/launch.sh -c vlabench-lerobot -i 15 --down \
  cloud/skypilot/vlabench_eval.yaml --secret HF_TOKEN \
  --env LEROBOT_POLICY=tc-huang/pi05_vlabench_mahjong \
  --env LEROBOT_REVISION=2f4e82f930f6348c4f96879c6c3f510f39a60cad \
  --env PARALLEL=3 \
  --env CELLS="track_1_in_distribution:select_mahjong track_2_cross_category:select_mahjong track_3_common_sense:select_unique_type_mahjong"
rsync -a vlabench-lerobot:sky_workdir/outputs/vlabench/ outputs/vlabench/
```

這次實際是跑五格的預設 `CELLS`，再在 pod 上結束 track 4、6；只列前三格的 `CELLS` 得到同樣的三格。成功與否有隨機性（flow matching 的雜訊、MuJoCo），重跑的數字會在抽樣誤差內變動。

**3. 比較兩次評估**（本機，免費）

```sh
# success, intention, progress and steps per track
uv run scripts/vlabench/compare_runs.py \
  experiments/vlabench/results/pi05-primitive-10task_20261009_050502 \
  experiments/vlabench/results/pi05_vlabench_mahjong_20261009_110847
# the same episode from both runs, one row each (needs the videos in outputs/)
uv run scripts/vlabench/compare_runs.py \
  outputs/vlabench/pi05-primitive-10task_20261009_050502 \
  outputs/vlabench/pi05_vlabench_mahjong_20261009_110847 \
  --sheet track_1_in_distribution 0 --out episode0.png
```

**4. 資料裡的跳號**（本機，免費；第一次下載約 65 MB 的 frame 表格）

```sh
uv run scripts/vlabench/roll_wrap.py --out experiments/vlabench/results/roll_wrap.md
```

結果是決定性的，重跑應得到同一張表。

**5. 模型的 open-loop 檢查**（要 GPU 與 checkpoint；評估叢集 setup 後兩者都有）

```sh
# on the evaluation cluster, after its setup, with no evaluation running
ssh vlabench-lerobot
cd sky_workdir
export HF_TOKEN=...
PYTHONPATH=src uv run --no-dev --with msgpack python -m vlabench.open_loop \
  --policy tc-huang/pi05_vlabench_mahjong \
  --revision 2f4e82f930f6348c4f96879c6c3f510f39a60cad \
  --task "Pick up the mahjong of 4 sou" --out open_loop.json
```

不要和評估同時跑：多載一份模型會讓 50 GB 的 pod 記憶體不足（見上表）。`--seed` 固定 flow matching 的雜訊，同一台 GPU 上應可重現。

### 問題與未解的疑問

| 問題                                                                                    | 狀態                                                                                                                                                                                                               |
| --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 作者的 `DeltaActions` 不處理 euler 角的 ±π 接縫，roll（與麻將的 yaw）的訓練目標是雙峰的 | 已確認；這次的模型有 11.6% 的 chunk 把 roll 預測到兩峰之間。修法（把 delta 包回 (-π, π]）還沒做                                                                                                                    |
| 官方 checkpoint 有沒有受同樣的影響                                                      | 未知。它在 track 1 也只有 29%，失敗回合裡有沒有同樣的翻轉，還沒看影片、也沒量。量法：開 openpi 的 server 跑同樣的 open-loop 檢查                                                                                   |
| `src/vlabench/open_loop.py` 還沒在真正的 checkpoint 上跑過                              | 上面的 open-loop 數字來自評估時的臨時腳本（同樣的邏輯；整理後另加 pitch、yaw 與圓周距離的角度誤差）。整理後的腳本只用隨機權重的替身測過機制。要在 GPU 上跑一次（約 $0.5），把結果存成 `results/.../open_loop.json` |
| 官方資料集 `9846a2f` 的 episode 表，frame 範圍與 data 檔案位置除了 episode 0 都是錯的   | 訓練時在 `finetune_dataset.py` 從 frame 表格重建。線上 visualizer 的 state 與 action 曲線是否受影響，沒確認                                                                                                        |
| `select_mahjong` 的 seen 與 unseen 都是 `MAHJONGS[::2]`，只用 27 種牌裡的 14 種         | 已確認（見[為什麼只有 14 種牌](#為什麼只有-14-種牌)）；`track_2_cross_category` 對麻將沒測到沒看過的牌，另外 13 種牌的表現無從得知。是否為筆誤，作者沒說明                                                         |
| 訓練前就看到 roll、yaw 的範圍橫跨 ±π，作者的 stats 裡 roll delta 是 ±6.28               | 當時只當作要觀察 loss 的備註，沒有評估它對只用麻將、訓練量少的模型會有多大影響，也沒有在訓練前提出修法讓使用者選擇                                                                                                 |
| LeRobot 0.6.1 內建的 `--env.type=vlabench`                                              | 沒用來評估：prompt 會退回 task 名稱 `select_mahjong`、相機順序和作者不同、`reset()` 不換擺法、最多 500 步而不是 200                                                                                                |
| `vlabench_eval.yaml` 在新 pod 上 setup 會失敗                                           | 已修：import 檢查原本在下載 assets 之前                                                                                                                                                                            |
| `pre-commit run --all-files` 在 `check-added-large-files` 停住                          | 沒查原因，可能和 submodule 有關；改過的檔案都個別跑過 hook                                                                                                                                                         |

## 新增與修改的檔案

| 檔案                                                                         | 內容                                                                                               |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `cloud/skypilot/vlabench_eval.yaml`                                          | 評測 task                                                                                          |
| `cloud/skypilot/README.md`、`README_zh_hant.md`                              | 新增「VLABench 評測」一節                                                                          |
| `scripts/vlabench/mahjong_episodes.py`                                       | 列出官方資料集的麻將回合，下載指定回合的影片                                                       |
| `experiments/vlabench/README.md`、`README_zh_hant.md`                        | 這份紀錄                                                                                           |
| `experiments/vlabench/mahjong_episodes.md`                                   | 腳本產生的麻將回合清單                                                                             |
| `experiments/vlabench/results/...`                                           | 這次評測的小型結果檔                                                                               |
| `cloud/skypilot/train_pi05.yaml`                                             | 新增 `HUB_PRIVATE` 與 Gemma `NOTICE`；`VLABENCH_TASK` 也是加在這裡，之後移到 `vlabench_train.yaml` |
| `cloud/skypilot/vlabench_train.yaml`                                         | 照作者設定訓練                                                                                     |
| `scripts/vlabench/finetune_dataset.py`                                       | 建麻將子集的本機 LeRobot 資料集，修正 episode 表，換上作者的 stats                                 |
| `src/models/openpi_processors.py`、`tests/test_openpi_processors.py`         | openpi 的 prompt 格式與影像增強，以 LeRobot processor step 實作                                    |
| `src/vlabench/openpi_server.py`                                              | 以 openpi 的 websocket 協定服務 LeRobot checkpoint，給作者的 `eval.py` 用                          |
| `scripts/vlabench/roll_wrap.py`、`experiments/vlabench/results/roll_wrap.md` | 依任務統計 delta 跨過 ±π 的比例，與產生的表                                                        |
| `scripts/vlabench/compare_runs.py`                                           | 比較評估結果，畫同一回合的並排影格                                                                 |
| `src/vlabench/open_loop.py`                                                  | 以評估用的同一個 `Policy`，在訓練回合上做 open-loop 檢查                                           |
| `cloud/skypilot/vlabench_eval.yaml`                                          | 新增 `LEROBOT_POLICY`、`LEROBOT_REVISION`；import 檢查移到 assets 之後；清掉權重檔的 page cache    |
| `experiments/vlabench/results/pi05_vlabench_mahjong_...`                     | 這次評估的小型結果檔                                                                               |
