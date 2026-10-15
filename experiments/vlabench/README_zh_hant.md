# VLABench 麻將任務：復現官方 pi0.5 的成功率（2026-10-09）

[English](README.md) | 繁體中文

目標：用作者自己的評測流程，重跑 [`VLABench/pi05-primitive-10task`](https://huggingface.co/VLABench/pi05-primitive-10task) 在五格麻將任務上的成功率，對照 model card 的 Reference Results。不重新訓練。流程是 [`skypilot/vlabench_eval.yaml`](../../skypilot/vlabench_eval.yaml)，用法見 [skypilot](../../skypilot/README_zh_hant.md#vlabench-評測作者的流程)。

另外，官方 LeRobot 資料集裡的麻將示範可以逐回合瀏覽，見[瀏覽官方資料集的麻將回合](#瀏覽官方資料集的麻將回合)。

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
skypilot/launch.sh -c vlabench -i 15 --down skypilot/vlabench_eval.yaml \
  --env N_EPISODE=2 --env CELLS=track_1_in_distribution:select_mahjong
# all five mahjong cells, 50 episodes each; skips setup
sky exec vlabench skypilot/vlabench_eval.yaml --env PARALLEL=5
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

## 新增與修改的檔案

| 檔案                                                  | 內容                                         |
| ----------------------------------------------------- | -------------------------------------------- |
| `skypilot/vlabench_eval.yaml`                         | 評測 task                                    |
| `skypilot/README.md`、`README_zh_hant.md`             | 新增「VLABench 評測」一節                    |
| `scripts/vlabench/mahjong_episodes.py`                | 列出官方資料集的麻將回合，下載指定回合的影片 |
| `experiments/vlabench/README.md`、`README_zh_hant.md` | 這份紀錄                                     |
| `experiments/vlabench/mahjong_episodes.md`            | 腳本產生的麻將回合清單                       |
| `experiments/vlabench/results/...`                    | 這次評測的小型結果檔                         |
