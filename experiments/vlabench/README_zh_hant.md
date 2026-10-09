# VLABench 麻將任務：復現官方 pi0.5 的成功率（2026-10-09）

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

| 檔案                                       | 內容                                         |
| ------------------------------------------ | -------------------------------------------- |
| `skypilot/vlabench_eval.yaml`              | 評測 task                                    |
| `skypilot/README.md`、`README_zh_hant.md`  | 新增「VLABench 評測」一節                    |
| `scripts/vlabench/mahjong_episodes.py`     | 列出官方資料集的麻將回合，下載指定回合的影片 |
| `experiments/vlabench/README_zh_hant.md`   | 這份紀錄                                     |
| `experiments/vlabench/mahjong_episodes.md` | 腳本產生的麻將回合清單                       |
| `experiments/vlabench/results/...`         | 這次評測的小型結果檔                         |
