# VLABench 的官方微調資料集（2026-10-09）

[English](dataset.md) | 繁體中文

## 瀏覽官方資料集的麻將回合

[`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video) 是 VLABench 的作者用來 fine-tune [官方 checkpoint](pi05_reproduce_zh_hant.md) 的資料集：5,000 回合、10 fps、3 個相機（`image`、`second_image`、`wrist_image`），LeRobot v3.0 格式。其中 500 回合是麻將，指令都是 "Pick up the mahjong of <數字> <man / pin / sou>"，共 14 種牌，每種 24 到 42 回合；回合編號散在 0 到 4,994 之間，不連續。

**[mahjong_episodes.md](mahjong_episodes.md)** 依指令列出這 500 回合並附上合計，每個編號都連到 LeRobot 的線上 dataset visualizer，點開就是那一回合的三個相機畫面、state 與 action 曲線。清單開頭是 episode 0（"Pick up the mahjong of 1 pin"）的動態 WebP：三個相機並排，上方標出 episode 編號與指令；選 episode 0 是因為資料集的 episode 表只有這一列完全正確（見 [episode 表](pi05_mahjong_finetune_zh_hant.md#官方資料集的-episode-表有錯)）。清單由腳本產生，加上 `--webp` 也會產生動圖，資料集固定在 revision `9846a2f`：

```sh
uv run scripts/vlabench/mahjong_episodes.py
uv run scripts/vlabench/mahjong_episodes.py --webp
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
