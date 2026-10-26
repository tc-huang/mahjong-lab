# VLABench's official fine-tuning dataset (2026-10-09)

English | [繁體中文](dataset_zh_hant.md)

## Browsing the official dataset's mahjong episodes

[`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video)
is the dataset VLABench's authors fine-tuned
[the official checkpoint](pi05_reproduce.md) on: 5,000
episodes at 10 fps with 3 cameras (`image`, `second_image`, `wrist_image`),
in LeRobot v3.0 format. 500 of the episodes are mahjong, all with
instructions like "Pick up the mahjong of <number> <man / pin / sou>", 14
tiles with 24 to 42 episodes each; their indices are scattered from 0 to
4,994.

**[mahjong_episodes.md](mahjong_episodes.md)** lists the 500 episodes by
instruction, with their total, each index linking to LeRobot's online dataset
visualizer, which opens that episode's three cameras and its state and action
curves. It opens with episode 0 ("Pick up the mahjong of 1 pin") as an
animated WebP, its three cameras side by side under a band naming the
episode; episode 0 is the one row of the dataset's episode table that is
right throughout (see
[the episode table](pi05_mahjong_finetune.md#the-official-datasets-episode-table-is-wrong)).
A script generates the list and, with `--webp`, the animation, with the
dataset pinned at revision `9846a2f`:

```sh
uv run scripts/vlabench/mahjong_episodes.py
uv run scripts/vlabench/mahjong_episodes.py --webp
```

- The online visualizer works: the episode list, the instructions, the three
  cameras' videos and the state and action curves all load (checked on
  2026-10-09 in a foreground browser tab; a background tab, as automation
  uses, does not load the videos).
- A local fallback: `--episodes` downloads those episodes' videos, which
  LeRobot's `lerobot-dataset-viz` then opens. The dataset on the Hub lacks
  the codebase-version tag LeRobot wants, so it cannot load from the Hub with
  `--repo-id` alone; point `--root` at the downloaded folder. Episode 0 was
  checked to open.

  ```sh
  uv run scripts/vlabench/mahjong_episodes.py --episodes 32 55
  uv run lerobot-dataset-viz --repo-id VLABench/vlabench_primitive_ft_lerobot_video \
    --root outputs/vlabench/dataset --episode-index 32
  ```

  The first run downloads the metadata and frame tables (about 65 MB, no
  images); after that each episode downloads only the 3 video files it is in
  (about 1 MB each). `lerobot-dataset-viz` opens the Rerun viewer; with
  `--save 1 --output-dir <folder>` it saves an `.rrd` file instead (about
  75 MB an episode).

### Why only 14 kinds of tiles

`select_mahjong` lays out a row of 6 or 7 tiles each episode
(`num_objects=[6, 7]`, one picked at random): the target plus distractors, no
two alike, and the task is to pick the target up onto the placemat. Over the 50
episodes of the five evaluation tracks, 6 and 7 tiles come about half and half
(track 1: 29 episodes with 6, 21 with 7). The tiles are only the numbered ones
of the three suits, characters (`man`), dots (`pin`) and bamboo (`sou`), with
no honors, and only 14 of those 27 ever appear:

| The 14 used (`MAHJONGS[::2]`) | The 13 never used (`MAHJONGS[1::2]`) |
| ----------------------------- | ------------------------------------ |
| 1, 3, 5, 7, 9 man             | 2, 4, 6, 8 man                       |
| 1, 3, 5, 7, 9 pin             | 2, 4, 6, 8 pin                       |
| 2, 4, 6, 8 sou                | 1, 3, 5, 7, 9 sou                    |

This is not a choice about mahjong itself but a side effect of how VLABench
splits seen from unseen objects in general (VLABench `cf588fe`,
`VLABench/tasks/hierarchical_tasks/primitive/select_mahjong_series.py`):

```python
MAHJONGS = [(value, type) for value in VALUES for type in ["man", "sou", "pin"]]
...
super().__init__(task_name, num_objects, seen_object=MAHJONGS[::2], unseen_object=MAHJONGS[::2], **kwargs)
```

- The list runs over the numbers outside and the suits inside (1 man, 1 sou,
  1 pin, 2 man, ...), so the three tiles of the v-th number sit at 3(v-1),
  3(v-1)+1 and 3(v-1)+2. `[::2]` takes the even positions: for an odd v,
  3(v-1) is even, which takes man (+0) and pin (+2); for an even v only +1 is
  even, which takes sou.
- Every other task takes `[::2]` as seen and `[1::2]` as unseen
  (`select_painting`, `select_billiards`, snooker,
  `take_chemistry_experiment`, `play_math_game`, `cluster_series`). Only
  mahjong writes its unseen as `[::2]` too, so seen and unseen are the same 14.
- The assets are not why: `Mahjong`
  (`VLABench/tasks/components/specific_entities/mul_texture_entities.py`)
  lists textures for all 27. The line has read this way since the first public
  version (`4a55985`, 2024-12-25), and the git history does not explain it. It
  looks like a copy left unedited, but that is an inference; the authors have
  not said.

What follows from it:

- The other 13 tiles appear neither in the official training data nor in the
  five evaluation tracks. All five tracks' json were checked: they use exactly
  the tiles of the training data.
- For mahjong, `track_2_cross_category` tests no unseen tile; it differs from
  track 1 only in the episodes' layouts.
- `select_unique_type_mahjong` (track 3) draws from the same 14: one tile of
  the target suit, the rest from the other two suits. Its instruction is
  always "Put the unique type mahjong on the placemat", a task the training
  data does not have.
- This run's model and the official checkpoint have both learned only these
  14; whether they recognize a tile such as 2 man or 1 sou, the current
  evaluation cannot tell.

To reproduce (VLABench pinned at `cf588fe`):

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

### No official data for the composite `play_mahjong`

Among the official public datasets, mahjong appears only as the primitive
`select_mahjong`:

| Dataset                                                                                                                        | Revision  | Episodes / instructions | Mahjong                                        |
| ------------------------------------------------------------------------------------------------------------------------------ | --------- | ----------------------- | ---------------------------------------------- |
| [`VLABench/vlabench_primitive_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_primitive_ft_lerobot_video) | `9846a2f` | 5,000 / 128             | 14 `select_mahjong` instructions, 500 episodes |
| [`VLABench/vlabench_composite_ft_lerobot_video`](https://huggingface.co/datasets/VLABench/vlabench_composite_ft_lerobot_video) | `8ceba7d` | 5,977 / 167             | none                                           |
| [`lerobot/vlabench_unified`](https://huggingface.co/datasets/lerobot/vlabench_unified) (the two above merged)                  | `f61ad89` | 10,977 / 295            | the same 14 primitive instructions             |

The composite `play_mahjong`
(`VLABench/tasks/hierarchical_tasks/composite/play_mahjong.py`) is defined
in VLABench: a ready hand on the table plus 3 candidate tiles, with the fixed
instruction "Please select the winning hand.", succeeding when the jaws close
on the winning tile. But it has:

- No data: the instruction is not among the composite dataset's 167, and
  searching for tile, hand, pung, chow, game and the like finds no
  mahjong-related instruction either (in the `meta/tasks.parquet` of each
  revision above).
- No evaluation track: none of the five tracks' json has it, so it has no
  official success rate either.
- No scripted expert: it does not override `get_expert_skill_sequence`, and
  the composite tasks' default is meant for the `cls_1` and `cls_2` sorting
  tasks and does not fit, so the official trajectory script cannot record it
  as is.

LeRobot's `--env.type=vlabench` lists `play_mahjong`, so `lerobot-eval` can
run it on random layouts, but there is no training data and no reference
number. Demonstrations for it would need a scripted expert first (find the
winning tile, pick it up with `SkillLib.pick`), then VLABench's
`convert_to_lerobot.py`; that has not been done.
