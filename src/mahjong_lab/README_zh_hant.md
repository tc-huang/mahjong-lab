# 麻將模擬環境 v1

[English](README.md) | 繁體中文

> [!NOTE]
> v1 取代 [`archive/v0/src/env/lightbox`](../../archive/v0/src/env/lightbox/README_zh_hant.md)（以下稱 v0）的 Reach task。v1 已經在本機通過驗收，v0 已封存在 [`archive/v0`](../../archive/v0/README_zh_hant.md)。這份 README 是概要，每個決定和它的出處記在 [`docs/`](#文件) 的各份文件。

SO-101 在燈箱裡依指令處理麻將牌：停在指定的牌上方（Reach）、夾起放進托盤（托盤）、把牌立起來（立牌）、立起來再放進牌架（牌架）。擺牌、觀測與成功判定都寫在 Isaac Lab 的 task 裡，物理引擎可選 PhysX 或 Newton MuJoCo-Warp，示範資料由 scripted policy 產生。

## Task 總覽

四種 task 共用同一個燈箱場景、同一套擺牌與觀測（六個關節角度、`front_cam`、`gripper_cam`），控制頻率 30 Hz。

| Task  | Task ID                                                                                                                                                                   | 指令                                                | 時限                      | 成功                                                                      |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- | ------------------------- | ------------------------------------------------------------------------- |
| Reach | `Mahjong-Reach{N}-SO101-v1`（N = 1 到 17），以及牌面集合版 `Reach7V0Faces`、`Reach7TwosFaces`、`Reach5SharedFaces`、`Reach1RedFaces`                                      | `Point at the {name} tile.`                         | 10 s                      | 夾爪固定側的尖點停在目標牌面上方 -1 到 10 mm，1 s                         |
| 托盤  | `Mahjong-Tray7TwosFaces-SO101-v1`、`Mahjong-Tray1RedFaces-SO101-v1`                                                                                                       | `Pick up the {name} tile and place it in the tray.` | 20 s                      | 牌平放進凹槽、夾爪放手，1 s                                               |
| 立牌  | `Mahjong-Stand7TwosFaces-SO101-v1`、`Mahjong-Stand1RedFaces-SO101-v1`                                                                                                     | `Stand the {name} tile up.`                         | 45 s                      | 牌立在立牌點、字面朝向手臂、不在手中，1 s                                 |
| 牌架  | `Mahjong-StandRack7TwosFaces-SO101-v1`、`Mahjong-StandRack1RedFaces-SO101-v1`；從牌已立在立牌點開始的 `Mahjong-Rack7TwosFaces-SO101-v1`、`Mahjong-Rack1RedFaces-SO101-v1` | `Put the {name} tile in the rack.`                  | 70 s；從立牌點開始的 25 s | 牌放進牌架靠端擋那一格、字面朝 `front_cam`，字頭朝上或朝下都算，放開，1 s |

失敗條件：推動牌超過 1 mm（托盤、立牌不計目標本身）、停在錯的牌上（Reach）、牌在途中掉落（托盤、立牌、牌架），或逾時。每種 task 的完整定義、成功與失敗，以及場景的差異，以程式碼為準寫在 [tasks](tasks/README_zh_hant.md)。

## 狀態

各 task 現在的狀況。怎麼走到這一步：前 53 個階段見[實作順序與驗收](docs/implementation_zh_hant.md)，之後的見各 task 的文件；各 task ID 的資料集與模型見[實驗索引](../../experiments/mahjong/README_zh_hant.md#各-task-的資料集與模型)。

| Task  | Scripted policy                                                                                                                                                              | 資料集                                                                                                              | 評估                                                                        |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Reach | 17 個 N 共 136/136，Newton 與 PhysX 都是（[驗收結果](docs/implementation_zh_hant.md#驗收結果)）                                                                              | 每個 N 或牌面組一個，有不加擾動的，也有加懸停擾動（DART）的（[錄製](docs/recording_zh_hant.md)）                    | `scripts/serve.py`                                                          |
| 托盤  | PhysX 上目標擺滿整塊墊子 128/128；Newton 上牌會沉進托盤，所以只驗夾取（[托盤的驗收結果](docs/tray_zh_hant.md#托盤的驗收結果)）                                               | 每個牌面組一個，有不加選項的，也有加各種示範選項（DART、detour、vary）和模擬 DAgger 的                              | `scripts/serve.py`，可以移動手臂、`front_cam` 和托盤做 domain randomization |
| 立牌  | 加示範選項時 PhysX 上兩個牌面組都是 128/128（2026-10-22），Newton 上 62/64 與 64/64；2026-10-26 起牌立在哪一端都算（[立牌的驗收結果](docs/stand_zh_hant.md#立牌的驗收結果)） | 還沒有：唯一一次錄製在錄製前的驗收就停了，那時 PhysX 的修正還沒做（[立牌的限制](docs/stand_zh_hant.md#立牌的限制)） | 不能評估                                                                    |
| 牌架  | Rack 與 StandRack、兩個牌面組，PhysX 上 125/128 到 128/128（[PhysX 驗收與資料集](docs/rack_zh_hant.md#physx-驗收與資料集)）                                                  | 四個 task 都有                                                                                                      | `scripts/serve.py`                                                          |

| 項目                 | 狀態                                                                                     |
| -------------------- | ---------------------------------------------------------------------------------------- |
| 物理引擎             | 本機 CPU image 用 Newton MuJoCo-Warp，雲端 GPU 用 PhysX；錄製前的驗收與錄製都在 PhysX 上 |
| GPU 效能             | 錄製時量過，見[錄製](docs/recording_zh_hant.md)與各 task 的文件                          |
| Domain randomization | 托盤 task 的手臂、`front_cam`、托盤移動（`tasks/tray/variation.py`），其他的還沒有       |
| `top_cam`            | 還沒開始，見[待討論](docs/implementation_zh_hant.md#待討論)                              |
| v0                   | 已封存在 `archive/v0/`                                                                   |

## 使用方式

### 執行 task

在 Isaac Lab 的 Python 環境裡安裝本專案。只裝 `mahjong_lab` 套件、不動 Isaac Lab 的依賴；Isaac Lab 的 CLI 透過 entry point `isaaclab.tasks` 找到這些 task。本機沒有 CUDA 時，用 [`docker/Dockerfile`](../../docker/Dockerfile) 的映像檔（建法見[在瀏覽器預覽 task](#在瀏覽器預覽-task)），Isaac Lab 在 `/opt/IsaacLab`。

```bash
uv pip install --python /opt/IsaacLab/.venv/bin/python --no-deps -e .
isaaclab list_envs   # 21 Mahjong-Reach, 2 Tray, 2 Stand, 2 StandRack and 2 Rack tasks
isaaclab zero_agent --task Mahjong-Reach5-SO101-v1 --num_envs 2 --device cpu physics=newton_mjwarp
```

不加 `physics=` 時用預設的 PhysX，要有 Isaac Sim。在程式裡：

```python
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab_tasks.utils.hydra import resolve_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import mahjong_lab.tasks  # registers the tasks

cfg = load_cfg_from_registry("Mahjong-Reach5-SO101-v1", "env_cfg_entry_point")
cfg = resolve_presets(cfg, ("newton_mjwarp",))
cfg.scene.num_envs = 2
cfg.sim.device = "cpu"
env = ManagerBasedRLEnv(cfg)
obs, extras = env.reset()
```

`obs["policy"]` 是六個關節角度，`obs["images"]` 有 `front_cam` 和 `gripper_cam`；`extras["instruction"]` 是每個 env 的指令，也是 policy 得知目標的唯一來源。回合怎麼結束，用 `env.termination_manager.get_term(name)` 查 `success`、`pushed`、`wrong_tile`（Reach）、`dropped`（托盤、立牌、牌架）、`time_out`。

### 在瀏覽器預覽 task

[`docker/Dockerfile`](../../docker/Dockerfile) 的映像檔含 CPU 上的 Isaac Lab 和本專案，Isaac Lab 的 CLI 就能直接跑這些 task。在 repo 根目錄執行：

```bash
docker build -t mahjong-newton-cpu -f docker/Dockerfile .
docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro mahjong-newton-cpu isaaclab zero_agent --task Mahjong-Tray7TwosFaces-SO101-v1 --num_envs 1 --device cpu --viz viser presets=newton_mjwarp,newton_renderer
```

接著打開 http://localhost:8080，按 Ctrl+C 結束。安裝是 editable，執行時掛載的目錄會取代 `/workspace`，所以改程式碼不用重建映像檔；`pyproject.toml` 的 entry point 改了才要重建。第一次啟動要編譯 Warp 的 kernel，約 30 秒；加上 `-v isaaclab-cpu-cache:/root/.cache` 可以在每次執行之間保留。

映像檔裡的 `sitecustomize.py` 讓 Viser 照 stage 的方式打光，盡量接近 Isaac Sim：

- 關掉 Viser 自己的燈、環境貼圖和白色背景（Isaac Sim 只有 stage 上的燈，也沒有 dome light）。
- 把 stage 上每盞 `RectLight` 依尺寸、位置、色溫、亮度放成面光源。
- 修正 Newton 傳給 Viser 的顏色色彩空間（原本黑色墊子會顯示成灰色），牌面用白色牌面的 roughness 0.16。

Viser 是光柵化，所以用近似補上光柵化做不到的部分：

- 面光源不能投影，四分之一的亮度移到同位置、會投影的 spot light。
- 白色箱壁的反光（RTX 的 indirect diffuse）用 ambient 補光代替。
- 曝光和補光量是對著第一個評估回合 `front_cam` 的 RTX 畫面調的，箱底和牌的側面亮度差在 255 分之 5 以內，牌面暗約 20；墊子仍比 RTX 黑，因為它反射白色箱壁的光做不出來。

所以這裡適合看擺位和動作，也可以拿來展示，但不能拿來判斷 policy 看到的畫面：policy 看的是相機的 Newton renderer 影像。

視角一開始在燈箱裡、手臂的左側；用 `-e VISER_EYE=x,y,z -e VISER_LOOKAT=x,y,z` 移動，單位是公尺，座標是場景座標系，`-e VISER_FOV_DEG=` 改垂直視角。

### 即時看評估

![評估時的 Viser：手臂停在用橘色外框標出的目標牌上方，側邊欄有 task、預設視角和 policy 的兩支相機畫面](../../assets/media/mahjong_viser_eval.webp)

圖中是 PhysX 上的托盤模型 [`pi05_mahjong_v1_tray07_twos_vary_nodr`](https://huggingface.co/tc-huang/pi05_mahjong_v1_tray07_twos_vary_nodr) 的 `step-030000`（PhysX 上 57/84，[紀錄](../../experiments/mahjong/v1_pi05_tray07_twos_vary_nodr_zh_hant.md)），在 CPU 映像檔上跑 Tray7TwosFaces 第一個評估回合的第 220 步左右：夾爪停在目標牌二萬上方。模型照紀錄裡的重現步驟下載；用 `HF_HUB_OFFLINE=1` 時，PaliGemma 的 tokenizer 要先在 Hub cache 裡。指令在 `mahjong/` 下執行。

```sh
docker run --rm -p 127.0.0.1:8765:8765 -p 127.0.0.1:8080:8080 -v "$PWD":/workspace:ro \
  -v "$PWD/outputs":/workspace/outputs mahjong-newton-cpu \
  python -m mahjong_lab.scripts.serve --task tray --faces twos --num-envs 1 \
  --physics newton_mjwarp --device cpu --start-offset-deg 5 --settle-steps 10 \
  --host 0.0.0.0 --viz viser --eval-output-dir /workspace/outputs/eval/<run>
# 在 host 的另一個終端機，然後打開 http://localhost:8080
HF_HUB_OFFLINE=1 PYTHONPATH=src uv run lerobot-eval \
  --policy.path=outputs/hub/pi05_mahjong_v1_tray07_twos_vary_nodr/step-030000 \
  --policy.device=mps --policy.dtype=bfloat16 --policy.compile_model=false \
  --policy.n_action_steps=10 \
  --env.discover_packages_path=mahjong_lab.lerobot_plugin --env.type=mahjong \
  --eval.batch_size=1 --eval.n_episodes=1 --output_dir=outputs/eval/<run>_policy
```

畫面要等 `lerobot-eval` 開始 step 才會出現。3D 畫面是物理模擬的狀態，打光照 stage 的方式做（[上一節](#在瀏覽器預覽-task)）；側邊欄另外顯示第 0 個環境的（[`viser_view.py`](viser_view.py)）：

- **Task**：指令、目標牌的牌面和 batch，以及回合怎麼結束。
- **Views**：預設視角：手臂左側（一開始的視角）、手臂後方、墊子上方、托盤，以及 `front_cam` 本身的位置。
- **Policy cameras**：policy 收到的 `front_cam` 和 `gripper_cam` 畫面，半尺寸、經 policy 的 processor 之前，每秒最多 10 張。
- 目標牌用橘色外框和上方的箭頭標出。

這些都不在 USD stage 上，任何相機都拍不到，policy 的觀測不受影響。一個回合最多 600 步，在 M5 Max 上每秒約 1.75 步，大約 6 分鐘。這裡的結果不代表模型的表現：這個回合 time out，因為 MuJoCo-Warp 和 Newton 的 renderer 不是它訓練時用的。評估進行時不要按 **Reset Episode** 和 **Pause Simulation**：它們會直接作用在 `lerobot-eval` 正在跑的環境上。

<details>
<summary>這張圖怎麼截的</summary>

這張圖是評估進行時，用 `scripts/media/record_page.py` 從共用 server 網路的 container 以 headless Chromium 截的（[做法](https://github.com/tc-huang/isaac-lab-notes/blob/main/docker/isaaclab-newton-cpu/README_zh_hant.md#錄製-gif)）；`REC_CLICKS` 關掉 Chromium 的 software WebGL 提示：

```sh
REC_WIDTH=1600 REC_HEIGHT=1100 REC_CLICKS="288,81" docker run --rm \
  --network container:<serve container> -e REC_WIDTH -e REC_HEIGHT -e REC_CLICKS \
  -v "$PWD/scripts/media:/scripts:ro" -v "$PWD/outputs/recordings:/out" \
  mcr.microsoft.com/playwright/python:v1.58.0-noble bash -c '
    pip install -q --target /tmp/pw --break-system-packages playwright==1.58.0
    PYTHONPATH=/tmp/pw python3 /scripts/record_page.py http://localhost:8080 /out 15 1'
```

再把 `outputs/recordings/still.png` 縮成 1200 px 寬的 WebP。

</details>

### 工具

| 用途                       | 指令                                                                                                                                                                               | 環境          |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| 重建場景資產               | `uv run scripts/mahjong/build_scene.py`，再 `uv run scripts/mahjong/check_scene.py`                                                                                                | uv（PEP 723） |
| 驗證支架不被手臂碰到       | `python -m mahjong_lab.scripts.check_camera_stand`，6 顆 CPU 約 17 分鐘；空隙小於 1 cm 時 exit 1；相機、墊子、手臂或規劃改了要重跑                                                 | Isaac Lab     |
| 驗證搆得到的半徑           | `python -m mahjong_lab.scripts.check_reach`；墊子或手臂改了，加 `--write assets/scenes/mahjong/reach.json` 重量                                                                    | Isaac Lab     |
| 驗收                       | `python -m mahjong_lab.scripts.smoke --envs 4`；PhysX 加 `--physics isaacsim_physx --device cuda:0`                                                                                | Isaac Lab     |
| Reach scripted policy 驗收 | `python -m mahjong_lab.scripts.run_reach --envs 4 --episodes 2`；PhysX 同上加參數。錄製前用同樣的 `--faces`、`--start-offset-deg`、`--perturb` 不渲染試跑，看結束方式和 `clear mm` | Isaac Lab     |
| 效能                       | `isaaclab benchmark runtime --task Mahjong-Reach17-SO101-v1 --device cpu physics=newton_mjwarp`                                                                                    | Isaac Lab     |
| 錄製資料集                 | `python -m mahjong_lab.scripts.record --faces twos --episodes 1000 --root dataset`，見[錄製](docs/recording_zh_hant.md)                                                            | Isaac Lab     |
| 驗證夾取搆得到的範圍       | `python -m mahjong_lab.scripts.check_grasp`；墊子、托盤、手臂或抓法改了，加 `--write assets/scenes/mahjong/grasp.json` 重量，`--stride` 調格點                                     | Isaac Lab     |
| 托盤 task 驗收             | `python -m mahjong_lab.scripts.run_tray --envs 4 --episodes 2`；Newton 上自動只判斷夾取（`--pick-only`），放牌的驗收要 PhysX（`--physics isaacsim_physx --device cuda:0`）         | Isaac Lab     |
| 驗證立牌點                 | `python -m mahjong_lab.scripts.check_stand_tile`；立牌點、墊子、手臂或立牌動作改了，加 `--write assets/scenes/mahjong/stand.json` 重量                                             | Isaac Lab     |
| 立牌 task 驗收             | `python -m mahjong_lab.scripts.run_stand --envs 4 --episodes 2`；PhysX 同上加參數                                                                                                  | Isaac Lab     |
| 驗證牌架的夾法             | `python -m mahjong_lab.scripts.check_rack`；牌架、立牌點、手臂或牌架的 policy 改了，加 `--write assets/scenes/mahjong/rack.json` 重量                                              | Isaac Lab     |
| 牌架 task 驗收             | `python -m mahjong_lab.scripts.run_rack --task rack --envs 4 --episodes 2`，StandRack 用 `--task stand_rack`；PhysX 同上加參數                                                     | Isaac Lab     |
| 評估 policy                | `python -m mahjong_lab.scripts.serve --task tray --faces red --lerobot-eval <pretrained_model> --n-episodes 100`，見[在模擬中評估](../../README_zh_hant.md#在模擬中評估)           | Isaac Lab     |
| 驗證評估用的 env           | `python -m mahjong_lab.scripts.replay_tray <record.py 錄的托盤 HDF5> --faces red`：在評估用的 env 重播錄下的回合，看它們能不能再成功一次                                           | Isaac Lab     |
| StandRack 評估依路線拆分   | `python -m mahjong_lab.scripts.eval_routes outputs/eval/NAME --faces twos`，寫出 `routes.csv`                                                                                      | Isaac Lab     |
| 模擬 DAgger                | `python -m mahjong_lab.scripts.dagger --faces twos --lerobot-eval <pretrained_model> ...`，托盤 task；參數見它的 docstring                                                         | Isaac Lab     |
| 擷取 front_cam 畫面        | `python -m mahjong_lab.scripts.capture_faces --num-tiles 17 --out outputs/faces/front_cam.npz`，給 `scripts/analysis/face_probe.py` 用                                                 | Isaac Lab     |
| 擷取同一場景給不同引擎比對 | `python -m mahjong_lab.scripts.capture_scene --task tray --faces twos --out outputs/scenes/tray_physx.npz`，每個引擎各跑一次，再用 `scripts/analysis/compare_renders.py` 比較          | Isaac Lab     |
| 用別的引擎重新渲染回合     | `python -m mahjong_lab.scripts.rerender scene.npz --out rerendered.npz`，輸入是 `src/data/export_scene.py` 匯出的檔案，見[錄製](docs/recording_zh_hant.md)                         | Isaac Lab     |
| 預覽整副牌                 | 在 host 執行 `scripts/mahjong/view_tiles.sh`，再打開 http://localhost:8080；見[麻將牌資產](../../assets/objects/mahjong/README_zh_hant.md#docker-newton-cpu-預覽)                  |

### Policy 選項

驗收的是一組 policy 選項。本機直接給 `run_*` 工具，在 vast.ai 上放進 `RECORD_ARGS`；`RECORD_ARGS` 和錄製 job 的寫法相同（用 `--task` 指定任務），所以驗收和錄製用的是同一組。各任務有哪些選項：

| 任務            | 本機的工具                         | `--perturb` | `--detour` | `--vary` | 起始靜止（`record.py` 的 `--skip-frames`） |
| --------------- | ---------------------------------- | ----------- | ---------- | -------- | --------------------------- |
| Reach           | `run_reach`                        | 有          | 無         | 無       | 有（`--start-still-steps`） |
| 托盤            | `run_tray`                         | 有          | 有         | 有       | 有（`--start-still-steps`） |
| 立牌            | `run_stand`                        | 無          | 有         | 有       | 有（`--start-still-steps`） |
| 牌架、StandRack | `run_rack --task rack\|stand_rack` | 無          | 有         | 有       | 有（`--start-still-steps`） |

腳本沒有的選項加了會報錯。每個任務都有 `--faces` 和 `--start-offset-deg`：

| 選項                 | 意思                         | 可以是                        |
| -------------------- | ---------------------------- | ----------------------------- |
| `--faces`            | 牌面集合                     | `twos`（七張）、`red`（一張） |
| `--start-offset-deg` | 手臂起始姿勢的偏移（度）     | 預設 0                        |
| `--perturb`          | 把手臂從懸停點推開再回來     | 不加就不推                    |
| `--detour`           | 有時偏離懸停點接近，再穿過它 | 不加就是直接接近              |
| `--vary`             | 每次夾取抽樣夾法、懸停和速度 | 不加就是固定值                |

`run_reach` 還要用 `--num-tiles` 給牌數：`twos` 是 7，`red` 是 1。

### 測試

純邏輯的測試在 uv 環境跑，需要 Isaac Lab 的會自動跳過；那些在 Docker 裡跑。場景會引用手臂的產生檔，這些檔案沒有放進 repo，要先建一次，做法見 [assets/robots/so_follower](../../assets/robots/so_follower/README_zh_hant.md)；沒建的話，約 75 個測試會因為找不到 `webcam_mount_wrist.usdc` 而失敗。在 CPU 上約要 12 分鐘。

```bash
uv run assets/robots/so_follower/fetch_so_arm.py
uv run assets/robots/so_follower/build_so_follower.py
```

```bash
uv run pytest tests/test_mahjong_*.py
docker run --rm -v "$PWD":/work:ro -w /work --entrypoint bash mahjong-newton-cpu -c '
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python --no-deps -e /work
  uv pip install -q --python /opt/IsaacLab/.venv/bin/python pytest
  /opt/IsaacLab/.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_mahjong_*.py'
```

需要 Isaac Lab 的測試預設用 Newton MuJoCo-Warp 和 CPU。在裝了 Isaac Sim、有 GPU 的環境換成 PhysX：`pytest tests/test_mahjong_*.py --physics isaacsim_physx --device cuda:0`；Kit 由 Isaac Lab 的 `launch_simulation` 視需要啟動，整個測試行程只啟動一次。`--physics ovphysx` 是不需要 Kit 的 PhysX，相機改用 OVRTX；要裝 Isaac Lab 的 `ov` extra，而且不能和 Kit 在同一個行程。

標成 `sim` 的測試會建 env 或規劃完整的回合，在 CPU image 上每個要 5 秒以上，沒加 `--run-sim` 時會跳過。不加時 CPU image 跑其餘的測試約 2 分鐘（2026-10-29 實測 129 秒），加上則全部約 23 分鐘。改動碰到 task、scripted policy 或 recorder 時加 `--run-sim`；改名這類不碰它們的改動，只跑預設即可。CPU image 只跑 `tests/test_mahjong_*.py`：其他測試檔需要 LeRobot 或 OpenCV，image 裡沒有。

## 範圍

| 項目                 | 決定                                                                                                                                                                                                                 |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task                 | Reach、放進托盤的[托盤 task](docs/tray_zh_hant.md)、[立牌 task](docs/stand_zh_hant.md)、立起來再放進牌架的[牌架 task](docs/rack_zh_hant.md)                                                                          |
| 模擬器               | 只用 Isaac Lab，物理引擎可選 PhysX（`physics=isaacsim_physx`，預設）、Newton MuJoCo-Warp（`physics=newton_mjwarp`），或 OvPhysX（`physics=ovphysx`，不需要 Kit 的 PhysX，相機用 OVRTX；Isaac Lab 標為 experimental） |
| Newton 原生版        | 不再維護；本機 CPU 改用 Isaac Lab 的 `newton_mjwarp`                                                                                                                                                                 |
| Isaac Lab            | 維持 `v3.0.0`（`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`）                                                                                                                                                          |
| 錄製                 | Isaac Lab 的 HDF5 轉成 LeRobot，Reach 每個 N 一個資料集，托盤、立牌與牌架 task 每個牌面組一個，見[錄製](docs/recording_zh_hant.md)                                                                                   |
| 評估                 | `scripts/serve.py` 經 WebSocket 交給 lerobot-eval                                                                                                                                                                    |
| Domain randomization | 只有托盤 task 的場景移動（`tasks/tray/variation.py`）                                                                                                                                                                |
| Reward               | 不做                                                                                                                                                                                                                 |

## 文件

| 文件                                                        | 內容                                                                                  |
| ----------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| [任務](tasks/README_zh_hant.md)                             | 各任務的定義、成功與失敗，以及場景的差異，以程式碼為準                                |
| [Reach task 與場景](docs/reach_zh_hant.md)                  | reach 任務定義的補充說明、牌名；燈箱、相機取景、牌的接觸參數                          |
| [Scripted policy 與 expert](docs/scripted_zh_hant.md)       | `scripted/` 的分層、policy 的兩種規劃方式、工具驅動的 expert，以及從哪裡開始讀        |
| [Reach 的 scripted policy](docs/scripted_policy_zh_hant.md) | 產生示範的規劃方式、懸停擾動（DART），以及伺服在重力下的下垂與前饋補償                |
| [托盤 task](docs/tray_zh_hant.md)                           | 夾取與放牌、斜夾、修正示範（detour）、模擬裡的 DAgger、驗收結果與限制                 |
| [立牌 task](docs/stand_zh_hant.md)                          | 立牌點、平放與重夾、翻起與放手、驗收結果與限制                                        |
| [牌架 task](docs/rack_zh_hant.md)                           | 7 槽牌架與它的位置、放好的判定、從立牌點開始的子 task、scripted policy 的設計         |
| [錄製](docs/recording_zh_hant.md)                           | HDF5 到 LeRobot 的錄製流程、公開資料集、GPU 記憶體與磁碟的實測                        |
| [程式架構與參數來源](docs/design_zh_hant.md)                | 設計原則、檔案結構、每個參數的出處、套用的 Isaac Lab 慣例、Python 環境                |
| [實作順序與驗收](docs/implementation_zh_hant.md)            | 前 53 個階段（到托盤的 detour）的實作與驗證、Newton 與 PhysX 上的驗收結果、待討論的事 |

用這個環境做的訓練與評估實驗，見 [experiments/mahjong](../../experiments/mahjong/README_zh_hant.md)。
