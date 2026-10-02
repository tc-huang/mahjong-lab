# hands-on-robot-learning

[English](README.md) | 繁體中文

**不只是 robot learning，而是和機器人一起學習。**

受 Andrej Karpathy 的 [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) 系列啟發，我想建立一個能自己動手嘗試、摸索各種技術和有趣想法的 playground，而不只是照著文件執行現成的指令。

## 運算資源

**本機**：日常開發都在一台 MacBook Pro（M5 Max、128 GB 記憶體）上，包括寫程式、建立 3D 資產、處理資料，以及操作 SO-100 手臂；只要 policy 沒有限定 CUDA，推論也能直接在本機執行。Mac 沒有 NVIDIA GPU，所以本機的模擬只用 CPU 跑；速度不快，但足以先驗證想法。

**雲端**：需要 NVIDIA GPU 的工作，例如高畫質渲染和模型訓練，才租用雲端 GPU。租用交給 SkyPilot 管理：只要寫好需要的 GPU、價格上限和閒置多久自動關機，它就會挑有貨又便宜的機器，用完自動刪除，不會因為忘了關機而一直計費，也不綁定單一雲端供應商。

## 機器人與設備

| 項目     | 內容                                                                                                                 |
| -------- | -------------------------------------------------------------------------------------------------------------------- |
| 機械手臂 | SO-100，leader 和 follower 各一支，都是 12 V 版本，伺服馬達保留減速齒輪。在 SO-101 推出之前就買了，所以用的是 SO-100 |
| 相機     | 夾爪上一台 Vinmooog 1080p webcam，燈箱裡一台 Logitech C920                                                           |
| 燈箱     | 用白色 PP 板自製、前方開口，頂部一支 Ulanzi 燈管                                                                     |
| 工作區   | A4 黑色泡棉墊，以及自己設計的托盤和牌架                                                                              |
| 3D 列印  | Bambu Lab A1，標準 PLA，印托盤、牌架和相機支架                                                                       |

## Repository 地圖

這個 repository 分成四個部分。它們之間會傳遞資料檔，但沒有共用任何 Python import，而且各自用自己的 interpreter 執行。

`src/` 同時是 policy 訓練和模擬環境的 import 根目錄。`src/env/` 裡每個環境一個套件：`pusht/` 是給訓練用的 Gymnasium 環境包裝，`lightbox/` 和 `mahjong/` 則是在這個 repository 裡建立、在 Isaac Lab 的 Python 裡執行的環境。
`assets/` 則依種類分成 `robots/`（手臂）、`objects/`（麻將牌、托盤、牌架、側面相機）、`scenes/`（燈箱）和 `media/`（README 裡的 GIF）。

| 部分         | 目錄                                                                                          | 從這裡開始                                                                                                                         | 執行環境                                                        |
| ------------ | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Policy 訓練  | `src/`、`conf/`、`tests/`                                                                     | `src/train.py`、`scripts/train_lerobot.sh`                                                                                         | 根目錄的 uv 專案，Python 3.12                                   |
| 麻將燈箱     | `src/env/lightbox/`、`src/env/mahjong/`、`assets/`、`scripts/`、`docker/isaaclab-newton-cpu/` | [src/env/lightbox](src/env/lightbox/README_zh_hant.md)、[assets/scenes/lightbox](assets/scenes/lightbox/README_zh_hant.md)         | 好幾種 interpreter，見下表                                      |
| 課程         | `courses/`                                                                                    | [sim-to-real-so-101](courses/sim-to-real-so-101/README_zh_hant.md)、[isaac-sim-basics](courses/isaac-sim-basics/README_zh_hant.md) | 各子專案自己的 `pyproject.toml` 或 container，見各自的 README   |
| 雲端基礎設施 | `skypilot/`、`docker/isaac-lab/`、`.github/workflows/`                                        | [在雲端 GPU 上測試](#用-skypilot-在雲端-gpu-上測試)、[skypilot](skypilot/README_zh_hant.md)                                        | 根目錄 uv 專案裡的 SkyPilot CLI；image 在 GitHub Actions 上建置 |

麻將燈箱的程式碼使用以下 interpreter：

| 程式碼                                                              | Interpreter                                                                                                                                                                                            |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/env/lightbox/`、`src/env/mahjong/`                             | Isaac Lab 的 venv，Python 3.12（Isaac Lab 要求 `>=3.12,<3.13`），以 `python -m env.<module>` 執行並設定 `PYTHONPATH=src`：在 CPU 上用下面的 Docker image，在雲端 GPU 上用 `skypilot/isaaclab/lab.yaml` |
| `scripts/` 裡有 PEP 723 header 的檔案，例如 `build_lightbox.py`     | `uv run scripts/<name>.py`，Python 3.13                                                                                                                                                                |
| 其他的 `scripts/*mahjong*.py`、`scripts/render_lightbox_blender.py` | Blender 內建的 Python，或用 `scripts/requirements-mahjong.txt` 建立的隔離 Python 3.13 環境；見 [assets/objects/mahjong](assets/objects/mahjong/README_zh_hant.md)                                      |
| `scripts/render_replay_isaac_sim.py`                                | Isaac Sim 的 `/isaac-sim/python.sh`，透過 `skypilot/render_replay.yaml` 執行                                                                                                                           |

## 用 Docker 在本機測試（CPU，Newton）

在只用 CPU 的 Isaac Lab Newton image 裡執行 repository 的程式碼；不需要 GPU，也不需要 Isaac Sim。細節見 [docker/isaaclab-newton-cpu](docker/isaaclab-newton-cpu/README_zh_hant.md)。所有指令都在 repository 根目錄執行。

```sh
docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu
```

在 image 裡執行 repository 的 script。repository 以唯讀方式掛載在 `/workspace`；把 script 路徑換成你自己的。這個範例會在 CPU 上執行一個 Warp kernel：

```sh
docker run --rm --cpus 2 --memory 4g \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python docker/isaaclab-newton-cpu/warp_cpu_check.py
```

如果 script 會提供 viser viewer，就開放 port，再打開 <http://localhost:8080>：

```sh
docker run --rm -it --cpus 2 --memory 4g -p 127.0.0.1:8080:8080 \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python path/to/your_script.py
```

注意事項：

- image 內建 Python 3.12，也就是 `pyproject.toml` 為了配合 Isaac Lab 釘住的版本，但套件和根目錄環境不同；測試結果只適用於 image 的 runtime。
- 第一次執行最多會花兩分鐘編譯 Warp kernel；`isaaclab-cpu-cache` volume 會把它們保留給之後使用。

## 用 SkyPilot 在雲端 GPU 上測試

會開在 RunPod 上，每小時上限 $1（PI0 為 $1.50）。task 裡也列了 vast.ai 的 GPU，但 Vast 無法搭配 SkyPilot 0.13 使用：這些候選會在建立任何機器之前失敗，接著 failover 到 RunPod。不要把 `vastai-sdk` 升級到 1.x，那個版本可能無視價格上限租到任意 GPU；詳見 [skypilot/isaac/README_zh_hant.md](skypilot/isaac/README_zh_hant.md)。叢集閒置後會自動關閉。所有指令都在 repository 根目錄執行。

SkyPilot 只需要設定一次：

```sh
uv sync
source .venv/bin/activate
sky check vast runpod
```

launch 前先在本機跑單元測試：

```sh
uv run pytest
```

### 訓練一個實驗

`EXP` 指定 `conf/experiment/<EXP>.yaml`。`.env` 裡必須定義 `WANDB_API_KEY`。見 [skypilot/README_zh_hant.md](skypilot/README_zh_hant.md) 和 [conf/experiment/README_zh_hant.md](conf/experiment/README_zh_hant.md)。

```sh
sky launch --secret-file .env --env EXP=E001-R001 -r skypilot/train.yaml
```

### 在 SO-101 dataset 上訓練 LeRobot ACT 或 PI0

`scripts/train_lerobot.sh` 會在本機的 LeRobot dataset `dataset/so101_pick_place_sim`（由 `src/data/sim_to_lerobot.py` 產生）上執行 `lerobot-train`。policy 名稱後面的 flag 會覆蓋 script 裡的預設值。checkpoint 會存到 `outputs/lerobot/<job name>/checkpoints/`。

```sh
scripts/train_lerobot.sh act
scripts/train_lerobot.sh act --steps=2 --batch_size=2 --num_workers=0  # smoke test
scripts/train_lerobot.sh pi0 --wandb.enable=true
```

本機執行時，只有加上 `--wandb.enable=true` 才會記錄到 wandb，這需要先執行一次 `uv run wandb login`。

PI0 會 fine-tune `lerobot/pi0_base`（下載 14 GB，Gemma 授權），並從需要申請存取的 `google/paligemma-3b-pt-224` 載入 tokenizer：請在 Hugging Face 上接受該授權，並設定 `HF_TOKEN`。預設設定需要 48 GB 的 GPU；用 24 GB 的 GPU 時，請加上 `--policy.train_expert_only=true` 或調低 `--batch_size`。

> [!NOTE]
> 目前只實際跑過 ACT，也就是上面那個兩步的 smoke test。PI0 的預設設定能通過 `lerobot-train` 的參數解析，但還沒真正訓練過，batch 32 能放進 48 GB 也只是估計。正式訓練前，請先跑一次 `--steps=500` 之類的短訓練。

從最後一個 checkpoint 接續訓練：

```sh
uv run lerobot-train --resume=true \
  --config_path=outputs/lerobot/<job name>/checkpoints/last/pretrained_model/train_config.json
```

在雲端 GPU 上，dataset 會透過 `file_mounts` 上傳，最後一個 checkpoint 會以 artifact `lerobot/<job name>` 上傳到 wandb。`.env` 裡必須定義 `WANDB_API_KEY`，PI0 另外需要 `HF_TOKEN`。額外的 flag 透過 `TRAIN_ARGS` 傳入。

```sh
sky launch --secret-file .env -r skypilot/train_act.yaml
sky launch --secret-file .env --env TRAIN_ARGS="--steps=10000" -r skypilot/train_pi0.yaml
```

叢集閒置後會自動關閉，所以 wandb artifact 是雲端 checkpoint 唯一的副本。用 run log 裡印出的 job name（也就是 wandb 的 run name）下載它，再像本機 checkpoint 一樣載入：

```sh
uv run wandb artifact get --root outputs/lerobot/<job name>/pretrained_model \
  <wandb entity>/lerobot/<job name>:latest
```

### 在 dev 叢集上執行自己的程式碼

`skypilot/dev.yaml` 會開一台 GPU 機器、同步 repository 並執行 `uv sync`，除此之外什麼都不跑。閒置 30 分鐘後會自動關閉；開著的 SSH session 算是有在使用。

```sh
sky launch -c dev skypilot/dev.yaml
sky exec dev -- uv run python path/to/your_script.py
```

每次 `sky exec` 都會先重新同步 working tree。同步永遠不會刪除遠端的檔案，所以過時的輸出要自己手動刪。其他常用指令：

```sh
ssh dev           # interactive shell; the code is in ~/sky_workdir
sky status        # list clusters
sky down dev      # tear down now
```

## LeRobot 與 Isaac Lab 的依賴衝突

LeRobot 和 Isaac Lab 不能裝在同一個 Python 環境：LeRobot 把 `torch` 和 `numpy` 限制在 Isaac Lab 所附版本以下。

| 套件    | LeRobot 0.6.1 的要求 | Isaac Lab venv（`c9f9e22`） |
| ------- | -------------------- | --------------------------- |
| `torch` | `>=2.7,<2.12.0`      | 2.12.0                      |
| `numpy` | `>=2.0.0,<2.3.0`     | 2.5.1                       |

要求取自 LeRobot 0.6.1 的套件 metadata，安裝的版本取自 CPU image `isaaclab3-newton-cpu:c9f9e22`。雲端 pod 安裝同一個 commit 的 Isaac Lab，但版本還沒在 pod 上確認。用 `--no-deps` 硬裝 LeRobot 也許跑得動，但這種組合沒有經過測試，出錯時看起來可能只像 policy 不好，很難察覺。

所以 repository 維持兩個環境，彼此不互相 import：

| 環境                                                     | 內容                         | 執行                                                         |
| -------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------ |
| Isaac Lab 的 venv（`/opt/IsaacLab/.venv`、`~/IsaacLab`） | Isaac Sim、Isaac Lab、Newton | `src/env/lightbox/`：任務、scripted policy、錄製             |
| 根目錄的 uv 專案（`.venv`）                              | LeRobot 和它的 PyTorch       | `src/data/`、`src/train.py`：把錄製轉成 LeRobot 資料集、訓練 |

兩邊透過檔案交換資料：Isaac Lab 輸出回合（`.npz` 或 HDF5），uv 專案負責轉換；這也是 `skypilot/isaaclab/lab.sh convert` 在 pod 上用 uv 專案、而不是 Isaac Lab venv 執行的原因。在 Isaac Lab 裡評估訓練好的 policy 需要兩邊同時執行：`env.lightbox.isaaclab.serve` 在 Isaac Lab 的 venv 把任務跑成 server，uv 專案的 `lerobot-eval` 透過 `src/env/remote/` 驅動它；tensor 以 safetensors 格式經 WebSocket 傳輸，不用 pickle，兩邊都不必依賴對方的套件。見[評估 LeRobot policy](src/env/lightbox/README_zh_hant.md#評估-lerobot-policy)。

## 麻將

讓 SO-101 在燈箱裡操作麻將牌：把牌放進托盤、立起來、排進牌架。同一組場景有兩套模擬，Newton 版直接用 Newton 跑 scripted policy，Isaac Lab 版把同樣的任務註冊成 gym task。指令與細節見 [src/env/lightbox](src/env/lightbox/README_zh_hant.md)。

### 模擬環境

| 環境      | 程式                         | 物理                                          | 執行在                                                         | 用途                                                          |
| --------- | ---------------------------- | --------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------- |
| Newton    | `src/env/lightbox/newton/`   | Newton 的 MuJoCo solver（CPU）                | 本機 Docker                                                    | scripted policy、Viser viewer、錄 LeRobot dataset             |
| Isaac Lab | `src/env/lightbox/isaaclab/` | PhysX，或 Newton MuJoCo-Warp（`physics=` 選） | 本機 Docker（Newton、CPU），或 SkyPilot 雲端 GPU（PhysX、RTX） | gym task、平行環境、在 Isaac Lab 跑 Newton 的 scripted policy |

兩邊共用 `assets/scenes/lightbox/` 的場景與 `lab/layout.json` 的配置，Isaac Lab 的 scripted runner 直接沿用 Newton 版的 policy。

### Task

由易到難排列，task ID 裡的 L 是等級。回合在成功判定通過或時間到時結束；目前還沒有 reward。

| 等級 | Isaac Lab task ID                | 目標                       | 場景                            | 時限 | 成功判定          | Newton scripted policy        |
| ---- | -------------------------------- | -------------------------- | ------------------------------- | ---- | ----------------- | ----------------------------- |
| L3a  | `Mahjong-L3a-TrayRound-SO101-v0` | 紅中放進圓形托盤，yaw 不限 | `scene.usda`，托盤 `round_5mm`  | 20 s | `tile_seated()`   | `pick_place --tray round_5mm` |
| L3b  | `Mahjong-L3b-TrayRect-SO101-v0`  | 紅中轉到對齊後放進牌形托盤 | `scene.usda`，托盤 `rect_5x3mm` | 20 s | `tile_seated()`   | `pick_place`                  |
| L4   | `Mahjong-L4-Stand-SO101-v0`      | 紅中立起來，字面朝向手臂   | `scene_stand.usda`              | 30 s | `tile_standing()` | `stand_tile`                  |
| L5   | `Mahjong-L5-RackOne-SO101-v0`    | 紅中立進牌架，靠著端擋     | `scene_rack_one.usda`           | 50 s | `tiles_in_rack()` | `rack --task rack_one`        |
| L6   | `Mahjong-L6-RackTwo-SO101-v0`    | 紅中、青發依序立進牌架     | `scene_rack.usda`               | 90 s | `tiles_in_rack()` | `rack`                        |

暫時擱置的 task 放在 `src/env/lightbox/isaaclab/shelved/`，要另外 import 才會註冊；它們需要辨識牌面：

| 等級 | Isaac Lab task ID              | 目標                         | 場景                  | 時限  | Newton scripted policy |
| ---- | ------------------------------ | ---------------------------- | --------------------- | ----- | ---------------------- |
| L7   | `Mahjong-L7-Pick-SO101-v0`     | 五張牌中只把二萬放進牌架     | `scene_pick.usda`     | 60 s  | `rack --task pick`     |
| L8   | `Mahjong-L8-Sequence-SO101-v0` | 一萬、二萬、三萬依序排進牌架 | `scene_sequence.usda` | 130 s | `rack --task sequence` |

Newton 另外有 `hand`：把紅中、青發並排立在墊子上（`scene_hand.usda`），沒有對應的 Isaac Lab task。

### 結果

同一套 scripted policy 跑在三種模擬上，都在 seed 0 下執行，手臂用 STS3215 伺服馬達模型。前兩種都透過 Newton 物理引擎，差別在底層的求解器：自寫模擬（`src/env/lightbox/newton/`）用 MuJoCo C，Isaac Lab 的 `newton_mjwarp` 用 MuJoCo-Warp，都在本機 CPU image 裡執行。第三種是 Isaac Lab 的 PhysX（`isaacsim_physx`），在 SkyPilot 租的 RunPod A40 上執行。表中是「成功回合數 / 總回合數」。

| 等級 | 自寫模擬（Newton + MuJoCo C） | Isaac Lab（Newton + MuJoCo-Warp） | Isaac Lab（PhysX） |
| ---- | ----------------------------- | --------------------------------- | ------------------ |
| L3a  | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| L3b  | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| L4   | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| L5   | 100/100                       | 0/4（4 回合全部失敗）             | 4/4                |
| L6   | 99/100                        | 0/4（4 回合全部失敗）             | 4/4                |

- 自寫模擬每個等級連續跑 100 回合（`scripts/benchmark_newton_levels.sh`），每回合的牌位置都隨機。
- Isaac Lab 開 4 個平行環境、每個環境跑 1 回合，所以是 4 回合。MuJoCo-Warp 每個等級的 4 回合都以同樣方式失敗：夾爪一碰到靜置在托盤或墊子上的牌，MuJoCo-Warp 就讓牌往下穿過去；多跑也不會改變結論。追查過程見[紀錄](src/env/lightbox/notes/2026-10-01-sts3215-and-mjwarp.md)。
- PhysX 於 2026-10-02 用 `skypilot/isaaclab/lab.sh gui -m env.lightbox.isaaclab.scripted --task <id> --num_envs 4 --viz kit` 執行。L4 的 4 回合牌面朝向都偏了 -6.3° 到 -6.9°，在 `tile_standing()` 容許的 20° 以內。原因是牌放開後以底邊為支點倒回直立時，PhysX 讓它繞垂直軸轉了約 6°，見[紀錄](src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) 3.12；L5、L6 的牌面朝向誤差都在 3° 以內。

各等級的一個回合，左邊是自寫模擬的 viser viewer，右邊是 Isaac Lab PhysX 的 Kit viewport（RTX 渲染）。兩邊用同一個相機位置，都轉成 560×316、10 fps 的 animated WebP，並以模擬時間計算加速倍率：L3a、L3b 為 1.75 倍，L4 為 5 倍，L5 為 6 倍，L6 為 10 倍。兩邊的牌位置各自隨機，不是同一個回合。

| 等級 | 自寫模擬（Newton + MuJoCo C）                                         | Isaac Lab（PhysX，RTX）                                                     |
| ---- | --------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| L3a  | ![L3a：紅中放進圓形托盤](assets/media/mahjong_l3a_tray_round.webp)    | ![L3a：紅中放進圓形托盤](assets/media/mahjong_l3a_tray_round_isaac.webp)    |
| L3b  | ![L3b：紅中轉正放進牌形托盤](assets/media/mahjong_l3b_tray_rect.webp) | ![L3b：紅中轉正放進牌形托盤](assets/media/mahjong_l3b_tray_rect_isaac.webp) |
| L4   | ![L4：紅中立起來](assets/media/mahjong_l4_stand.webp)                 | ![L4：紅中立起來](assets/media/mahjong_l4_stand_isaac.webp)                 |
| L5   | ![L5：紅中立進牌架](assets/media/mahjong_l5_rack_one.webp)            | ![L5：紅中立進牌架](assets/media/mahjong_l5_rack_one_isaac.webp)            |
| L6   | ![L6：紅中、青發依序立進牌架](assets/media/mahjong_l6_rack_two.webp)  | ![L6：紅中、青發依序立進牌架](assets/media/mahjong_l6_rack_two_isaac.webp)  |

- 自寫模擬用 `scripts/record_newton_view.sh <dir> 5 <秒數> <policy>` 錄製，5 是 viewer 的「Isaac Lab」視角，與 Kit viewport 的 `KIT_EYE`、`KIT_LOOKAT` 和 60° 水平視角相同。viewer 在本機 CPU 上只跑到實際時間的一半左右，所以轉檔時依面板上的模擬時間換算加速倍率。
- Isaac Lab 用 `scripted --num_envs 1 --viz kit --viewport_video_dir <dir>` 錄製（Isaac Lab 的 `VideoRecorder`），影片本身就是模擬時間。
- 兩邊都用 `scripts/to_webp.py` 轉檔。

### 資料集錄製

各等級在 Isaac Lab（PhysX、RTX 渲染）錄 60 個成功回合，轉成 LeRobot v3 資料集，存在 `dataset/mahjong_isaac/<名稱>/`（`dataset/` 不進 git）。於 2026-10-02 在 SkyPilot 租的 RunPod A40（48 GB VRAM、7.65 核 CPU）上執行：

```sh
skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
  --task <id> --num_envs <環境數> --episodes 60 --root dataset/mahjong_isaac/<名稱> \
  --example_hdf5 dataset/mahjong_isaac/examples/<名稱>.hdf5 --no-hdf5_compression
```

`record_dataset.py` 一批一批跑 `scripted.py --hdf5_file`，每批換一個 seed。每批用 Isaac Lab 的 recorder（`ActionStateRecorderManagerCfg`）錄成 HDF5，再由 `src/data/isaaclab_to_lerobot.py` 在 repository 的 uv 環境裡接到 LeRobot 資料集（30 fps，`side_cam`、`gripper_cam` 各 640×480），轉換與下一批錄製同時進行，轉完就刪掉 HDF5。每個等級另外保留 1 個回合的 HDF5（Isaac Lab 格式，gzip）當範例，放在 `dataset/mahjong_isaac/examples/`。

| 等級 | 環境數 | 批次 | 成功 / 錄製回合 | 總耗時   | 每批原始 HDF5         | LeRobot 資料集               | HDF5 範例 |
| ---- | ------ | ---- | --------------- | -------- | --------------------- | ---------------------------- | --------- |
| L3a  | 20、10 | 4    | 70/70           | 30.7 分  | 約 22 GB（20 個環境） | 120 MB（60 回合、14,672 幀） | 224 MB    |
| L3b  | 20、10 | 4    | 70/70           | 30.4 分  | 約 22 GB（20 個環境） | 117 MB（60 回合、14,672 幀） | 223 MB    |
| L4   | 8      | 8    | 64/64           | 68.4 分  | 約 19 GB              | 212 MB（60 回合、28,038 幀） | 375 MB    |
| L5   | 5      | 13   | 62/65           | 109.9 分 | 約 11 到 17 GB        | 358 MB（60 回合、42,846 幀） | 508 MB    |

- 總耗時是 `record_dataset.py` 從第一批開始到最後一批轉完的時間，不含開機與下載。20 個環境的一批約 7.5 分鐘：模擬約 390 秒，匯出約 25 秒，Kit 啟動約 25 秒。L4、L5 每批約 7 到 9 分鐘。
- L3a、L3b 原本以 50 回合為目標，錄了 3 批、每批 20 個環境，第 3 批多出的 10 個成功回合沒有轉進資料集；目標改成 60 回合後，再用 seed 3 補錄一批 10 個環境。成功數超過 60 的回合（L4 4 個、L5 2 個）也沒有轉進資料集。
- L5 的 3 個失敗回合不在資料集裡；失敗原因沒有追查。
- L6 這次沒有錄：它的回合最長，每個環境佔的 GPU 記憶體最多，只能開 3 個環境左右，估計要 4 小時以上。
- pod 從開機（含試跑）到刪除約 5 小時，A40 每小時 0.49 美元，合計約 2.5 美元。
- 環境數由 GPU 記憶體決定。recorder 把每一步的影像留在 GPU 上直到回合結束，每個環境每模擬 1 秒約多佔 0.125 GB；L3a 開 20 個環境時峰值 35.3 GB，GPU 使用率已達 97%，再多開也快不了多少。
- 每個環境每模擬 1 秒要花的實際時間：2 個環境 5.3 秒、4 個環境 3.3 秒、20 個環境 2.1 秒。
- 原始 HDF5 不壓縮（`--no-hdf5_compression`）：Isaac Lab 預設的 gzip 只用一個核心，約 70 MB/s，20 回合要 4 分鐘以上；不壓縮只要約 25 秒，檔案大約 5 倍，但轉完就刪。範例檔另外用 gzip 存。

### 相關檔案

| 類別               | 路徑                                                                               | 內容                                                                                            |
| ------------------ | ---------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| 麻將牌             | [`assets/objects/mahjong/`](assets/objects/mahjong/README_zh_hant.md)              | 42 種牌面與 144 張牌的 USD；場景用 `red_zhong.usdc` 和 `tiles/` 下的單張牌                      |
| 托盤               | `assets/objects/tray/`                                                             | 牌形（`rect_5x3mm`）和圓形（`round_5mm`）托盤的 STL 與 USD                                      |
| 牌架               | `assets/objects/rack/`                                                             | 麻將牌架的 STL 與 USD                                                                           |
| 場景               | [`assets/scenes/lightbox/`](assets/scenes/lightbox/README_zh_hant.md)              | 燈箱、泡棉墊，以及上表各任務的場景 USD                                                          |
| Isaac Lab 資產     | `assets/scenes/lightbox/lab/`                                                      | 靜態場景（`env_open`、`env_rack`）、手臂、牌、托盤的 wrapper，以及各任務的 `layout.json`        |
| 產生腳本           | [`scripts/`](scripts/README_zh_hant.md)                                            | `rebuild_mahjong.py`（牌）、`build_trays.py`、`build_rack.py`、`build_lightbox.py`              |
| Isaac Lab task     | `src/env/lightbox/isaaclab/`                                                       | `__init__.py` 註冊、`env_cfg.py` 環境設定、`terminations.py` 成功判定、`layout.py` 讀配置       |
| Isaac Lab 執行工具 | `src/env/lightbox/isaaclab/`                                                       | `scripted.py` 跑 scripted policy 並錄影、錄 dataset；`smoke.py`、`check_kinematics.py` 檢查場景 |
| Newton             | `src/env/lightbox/newton/`                                                         | `scene.py` 場景與 viewer、各 scripted policy、`record_*.py` 錄製                                |
| 資料轉換           | `src/data/sim_to_lerobot.py`                                                       | 把錄好的 npz 轉成 LeRobot dataset                                                               |
| 建置紀錄           | [`src/env/lightbox/notes/`](src/env/lightbox/notes/2026-10-01-isaaclab-bringup.md) | Isaac Lab 任務的建置過程、問題與解法                                                            |
