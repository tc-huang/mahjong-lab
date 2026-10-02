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

## 開發

| 方式                  | 模擬與渲染                          | 硬體       | 適合                               |
| --------------------- | ----------------------------------- | ---------- | ---------------------------------- |
| Docker（CPU、Newton） | Newton，不含 Isaac Sim              | 本機 Mac   | 寫任務、除錯、先驗證想法           |
| SkyPilot + Isaac Lab  | PhysX 或 Newton，Isaac Sim RTX 渲染 | RunPod GPU | 跑同一份任務的 GPU 版、錄 RTX 相機 |

本機與雲端的 Isaac Lab 都釘在 `develop` 的 `c9f9e22`，`src/env/` 的任務不用改就能在兩邊執行。除非另外註明，指令都在 repository 根目錄執行。

### 本機：Docker（CPU、Newton）

建置 image 並跑 smoke test：

```sh
docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu
docker run --rm isaaclab3-newton-cpu:c9f9e22
```

在 image 裡執行 Python；把最後一行換成要跑的程式：

```sh
docker run --rm -it --cpus 2 --memory 4g -p 127.0.0.1:8080:8080 \
  -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/src -w /workspace isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -c 'print("hello world")'
```

- `--cpus 2 --memory 4g`：資源上限。Newton 在 CPU 上的模擬大致只用一個核心，4 個環境的麻將任務實測峰值約 0.6 GB；大量環境的 RL 訓練再調高。
- `-p 127.0.0.1:8080:8080`：viser viewer 的 port，只開給本機，用 <http://localhost:8080> 觀看。
- `-v "$PWD:/workspace:ro"`、`-e PYTHONPATH=/workspace/src`：repository 唯讀掛載，`src/` 下的 `env.*` 模組可以直接 import。
- `-v isaaclab-cpu-cache:/root/.cache`：保留編譯好的 Warp kernel。第一次執行最多花兩分鐘編譯，之後就快了。

在前景執行時按 Ctrl+C 停止，`--rm` 會在停止後刪除 container。在背景還開著的 container，或 port 8080 已被佔用時，先找出 container 再停掉：

```sh
docker ps --filter publish=8080
docker stop <container name>
```

細節見 [docker/isaaclab-newton-cpu](docker/isaaclab-newton-cpu/README_zh_hant.md)。

### 雲端：SkyPilot

一次性設定：

```sh
uv sync
source .venv/bin/activate
sky check runpod
brew install --cask tigervnc-viewer
```

在 `.env`（已被 git 忽略）放拉取 private image 用的 GHCR 唯讀 token。`--secret-file` 會把 `.env` 的每個 key 都送到 pod，只放需要的：

```sh
SKYPILOT_DOCKER_PASSWORD=<classic PAT, read:packages only>
```

注意事項：

- 只用 RunPod：Vast 無法搭配 SkyPilot 0.13 使用，見 [skypilot/isaac](skypilot/isaac/README_zh_hant.md#限制)。
- `ACCEPT_EULA=Y` 表示接受 NVIDIA Isaac Sim 授權，沒設定時 setup 會直接失敗。
- 叢集閒置後自動刪除，上面的檔案也一起消失；開著的 SSH 連線（包含 VNC tunnel）算是使用中。
- SkyPilot 會把 secret 以明文寫進 pod 上的 setup script（`/tmp/sky_setup_*`），不要把這個檔案印出來或分享出去。

#### Isaac Lab

開機，安裝 `c9f9e22` 的 Isaac Lab 與 Isaac Sim。`CMD=-V` 讓 launch 只印出 Python 版本，不跑 `lab.yaml` 預設的 `CMD`：

```sh
sky launch -c isaaclab --secret-file .env --env ACCEPT_EULA=Y --env CMD=-V skypilot/isaaclab/lab.yaml
```

在 pod 上用 Isaac Lab 的 uv 專案執行 Python。整段指令要加引號；python 要寫絕對路徑，`~` 會在本機就被展開：

```sh
sky exec isaaclab "/root/IsaacLab/.venv/bin/python -c 'print(\"hello world\")'"
```

這種寫法不會同步 working tree。要跑 repository 裡的程式，改用 yaml，`sky exec` 會先同步，再在 repository 根目錄以 `PYTHONPATH=src` 執行 `python $CMD`；把路徑換成你的 script：

``sh
sky exec isaaclab --secret-file .env --env ACCEPT_EULA=Y skypilot/isaaclab/lab.yaml \
 --env "CMD=path/to/your_script.py"

````

連線進去；repository 在 `~/sky_workdir`，Isaac Lab 在 `~/IsaacLab`：

```sh
ssh isaaclab
````

停止。`sky launch` 和 `sky exec` 按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行：

```sh
sky queue isaaclab      # list jobs
sky cancel isaaclab -a  # cancel all jobs, keep the pod
sky down isaaclab       # delete the pod and stop billing
sky status              # confirm nothing is left running
```

沒有 job 也沒有 SSH 連線 20 分鐘後，pod 會自動刪除。viser、Isaac Sim GUI 和錄資料見 [src/env/lightbox](src/env/lightbox/README_zh_hant.md) 與 [VNC 畫面](#vnc-畫面)。

#### VNC 畫面

RunPod 不支援 UDP，Isaac Sim 的 WebRTC 串流不能用，所以改用只聽 localhost 的 VNC，透過 SSH tunnel 連線，不對外開 port。

`lab.yaml` 的 setup 已在 pod 上開好顯示器 `:1`，並產生隨機的 VNC 密碼。以下都在 Mac 上執行，不用登入 pod，也不用輸入密碼。

帶 `DISPLAY=:1` 執行，Isaac Sim 視窗就會開在 VNC 顯示器上：

```sh
sky exec isaaclab --secret-file .env --env ACCEPT_EULA=Y --env DISPLAY=:1 skypilot/isaaclab/lab.yaml \
  --env "CMD=path/to/your_script.py --viz kit"
```

`skypilot/isaaclab/lab.sh gui <python 參數>` 是同一件事的簡寫。Kit 視窗會以顯示器的大小啟動。pod 上第一次啟動 Kit 要先編譯 shader，約 3 到 4 分鐘後畫面才會出現，之後約 20 秒。按 Ctrl+C 只會停止顯示 log，job 仍在 pod 上執行。

開背景 tunnel，取回密碼檔交給 TigerVNC。Tight 加 JPEG 編碼比 macOS 內建的螢幕共享省頻寬許多；仍然卡頓時把 `-QualityLevel` 降到 3：

```sh
ssh -fN -o ExitOnForwardFailure=yes -L 127.0.0.1:5901:localhost:5901 isaaclab
passwd_file=$(mktemp) && ssh isaaclab cat .vnc/passwd >"$passwd_file"
/Applications/TigerVNC.app/Contents/MacOS/vncviewer -AutoSelect=0 -PreferredEncoding=Tight \
  -QualityLevel=5 -CompressLevel=6 -RemoteResize=0 -passwd "$passwd_file" localhost:5901
rm -f "$passwd_file"
```

用完關掉 tunnel；tunnel 開著時 pod 不會自動刪除：

```sh
pkill -f 'ssh -fN .*5901:localhost:5901'
```

## LeRobot 與 Isaac Lab 的依賴衝突

LeRobot 和 Isaac Lab 不能裝在同一個 Python 環境：LeRobot 把 `torch` 和 `numpy` 限制在 Isaac Lab 所附版本以下。

| 套件    | LeRobot 0.6.1 的要求 | Isaac Lab 的 uv 專案（`c9f9e22`） |
| ------- | -------------------- | --------------------------------- |
| `torch` | `>=2.7,<2.12.0`      | 2.12.0                            |
| `numpy` | `>=2.0.0,<2.3.0`     | 2.5.1                             |

要求取自 LeRobot 0.6.1 的套件 metadata，安裝的版本取自 CPU image `isaaclab3-newton-cpu:c9f9e22`。雲端 pod 安裝同一個 commit 的 Isaac Lab，但版本還沒在 pod 上確認。用 `--no-deps` 硬裝 LeRobot 也許跑得動，但這種組合沒有經過測試，出錯時看起來可能只像 policy 不好，很難察覺。

所以 repository 維持兩個環境，彼此不互相 import。兩個都是 uv 專案，各有自己的 `pyproject.toml` 和 lock：Isaac Lab 的由 Isaac Lab 的原始碼定義，在 Docker image 和 pod 上用 `uv sync` 建立；repository 的就是根目錄這個。

| 環境                                                              | 內容                         | 執行                                                         |
| ----------------------------------------------------------------- | ---------------------------- | ------------------------------------------------------------ |
| Isaac Lab 的 uv 專案（`/opt/IsaacLab/.venv`、`~/IsaacLab/.venv`） | Isaac Sim、Isaac Lab、Newton | `src/env/lightbox/`：任務、scripted policy、錄製             |
| repository 的 uv 專案（`.venv`）                                  | LeRobot 和它的 PyTorch       | `src/data/`、`src/train.py`：把錄製轉成 LeRobot 資料集、訓練 |

兩邊透過檔案交換資料：Isaac Lab 輸出回合（`.npz` 或 HDF5），repository 的 uv 專案負責轉換；這也是 `skypilot/isaaclab/lab.sh convert` 在 pod 上用 repository 的 uv 專案、而不是 Isaac Lab 的 uv 專案執行的原因。在 Isaac Lab 裡評估訓練好的 policy 需要兩邊同時執行：`env.lightbox.isaaclab.serve` 在 Isaac Lab 的 uv 專案把任務跑成 server，repository 的 uv 專案裡的 `lerobot-eval` 透過 `src/env/remote/` 驅動它；tensor 以 safetensors 格式經 WebSocket 傳輸，不用 pickle，兩邊都不必依賴對方的套件。見[評估 LeRobot policy](src/env/lightbox/README_zh_hant.md#評估-lerobot-policy)。

## 麻將

讓 SO-101 在燈箱裡操作麻將牌：把牌放進托盤、立起來、排進牌架。托盤、立牌、牌架這 5 個 task 的 scripted policy 在自寫的 Newton 模擬和 Isaac Lab PhysX 上成功率都在 99% 以上，其中 TrayRound、TrayRect、Stand、RackOne 已錄成 LeRobot 資料集，TrayRound 訓練了 ACT，在 Isaac Lab 評估 50 回合成功 5 回合（10 %）。

![RackTwo：紅中、青發依序立進牌架（Isaac Lab PhysX，RTX）](assets/media/mahjong_rack_two_isaac.webp)

資料蒐集、訓練、模擬評估與實機的流程見 [experiments/mahjong](experiments/mahjong/README_zh_hant.md)。

## Isaac Lab 3.0 How-to

依 Isaac Lab how-to 指南的分類，列出每一篇在本機 Docker（CPU、Newton）的執行指令，不能執行的寫明原因。見 [courses/isaac-lab-howto](courses/isaac-lab-howto/README_zh_hant.md)。

## Sim to Real SO-101

把 NVIDIA 的 Sim-to-Real SO-101 課程改寫成用 SO-100、Mac 和雲端 GPU 從頭做到尾的版本。見 [courses/sim-to-real-so-101](courses/sim-to-real-so-101/README_zh_hant.md)。

## Isaac Sim

Isaac Sim 6.1 的官方教學，以及 SO-100 的模擬資產與系統識別（SysID）。見 [courses/isaac-sim-basics](courses/isaac-sim-basics/README_zh_hant.md)。
