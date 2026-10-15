# hands-on-robot-learning

[English](README.md) | 繁體中文

**不只是 robot learning，而是和機器人一起學習。**

受 Andrej Karpathy 的 [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) 系列啟發，我想建立一個能自己動手嘗試、摸索各種技術和有趣想法的 playground，而不只是照著文件執行現成的指令。

目前大部分的工作是同一個專案：讓 SO-101 手臂在燈箱裡操作麻將牌。我在 Isaac Lab 裡建了模擬環境，用 scripted policy 錄示範資料，拿來訓練 ACT、SmolVLA 和 pi0.5，再把最好的 checkpoint 放到實體的 SO-100 上跑。

|                     ReachRandom：停在指定的牌上方                     |                    TrayRound：把紅中放進托盤                    |                    RackTwo：把兩張三元牌立進牌架                    |
| :-------------------------------------------------------------------: | :-------------------------------------------------------------: | :-----------------------------------------------------------------: |
| ![七張牌中停在二萬上方](assets/media/mahjong_reach_random_isaac.webp) | ![紅中放進圓形托盤](assets/media/mahjong_tray_round_isaac.webp) | ![紅中、青發依序立進牌架](assets/media/mahjong_rack_two_isaac.webp) |

<sub>第一版燈箱環境的 scripted 示範，Isaac Lab（PhysX、RTX 渲染）；TrayRound 以模擬時間的 1.75 倍、RackTwo 以 10 倍播放。學習的 policy 做到什麼程度，見 [experiments/mahjong](experiments/mahjong/README_zh_hant.md)。</sub>

## 目前的結果

- **Reach**：在模擬裡，pi0.5 在沒看過的擺法裡，從七張牌中停到指定的牌上方 60/84（71 %）；起始姿勢偏 5° 時仍然有效，兩份資料共同的牌面 69/90，沒加起始偏移前訓練的模型只有 19/90。
- **托盤**：在模擬裡，只有一張牌時，ACT 把牌放進每邊只剩約 3 mm 的凹槽 31/50（62 %）。要從七張相似的牌裡選一張時，pi0.5 加上修正示範後 22/84（26 %），最常見的失敗是夾錯牌（62 回合失敗中的 30 回合）。
- **實機**：第一次在 SO-100 上測試，找出失敗的原因在關節狀態而不在畫面：模型只有在完全等於模擬起始姿勢時才讀指令。從那個姿勢出發後，3 回合都去了對的牌；剩下的失敗是尖點撞到牌，因為實機的牌面相對於手臂比模擬高約 4 到 6 mm。
- **別人的 benchmark**：在 VLABench 的麻將任務上重跑官方 pi0.5，結果和 model card 的差異在抽樣誤差內。

這些數字和公開結果怎麼比、為什麼牌面是最難的部分，見 [experiments/mahjong](experiments/mahjong/README_zh_hant.md#和公開結果的對照)。

## 內容

| 部分          | 內容                                                                                                               | 位置                                                                                                                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 麻將模擬環境  | Isaac Lab 的 task：指出、夾放、立起指定的牌；補償伺服下垂的 scripted policy；公開的 LeRobot 資料集                 | [src/env/mahjong](src/env/mahjong/README_zh_hant.md)                                                                                                                                             |
| 麻將實驗      | 用這些示範訓練 ACT、SmolVLA、pi0.5 和 robomimic，在模擬與實機上評估，附上費用                                      | [experiments/mahjong](experiments/mahjong/README_zh_hant.md)                                                                                                                                     |
| VLABench 復現 | 用作者的流程評測官方 pi0.5 在 VLABench 麻將任務上的成功率                                                          | [experiments/vlabench](experiments/vlabench/README_zh_hant.md)                                                                                                                                   |
| 課程          | 用 SO-100、Mac 和雲端 GPU 從頭做完 NVIDIA 的 Sim-to-Real SO-101 課程；Isaac Sim 基礎；在 CPU 上跑 Isaac Lab how-to | [sim-to-real-so-101](courses/sim-to-real-so-101/README_zh_hant.md)、[isaac-sim-basics](courses/isaac-sim-basics/README_zh_hant.md)、[isaac-lab-howto](courses/isaac-lab-howto/README_zh_hant.md) |
| 雲端工具      | SkyPilot task；在社群主機上不帶帳號金鑰執行的 vast.ai 與 RunPod 啟動器；只用 CPU 的 Isaac Lab image                | [skypilot](skypilot/README_zh_hant.md)、[vast](vast/README_zh_hant.md)、[runpod](runpod/README_zh_hant.md)、[docker](docker/isaaclab-newton-cpu/README_zh_hant.md)                               |

## 機器人與設備

| 項目     | 內容                                                                                                                 |
| -------- | -------------------------------------------------------------------------------------------------------------------- |
| 機械手臂 | SO-100，leader 和 follower 各一支，都是 12 V 版本，伺服馬達保留減速齒輪。在 SO-101 推出之前就買了，所以用的是 SO-100 |
| 相機     | 夾爪上一台 Vinmooog 1080p webcam，燈箱裡一台 Logitech C920                                                           |
| 燈箱     | 用白色 PP 板自製、前方開口，頂部一支 Ulanzi 燈管                                                                     |
| 工作區   | A4 黑色泡棉墊，以及自己設計的托盤和牌架                                                                              |
| 3D 列印  | Bambu Lab A1，標準 PLA，印托盤、牌架和相機支架                                                                       |

## 運算資源

**本機**：日常開發都在一台 MacBook Pro（M5 Max、128 GB 記憶體）上，包括寫程式、建立 3D 資產、處理資料，以及操作 SO-100 手臂；只要 policy 沒有限定 CUDA，推論也能直接在本機執行。Mac 沒有 NVIDIA GPU，所以本機的模擬只用 CPU 跑；速度不快，但足以先驗證想法。

**雲端**：需要 NVIDIA GPU 的工作，例如高畫質渲染和模型訓練，才租用雲端 GPU。租用交給 SkyPilot 管理：只要寫好需要的 GPU、價格上限和閒置多久自動關機，它就會挑有貨又便宜的機器，用完自動刪除，不會因為忘了關機而一直計費，也不綁定單一雲端供應商。

## 目錄

| 路徑                                                    | 內容                                                                                                     |
| ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `src/env/mahjong/`                                      | v1 麻將 task、scripted policy 與錄製，給 Isaac Lab 用                                                    |
| `src/env/lightbox/`                                     | v0，第一版的燈箱環境（Newton 與 Isaac Lab），之後會移除                                                  |
| `src/env/remote/`、`src/data/`、`src/train.py`、`conf/` | LeRobot 這一側：經 WebSocket 評估、轉換資料集、訓練                                                      |
| `src/*_probe.py`、`src/reach_eval_summary.py`           | 訓練好的 policy 的離線檢查，以及評估結果的統計                                                           |
| `experiments/`                                          | 實驗紀錄：設定、結果、費用和遇到的問題                                                                   |
| `assets/`                                               | 手臂、牌、托盤、牌架與場景的 USD 和 STL；上游的手臂模型由腳本下載，不放進 repo                           |
| `scripts/`                                              | 資產建置、實機校正與 rollout、訓練的包裝腳本，見 [scripts](scripts/README_zh_hant.md)                    |
| `courses/`                                              | 課程，各自有自己的環境                                                                                   |
| `skypilot/`、`vast/`、`runpod/`、`docker/`              | 雲端 GPU 與 container image                                                                              |
| `tests/`                                                | pytest；需要 Isaac Lab 的測試在沒有 Isaac Lab 的環境會自動跳過                                           |
| `third_party/`                                          | LeRobot 外掛 [lerobot-policy-robomimic](https://github.com/tc-huang/lerobot-policy-robomimic)，submodule |

## 開始使用

```sh
git clone --recurse-submodules https://github.com/tc-huang/hands-on-robot-learning.git
cd hands-on-robot-learning
uv sync
uv run pytest
```

模擬在 Isaac Lab 自己的環境裡執行。沒有 NVIDIA GPU 時，建置只用 CPU 的 image 並跑 smoke test，見 [docker/isaaclab-newton-cpu](docker/isaaclab-newton-cpu/README_zh_hant.md)：

```sh
docker build -t isaaclab3-newton-cpu:c9f9e22 docker/isaaclab-newton-cpu
docker run --rm isaaclab3-newton-cpu:c9f9e22
```

雲端 GPU 的設定見 [skypilot](skypilot/README_zh_hant.md#一次性設定)。除非另外註明，repository 裡的指令都在根目錄執行。

## LeRobot 與 Isaac Lab 的依賴衝突

LeRobot 和 Isaac Lab 不能裝在同一個 Python 環境：LeRobot 把 `torch` 和 `numpy` 限制在 Isaac Lab 所附版本以下。

| 套件    | LeRobot 0.6.1 的要求 | Isaac Lab 的 uv 專案（`c9f9e22`） |
| ------- | -------------------- | --------------------------------- |
| `torch` | `>=2.7,<2.12.0`      | 2.12.0                            |
| `numpy` | `>=2.0.0,<2.3.0`     | 2.5.1                             |

用 `--no-deps` 硬裝 LeRobot 也許跑得動，但這種組合沒有經過測試，出錯時看起來可能只像 policy 不好。所以 repository 維持兩個 uv 環境，彼此不互相 import：Isaac Lab 的環境跑 task、scripted policy 與錄製，根目錄的專案負責轉換 LeRobot 資料集與訓練。兩邊透過檔案交換資料（錄下的回合存成 HDF5）；評估時，task 在 Isaac Lab 的環境裡當成 server，根目錄專案的 `lerobot-eval` 透過 `src/env/remote/` 驅動它，tensor 以 safetensors 格式經 WebSocket 傳輸。

## 授權

- 程式碼採用 [Apache License 2.0](LICENSE)。
- 麻將牌面圖案改作自 Cangjie6 以 CC BY-SA 4.0 授權的 [Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)，改作的圖案與由它衍生的檔案同樣採用 CC BY-SA 4.0，見 [ARTWORK_NOTICE.md](assets/objects/mahjong/ARTWORK_NOTICE.md)。Hugging Face Hub 上的資料集含有渲染出的牌面，也採用 CC BY-SA 4.0。
- SO-100 與 SO-101 的模型來自 TheRobotStudio 的 SO-ARM100 與 newton-assets（Apache-2.0），由 `assets/robots/so_follower/fetch_so_arm.py` 下載，這個 repository 不重新散布。
- 執行 Isaac Sim 需要接受 NVIDIA 的授權（`ACCEPT_EULA=Y`）。
