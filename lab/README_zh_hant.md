# Isaac Lab 麻將燈箱任務（`lab/`）

[English](README.md) | 繁體中文

`scene_rack`、`scene_pick`、`scene_sequence` 三個場景的 Isaac Lab 版本。同一套程式碼可以在本機 CPU（Docker，Newton）和雲端 GPU（SkyPilot，Isaac Sim）跑，物理和顯示方式都在指令上選。

詳細的建置過程、遇到的問題與解法、待研究題目：[`notes/2026-10-01-isaaclab-bringup.md`](notes/2026-10-01-isaaclab-bringup.md)。

## 任務

| Task id                     | 場景                  | 內容                         |
| --------------------------- | --------------------- | ---------------------------- |
| `Mahjong-Rack-SO101-v0`     | `scene_rack.usda`     | 紅中、青發依序立進架子       |
| `Mahjong-Pick-SO101-v0`     | `scene_pick.usda`     | 五張牌中只把二萬放進架子     |
| `Mahjong-Sequence-SO101-v0` | `scene_sequence.usda` | 一萬、二萬、三萬依序排進架子 |

- 資產和配置由 `scripts/build_lightbox.py` 產生到 `assets/lightbox/lab/`（`build_lab()`），不要手改。
- Action 是 6 個關節的絕對位置目標，順序是 `shoulder_pan` 到 `gripper`；控制 60 Hz、物理 240 Hz，和 `examples/` 的 Newton 範例相同。

## 選項

所有腳本都用 Isaac Lab 自己的 CLI：

| 選項         | 值                                                                                                                                  |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| `physics=`   | `isaacsim_physx`（預設，需要 Isaac Sim）、`newton_mjwarp`（kitless，本機 CPU 也能跑）                                               |
| `--viz`      | `none`、`viser`（網頁，port 8080）、`kit`（Isaac Sim GUI，要有顯示器，雲端用 VNC）、`newton_gl`（要有顯示器）；可以用逗號同時開多個 |
| `--device`   | `cpu`、`cuda:0`                                                                                                                     |
| `--num_envs` | 平行環境數                                                                                                                          |

## 腳本

| 腳本                                                   | 用途                                                                                                                                                                                                                                                                                                                                           |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `scripts/smoke.py`                                     | 手臂維持初始姿勢、牌自然靜置，檢查手臂漂移 < 2 mm、牌移動 < 1 mm；`--hold` 會持續播放給 viewer 看                                                                                                                                                                                                                                              |
| `scripts/check_kinematics.py`                          | 比對 Isaac Lab articulation 的 link 位姿和 policy 用的 IK model 的 FK                                                                                                                                                                                                                                                                          |
| `scripts/scripted_rack.py`                             | 在 Isaac Lab 裡跑 `examples/lightbox_rack.py` 的 scripted policy，所有環境同步推進，最後判定成敗。`--video_dir` 會錄下 `side_cam` 和 `gripper_cam` 的 RTX 影片（notes 3.11）；`--dataset_dir` 邊錄邊寫磁碟，每個環境輸出一個給 `src/data/sim_to_lerobot.py` 轉成 LeRobot dataset 的 npz（notes 4.4、4.7），另外寫 `timing.json` 記錄各階段耗時 |
| `tools/diag_drives.py`、`tools/diag_mass_and_drive.py` | 除錯用：查關節 drive、質量與質心、重力的影響                                                                                                                                                                                                                                                                                                   |

## 本機 CPU（Newton）

```sh
docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/lab -w /workspace isaaclab3-newton-cpu:develop \
  /opt/IsaacLab/.venv/bin/python lab/scripts/smoke.py --num_envs 4 --device cpu --viz none physics=newton_mjwarp
```

在瀏覽器看：加上 `-p 127.0.0.1:8080:8080`，並改用 `--viz viser --hold`，再打開 http://localhost:8080。

Image 由 `docker/isaaclab-newton-cpu/Dockerfile` 產生，Isaac Lab 是 `develop` 的 `c9f9e22`。

## 雲端（SkyPilot，RunPod，Isaac Sim）

在 repo 根目錄執行；`.env` 裡要有 `SKYPILOT_DOCKER_PASSWORD`（GitHub classic PAT，只勾 `read:packages`）。

```sh
ACCEPT_EULA=Y skypilot/isaaclab/lab.sh up          # 開機、安裝、跑 PhysX smoke test
skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Sequence-SO101-v0 --num_envs 4 --viz none
skypilot/isaaclab/lab.sh run lab/scripts/smoke.py --viz none physics=newton_mjwarp   # 同一台，改用 Newton
skypilot/isaaclab/lab.sh viser lab/scripts/smoke.py --num_envs 4 --hold             # 瀏覽器：http://localhost:8080
skypilot/isaaclab/lab.sh gui lab/scripts/smoke.py --num_envs 4 --viz kit --hold     # 在 VNC 顯示器上開 Isaac Sim GUI
skypilot/isaaclab/lab.sh vnc                                                        # 用 TigerVNC 看
skypilot/isaaclab/lab.sh down
```

### 錄 LeRobot dataset

```sh
skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Sequence-SO101-v0 \
  --num_envs 4 --viz none --dataset_dir dataset/isaac_raw/sequence      # PhysX + RTX 雙相機，30 fps
skypilot/isaaclab/lab.sh convert dataset/isaac_raw/sequence so101_sequence_isaac_rtx  # 在 pod 上轉換，拉回 dataset/
uv run lerobot-dataset-viz --repo-id local/so101_sequence_isaac_rtx \
  --root dataset/so101_sequence_isaac_rtx --episode-index 0             # 本機用 Rerun 看
```

- 原始 npz 每回合約 3.7 GB，只留在 pod 上；轉好的資料集 4 回合約 84 MB。
- `convert` 預設只收成功的回合，要包含失敗的回合就在最後加 `--include-failed`。
- 效率（A40，2026-10-01）：4 個環境約 21 回合 / 小時，16 個環境約 44 回合 / 小時（只算錄製）。RTX 相機讀回占大部分時間，詳見 notes 4.4 到 4.5；畫面真實感的檢查見 notes 4.6。

- `ACCEPT_EULA=Y` 代表接受 NVIDIA Isaac Sim 的授權條款。
- 主機的 driver 必須 ≥ 580.95.05（CUDA 13 的 PyTorch），太舊的話 setup 會立刻失敗，換一台再開。
- 閒置 20 分鐘會自動 `down`；VNC 或 Viser 的 SSH tunnel 開著時不算閒置。
- 只用 RunPod：SkyPilot 0.13 的 Vast 整合目前不能用（見 notes 5.2）。
