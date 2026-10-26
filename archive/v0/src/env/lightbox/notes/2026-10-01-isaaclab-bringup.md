# 2026-09-30 到 10-01：把麻將燈箱場景接上 Isaac Lab（Isaac Sim PhysX / Newton）

> 路徑說明：這份紀錄保留當時的路徑。之後 `lab/mahjong_lab/` 搬到 `src/env/lightbox/isaaclab/`，`lab/scripts/` 和 `lab/tools/` 的程式也併入同一個套件（改以 `python -m env.lightbox.isaaclab.<module>` 執行），`examples/lightbox_*.py` 則搬到 `src/env/lightbox/newton/`；對照見 [README](../README_zh_hant.md)。

這份紀錄把這兩天遇到的問題、怎麼查出原因、怎麼解決，以及還沒解決、之後要研究的題目都寫下來。
目標是：同一套 `lab/` 程式碼，在本機 CPU（Docker、Newton）和雲端 GPU（SkyPilot、RunPod、Isaac Sim）都能跑，物理可選 PhysX 或 Newton，顯示方式也能切換。

## 0. 結果總覽

| 環境                                      | 物理                              | pick（撿二萬進架子） | sequence（一二三萬依序） | 備註                  |
| ----------------------------------------- | --------------------------------- | -------------------- | ------------------------ | --------------------- |
| Newton 範例（`examples/`，本機 CPU）      | MuJoCo C（`use_mujoco_cpu=True`） | 49/50（98%）         | 46/50（92%）             | 基準線，60 Hz 控制    |
| Newton 範例，30 Hz 控制（錄 dataset 用）  | MuJoCo C                          | 10/10                | 7/10                     | 見 4.3                |
| Isaac Lab，本機 CPU                       | Newton MuJoCo-Warp                | 1/2                  | 未測                     | 牌會陷進墊子，見 3.10 |
| **Isaac Lab，雲端 A40**                   | **PhysX**                         | **4/4**              | **4/4**                  | 間隙 0.0 到 1.8 mm    |
| Isaac Lab，雲端 A40，RTX 雙相機錄 dataset | PhysX                             | 未測                 | 4/4（seed 0）            | 見 4.4                |

Isaac Lab 的 scripted policy 就是 `examples/` 裡那一份（`RackPolicy`），沒有改寫也沒有分岔；見 2.3。

## 1. 最後的架構

```
scripts/lightbox/build_lightbox.py   唯一的資料來源；另外輸出 assets/lightbox/lab/：
  lab/env_rack.usda          靜態場景（燈箱、墊子、架子、C920），停用 PhysicsScene / SO101 / Tiles，加上 PadCollider
  lab/so101.usda             手臂：金色 PLA、停用 MjcActuator 與固定 joint
  lab/tile_<name>.usda       每張牌，collision 設成 boundingCube
  lab/layout.json            各任務的手臂位姿、牌位姿、任務規格，以及兩台相機的規格（不需 pxr 就能讀）
lab/mahjong_lab/            Isaac Lab 任務（Mahjong-{Rack,Pick,Sequence}-SO101-v0）
  env_cfg.py                 場景、PD actuator、physics preset（isaacsim_physx / newton_mjwarp）
  layout.py                  讀 layout.json
  kinematics.py              用 Newton 從手臂 USD 建 IK 用的 MuJoCo model
lab/scripts/                smoke.py、check_kinematics.py、scripted_rack.py
lab/tools/                  除錯用：diag_drives.py、diag_mass_and_drive.py
cloud/skypilot/isaaclab/          lab.yaml（雲端 task）、lab.sh（up/run/viser/gui/vnc/pull/down；gui 共用 skypilot/isaac/gui.sh）
```

Isaac Lab 版本：本機 CPU image 與雲端都釘在 **`c9f9e22c613c3646ba538352de46cbd170560770`**（`develop`，2026-09-27）。雲端多裝 `--extra isaacsim`（Isaac Sim 6.1.0.0，Kit、PhysX、RTX）。

## 2. 設計決定

### 2.1 本機與雲端釘同一個 Isaac Lab commit

- **原因**：本機 image 是 `develop`，雲端私有 image 內建的是 `3.0.0-rc1`，API 已經分岔，例如 `PhysxArticulationCfg` 對 `PhysxArticulationRootPropertiesCfg`、`PhysxRigidBodyCfg` 對 `PhysxRigidBodyPropertiesCfg`。
- **做法**：Isaac Lab `develop` 的 `pyproject.toml` 有 `isaacsim = ["isaacsim[all,extscache]==6.1.0.0"]` 這個 extra，所以雲端只要 clone 同一個 commit，再 `uv sync --extra isaacsim --extra viser`。私有 image 只用來取得 root、`NVIDIA_DRIVER_CAPABILITIES=all` 和 Kit 需要的系統函式庫，**不用它內建的 Isaac Lab**。
- **實測**：在 A40 上，`uv sync` 加上 Isaac Sim 6.1 的安裝大約 5 分鐘（從 SkyPilot 的時間軸粗估，沒有精確計時），比預期快很多。

### 2.2 手臂 IK 用 Newton 從同一個 USD 建 model，不用 Menagerie MJCF

- Newton 範例的 `Kinematics` 用的是 `Sim(stage).solver.mj_model`，也就是 Newton 從 USD 建出來的 MuJoCo model。沿用同一個建法，`GRASP_POINT`、夾爪面等常數就能原封不動地用。
- `lab/scripts/check_kinematics.py` 比對 Isaac Lab articulation 的 link 位姿和這個 model 的 FK：
  - Newton 後端：最大誤差 0.0001 mm、0.040°，PASS。
  - **PhysX 後端：最大誤差 0.0003 mm、0.064°，被判 FAIL**，但只是因為門檻 1e-3 rad（0.057°）太緊。這個量級是 float32 的數值誤差，運動學是一致的。**待決定**：門檻要不要放寬到 2e-3 rad。

### 2.3 Scripted policy 不重構，Isaac Lab runner 直接 import `examples/`

- `lab/scripts/scripted_rack.py` 在 Kit 啟動後，import `examples/lightbox_rack.py` 的 `RackEpisode` 和 `RackPolicy`，只拿它們來做運動學、隨機擺牌、架子幾何和判定成敗。Newton 的 `Sim` 只用來建 model，從不推進。
- Isaac Lab 的世界座標減掉 env 原點，就是 scene 座標，policy 就是在這個座標系下運作。四元數兩邊都是 xyzw；控制頻率 60 Hz（物理 240 Hz，decimation 4），和範例相同。
- 好處：`examples/` 底下的 Newton CPU 流程一行都沒改，policy 只有一份。

### 2.4 手臂 PD 參數由 `MjcActuator` 換算

| 項目         | MuJoCo（Menagerie STS3215）            | Isaac Lab `ImplicitActuatorCfg`                                 |
| ------------ | -------------------------------------- | --------------------------------------------------------------- |
| kp           | gainPrm 998.22                         | stiffness 998.22                                                |
| kd           | biasPrm kv 2.731，加上關節被動阻尼 0.6 | damping 3.331                                                   |
| armature     | 0.028                                  | 0.028                                                           |
| 力矩上限     | forcerange ±2.94 N·m                   | joint_effort_limit 2.94                                         |
| frictionloss | 0.052 N·m                              | **沒有對應**：Isaac Lab 的 joint friction 是 PhysX 的無單位係數 |

## 3. Isaac Lab 相關的問題（依發現順序）

### 3.1 `develop` 的 manager 不接受 `None` 設定

- **症狀**：`gym.make` 時 `AttributeError: 'NoneType' object has no attribute '__dict__'`（`manager_base._resolve_terms_callback`）。
- **原因**：照 workshop 的寫法設了 `rewards = None`、`terminations = None`、`events = None`；`develop` 版會為它們建 manager，就崩潰了。
- **解法**：rewards 和 terminations 給空的 `@configclass NoTermsCfg`，events 用 Isaac Lab 的預設值。

### 3.2 `NewtonCfg` 的 `collision_cfg` 和 MuJoCo contacts 不能同時用

- **症狀**：`ValueError: collision_cfg cannot be set when solver_cfg.use_mujoco_contacts=True`。
- **解法**：拿掉 `NewtonCollisionPipelineCfg`，使用 MuJoCo 自己的接觸偵測，和 Newton 範例相同。

### 3.3 `InteractiveScene` 不能直接迭代

- **症狀**：`KeyError: "Scene entity with key '0' not found"`。
- **原因**：我照 ruff SIM118 的建議，把 `scene.keys()` 改成 `for name in scene`；但 `InteractiveScene` 沒有 `__iter__`，Python 就退回用 `__getitem__(0)`。
- **解法**：保留 `scene.keys()`，加上 `# noqa: SIM118` 和說明。

### 3.4 `ls_iterations=15` 讓 MuJoCo-Warp 慢到不能用

- **症狀**：Viser viewer 10 分鐘跑不完 120 步；log 印了 2.7 萬行 `linesearch iterations limit reached - please increase ls_iterations to 15`。
- **原因**：這個警告印的是**目前的上限**，不是建議值。15 是我照抄課程的 Newton 設定，預設其實是 50。line search 幾乎每一步都用完次數，每次還印一行。
- **解法**：用預設的 50。4 個環境每個控制步 17 ms，警告 0 次。
- **附帶**：試過讓 Isaac Lab 用 MuJoCo C 版本（`use_mujoco_cpu=True`）。多環境時不支援（`separate_worlds=False is only supported for single-world models`），單一環境時 Isaac Lab 直接 `NotImplementedError`（`get_max_contact_count`）。**Isaac Lab 的 Newton 後端只能用 MuJoCo-Warp。**

### 3.5 背景 container 的輸出看起來「卡住」

- **症狀**：`docker run -d` 加上 `--hold` 時，`docker logs` 一直看不到 `[smoke] PASS`，看起來像卡住。
- **原因**：stdout 不是 TTY，Python 用區塊緩衝，而 `--hold` 的迴圈不會結束，輸出就一直沒 flush。其實 4 個環境加 Viser 每步只要 37 ms。
- **解法**：`sys.stdout.reconfigure(line_buffering=True)`。

### 3.6 手臂 USD 的固定 joint

- **原因**：`so101_vinmooog.usda` 有一個把 base 固定到世界座標的 `PhysicsFixedJoint`，錨點是依手臂放在原點時寫的。Isaac Lab 會把手臂搬到每個 env 各自的位置。
- **解法**：`lab/so101.usda` 停用它，改用 spawn 的 `fix_root_link=True`。PhysX 上實測 base 漂移 0。

### 3.7 PhysX 的 `pxr` 衝突（Kit 啟動前就 import 了 pip 的 usd-core）

- **症狀**：Kit 的 extension 一堆起不來，例如 `No to_python (by-value) converter found for C++ type: pxrInternal_v0_25_11__...::UsdTimeCode`、`omni.physx` 載入失敗。
- **原因**：Isaac Lab 會在**Kit 啟動前**建立 env cfg，而我的 `layout.py` 在 cfg 的 `__post_init__` 裡 `from pxr import ...` 去讀 scene USD，結果載入了 venv 裡 pip 版的 usd-core 25.11，和 Kit 內建的 USD 撞在一起。本機是 kitless，所以一直沒發現。`check_kinematics.py` 在啟動前就建 Newton model（Newton 的 `add_usd` 也會 import pxr），同樣中招。
- **解法**：
  1. `build_lightbox.py` 的 `write_lab_layout()` 在 build 時把配置寫成 `assets/lightbox/lab/layout.json`，`layout.py` 只讀 JSON。
  2. 所有會 import pxr 的東西（Newton 建 model、`examples/` 的模組）都移到 `launch_simulation` **之後**才 import。
- **規則**：`lab/mahjong_lab/` 在 import 時不能碰 pxr。

### 3.8 Kit launcher 拿到 `device=None`

- **症狀**：`TypeError: argument of type 'NoneType' is not iterable`（`kit_launcher._resolve_device_settings`）。
- **原因**：Isaac Lab 自己的 `simple_agents` 在 `apply_env_overrides` 之後會執行 `args.device = env_cfg.sim.device`，我漏了這行。本機都有明確傳 `--device cpu`，所以沒發現。
- **解法**：三支腳本都補上這行。

### 3.9 PhysX 上手臂撐不住重力（重點）

- **症狀**：PhysX 的 smoke test，手臂最大漂移 201 mm；base 漂移 0，但 shoulder_lift、elbow、wrist_flex 誤差 0.5 到 1.1 rad。Newton 同樣的設定只有 0.33 mm。
- **排查過程**（`lab/tools/` 兩支腳本）：
  1. 目標有送到：`joint_pos_target` 全是 0。
  2. Isaac Lab 的 `applied_torque` 在第 5 步就頂到 2.94 N·m。**注意這只是 Isaac Lab 的估算值，不是 PhysX 實際施加的力矩。**
  3. PhysX 和 Newton 的質量、質心、stiffness、damping、力矩上限**完全相同**，所以不是資產或換算的問題。
  4. 手臂重力關掉之後誤差變 0，所以 drive 追得到目標，只是擋不住重力。
  5. spawn 後 USD 的關節上**沒有任何 `drive:*` 屬性**，因為原本驅動它的是 `MjcActuator`，已經被我們停用了。加上 `ensure_drives_exist=True` 也沒有建立，結果完全不變。
  6. 用 `JointDrivePropertiesCfg(drive_type=...)` 加上 `joint_drive_props_create_if_missing=True` 明確建立 drive：
     - force：誤差 `[0, 0.0007, 0.0006, 0.0002, 0, 0]` rad，**和 Newton 完全一致**。
     - acceleration：約 0.012 rad，鬆了約 20 倍。
- **解法**：`env_cfg.py` 的手臂 spawn 改用 `joint_drive_props=JointDrivePropertiesCfg(drive_type="force")` 和 `joint_drive_props_create_if_missing=True`。
- **待研究**：沒有 drive 時 PhysX 實際是怎麼作用的（Isaac Lab 寫入的 stiffness 用到哪裡去了）；以及 `ensure_drives_exist` 為什麼沒有效果（是不是需要搭配其他設定）。

### 3.10 MuJoCo-Warp 上，牌會陷進墊子（未解決）

> 後續：10-01 晚上的追查（換成 STS3215 伺服參數之後，最小重現、排除的假設和量測數據）見 [2026-10-01-sts3215-and-mjwarp.md](2026-10-01-sts3215-and-mjwarp.md) 第 2 節。

- **症狀**：Isaac Lab + Newton（MuJoCo-Warp）跑 pick 任務 0/2。追蹤環境 0：第一次夾取成功、牌舉高 4 cm；quarter turn 把牌放回墊子後，牌在 z = 0.6155 停穩，但**夾爪張開往上抬的那半秒內**，牌從 0.6151 → 0.6066 → 0.5968 一路沉下去，穿過 2 mm 的墊子和 5 mm 的底板，卡進下面的支架方塊，之後夾爪被墊子擋住碰不到牌。
- **已排除**：
  - contact 數量爆掉：沒有 overflow 警告。
  - Isaac Lab 的 `gap=0.01`：改成 Newton 預設的 `None`，結果不變，已撤回。
  - Isaac Lab 的設定：把 Newton **範例本身**改用 MuJoCo-Warp（`use_mujoco_cpu=False`），pick 也失敗，而且牌的位姿變成 NaN。
- **部分緩解**：在墊子下加一個 5 cm 厚、看不見的 `PadCollider`，上表面和墊子頂面對齊（`build_lab()`，`PAD_COLLIDER_DEPTH`）。pick 從 0/2 變成 1/2，但剩下的那個環境，牌仍陷進碰撞體 12 mm（停在 z = 0.6031）。
- **推測**：MuJoCo-Warp 的 box-box（或凸包對 box）接觸，和 MuJoCo C 行為不同，接觸偏軟、法向量可能不對。也可能是夾爪張開上抬時，凸包往下擠壓牌。
- **之後的研究方向**：
  1. 在 MuJoCo-Warp 上調接觸參數（solref、solimp、`NewtonShapeCfg.ke`、`kd`、`margin`），看能不能消除下沉。
  2. 做最小重現：只放一張牌、墊子和一個往下壓的物體，比較 MuJoCo C 和 Warp。
  3. 檢查 Newton 範例在 MuJoCo-Warp 下為什麼會出現 NaN，這可能是同一個問題。
  4. 把手臂 jaw 的碰撞換成較簡單的 box，看是不是凸包造成的。
- **PhysX 沒有這個問題**：PhysX 上 pick、sequence 都是 4/4。

### 3.11 RTX 雙相機錄影（10-01 已在 A40 上驗證）

目標：用 Isaac Sim 的 RTX 渲染，錄下一個成功回合的 `side_cam` 和 `gripper_cam` 影片。程式在第一次 pod 關機前寫完，10-01 第二次開機時驗證可用，並接上 LeRobot dataset（見 4.4）。

- **做法**
  - `build_lightbox.py` 的 `lab_cameras()` 把兩台相機的規格寫進 `layout.json` 的 `cameras`，因為 cfg 在 Kit 啟動前就要建好，不能 import pxr（見 3.7）：
    - `side_cam`：直接用 `lab/env_rack.usda` 裡既有的 C920 相機 prim（`Env/side_cam`），不 spawn 新的。
    - `gripper_cam`：spawn 在手臂 webcam prim 底下（`Robot/Geometry/.../camera_mount/webcam/gripper_cam`），焦距 3.6 mm、水平光圈 4.32 mm、垂直光圈 3.24 mm，取自手臂 USD 的 `wrist_camera` customData，和 `build_scene` 放 `gripper_cam` 的方式相同。
    - 解析度 640×480、clipping range 0.01 到 10 m，和 Newton 版一致。
  - `env_cfg.py` 的 `add_cameras(cfg)` 把兩台相機加成名為 `side_cam`、`gripper_cam` 的 `CameraCfg`（只要 RGB）。任務預設**不含相機**，平常跑不會多花渲染時間。
  - `scripted_rack.py --video_dir DIR`：呼叫 `add_cameras()`、自動開 `enable_cameras`，每 2 個控制步（60 Hz → 30 fps）取一次各環境兩台相機的 RGB，直接串流給 ffmpeg 編成 H.264。每個環境輸出 `env<i>_side_cam.mp4`、`env<i>_gripper_cam.mp4`、左右並排的 `env<i>_both.mp4`，另外寫 `result.json` 記錄哪幾個環境成功。
  - ffmpeg 取自 `imageio-ffmpeg`：`lab.yaml` 的 setup 改成 `uv sync ... --extra video`（Isaac Lab 的 `video` extra 是 moviepy，會帶入 imageio-ffmpeg）。關機前已在那台 pod 上手動裝過，確認可以取得 ffmpeg 執行檔（v7.0.2）。
- 兩台相機另外設了 DLAA 抗鋸齒（`set_isaac_rtx_global_settings`，和 Isaac Lab 自己的 visuomotor 任務相同），以及 `num_rerenders_on_reset = 3`。
- **驗證結果**（原本列的 5 個疑慮都沒有問題，程式不用改）
  1. `gripper_cam` 用 `convention="opengl"` 加零 offset，朝向正確：畫面下方是兩片夾爪，夾取時牌在正中間。
  2. `side_cam` 用 `spawn=None` 會沿用既有 prim 的焦距和光圈，視角和 Newton 版一致（俯看整塊墊子和架子）。
  3. `data.output["rgb"]` 取 `[..., :3]` 後是 `(num_envs, 480, 640, 3)` 的 uint8。
  4. RTX 的成本見 4.4：在這個場景，渲染加讀回占了錄製時間的 65%。
  5. CA 的 A40 driver 是 595.91.07，即時模式加 DLAA 畫面乾淨、沒有雜訊。
- **無害的警告**：每個環境都會印出約 20 行 `[omni.physx.tensors.plugin] Failed to find rigid body at '.../camera_mount/...'`，列出的都是 `camera_mount` 底下的非剛體 prim（mesh、material、`gripper_cam`）。推測是相機掛在手臂 link 底下時，相機的 view 去找 rigid body 造成的（未查證）；成功率和畫面都不受影響。
- **第一次啟動很慢**：短測時 `launch` 花 284 s（RTX shader 編譯與快取），同一台機器之後的啟動只要 11 到 18 s。
- **執行方式**：見第 7 節。
- **另外踩到的小坑**：`build_lightbox.py` 裡 `Usd.Stage.Open(...)` 或 `open_arm()` 的回傳值如果沒有存成變數，stage 會立刻被回收，prim 就失效（`Accessed schema on invalid prim`、`Accessed invalid expired prim`）。這次在 `build_lab()` 和 `lab_cameras()` 各踩了一次，都改成先把 stage 存成變數。

### 3.12 Stand 的牌面朝向一致偏 -6.6°（10-02，原因已確認）

- **現象**：PhysX 上 Stand 的 4 回合都成功，但 `face_error_deg` 都在 -6.3° 到 -6.9°，在 `tile_standing()` 容許的 20° 以內。Newton 自寫模擬 12 回合是 -5.7° 到 +0.3°，平均約 -2.2°，同樣偏負，但比較散。
- **量測**：每個控制步記錄關節目標值、實際值，以及牌的姿態（scratch script，沒有進 repo）。
  - 關節追蹤不是原因：`wrist_roll` 和 `shoulder_pan` 的穩態誤差都在 0.12° 以內。`shoulder_lift`、`elbow_flex`、`wrist_flex` 差 0.5° 到 2°，是重力負載下 servo 差一點到位，`ServoFeedforward` 本來就有考慮。
  - 夾爪放開前，牌面朝向和目標只差不到 1°。
  - policy 讓牌往外傾斜 20°（`STAND_TILT`）時放開，牌以貼在墊子上的底邊為支點倒回直立。倒回的那 0.3 秒內，4 回合都繞垂直軸轉了 +5.7° 到 +6.0°。最後量到的 -6.6° 就是這一段造成的。
  - PhysX 跑在 CPU 或 GPU 上，結果都一樣（CPU 4 回合是 -6.55° 到 -6.76°）。
- **試過**：在 Newton 上把 `STAND_TILT` 改小，20° 是 8/8，15° 只有 5/8，10° 是 0/8，失敗的回合都轉了好幾十度。所以維持 20°，policy 不改。
- **結論**：牌倒回直立時的接觸行為，PhysX 讓牌轉得比 Newton 多。偏差還在容許範圍內；要再縮小，可能得調整牌和墊子在 PhysX 裡的摩擦或接觸參數。

### 3.13 PhysX 每步的時間：環境少時 CPU 比 GPU 快（10-02）

- **現象**：smoke 每個 env.step 約 38 ms，而且 1 個環境和 4 個環境差不多。
- **量測**：包住 env 各部分的方法直接計時。cProfile 在 Kit 底下不可靠，Kit 會換掉 profile hook，只抓得到一半的時間。Stand 跑 8 秒模擬（480 個 env.step），A40 的 pod：

  | 環境數 | GPU（`cuda:0`） | CPU（`--device cpu`） |
  | ------ | --------------- | --------------------- |
  | 1      | 40.1 ms         | 9.6 ms                |
  | 4      | 40.6 ms         | 20.9 ms               |
  | 16     | 41.7 ms         | 30.2 ms               |
  - GPU 的 40 ms 裡，約 31 ms 是 4 個物理 substep 的 `simulate` 加 `fetch_results`，每個 substep 約 7.8 ms，而且和環境數無關。這麼小的場景，時間是每一步固定的 GPU 開銷，不是物理運算本身。
  - CPU 完整跑 Stand 和 RackTwo（各 4 個環境）也都是 4/4。Stand 的 wall time 從約 75 s 降到 35 s。

- **建議**：環境不多的 scripted 驗證或除錯，加上 `--device cpu`。只量了 headless；要錄 RTX 相機時能不能搭配 CPU 物理，還沒驗證。Newton CPU 的 37 ms 則幾乎都花在 MuJoCo-Warp 的 CPU kernel launch 上，和 PhysX 這邊無關。

## 4. 本機錄 LeRobot dataset（Newton）

### 4.1 另一個 session 已經錄好的資料

`dataset/so101_pick_place_sim`：托盤 pick-and-place，50 個回合，v3.0 格式，30 fps，`gripper_cam` 加 `side_cam`。由 `examples/record_pick_place.py` 和 `src/data/sim_to_lerobot.py` 產生。

### 4.2 sequence 的錄製

- 新增 `examples/record_rack.py`，輸出和 `record_pick_place.py` 同一種格式的 `.npz`。
- 錄了 7 個回合（6 成功、1 失敗）在 `dataset/sim_raw/sequence/`，**還沒轉成 LeRobot 格式**。後來決定改走 Isaac Lab，就先停下來了。
- 每回合要 13 到 15 分鐘，因為每一步都要在 CPU 上光追兩個鏡頭。
- 其中成功的 `sequence_seed1_ep000.npz` 已經編成雙鏡頭影片，放在 `dataset/videos/sequence/`（已被 git 忽略）。**這是 Newton renderer 的畫面，不是 Isaac Sim RTX**；RTX 版見 3.11。

### 4.3 30 Hz 控制讓 sequence 成功率下降

- 為了和 LeRobot SO-101 的 30 fps 一致，改成真正的 30 Hz 控制（不是從 60 Hz 降取樣）後，sequence 從 92% 掉到 7/10，pick 還是 10/10。
- **待研究**：是 `_step_to` 每步最多 0.1 rad 的限制，在 30 Hz 下等於速度上限減半造成的，還是 IK 追蹤的問題。

### 4.4 Isaac Lab（PhysX + RTX）錄 LeRobot dataset 與產生效率（10-01）

- **做法**：`scripted_rack.py --dataset_dir DIR` 每個環境輸出一個和 `examples/record_rack.py` 同格式的 `.npz`（每 2 個控制步取一次：當下的兩張 RTX 畫面、關節位置、接著送出的關節目標，所以是 30 fps；policy 本身仍是 60 Hz 控制，和 4.3 的 30 Hz 控制不同），再用 `src/data/sim_to_lerobot.py` 在 pod 上轉成 LeRobot v3.0，最後拉回本機。
- **npz 不壓縮**：每回合約 3.7 GB；用 `savez_compressed` 壓縮算繪後的畫面會比算繪本身還久。這次錄製時 npz 先放在記憶體裡，之後改成邊錄邊寫磁碟（見 4.7）。
- **結果**：`sequence`、seed 0、4 個平行環境，**4/4 成功**（間隙 ≤ 1.8 mm），7920 幀（每回合 1837 到 2097 幀，61 到 70 s）。資料集在本機 `dataset/so101_sequence_isaac_rtx/`（被 git 忽略），84 MB（AV1）。本機用 `LeRobotDataset` 讀取正常；torchcodec 在 pod 和本機都缺系統 ffmpeg，LeRobot 會自動改用 pyav。
- **機器**：RunPod CA A40（46 GB VRAM，driver 595.91.07），US$0.49/hr。
- **時間**（同一個 seed 另外跑了一次不開相機的基準，結果完全一樣）：

  | 階段                                           | 不開相機 | RTX 雙相機 |
  | ---------------------------------------------- | -------- | ---------- |
  | 啟動（cfg、Kit、場景）                         | 11 s     | 18 s       |
  | 回合迴圈（4193 個控制步，模擬 69.9 s）         | 231 s    | **661 s**  |
  | 其中 policy（IK，CPU）                         | 31 s     | 32 s       |
  | 其中 `env.step`（物理，加上送出 RTX 算繪）     | 200 s    | 289 s      |
  | 其中相機讀回（每 2 步一次，中位數每次 0.14 s） |          | 302 s      |
  | 存 npz                                         |          | 12 s       |
  | 轉成 LeRobot（CPU，AV1 編碼，約 2.8 核）       |          | 441 s      |

- **效率**：
  - 錄製：每個控制步 158 ms（不開相機 55 ms），RTX 讓回合迴圈慢 2.9 倍。4 個環境合計每秒產生 12.0 幀，是即時速度（30 fps）的 0.40 倍；**每回合約 2.9 分鐘**，約 21 回合 / 小時。
  - 加上轉換（目前是錄完才轉、依序執行）：4 回合共約 19 分鐘，約 **13 回合 / 小時、每回合約 US$0.04**。
  - 對照 4.2 的本機 Newton：單一環境每回合 13 到 15 分鐘，畫面是 Newton 的 renderer。
- **加速的嘗試**：見 4.5。

### 4.5 加速測試：環境數與算繪頻率（10-01）

同一台 A40、`sequence`、seed 0，每組只跑前 20 s（1200 個控制步，每個環境 600 幀），都輸出 dataset。B 到 D 組用了當時加的 `--sparse_render`：`render_interval` 改成 2 個控制步，只在要存的那一步算繪，並依 Isaac Lab 的 `_sim_step_counter` 判斷哪一步有算繪，確保畫面和狀態對齊。

| 組  | 環境數 | 算繪       | 回合迴圈 | `env.step` | 相機讀回 | 中位數 / 次 | policy | 幀 / 秒  | 相對 A   |
| --- | ------ | ---------- | -------- | ---------- | -------- | ----------- | ------ | -------- | -------- |
| A   | 4      | 每步       | 180 s    | 79 s       | 88 s     | 0.14 s      | 10 s   | 13.3     | 1.00     |
| B   | 4      | 只算存的步 | 185 s    | 84 s       | 87 s     | 0.14 s      | 10 s   | 13.0     | 0.98     |
| C   | 8      | 只算存的步 | 255 s    | 83 s       | 149 s    | 0.25 s      | 17 s   | 18.8     | 1.41     |
| D   | 16     | 只算存的步 | 391 s    | 82 s       | 271 s    | 0.45 s      | 28 s   | **24.5** | **1.84** |

- **`--sparse_render` 沒有效果**（B 對 A）：`env.step` 的時間沒有變少，代表 `env.step` 裡呼叫的算繪不是瓶頸。相機讀回的時間也一樣，推測 RTX 是在讀回時才同步等待算繪完成（未查證）。因為沒有效果，這個選項之後已經移除（見 4.7）。
- **環境數是最有效的加速**：`env.step` 從 4 到 16 個環境都約 82 s（GPU 物理還沒吃滿）；相機讀回大致隨環境數線性增加（每個環境每次約 28 到 36 ms）；policy 在 CPU 上逐個環境計算，也是線性。16 個環境時，相機占回合迴圈的 69%。
- **換算**：16 個環境每秒 24.5 幀，是即時速度的 0.82 倍。完整的 sequence 回合約 2000 幀，16 個環境一輪約 22 分鐘，約 **44 回合 / 小時、錄製每回合約 US$0.011**（4 個環境是 21 回合 / 小時）。
- **限制（已改善，見 4.7）**：當時 npz 先放在記憶體裡，完整回合每個環境約 3.7 GB，16 個環境約 60 GB，超過這台 pod 的 48 GB。
- **轉換加速**：`src/data/sim_to_lerobot.py` 加了 `--streaming-encoding`（LeRobot 0.6.1 的 `streaming_encoding=True`，不先寫 PNG）。同樣 4 個回合從 441 s 降到 **157 s（2.8 倍）**；編碼設定相同（AV1、CRF 30、preset 12、GOP 2），影片檔大小幾乎一樣（約 84 MB），第 1200 幀的 PSNR 都是 40.1 dB。pod 上 `du` 會把兩者都算成約 209 MB，是檔案系統的計算方式，實際檔案大小以 `ls -l` 為準。
- **合起來**：16 個環境加串流轉換，錄製每回合約 82 s、轉換每回合約 39 s，依序執行約 **30 回合 / 小時、每回合約 US$0.016**；轉換和下一輪錄製同時跑的話，接近錄製本身的 44 回合 / 小時。
- **還沒試**：Isaac Lab 的 tiled rendering（一次讀回所有環境）、把 policy 的 IK 批次化。
- **注意**：4.4 到 4.5 的結果都是 11:56 之前的手臂 PD 參數（`_KP = 998.22`）。之後 `env_cfg.py` 被改成 STS3215 的參數（`_KP = 16.94`、`_KD = 1.259`、effort 6.58，夾爪另設一半），新參數下的成功率和速度還沒測。

### 4.6 RTX 畫面「看起來假」的檢查（10-01）

- **dataset 本身沒有問題**：
  - 原始 npz 和 dataset 解碼後的同一幀 PSNR 約 40 dB，AV1 壓縮沒有明顯失真。
  - 沒有過曝（≥ 250 的像素 0%），白色 PP 板約 225、黑墊約 30。
  - 牌綠色側面的亮度換算回反照率，和 USD 的設定一致（側面受光較少）。
- **看起來假的原因**（依影響大小）：
  1. 材質完全均勻、沒有紋理：泡棉墊取一塊 40 × 100 的區域，標準差只有 1.6/255；只有牌面有貼圖。
  2. 沒有相機模型：RTX 輸出沒有感光雜訊、自動曝光與白平衡、鏡頭變形、暗角、運動模糊、MJPEG 壓縮，DLAA 又把畫面抹得很平滑。
  3. 光源單純：只有均勻的 DomeLight（4000 K）和燈管 RectLight（6500 K），牌（roughness 0.34）沒有可反射的環境；墊子反照率 0.0072，影子在上面幾乎看不到。
  4. 即時路徑追蹤每像素樣本少，細節偏軟。
- **可行的方向**（都還沒做）：
  - 相機模型：Isaac Lab develop 有 `isaaclab_ppisp`（曝光、暗角、相機響應曲線，參數要從實際相機校正，不含雜訊和模糊）；雜訊、模糊、JPEG 可以在訓練時當 augmentation。
  - 紋理：泡棉墊沒有現成合適的 PBR 素材（ambientCG 的 Foam 系列是海浪和肥皂泡沫，Poly Haven 的 Polystyrene 是保麗龍顆粒）；PP 板可以用 ambientCG Plastic 013 A（CC0），但要先確認是實心板還是中空瓦楞板。最準的是拍實物。
  - 光源：房間 HDRI 取代均勻 DomeLight。
  - **最優先**：用 C920 在燈箱實拍一張同構圖的照片，當比對基準和紋理來源。repo 裡目前沒有任何實拍圖。

### 4.7 依測試結果更新的程式（10-01，**尚未在 pod 上驗證**）

pod 在驗證前就關機了，以下改動只做過本機檢查。

- **`scripted_rack.py`**
  - 移除 `--sparse_render`（4.5：沒有效果）。
  - `--dataset_dir` 改用 `EpisodeWriter`：每一幀直接附加寫進 `DIR/.partial/env<i>/` 的原始檔，回合結束再打包成不壓縮的 `.npz`（zip 的每個成員是 `.npy` 標頭加上原始資料），最後刪掉 `.partial/`。輸出格式和 `np.savez` 相同，`src/data/sim_to_lerobot.py` 不用改。記憶體用量不再隨回合長度和環境數增加；磁碟在打包時會多佔一個回合的原始檔。
  - 本機檢查：把 `EpisodeWriter` 單獨抽出來寫 37 幀、讀回比對，資料完全一致，`.partial/` 有清乾淨，`sim_to_lerobot.features()` 也能讀。
- **`src/data/sim_to_lerobot.py`**：`--streaming-encoding`（4.5），選用，預設不變；原本的測試通過。
- **`cloud/skypilot/isaaclab/lab.sh convert <raw dir> <name> [args]`**：先同步 repo，在 pod 上用 repo 自己的 uv 環境（不是 Isaac Lab 的）加 `--streaming-encoding` 轉成 `dataset/<name>`，再拉回本機同一個路徑。`[args]` 會傳給轉換程式，例如 `--include-failed`。LeRobot 不會寫進已存在的資料集，所以 pod 上的 `dataset/<name>` 會先刪掉。
- **下次開機要驗證**：
  1. 2 個環境跑完整的 pick 回合，檢查 npz 能轉換、`.partial/` 有清掉。
  2. 16 個環境跑完整的 sequence 回合，確認記憶體不再是限制，並量實際吞吐量。
  3. 新的手臂 PD 參數下的成功率。

## 5. 雲端與 SkyPilot 相關的問題

| #    | 問題                                                                                                                     | 原因                                                                                                                                                                                           | 解法 / 狀態                                                                                                                                                                                               |
| ---- | ------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 5.1  | `sky launch` 失敗：`Failed to build pip wheel for SkyPilot`，`os.getcwd()` 出現 FileNotFoundError                        | 本機 SkyPilot API server 的工作目錄已經被刪掉                                                                                                                                                  | 在有效目錄執行 `sky api stop && sky api start`                                                                                                                                                            |
| 5.2  | Vast 全部失敗：`VastAI has no attribute client`                                                                          | SkyPilot 0.13 讀 `VastAI().client.api_key`，但釘住的 `vastai-sdk 0.2.5` 沒有這個屬性                                                                                                           | 只用 RunPod。**不要升級到 vastai-sdk 1.x**：`main` 的 `skypilot/isaac/README_zh_hant.md` 記載 1.x 會丟掉查詢條件、可能租到任意 GPU。在建立主機前就失敗，所以不會計費                                      |
| 5.3  | RunPod 各 region 都回 `There are no longer any instances available`                                                      | 庫存緊，SkyPilot 的目錄資料不準                                                                                                                                                                | 列多種 GPU，讓它輪 region；最後在 SE 拿到 A40                                                                                                                                                             |
| 5.4  | 官方 `nvcr.io/nvidia/isaac-sim:6.0.1` 的 pod 起不來，SSH 一直 `Connection refused`                                       | 讀 registry 裡的 image 設定：`Entrypoint=['/isaac-sim/runheadless.sh']`、`User=isaac-sim`、沒有 sudo。RunPod 的 start command 只會覆蓋 CMD，SkyPilot 的 SSH 啟動指令變成 runheadless.sh 的參數 | 改用 `main` 上的私有 image `ghcr.io/tc-huang/isaac-lab:3.0.0-rc1`（`Dockerfile.3.0` 清掉 ENTRYPOINT、改成 root）。拉 image 需要 `.env` 裡的 `SKYPILOT_DOCKER_PASSWORD`（read:packages classic PAT）       |
| 5.5  | driver 570.124 的主機：`The currently installed NVIDIA graphics driver is unsupported`、`rtx driver verification failed` | image 要求 ≥ 570.169                                                                                                                                                                           | 加上 `--/rtx/verifyDriverVersion/enabled=false` 可以算圖，但 **NGX（DLSS）起不來，即時模式（RealTimePathTracing）沒有降噪、全是雜訊**。Path Tracing 加 OptiX 降噪沒問題（64 spp，每幀 5 台攝影機約 5 秒） |
| 5.6  | Isaac Lab `develop` 的 PyTorch 是 CUDA 13（`cu130`）                                                                     | 需要 580 系列以上的 driver                                                                                                                                                                     | `lab.yaml` 的 `MIN_DRIVER` 設為 580.95.05（Isaac Lab 安裝文件的建議值）。這次 SE 的 A40 是 595.91.07，通過                                                                                                |
| 5.7  | `RaytracedLighting` 模式                                                                                                 | Kit 110 已經沒有這個模式，會自動變回 `RealTimePathTracing`                                                                                                                                     | 不使用                                                                                                                                                                                                    |
| 5.8  | 房間的 dome light 看起來很橘                                                                                             | 4000 K，而 Kit 沒有白平衡到燈管色溫                                                                                                                                                            | 渲染腳本加 `--neutral-room` 選項                                                                                                                                                                          |
| 5.9  | 渲染 job 顯示 SUCCEEDED，卻沒有任何圖檔                                                                                  | 例外在 `app.close()` 結束 process 時被吞掉                                                                                                                                                     | 在 `close()` 之前先印出 traceback                                                                                                                                                                         |
| 5.10 | 從 Blender 載入 `render_lightbox_blender.py` 時，repo 的預覽圖被整批重算覆寫                                             | 腳本結尾直接呼叫 `main()`                                                                                                                                                                      | 加上 `if __name__ == "__main__":`；tracked 的預覽圖已用 git 還原                                                                                                                                          |
| 5.11 | TigerVNC 連不上（`Connection refused`）                                                                                  | viewer 在 SSH tunnel 建好之前就連了，而且不會重試                                                                                                                                              | `lab.sh vnc` 改成等到 `nc -z 127.0.0.1 5901` 成功才開 viewer                                                                                                                                              |
| 5.12 | 雲端缺手臂 mesh                                                                                                          | `assets/so_arm/*/` 被 `.gitignore` 排除，SkyPilot 同步時會跳過                                                                                                                                 | setup 階段跑 `scripts/so_follower/fetch_so_arm.py` 抓同樣釘住 commit 的版本                                                                                                                               |
| 5.13 | 新 pod 的 setup 在 `build_so_follower.py` 失敗：`usd-core==25.11 has no wheels ... cp314`                                | pod 上沒有 Python，uv 依 `>=3.13` 下載了最新的 3.14                                                                                                                                            | 用到 `usd-core==25.11` 的 script，header 改成 `>=3.13,<3.14`                                                                                                                                              |
| 5.14 | setup 印完錯誤卻一直停在 `SETTING_UP`                                                                                    | SkyPilot 用 `bash -i` 跑 setup，背景啟動的 `Xtigervnc` 成了這個 shell 的 job，shell 卡在 `do_wait`                                                                                             | 在 subshell 裡啟動：`( ... &)`                                                                                                                                                                            |
| 5.15 | VNC 上的 Kit 只看到白牆                                                                                                  | 共用視角的 eye/lookat 是世界座標，多個環境時會落在環境之間的牆裡                                                                                                                               | `--viz kit` 時改用 `KitVisualizerCfg(origin_type="env")`，並給 Kit 較遠的視角                                                                                                                             |
| 5.16 | Kit 的面板變成互相重疊的浮動視窗，擋住 viewport                                                                          | 啟動後才用 xdotool 改主視窗大小；VNC 上沒有 window manager                                                                                                                                     | `lab.yaml` 改用 `--kit_args` 在啟動時指定視窗大小                                                                                                                                                         |

## 6. 還沒做 / 待研究清單

1. **3.10 MuJoCo-Warp 的下沉問題**（最重要的研究題目）。
2. **3.9 的後續**：沒有 drive 時 PhysX 的行為，以及 `ensure_drives_exist` 為什麼沒有效果。
3. `check_kinematics.py` 的姿態門檻（PhysX 是 0.064°，門檻 0.057°）要不要放寬。
4. ~~驗證 RTX 雙相機錄影~~（10-01 完成，見 3.11）。Newton 後端（Warp renderer）下的相機還沒測。
5. ~~在 Isaac Lab 裡錄 LeRobot dataset~~（10-01 完成 4 回合，見 4.4；加速測試見 4.5）。後續：驗證 4.7 的程式（邊錄邊寫磁碟、`lab.sh convert`）、16 個環境的完整回合、tiled rendering、新 PD 參數下重測。
6. 畫面真實感（4.6）：先取得 C920 實拍照片，再決定紋理、HDRI、相機模型的優先順序。
7. ~~把 `uv sync --extra isaacsim` 做成 image~~（10-02 放棄）：實測 setup 只占全新開機 13 分鐘裡的約 3 分鐘，其餘是開機和拉 image；預裝會讓 image 再大十幾 GB，而且 GitHub runner 解壓 base image 時就磁碟不足。
8. 4.3：30 Hz 控制下 sequence 成功率下降的原因。
9. ~~修正 drive 後用 VNC 的 GUI 看一次~~（10-02 完成：TrayRound、TrayRect、Stand、RackOne、RackTwo 都在 VNC 上看過，見 5.15、5.16）。

## 7. 可以重現結果的指令

```sh
# 本機 CPU（Newton）
docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" -v isaaclab-cpu-cache:/root/.cache \
  -e PYTHONPATH=/workspace/lab -w /workspace isaaclab3-newton-cpu:develop \
  /opt/IsaacLab/.venv/bin/python lab/scripts/scripted_rack.py --task Mahjong-Pick-SO101-v0 \
  --num_envs 2 --device cpu --viz none physics=newton_mjwarp

# 雲端（PhysX）
ACCEPT_EULA=Y cloud/skypilot/isaaclab/lab.sh up
cloud/skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Sequence-SO101-v0 --num_envs 4 --viz none
cloud/skypilot/isaaclab/lab.sh run lab/tools/diag_mass_and_drive.py --viz none --drive force

# 雲端 RTX 雙相機錄影（3.11）
cloud/skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Pick-SO101-v0 \
  --num_envs 2 --viz none --video_dir videos/pick
cloud/skypilot/isaaclab/lab.sh pull videos/pick <本機目錄>

# 雲端錄 LeRobot dataset（4.4、4.7）：錄製，再在 pod 上轉換並拉回本機 dataset/so101_sequence_isaac_rtx
cloud/skypilot/isaaclab/lab.sh run lab/scripts/scripted_rack.py --task Mahjong-Sequence-SO101-v0 \
  --num_envs 4 --seed 0 --viz none --dataset_dir dataset/isaac_raw/sequence
cloud/skypilot/isaaclab/lab.sh convert dataset/isaac_raw/sequence so101_sequence_isaac_rtx

# 本機看資料集
uv run lerobot-dataset-viz --repo-id local/so101_sequence_isaac_rtx \
  --root dataset/so101_sequence_isaac_rtx --episode-index 0

cloud/skypilot/isaaclab/lab.sh down
```

## 8. 雲端費用

| 項目                                                    | 機器                   | 時間                        | 約略費用                             |
| ------------------------------------------------------- | ---------------------- | --------------------------- | ------------------------------------ |
| Isaac Sim 官方 image 起不來                             | RunPod SE A40          | 約 35 分鐘                  | US$0.29                              |
| Isaac Sim 回放渲染（driver 570、停在即時模式問題）      | RunPod US RTX 6000 Ada | 約 35 分鐘                  | US$0.49                              |
| Isaac Lab 階段 1（本文件的 PhysX 結果）                 | RunPod SE A40          | 02:18 到 03:25，約 67 分鐘  | US$0.55                              |
| RTX 驗證、LeRobot dataset、加速測試（3.11、4.4 到 4.6） | RunPod CA A40          | 10:48 到 12:05（手動 down） | 約 US$0.63                           |
| **合計**                                                |                        |                             | **約 US$1.96**（以 RunPod 帳單為準） |
