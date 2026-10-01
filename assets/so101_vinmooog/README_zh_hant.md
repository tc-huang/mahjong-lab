# 裝上 Vinmooog 腕部 webcam 的 SO-101

[English](README.md) | 繁體中文

這是這裡實際使用的 SO-101：以 newton-assets 的 `so101.usda` 為基礎，把 Menagerie 的相機支架換成 The Robot Studio 的 [Vinmooog webcam 腕部支架](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam)，裡面裝一台 Vinmooog 1080p webcam，拆掉夾式底座並上下顛倒安裝。`scripts/build_lightbox.py` 的每個燈箱場景都用它。

```
uv run scripts/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
uv run scripts/build_so101_vinmooog.py   # the three files below
uv run scripts/check_so101_vinmooog.py   # re-measure the inputs, check the fit
```

| 檔案                      | 內容                                                                             | 是否追蹤                    |
| ------------------------- | -------------------------------------------------------------------------------- | --------------------------- |
| `so101_vinmooog.usda`     | 手臂；引用 `../so_arm/newton_robotstudio_so101/usd_structured/so101.usda`        | 是                          |
| `webcam.usda`             | webcam，在 `scripts/build_so101_vinmooog.py` 裡繪製                              | 是                          |
| `webcam_mount_wrist.usdc` | 上游的 `Webcam_Mount_Wrist.stl`，換算成公尺、維持 STL 座標系，由 script 轉換產生 | 否，和 `assets/so_arm` 一樣 |

手臂保留 `so101.usda` 的 prim 路徑、關節和 actuator，只改了兩處。第一是 `gripper` 底下的 `camera_mount` body：停用它的 Menagerie mesh 和兩個 box collider，改掛上支架、webcam、四個和 `so101.usda` gripper collider 相同設定方式的 box collider，以及它們的質量。它仍然固定在 `gripper` 上。第二是六個 actuator 和對應關節的伺服參數，見[伺服馬達](#伺服馬達)。`/so101` 上的 `customData["sources"]`、`customData["servo"]`，以及 `/Webcam` 上的 `customData["webcam"]["source"]`，記錄了下面提到的各項輸入。

## 建置過程

1. **用哪些零件。** 上游的 [README](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md) 列了兩個列印件：`Updated_Wrist_Camera_Insert.stl` 是帶有螺帽槽的 SO-100 固定夾爪，註明「SO-101 不需要」；`Webcam_Mount_Wrist.stl` 用一根 M3 x 12 鎖在那顆螺帽上，再用兩根 M3 x 35 固定 webcam。裝到手臂上的只有支架；抓下 insert 只是為了找出螺帽的位置。
2. **固定片鎖在哪裡。** 在 STL 上量了固定片的平面和孔位，也量了 SO-101 固定夾爪（`wrist_roll_follower_so101_v1`，即 `so101.usda` 裡的那個）和 SO-100 insert 上的螺帽槽。SO-101 零件外側有兩個螺帽槽，位於 x = -5.0 和 3.1 mm；insert 只有一個，位於 x = -5.0。兩個零件的 STL 座標系在 x 方向對齊，所以支架裝在 x = -5.0 的那個槽。接著讓固定片的平面貼齊固定夾爪的表面，孔位對準該螺帽槽的軸線。
3. **朝哪個方向。** 剩下的自由度是繞螺栓的旋轉。上游的照片（`media/cam_mount1.jpg`、`cam_mount2.jpg`，裝在 SO-100 上）顯示固定片的圓頭朝向夾爪尖端，支架臂往後朝手腕延伸，webcam 吊在 gripper 伺服馬達下方；其他任何角度都會讓鏡頭對著手腕或偏向側邊。這樣就決定了支架的座標系，矩陣寫在 `frames()` 裡。
4. **webcam 怎麼放。** 由托架的形狀決定：底板有一個和固定片孔位對齊的 20 mm 孔，兩側壁的間距從底部的 27 mm 收窄到 20 mm 高處的 25.4 mm，兩根 M3 x 35 在底板上方 21.5 mm 處橫跨。webcam 鏡面朝下，鏡頭外框卡進底板的孔，26 mm 的高度被兩側壁夾住，背面壓在螺栓下。商品頁標示的 23 mm 深度（含鏡頭）拆成 3 mm 的外框加 20 mm 的機身，剛好放得進去。這樣鏡頭的視線會偏離 gripper 軸線 33.7 度，朝向夾爪。
5. **上下顛倒。** 托架其中一側壁留有缺口給夾式底座的頸部通過，在上游的組裝方式裡這決定了 webcam 的 roll。這裡拆掉了夾式底座，webcam 繞鏡頭轉 180 度裝入，所以夾爪會出現在畫面下方（擁有者的實際配置）。
6. **放進模擬。** 支架和 webcam 掛在 `camera_mount` 底下，它原本就有連到 `gripper` 的 fixed joint。質量是 100 % 填充的列印支架，加上視為均勻長方體的 webcam；collider 則是 webcam、托架、固定片，以及兩者之間的支架臂各一個 box。

`scripts/check_so101_vinmooog.py` 會用抓下來的 mesh 重做第 2 和第 4 步，只要建置 script 裡的任何常數偏差超過 0.01 mm 就會失敗。它也會檢查建好的手臂：支架和 webcam 不會切進固定夾爪、gripper 伺服馬達或活動夾爪；webcam 壓進錐形側壁 46 mm³（也就是夾持的部分），沒有其他重疊；兩個夾爪尖端都落在 webcam 畫面的下半部。

燈箱場景已經用新手臂檢查過，當時還是 Menagerie 的伺服參數：`env.lightbox.newton.scene --headless` 通過（手臂漂移 0.33 mm，`gripper_cam` 看得到兩個夾爪），四個 scripted policy（pick-and-place、立牌、兩張牌的手牌、牌架）在 seed 0 下也都 20 個 episode 全數成功。換成 12 V 伺服參數後手臂會下垂，這些檢查會失敗；見[影響](#影響)。

## 支架

以下尺寸是在 STL 上量的：

| 特徵         | 量測值                                                           |
| ------------ | ---------------------------------------------------------------- |
| 固定片       | 22 × 17 × 8 mm，平面法向量 (0, 3, -2) / √13                      |
| 螺栓孔       | Ø3.4，距固定片圓頭 11 mm，有 3 mm 深的沉頭孔容納螺栓頭           |
| 托架底板     | 厚 4 mm，有一個 Ø20 的鏡頭孔，底面為圓弧，和螺栓孔對齊           |
| 托架側壁     | 底部間距 27 mm，在 webcam 背面處為 25.4 mm：夾住 webcam 的 26 mm |
| M3 x 35 兩根 | 沿 y 方向穿過兩側壁，在底板上方 21.5 mm，越過 webcam 背面        |

支架用 Bambu Lab PLA Basic Black（10101）列印，和托盤、牌架相同，算圖也沿用它們的估計值：sRGB `#262626`，帶一點光澤。它的材質是 `/so101/Looks/PLABlack`，放在 `/so101/Materials` 之外，所以燈箱的金色 override 不會影響它，維持黑色。質量以 100 % 填充（1240 kg/m³）計算，和托盤的假設相同：26.7 g。STL 有一個沒封閉的小洞，只在計算體積時補起來。

## Webcam

找不到這台 webcam 的 3D 模型；Printables 和上游上的 Vinmooog 模型都只是它的支架。這裡把它畫成 70 × 26 mm 的跑道形，深 20 mm，前後邊緣導圓角，加上 Ø19 × 3 mm 的鏡頭外框和 Ø11 的鏡片。沒有夾式底座、頸部和 USB 線。

`webcam.usda` 的座標系和 USD 的相機慣例相同：原點在鏡頭前緣，視線朝 -z，畫面上方為 +y。燈箱場景裡的 `gripper_cam` 就放在它的原點。

| 規格                | 數值                   | 來源                                                           |
| ------------------- | ---------------------- | -------------------------------------------------------------- |
| 機身                | 70 × 26 × 23 mm        | 商品頁圖示，23 mm 含鏡頭                                       |
| 鏡頭外框            | Ø19 × 3 mm             | 從圖示估計，並以托架核對                                       |
| 解析度              | 1920 × 1080，30 fps    | 商品頁                                                         |
| 焦距                | 3.6 mm                 | 商品頁                                                         |
| 感光元件            | 未公布                 |                                                                |
| USD aperture        | 4.32 × 3.24 mm         | 估計值：3 µm 像素，640 × 480 取 4:3 中央裁切，水平視角 61.9 度 |
| 質量                | 30 g                   | 估計值，不含夾式底座和線材                                     |
| 鏡頭在 gripper 座標 | (-5.0, 68.5, -27.0) mm | 計算值                                                         |

請校正實體相機（例如用 OpenCV 的棋盤格校正，解析度 640 × 480），並在拆掉底座後秤重，再更新 script 裡的 `WEBCAM_CAMERA` 和 `WEBCAM_MASS`；這兩者目前都是猜測值。

## 伺服馬達

六顆伺服馬達是 Feetech STS3215 的 12 V 版本，由 LeRobot 0.6.1 的 `so_follower` 以預設值驅動：position mode，P 16、I 0、D 32，gripper 的 `Max_Torque_Limit` 為 1000 中的 500。`scripts/build_so101_vinmooog.py` 裡的 `SERVO` 和 `GRIPPER_TORQUE_FRACTION` 會用下列數值覆蓋 `so101.usda` 的 actuator 和關節：

| 參數               | 數值            | 設定位置                     | 來源                                                                   |
| ------------------ | --------------- | ---------------------------- | ---------------------------------------------------------------------- |
| kp                 | 16.94 N m/rad   | actuator `gainPrm`/`biasPrm` | BAM 的 12 V m1 擬合，由 `bam.to_mujoco --kp 16 --vin 12` 匯出          |
| kv                 | 0               | actuator `biasPrm`           | `bam.to_mujoco` 把反電動勢改放進關節 damping                           |
| damping            | 1.259 N m s/rad | 關節                         | 同一次匯出：黏滯摩擦加上 kt² / R                                       |
| armature           | 0.0280 kg m²    | 關節                         | 同一次匯出                                                             |
| frictionloss       | 0.200 N m       | 關節                         | 同一次匯出                                                             |
| forcerange         | ±6.58 N m       | actuator，手臂的五個關節     | 同一次匯出：12 V × kt / R                                              |
| forcerange gripper | ±3.29 N m       | actuator `gripper`           | 上一列的一半，對應 LeRobot 在 gripper 設的 `Max_Torque_Limit` 500/1000 |

`newton:damping` 依照轉換器的寫法，填入以「度」為單位的 damping；其他 `newton:` 關節屬性則填入和 `mjc:` 相同的數值。`src/env/lightbox/isaaclab/env_cfg.py` 也用同一組數值設定 Isaac Lab 的 PD drive。

在 Rhoban/bam PR #20 的 `ca3b3a3` checkout 裡重現這次匯出：

```
python -m bam.to_mujoco --params bam/params/feetech_sts3215_12V/m1.json --kp 16 --vin 12
```

### 為什麼選這組

- **在 12 V 伺服馬達上量測。** BAM（Rhoban，ICRA 2025）用擺錘的錄製資料擬合伺服馬達模型。PR #20 加入了 STS3215 12 V 的擬合結果，使用 97 筆錄製資料（末端質量 0.21 到 0.61 kg，韌體 P 4 到 32），並公開了這些錄製資料。這是唯一找到的、實際量測 12 V 版本的來源。
- **m1。** 這是 `bam.to_mujoco` 能精確匯出的模型；其他模型它會警告無法精確匯出，因為 MuJoCo 的關節只有庫倫摩擦和黏滯摩擦。
- **P 16。** LeRobot 的預設值。kp 和 P 成正比：用伺服馬達出廠的 32 會是 33.9。
- **和 TheRobotStudio 原本 kp 17.8 的做法相同**，那個數值來自 BAM 的 7.4 V 擬合（見下表），這裡改用 12 V 擬合和 P 16。

### 沒採用的數值

| 數值                                                                            | 出處                                                                                              | 為什麼不用                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| kp 998.22，kv 2.731，forcerange 2.94                                            | `so101.usda`（來自 Menagerie），以及 PR #141 之後 TheRobotStudio 的 `so101_new_calib.xml`         | 是計算值，不是量測值。Gregory119 的 `calc_actuator_model.py` 採用 ST-3215-C047 12 V datasheet 的堵轉與空載數據，把繞組電阻設為 1 Ω，並把電壓當作每度誤差 P 伏特。BAM 量到的是 R = 4.06 Ω，duty cycle 為每弧度 0.166 × P，在 12 V 下約為每度 0.035 × P 伏特。該 script 用的是 P 12；998.22 對應的是 16。作者回報用它做 RL sim-to-real 轉移成功。 |
| kp 17.8，kv 0，forcerange 3.35，damping 0.6，frictionloss 0.052，armature 0.028 | TheRobotStudio 的 `joints_properties.xml`，其中註明「Taken from」apirrone 的 Open_Duck_Playground | 這是 7.4 V 伺服馬達的數值。Open Duck Mini 的 `docs/sim2real.md` 說它的數值是 BAM `feetech_sts3215_7_4V` 經 `bam.to_mujoco` 匯出的結果。它們和 BAM 目前的 7.4 V m1 在 P 32 下的匯出結果相近：kp 18.1，damping 0.62，frictionloss 0.052，armature 0.026，forcerange 3.52。                                                                        |
| kp 16.82，damping 1.268，frictionloss 0.149，armature 0.0234，forcerange 6.53   | BAM 的 12 V m6，PR #20                                                                            | m6 的摩擦和負載有關，匯出時會被捨棄，所以在 MuJoCo 裡不精確。                                                                                                                                                                                                                                                                                   |
| 較早的 12 V m1（kt 1.44，R 2.03）                                               | Rhoban/bam PR #5                                                                                  | 只有一次擬合，沒有錄製資料可以核對，而且和 PR #20 不一致（kt 2.23，R 4.06；最大角速度 14.6 對 4.9 rad/s）。                                                                                                                                                                                                                                     |

### 限制

- `bam.to_mujoco` 只是近似，BAM 也已將它標為 deprecated。MuJoCo 的 position actuator 沒有韌體的速率上限（此擬合為 4.9 rad/s）、沒有指令延遲（12 V 擬合為 4 到 6 ms），也沒有 duty cycle 飽和。
- PR #20 的 m1 摩擦（0.19999）和位置偏移（−0.09999）都落在擬合邊界 0.2 和 ±0.1 上。摩擦值是下限；放寬邊界重新擬合可能會更高。
- BAM 錄製時用的是 D 0（`bam/feetech/record.py` 把 `D_Coefficient` 寫成 0）；LeRobot 用的是 D 32，這裡沒有任何地方模擬這一點。
- 擬合用的是別人的伺服馬達；這支手臂的可能不同。
- forcerange 6.58 N m 是模型的 12 V × kt / R。它高於 `calc_actuator_model.py` 引用的 C047 datasheet 堵轉扭矩 30 kg cm（2.94 N m）。
- gripper 只模擬了 `Max_Torque_Limit`；LeRobot 的 `Protection_Current` 250 和 `Overload_Torque` 25 % 都沒有模擬。
- Isaac Lab 沒有 frictionloss：它的關節摩擦是沒有單位的 PhysX 係數。

### 影響

2026-10-01 在 `isaaclab3-newton-cpu:develop` image 裡，用 `src/env/lightbox/newton/scene.py` 的場景量測。Newton 的 MuJoCo 模型套用了上面所有的數值。維持零點姿勢 2 秒後，`shoulder_lift` 下垂 2.05°、`elbow_flex` 1.69°、`wrist_flex` 0.38°，手臂各 body 最多移動 16.9 mm，而 Menagerie 的參數只有 0.33 mm。這超過了 `env.lightbox.newton.scene --headless` 的 2 mm 上限。scripted policy 假設手臂能到達 IK 目標：pick-and-place 和牌架在 seed 0 下 5 個 episode 都失敗。要再錄資料之前，需要先讓目標位置補償下垂量。

## 資料來源

2026-09-30 閱讀；伺服馬達相關來源於 2026-10-01 閱讀。可靠度等級：1 是第一手來源（檔案本身），2 是廠商或維護者發布的資料，4 是未經上游審查的社群貢獻。

| 來源                                                                                                                                                                                                                                                                                   | 版本                     | 用途                                                                                      | 等級 | 授權       |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ----------------------------------------------------------------------------------------- | ---- | ---------- |
| [newton-assets `robotstudio_so101`](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/robotstudio_so101) `usd_structured/so101.usda`                                                                                                       | commit `a054754`         | 手臂本身（以引用方式使用）；量測螺帽槽所用的固定夾爪 mesh                                 | 1    | Apache-2.0 |
| [SO-ARM100 `Webcam_Mount_Wrist.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Webcam_Mount_Wrist.stl)                                                                                    | commit `5f6d2b8`         | 支架的 mesh，以及上面所有支架尺寸                                                         | 1    | Apache-2.0 |
| [SO-ARM100 `Updated_Wrist_Camera_Insert.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Updated_Wrist_Camera_Insert.stl)                                                                  | commit `5f6d2b8`         | 判斷支架鎖在 SO-101 的哪個螺帽槽；模型中沒有使用                                          | 1    | Apache-2.0 |
| [SO-ARM100 支架的 `README.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)                                                                                                           | commit `5f6d2b8`         | 螺絲規格，以及 SO-101 不需要 insert                                                       | 1    | Apache-2.0 |
| SO-ARM100 [`media/cam_mount1.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount1.jpg)、[`cam_mount2.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount2.jpg) | commit `5f6d2b8`         | 支架繞螺栓的角度；注意：照片裡是 SO-100                                                   | 1    | Apache-2.0 |
| [Amazon 商品頁 B0BG1YJWFN](https://www.amazon.ca/dp/B0BG1YJWFN)，產品圖示與規格                                                                                                                                                                                                        | 2026-09-30 時的內容      | 機身尺寸、f = 3.6 mm、1920 × 1080；注意：這是電商商品頁，不是 datasheet，也沒標示感光元件 | 2    | 未複製     |
| [Rhoban/bam PR #20](https://github.com/Rhoban/bam/pull/20) `bam/params/feetech_sts3215_12V/m1.json`                                                                                                                                                                                    | commit `ca3b3a3`，未合併 | 伺服參數；注意：尚未合併，由貢獻者擬合                                                    | 4    | Apache-2.0 |
| [Rhoban/bam](https://github.com/Rhoban/bam) `bam/to_mujoco.py`、`bam/feetech/actuator.py`、`bam/feetech/record.py`                                                                                                                                                                     | commit `ca3b3a3`         | 匯出方式（照上面的指令執行）；BAM 錄製時使用 D 0                                          | 1    | Apache-2.0 |
| [STS3215 12 V 錄製資料](https://github.com/T-K-233/bam/releases/tag/sts3215-12v-bam-data-v1)                                                                                                                                                                                           | release `v1`             | PR #20 擬合所用的資料；這裡沒有使用                                                       | 4    | 未標示     |
| LeRobot `lerobot/robots/so_follower/so_follower.py`、`config_so_follower.py`                                                                                                                                                                                                           | 0.6.1，已安裝的版本      | P 16、I 0、D 32；gripper 的扭矩上限                                                       | 1    | Apache-2.0 |
| [SO-ARM100 `joints_properties.xml`、`so101_new_calib.xml`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO101)、[PR #141](https://github.com/TheRobotStudio/SO-ARM100/pull/141)                                                | commit `5f6d2b8`         | 沒採用的參數，以及它們的出處                                                              | 1    | Apache-2.0 |
| [Gregory119/RBE501-RL-arm-project](https://github.com/Gregory119/RBE501-RL-arm-project) `gymnasium_env/calc_actuator_model.py`                                                                                                                                                         | commit `58ae9dd`         | kp 998.22 的計算方式                                                                      | 4    | 未標示     |
| [Open Duck Mini `docs/sim2real.md`](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a/docs/sim2real.md)                                                                                                                                                                          | commit `b23317a`         | kp 17.8 是 7.4 V 伺服馬達的 BAM 匯出結果                                                  | 2    | Apache-2.0 |
| 本 repository 的擁有者                                                                                                                                                                                                                                                                 |                          | webcam 拆掉了夾式底座並上下顛倒安裝；支架是黑色 PLA；伺服馬達是 12 V 的 STS3215           |      |            |

這個支架是上游 README 為這台 webcam 連結的那一款；webcam 也是它指名的那一款。商品頁自己標示的「Size: 3.74 x 2.12 x 3.26 inches」包含夾式底座，所以沒有採用。

## 授權

支架 STL 來自 TheRobotStudio/SO-ARM100，授權為 Apache-2.0，採下載方式取得而不 commit；`webcam_mount_wrist.usdc` 由它衍生（縮放成公尺），基於相同理由列入 gitignore。webcam 模型是這裡自己畫的；除了上面列出的尺寸與規格，沒有從商品頁複製任何內容。`so101_vinmooog.usda` 只引用並 override newton-assets 以 Apache-2.0 授權的 `so101.usda`；見 `assets/so_arm/README_zh_hant.md`。
