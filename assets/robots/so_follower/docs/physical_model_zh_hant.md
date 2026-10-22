# 質量、伺服馬達、關節範圍與夾爪摩擦

[English](physical_model.md) | 繁體中文 · [SO follower](../README_zh_hant.md)

## 質量

`assets/robots/so_follower/build_so_follower.py` 從每個 link 上畫出的網格，算出它的質量、重心和慣量，取代 `so101.usda` 的數值。`so101.usda` 另外以 `newton:inertia` 給每個 link 完整的慣量張量，Newton 的 importer 會優先讀它，而不是 `physics:diagonalInertia`；build 會把它 block 掉，讓 Newton 和 PhysX 都使用下面的慣量：

- 每個列印件以 1240 kg/m³ 的 50 % 計算：擁有者用 Bambu Lab PLA Basic、50 % 填充列印手臂，密度的出處寫在燈箱的[放置托盤](../../../../archive/v0/assets/scenes/lightbox/docs/trays_and_rack_zh_hant.md#放置托盤)；
- 每顆 STS3215 以 55 g 計算，這是擁有者給的數值，均勻分布在它的網格裡；
- webcam 以秤得的 18 g 計算，視為均勻長方體（見 [Webcam](../docs/wrist_camera_zh_hant.md#webcam)）。

collider 網格、停用的 SO-101 固定夾爪和 Menagerie 的相機支架都不計入。`/so101` 上的 `customData["masses"]` 記錄了這三項輸入和每個 link 的質量。

| Link                  | `so101.usda` | 這裡    | 包含                                     |
| --------------------- | ------------ | ------- | ---------------------------------------- |
| `base`，固定          | 147.0 g      | 151.4 g | 底座、馬達座、Waveshare 板、一顆 STS3215 |
| `shoulder`            | 100.0 g      | 105.9 g | 馬達座、rotation pitch、一顆 STS3215     |
| `upper_arm`           | 103.0 g      | 127.8 g | 上臂、一顆 STS3215                       |
| `lower_arm`           | 104.0 g      | 121.2 g | 前臂、腕部馬達座、一顆 STS3215           |
| `wrist`               | 79.0 g       | 75.0 g  | wrist roll pitch、一顆 STS3215           |
| `gripper`             | 87.0 g       | 90.2 g  | SO-100 固定夾爪、一顆 STS3215            |
| `camera_mount`        | 12.0 g       | 31.4 g  | Vinmooog 支架 13.4 g、webcam 18 g        |
| `moving_jaw_so101_v1` | 12.0 g       | 12.8 g  | 活動夾爪                                 |
| 整支手臂              | 644.0 g      | 715.8 g |                                          |
| `base` 以外           | 497.0 g      | 564.4 g |                                          |

在這之前，手臂用的是 `so101.usda` 的質量，加上 100 % 填充的支架和 webcam（`camera_mount` 44.7 g），共 676.7 g。

**為什麼。** `so101.usda` 的質量從 The Robot Studio 的 URDF 經 Menagerie 而來，這些檔案都沒有說明它們是怎麼算的：用什麼密度和填充率、有沒有包含伺服馬達。組裝好的手臂連同 webcam、控制板和螺絲，秤起來約 1 kg。已知的是網格、PLA Basic 的密度、擁有者的填充率和伺服馬達的質量，所以改用這些算出質量；每個 link 的重心和慣量也由同樣的零件算出，而不是沿用 `so101.usda` 針對另一個質量給的數值。之後任何一項輸入量到了，都可以單獨替換。算出的重心和 `so101.usda` 的差距在 9 mm 以內，wrist 和活動夾爪的重心則完全相同，所以 `so101.usda` 的重心很可能也是從同樣的網格算出來的。

在零點姿勢下，手臂下垂得比之前略少（見[影響](#影響)）：上臂和前臂變重了，但它們的重心往各自的關節靠近了 7 到 9 mm，而在手臂末端的 `camera_mount` 輕了 13.3 g。

**限制。**

- 把 50 % 填充當成一半的密度是下限：外牆和頂層、底層都是實心的。以 100 % 計算，手臂會是 1083.6 g；秤得的 1 kg 落在兩者之間。Bambu Studio 給出的每個零件線材重量，可以取代這個估計。
- 螺絲、伺服馬達的線、控制板、USB 線和桌夾都沒有建模。連同填充率的下限，模型比秤得的手臂輕約 284 g。
- 55 g 是擁有者給的單顆 STS3215 質量，這裡沒有秤過。它均勻分布在網格裡，所以每顆伺服馬達的重心在網格的形心，而不是馬達和齒輪實際所在的位置。

**對任務的影響。** 一開始，換成這些慣量後，Newton 上所有要抓牌的任務都失敗了，但原因不在慣量本身，而是它觸發了 Newton 1.6.0 的一個 bug：`SolverMuJoCo` 在 MuJoCo compile 之後改寫每個 body 的慣性座標系，MuJoCo 的碰撞 BVH 卻還留在 compile 時的座標系。`gripper` 的兩個座標系剛好差 180°，BVH 不再包住固定夾爪，MuJoCo 的 midphase 就把固定夾爪和牌的接觸丟掉了。`archive/v0/src/env/lightbox/newton/scene.py` 的 `Sim` 現在關閉 MuJoCo 的 midphase；追查過程見[紀錄](../../../../archive/v0/src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md)。修正後，用 `archive/v0/scripts/newton/benchmark_newton_tasks.sh` 的任務量測，每個任務 20 回合、seed 0，這些慣量和 `so101.usda` 的慣量成績相當：ReachSingle、ReachFixed、ReachRandom、TrayRound、TrayRect 兩者都是 20/20，Stand 12/20 對 10/20，RackOne 5/20 對 6/20，RackTwo 都是 0/20。

## 伺服馬達

六顆伺服馬達是 Feetech STS3215 的 12 V 版本，由 LeRobot 0.6.1 的 `so_follower` 以預設值驅動：position mode，P 16、I 0、D 32，gripper 的 `Max_Torque_Limit` 為 1000 中的 500。`assets/robots/so_follower/build_so_follower.py` 裡的 `SERVO` 和 `GRIPPER_TORQUE_FRACTION` 會用下列數值覆蓋 `so101.usda` 的 actuator 和關節：

| 參數               | 數值             | 設定位置                     | 由 m1 算出                                                             |
| ------------------ | ---------------- | ---------------------------- | ---------------------------------------------------------------------- |
| kp                 | 18.2335 N m/rad  | actuator `gainPrm`/`biasPrm` | error_gain × error_gain_ratio × P × 12 V × kt / R                      |
| kv                 | 0                | actuator `biasPrm`           | 反電動勢改放在關節 damping                                             |
| damping            | 1.2586 N m s/rad | 關節                         | friction_viscous + kt² / R                                             |
| armature           | 0.028 kg m²      | 關節                         | armature                                                               |
| frictionloss       | 0.2 N m          | 關節                         | friction_base                                                          |
| forcerange         | ±6.3796 N m      | actuator，手臂的五個關節     | max_pwm × 12 V × kt / R                                                |
| forcerange gripper | ±3.1898 N m      | actuator `gripper`           | 上一列的一半，對應 LeRobot 在 gripper 設的 `Max_Torque_Limit` 500/1000 |
| max_velocity       | 4.9398 rad/s     | 只在 `customData["servo"]`   | max_velocity                                                           |
| command_delay      | 0.0041 s         | 只在 `customData["servo"]`   | command_delay                                                          |

kt、R、error_gain_ratio 等是 m1 的擬合值，放在 build script 的 `BAM_M1`；error_gain 0.166 和 max_pwm 0.97 是同一個 commit 裡 `bam/feetech/actuator.py` 的 `STS3215Actuator` 常數。`newton:damping` 依照轉換器的寫法，填入以「度」為單位的 damping；其他 `newton:` 關節屬性則填入和 `mjc:` 相同的數值。`archive/v0/src/env/lightbox/isaaclab/env_cfg.py` 也用同一組數值設定 Isaac Lab 的 PD drive。

### 把 m1 對應到 MuJoCo

`STS3215Actuator.compute_control` 對 duty cycle 執行韌體的比例控制律，`VoltageControlledActuator.compute_torque` 則是馬達本身：

```
duty   = clip(error_gain × error_gain_ratio × P × (goal − q), ±max_pwm)
torque = kt × (12 V × duty − kt × q̇) / R
```

未飽和時，扭矩是 kp × (goal − q) − (kt² / R) × q̇，kp 如上表；飽和時是 ±max_pwm × 12 V × kt / R，也就是 forcerange。一個用這組 kp 和 forcerange、再把 kt² / R 放進關節 damping 的 MuJoCo position actuator，就是同一條控制律。

BAM 自己在 `ca3b3a3` 的 `python -m bam.to_mujoco --kp 16 --vin 12` 會給出 kp 16.94 和 forcerange 6.58，這支手臂之前用的就是這組。它的 `voltage_controlled_to_mujoco` 和上面的控制律有兩處不同：kp 多乘了 max_pwm（這是飽和上限，不是增益），又漏掉 `compute_control` 會乘上的 error_gain_ratio；forcerange 則沒有乘上 max_pwm。它的 damping、armature 和 frictionloss 是一致的。

m1 有兩個部分在 MuJoCo 裡沒有對應：韌體會把內部目標以最多 max_velocity 的速度移向指令目標，指令也要經過 command_delay 才會送達。`archive/v0/src/env/lightbox/newton/scene.py` 的 `Sim` 從 `customData["servo"]` 讀取這兩項並套用：速率限制在每個 substep 套用，延遲則四捨五入成整數個 substep，在 240 Hz 下是一個。m1 的 q_offset 是被擬合那顆伺服馬達的編碼器偏移，所以沒有採用。

### 為什麼選這組

- **在 12 V 伺服馬達上量測。** BAM（Rhoban，ICRA 2025）用擺錘的錄製資料擬合伺服馬達模型。PR #20 加入了 STS3215 12 V 的擬合結果，使用 97 筆錄製資料（末端質量 0.21 到 0.61 kg，韌體 P 4 到 32），並公開了這些錄製資料。這是唯一找到的、實際量測 12 V 版本的來源。
- **m1。** 它的摩擦是固定的庫倫摩擦加黏滯摩擦，MuJoCo 的關節也有這兩項；其他模型的摩擦和負載有關，`bam.to_mujoco` 會警告它們無法精確對應。
- **P 16。** LeRobot 的預設值。kp 和 P 成正比：用伺服馬達出廠的 32 會是 36.5。
- **和 TheRobotStudio 原本 kp 17.8 的來源相同**，那個數值是 BAM 的 7.4 V 擬合經 `bam.to_mujoco` 匯出的結果（見下表），這裡改用 12 V 擬合、P 16，並做了上面兩處修正。

### 沒採用的數值

| 數值                                                                            | 出處                                                                                              | 為什麼不用                                                                                                                                                                                                                                                                                                                                      |
| ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| kp 998.22，kv 2.731，forcerange 2.94                                            | `so101.usda`（來自 Menagerie），以及 PR #141 之後 TheRobotStudio 的 `so101_new_calib.xml`         | 是計算值，不是量測值。Gregory119 的 `calc_actuator_model.py` 採用 ST-3215-C047 12 V datasheet 的堵轉與空載數據，把繞組電阻設為 1 Ω，並把電壓當作每度誤差 P 伏特。BAM 量到的是 R = 4.06 Ω，duty cycle 為每弧度 0.166 × P，在 12 V 下約為每度 0.035 × P 伏特。該 script 用的是 P 12；998.22 對應的是 16。作者回報用它做 RL sim-to-real 轉移成功。 |
| kp 17.8，kv 0，forcerange 3.35，damping 0.6，frictionloss 0.052，armature 0.028 | TheRobotStudio 的 `joints_properties.xml`，其中註明「Taken from」apirrone 的 Open_Duck_Playground | 這是 7.4 V 伺服馬達的數值。Open Duck Mini 的 `docs/sim2real.md` 說它的數值是 BAM `feetech_sts3215_7_4V` 經 `bam.to_mujoco` 匯出的結果。它們和 BAM 目前的 7.4 V m1 在 P 32 下的匯出結果相近：kp 18.1，damping 0.62，frictionloss 0.052，armature 0.026，forcerange 3.52。                                                                        |
| kp 16.82，damping 1.268，frictionloss 0.149，armature 0.0234，forcerange 6.53   | BAM 的 12 V m6，PR #20                                                                            | m6 的摩擦和負載有關，匯出時會被捨棄，所以在 MuJoCo 裡不精確。                                                                                                                                                                                                                                                                                   |
| 較早的 12 V m1（kt 1.44，R 2.03）                                               | Rhoban/bam PR #5                                                                                  | 只有一次擬合，沒有錄製資料可以核對，而且和 PR #20 不一致（kt 2.23，R 4.06；最大角速度 14.6 對 4.9 rad/s）。                                                                                                                                                                                                                                     |

### 限制

- 這個對應只有在 USD 之外的部分也一起套用時，才和 m1 完全一致：速率限制和延遲是由 `Sim` 套用的，其他模擬器載入這支手臂時兩者都不會有。BAM 已把 `bam.to_mujoco` 標為 deprecated，建議改成每一步都執行它的模型。
- PR #20 的 m1 摩擦（0.19999）和位置偏移（−0.09999）都落在擬合邊界 0.2 和 ±0.1 上。摩擦值是下限；放寬邊界重新擬合可能會更高。
- BAM 錄製時用的是 D 0（`bam/feetech/record.py` 把 `D_Coefficient` 寫成 0）；LeRobot 用的是 D 32，這裡沒有任何地方模擬這一點。
- 擬合用的是別人的伺服馬達；這支手臂的可能不同。
- forcerange 6.38 N m 是模型的 max_pwm × 12 V × kt / R。它高於 `calc_actuator_model.py` 引用的 C047 datasheet 堵轉扭矩 30 kg cm（2.94 N m）。
- gripper 只模擬了 `Max_Torque_Limit`；LeRobot 的 `Protection_Current` 250 和 `Overload_Torque` 25 % 都沒有模擬。
- Isaac Lab 沒有 frictionloss：它的關節摩擦是沒有單位的 PhysX 係數。

### 影響

2026-10-03 在 `isaaclab3-newton-cpu:c9f9e22` image 裡，用 `archive/v0/src/env/lightbox/newton/scene.py` 的場景和[質量](#質量)一節的質量量測。Newton 的 MuJoCo 模型套用了上面所有的數值。以零點姿勢作為目標維持 2 秒後，`shoulder_lift` 下垂 1.77°、`elbow_flex` 1.45°、`wrist_flex` 0.32°，手臂各 body 最多移動 14.5 mm：伺服馬達沒有積分項，所以會停在目標前方，差距是負載除以 kp。在實體手臂上也一樣，目標並不是手臂最後停下的位置。

scripted policy 先規劃想要到達的關節位置，再送出補償這段差距的目標，實體手臂上的 policy 也能這樣做：`scene.py` 裡的 `ServoFeedforward` 在每個目標上加上模型的重力扭矩，以及反電動勢 damping 乘以規劃速度，再除以 kp。加上它之後，手臂維持零點姿勢的誤差是 0.08 mm，低於 `env.lightbox.newton.scene --headless` 的 2 mm 上限，跟隨移動目標的誤差約為每個關節 1°。它無法得知的是摩擦的方向（最多 0.2 N m 除以 kp，約每個關節 0.6°）以及接觸負載；policy 為這些留了餘裕（見 `archive/v0/assets/scenes/lightbox/README_zh_hant.md`）。

作為對照，Menagerie 的 kp 998.22 直接以姿勢本身作為目標，就能把零點姿勢維持在 0.33 mm 以內，這是 P 16 的 STS3215 做不到的（2026-10-01 以 `so101.usda` 的質量量測）。

## 關節範圍

手臂各關節在模擬和實機上都只在零點附近的這些範圍內活動。`build_so_follower.py` 把它們寫成關節的 limit、actuator 的 `ctrlRange`，以及 `/so101` 上的 `customData["joint_limits_deg"]`；`scripts/real/so_follower_home.py` 從 USD 讀出同樣的範圍，寫成伺服馬達的位置上下限。LeRobot 0.6.1 的 degree 模式把 0 放在每個校正範圍的中點，所以每個手臂關節的範圍都對稱於零點，由兩側較近的限位決定。

| 關節            | 範圍                              | `so101.usda` | 機構限位，這裡建置的手臂 | 機構限位，SO-100 | 由什麼決定                                       |
| --------------- | --------------------------------- | ------------ | ------------------------ | ---------------- | ------------------------------------------------ |
| `shoulder_pan`  | ±100°                             | ±110°        | ±112°                    | +110°、−124.5°   | SO-100 在 +110° 的限位，再取整留餘量             |
| `shoulder_lift` | ±100°                             | ±100°        | +103.5°、−107°           | +103.5°、−106°   | `so101.usda`，離限位 3.5°                        |
| `elbow_flex`    | ±90°                              | ±96.8°       | +91°、−103°              | +90°、−104°      | 擁有者選的休息姿勢，在這隻手臂的前臂碰到上臂之前 |
| `wrist_flex`    | ±95°                              | ±95°         | +102.5°、−104.5°         | +104.5°、−116.5° | `so101.usda`                                     |
| `wrist_roll`    | ±150°                             | ±157.2°      | 無                       | 無               | 接到夾爪馬達的線；取整的數值，需實機確認         |
| `gripper`       | −10° 到 100°，LeRobot 的 0 到 100 | 相同         | −12°、+121.5°            | 閉合、+130.5°    | `so101.usda`，不變                               |

`assets/robots/so_follower/check_joint_stops.py` 在網格上找機構限位：從零點姿勢一次只轉一個關節，其他關節維持零點，直到它帶動的連桿和它掛著的連桿，重疊比零點時多出 5 mm³。只要有範圍離任一種手臂的限位不到 3.5°，它就會失敗；`elbow_flex` 例外，只要停在這隻手臂的限位之前。角度的正方向和 `so_follower_zero_pose.py` 印出的相同；夾爪的角度則是從各模型自己的閉合姿勢算起。

網格判斷不了的部分：

- _`wrist_roll` 的接線。_ 沒有零件會擋住這個關節，擋住它的是從手腕接到夾爪馬達的線，而模型都沒畫出接線。校正前先用手把手腕轉到 ±150°；如果線會拉緊，就把範圍收窄到線不緊的角度。
- _肩部和手肘的接線。_ 肩部那一圈線，可能在 `shoulder_lift` 或 `elbow_flex` 到達限位前就先拉緊或被夾住。在 `so_follower_home.py` 把各關節推到限位時，要看著接線。
- _`shoulder_lift` 只有 3.5°。_ 螺絲頭和列印誤差可能讓實機的限位提早出現。推到的限位比表列範圍窄時，`so_follower_home.py` 會印出 `note:`；這時把 `build_so_follower.py` 的 `JOINT_LIMITS_DEG` 改成同樣的值並重建，模擬才不會去到實機到不了的地方。
- _`elbow_flex` 沒有餘量。_ 這隻手臂的網格到 +90.5° 前臂都還沒碰到上臂，但 SO-100 的網格在 +90° 就碰到，列印誤差也可能讓實機到不了 90°。這時 `so_follower_home.py` 同樣會印出 `note:`，處理方式同上。
- _裝了 insert 之後夾爪的閉合角度。_ `so_follower_home.py` 把 homing 時夾住的閉合姿勢當成 0，所以校正不受影響；模擬裡的閉合角度可能差幾度。
- _姿勢。_ 關節範圍擋不住手臂碰到桌面、燈箱牆面或 C920 的支架：前臂水平時，`shoulder_lift` 在 +38.5° 碰到桌面；上臂直立時，`elbow_flex` 在 +50° 碰到桌面。這些都和其他關節的角度有關，要靠任務的規劃、`max_relative_target`，以及手放在電源旁邊來避免。

對任務的影響，Newton benchmark，每個任務 20 回合、seed 0，使用[質量](#質量)一節的慣量、關閉 midphase，並讓夾爪、托盤和牌架使用 [PLA 摩擦](#夾爪摩擦)：ReachSingle、ReachFixed、ReachRandom、TrayRound 和 TrayRect 維持 20/20；Stand 降到 15/20、RackOne 降到 3/20、RackTwo 降到 0/20。這三項修改之前，同樣的範圍是 15/20、3/20 和 0/20，而用 `so101.usda` 的範圍時三者都是 20/20。這幾個 scripted policy 立起牌時，會把手腕轉得很多、手肘彎過 85°：只要 `elbow_flex` 改回 ±96.8° 或 `wrist_roll` 改回 ±157.2° 其中一個，三者就都回到 20/20，所以是兩者同時收窄造成的（這是三項修改之前量的）。失敗訊息是 "no quarter turn brings the grasp within reach" 或 "the tile keeps toppling once stood up"。之前錄的回合在這些地方會超出新範圍：`dataset/sim_raw/pick_place` 的 Newton 回合 `wrist_roll` 到 −153°，`dataset/sim_raw/sequence` 的 `elbow_flex` 到 96.8°、`wrist_roll` 到 157°；ReachSingle 的 pilot 則都在範圍內。

牌架任務共用的立牌動作（`archive/v0/src/env/lightbox/newton/stand_tile.py`）現在已在這些範圍內完成：放開牌後，gripper 不再往手臂方向退出（那會讓 `elbow_flex` 超過 85° 並把牌撞倒），並且先轉到零點姿勢再去預備姿勢，手指就不會往下掃倒立著的牌。2026-10-03 修改後，每個任務（含 Pick、Sequence）在 seed 0 都是 20/20；seed 1 除了 RackTwo 29/30，其餘都是 30/30，那次失敗是牌架旁的一張牌兩次都沒夾到。

## 夾爪摩擦

夾爪的碰撞形狀，以及腕部相機支架的四個 box collider，都綁定 `so101.usda` 的 `/so101/Physics/PhysicsMaterial_1`。`build_so_follower.py` 的 `JAW_FRICTION` 把它設成下表的值；這些值取自 `scripts/lightbox/build_trays.py` 的 `PLA_FRICTION`，列印的托盤和牌架也用同一組（見燈箱的[模擬器注意事項](../../../../archive/v0/assets/scenes/lightbox/README_zh_hant.md#模擬器注意事項)）：

| 屬性                                | 值    | 誰會讀                                       |
| ----------------------------------- | ----- | -------------------------------------------- |
| `physics:staticFriction`            | 0.25  | PhysX                                        |
| `physics:dynamicFriction`           | 0.2   | PhysX；Newton 把它當成 MuJoCo 唯一的滑動摩擦 |
| `physxMaterial:frictionCombineMode` | `min` | PhysX，透過 `PhysxMaterialAPI`               |

它們取代 `so101.usda` 兩者都是 1.0 的值。那個 1.0 來自 MuJoCo Menagerie 的 `so101.xml`，`collision_gripper` 類別直接給了這個值，沒有寫出處。扭轉摩擦 0.005、滾動摩擦 0.0005、`condim` 6、`priority` 1 和 `solref` 0.01 維持 `so101.usda` 的值。牌本身的靜摩擦 0.5、動摩擦 0.4（暫定值，見 `assets/objects/mahjong`）不會用在夾爪接觸上，只影響牌在泡棉墊、托盤和牌架上的滑動。

**為什麼是這組值。** 還沒有實測。Stoimenov 等人量了乾的 3D 列印 PLA 對研磨過的鋼，負載 30 到 70 N：靜摩擦 0.20 到 0.30、動摩擦 0.14 到 0.23。上面的值是這兩個範圍的中段。鋼不是麻將牌，所以這只代表數量級，不是真正的係數。刻意往偏低的方向取：模擬比實機更夾得住，policy 會學到實機夾不住的抓法，而且要到實機上才會發現，那時資料已經錄好、policy 也訓練完了；模擬比實機更夾不住，只是讓模擬裡的抓取變難。

**為什麼用 `min`。** 夾爪接觸時，MuJoCo 只用夾爪的摩擦，因為夾爪碰撞形狀的 `priority` 比較高。PhysX 預設把兩個材質取平均，配上牌的 0.4 會得到 0.3；用 `min` 則取較小的，也就是夾爪的 0.2，和 MuJoCo 一致。兩個材質的合併模式不同時，PhysX 採用較大的那個模式，而 `min` 排在牌預設的 `average` 之上。

**對任務的影響。** scripted policy 在較低的摩擦下一樣抓得住。Newton，seed 0，在 session layer 覆寫夾爪材質：

| 夾爪摩擦 | TrayRect，10 回合 | Stand，20 回合 | RackOne，20 回合 |
| -------- | ----------------- | -------------- | ---------------- |
| 1.0      | 10/10             | 12/20          | 5/20             |
| 0.5、0.3 | 10/10             | 沒跑           | 沒跑             |
| 0.2      | 10/10             | 15/20          | 3/20             |
| 0.15     | 10/10             | 沒跑           | 沒跑             |

Stand 和 RackOne 的差異落在它們本來的變動範圍內，這兩個任務主要受[關節範圍](#關節範圍)限制。
夾爪、托盤和牌架都用這組值，跑 `archive/v0/scripts/newton/benchmark_newton_tasks.sh` 的任務，每個 20 回合、seed 0：ReachSingle、ReachFixed、ReachRandom、TrayRound、TrayRect 20/20，Stand 15/20，RackOne 3/20，RackTwo 0/20。

**限制。**

- 係數是 PLA 對鋼、負載 30 到 70 N 量到的，不是對麻將牌；夾取時的正向力也還不知道。
- 腕部相機支架的碰撞形狀共用這個材質。支架同樣是 PLA；webcam 外殼是另一種塑膠，但它很少碰到東西。
- 這組值只在 Newton 上跑過，PhysX 還沒有。

**什麼時候要實測。** 如果在實機上，牌在模擬裡夾得住的情況下，卻從夾爪間滑動或轉動，就代表實際的摩擦比 0.2 還低。那時用 [`experiments/friction`](../../../../experiments/friction/README_zh_hant.md) 的斜面法量測，再依結果設定 `JAW_FRICTION`。
