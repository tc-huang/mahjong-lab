# SO follower，12 V，Vinmooog 腕部 webcam

[English](README.md) | 繁體中文

實體手臂是 SO-100 follower，使用 12 V 的 STS3215 伺服馬達，手腕上用 The Robot Studio 為這台 webcam 設計的支架裝了一台 Vinmooog 1080p webcam。`so_follower_12v_vinmooog.usda` 以 newton-assets 的 SO-101 USD 模擬它，`scripts/lightbox/build_lightbox.py` 產生的每個燈箱場景都用它。

目錄依 LeRobot 的 `so_follower` 命名：`so100_follower` 和 `so101_follower` 兩個 type 背後是同一個 robot class。檔名標出變體：伺服馬達版本和腕部相機。兩代 follower 的運動學相同，伺服參數則跟著馬達版本走；見 [SO-100 和 SO-101](#so-100-和-so-101)。

```
uv run assets/robots/so_follower/fetch_so_arm.py        # the upstream inputs, ~10 MB
uv run assets/robots/so_follower/build_so_follower.py   # the generated files below
uv run assets/robots/so_follower/check_so_follower.py   # re-measure the inputs, check the fit
```

載入任何場景之前，都要先跑前兩行：手臂引用了抓下來的 `so101.usda`，而支架的 mesh 是 build 出來的，沒有 commit。

產生和檢查手臂的 script 就放在手臂旁邊，從 repository 根目錄用 uv 執行，例如 `uv run assets/robots/so_follower/<name>.py`：

| 腳本                   | 用途                                                                |
| ---------------------- | ------------------------------------------------------------------- |
| `fetch_so_arm.py`      | 下載固定版本的 upstream 輸入到 `assets/robots/so_follower/upstream` |
| `build_so_follower.py` | 建立裝上 12 V 伺服參數與 Vinmooog 腕部 webcam 的手臂                |
| `check_so_follower.py` | 重新量測 upstream 網格，檢查 mount 與 webcam 的配合                 |
| `fit_wrist_camera.py`  | 依實機 webcam 的一張畫面，擬合支架繞螺栓的角度和光學傾斜            |
| `build_zero_jig.py`    | 產生零點治具的兩件支架，校正實體手臂用                              |
| `check_zero_jig.py`    | 在 SO-100 和 SO-101 上檢查零點治具                                  |
| `check_joint_stops.py` | 在網格上找各關節的機構限位，並檢查關節範圍                          |

| 檔案                                      | 內容                                                                                     | 是否追蹤 |
| ----------------------------------------- | ---------------------------------------------------------------------------------------- | -------- |
| `so_follower_12v_vinmooog.usda`           | 手臂，由 script 產生；引用 `upstream/newton_robotstudio_so101/usd_structured/so101.usda` | 是       |
| `vinmooog_webcam.usda`                    | webcam，由 script 產生                                                                   | 是       |
| `webcam_mount_wrist.usdc`                 | 上游的 `Webcam_Mount_Wrist.stl`，換算成公尺、維持 STL 座標系，由 script 產生             | 否       |
| `zero_jig_rear.stl`、`zero_jig_front.stl` | [零點治具](#零點治具)的兩件支架，由 script 產生                                          | 否       |
| `upstream/sources.toml`                   | 上游輸入，各自釘在特定 commit                                                            | 是       |
| `upstream/<name>/`                        | 抓下來的輸入                                                                             | 否       |

抓下來的檔案不 commit：大多數 mesh 超過 `check-added-large-files` 的 1 MiB 上限。`assets/robots/so_follower/fetch_so_arm.py` 會把每個檔案和釘住 commit 裡的 git blob SHA-1 比對，Git LFS 物件則和 pointer 裡的 SHA-256 比對，所以抓下來的每個檔案都和上游逐 byte 相同。只有在 `sources.toml` 裡對應的項目改變，或加上 `--force` 時，才會重新下載該目錄。每個抓下來的目錄也會有一個 `.source.json`，記錄它是用哪個項目抓的。

## 這裡使用的模型

`so_follower_12v_vinmooog.usda` 引用 `newton_robotstudio_so101` 的 `usd_structured/so101.usda` 並 override 它，保留該檔案的 prim 路徑、關節名稱、範圍和零點、link、碰撞形狀以及 MuJoCo 屬性，但不保留它的質量。

### 為什麼用 SO-101 的模型

- **只有 SO-101 有給 Newton 用的 USD。** 燈箱跑在 Isaac Lab 搭 Newton 上，載入的是 USD。newton-assets 在釘住的 commit 和 2026-10-01 的 `main` 上都只有 `robotstudio_so101`，沒有 SO-100。SO-100 的模型只有沒有 actuator 的 `so100.urdf`，以及 Menagerie 的 `trs_so_arm100` MJCF；[現有的模型](#現有的模型)列出的來源都沒有把它們轉成 USD。
- **場景是仿照 NVIDIA 的 SO-101 workshop。** 燈箱是仿照 [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) 的場景建立的；見 [`assets/scenes/lightbox`](../../scenes/lightbox/README_zh_hant.md)。
- **和 LeRobot 的介面一致。** LeRobot 0.6.1 用同一個 `SOFollower` class 驅動 SO-100 和 SO-101，馬達名稱是 `shoulder_pan` … `gripper`；開啟 `use_degrees` 時，0 度在每個校正範圍的中間。SO-101 模型的關節名稱相同，零點也在每個範圍的中間，所以 `src/data/sim_to_lerobot.py` 只要換算單位就能轉換錄下來的關節值。`so100.urdf` 的名稱相同，但零點是 old calibration；`trs_so_arm100` 兩者都不同。

這個替代沒有反映的部分，見 [SO-100 和 SO-101](#so-100-和-so-101)：`so100.urdf` 的 link 比較重（0.608 kg 對 0.485 kg），關節範圍也不同。

### 改了什麼、為什麼

- **腕部相機。** `gripper` 底下的 `camera_mount` body：停用它的 Menagerie mesh 和兩個 box collider，改掛上 The Robot Studio 的 Vinmooog 支架、webcam、四個和 `so101.usda` gripper collider 相同設定方式的 box collider，以及它們的質量。它仍然固定在 `gripper` 上。原因：實體手臂裝的是這個支架上的這台 webcam，不是 Menagerie 的相機支架；這樣在模擬中訓練的 policy 看到的畫面，才會和在硬體上看到的一樣。見[腕部相機](#腕部相機)。
- **固定夾爪。** 停用 `wrist_roll_follower_so101_v1` 的 mesh，改畫 SO-100 的 `Updated_Wrist_Camera_Insert.stl`（`wrist_camera_insert`），材質不變。原因：擁有者的手臂裝的是這個 insert，支架的螺帽就在它上面。它的 STL 和 SO-101 固定夾爪共用座標系，兩者只在指部以下（z < 40 mm）不同，所以沿用 SO-101 固定夾爪的 collider。
- **六個 actuator 和對應關節的伺服參數。** 原因：實體伺服馬達是 12 V 的 STS3215，以 LeRobot 的 P 16 驅動；`so101.usda` 的 kp 998.22 是從 datasheet 算出來的，不是量測值。這組數值來自 BAM 對 12 V 伺服馬達錄製資料的擬合。見[伺服馬達](#伺服馬達)。
- **每個 link 的質量**，連同重心和慣量。原因：`so101.usda` 的質量是來源不明的估計值，而組裝好的手臂秤起來約 1 kg；這裡改由網格、線材密度、擁有者的 50 % 填充率和每顆伺服馬達 55 g 算出。見[質量](#質量)。
- **手臂關節的範圍**，連同 actuator 的 `ctrlRange`：從 `shoulder_pan` 到 `wrist_roll` 依序是 ±100°、±100°、±90°、±95°、±150°。原因：實體手臂的校正以零點為中心，伺服馬達也停在同樣的範圍，而這些範圍都在 SO-100 和 SO-101 的機構限位以內；`so101.usda` 的 `elbow_flex` 超過了前臂碰到上臂的角度，而 `elbow_flex` 要到得了擁有者選的休息姿勢 90°。見[關節範圍](#關節範圍)。
- **顏色**：十一個列印件的材質改成 Bambu Lab PLA Basic Gold（10401），`#E4BD68`；STS3215 伺服馬達維持黑色。原因：實體手臂就是用這個顏色列印的，每個場景看到的也就是同一支手臂。
- **`/so101` 上的 `simulator` variant set。** 預設的 `newton` 保留 `so101.usda` 的 MuJoCo actuator 和固定到世界的 fixed joint，讓 Newton 直接載入。`isaaclab` 停用 `/so101/Physics` 底下的六個 `MjcActuator` 和 `/so101/Geometry/base/PhysicsFixedJoint`：Isaac Lab 不論用 PhysX 或 Newton，都以自己的 PD actuator 驅動關節，並且自己把手臂放到每個 env、固定 root（`fix_root_link`）。同樣在 `/so101/Physics` 底下的碰撞物理材質則保留，兩種模擬器因此用同一組摩擦。`src/env/lightbox/isaaclab/env_cfg.py` 以 `variants={"simulator": "isaaclab"}` spawn 它。原因：兩種模擬器共用同一個手臂檔案，兩邊的差異也都寫在這裡，一眼就看得到。
- **夾爪的摩擦**：靜摩擦 0.25、動摩擦 0.2，取代原本的 1.0，並讓 PhysX 取兩個材質中較小的值。原因：`so101.usda` 的 1.0 沒有註明出處，又是 3D 列印 PLA 文獻值的好幾倍；模擬裡比實機更夾得住，會讓 policy 學到實機夾不住的抓法。見[夾爪摩擦](#夾爪摩擦)。

沒有改的部分：SO-101 的 link 和碰撞形狀，以及夾爪的範圍。`/so101` 上的 `customData["sources"]`、`customData["servo"]`、`customData["masses"]`，以及 `/Webcam` 上的 `customData["webcam"]["source"]`，記錄了[資料來源](#資料來源)列出的各項輸入。

## 腕部相機

### 支架的安裝位置

1. **用哪些零件。** 上游的 [README](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md) 列了兩個列印件：`Updated_Wrist_Camera_Insert.stl` 是帶有螺帽槽的 SO-100 固定夾爪，註明「SO-101 不需要」；`Webcam_Mount_Wrist.stl` 用一根 M3 x 12 鎖在那顆螺帽上，再用兩根 M3 x 35 固定 webcam。擁有者的手臂兩個都裝了：insert 就是它的固定夾爪。
2. **固定片鎖在哪裡。** 在 STL 上量了固定片的平面和孔位，以及 insert 唯一的螺帽槽：在 y = -24.00 mm 的外側面上，x = -5.0、z = 23.40。insert 的 STL 和 SO-101 固定夾爪（`wrist_roll_follower_so101_v1`，外側面在 y = -24.22，螺帽槽在 x = -5.0 和 3.1、z = 24.35）共用座標系。固定片的平面貼齊 insert 的外側面，孔位對準該螺帽槽的軸線。
3. **朝哪個方向。** 剩下的自由度是繞螺栓的旋轉。上游的照片（`media/cam_mount1.jpg`、`cam_mount2.jpg`，裝在 SO-100 上）顯示固定片的圓頭朝向夾爪尖端，支架臂往後朝手腕延伸，webcam 吊在 gripper 伺服馬達下方；其他任何角度都會讓鏡頭對著手腕或偏向側邊。照片只能大致決定這個角度，所以 2026-10-03 依擁有者的 `gripper_cam` 擬合：用 `scripts/real/compare_camera.py` 疊圖時，固定夾爪比模型偏右 35 到 40 px；把支架繞螺栓轉 -3.5 度（`MOUNT_TURN_DEG`）後輪廓對齊，每轉 1 度夾爪約移動 11 px。鎖緊螺栓後重新擬合，仍是這個角度；見[依實機畫面擬合支架](#依實機畫面擬合支架)。矩陣寫在 `frames()` 裡。
4. **webcam 怎麼放。** 由托架的形狀決定（見[支架](#支架)）：webcam 鏡面朝下，鏡頭外框卡進底板的孔，26 mm 的高度被錐形側壁夾住，背面壓在兩根 M3 x 35 下。商品頁標示的 23 mm 深度（含鏡頭）拆成 3 mm 的外框加 20 mm 的機身，剛好放得進去。同一次擬合發現夾爪在畫面中低了 25 到 30 px：webcam 的光學軸相對機身偏了 2.25 度，以穿過鏡頭的畫面 x 軸為軸（`OPTICS_TILT_DEG`）。機身若傾斜這麼多會切進托架，所以只有相機座標系 `camera_mount/webcam/optics` 帶著這個傾斜。這樣鏡頭的視線會偏離 gripper 軸線 36.1 度，朝向夾爪。
5. **上下顛倒。** 托架其中一側壁留有缺口給夾式底座的頸部通過，在上游的組裝方式裡這決定了 webcam 的 roll。這裡拆掉了夾式底座，模型裡的 webcam 繞鏡頭轉 180 度裝入，所以夾爪會出現在畫面下方。擁有者的 webcam 拍出的畫面方向相反，夾爪在上方，所以在軟體裡把畫面轉 180 度來配合：LeRobot 的相機設定用 `rotation: 180`，`scripts/real/compare_camera.py` 用 `--rotate-180`。內參仍是未旋轉畫面的值。
6. **放進模擬。** 支架和 webcam 掛在 `camera_mount` 底下，它原本就有連到 `gripper` 的 fixed joint。質量是以手臂的 50 % 填充率計算的列印支架（見[質量](#質量)），加上視為均勻長方體的 webcam；collider 則是 webcam、托架、固定片，以及兩者之間的支架臂各一個 box。

`assets/robots/so_follower/check_so_follower.py` 會用抓下來的 mesh 重做第 2 和第 4 步，只要建置 script 裡的任何常數偏差超過 0.01 mm 就會失敗。它也會檢查建好的手臂：支架和 webcam 不會切進固定夾爪、gripper 伺服馬達或活動夾爪；webcam 壓進錐形側壁 46 mm³（也就是夾持的部分），沒有其他重疊；兩個夾爪尖端都落在 webcam 畫面的下半部。

### 依實機畫面擬合支架

照片和量測出的零件只能讓 webcam 的位姿差到幾度以內，表現出來就是夾爪比模擬的 `gripper_cam` 畫的位置差了幾十 px。`assets/robots/so_follower/fit_wrist_camera.py` 用一張實機 webcam 的畫面擬合它。2026-10-03 擬合後，固定夾爪的輪廓到畫面邊緣的平均距離從 7.2 px 降到 4.8 px：

![固定夾爪的輪廓疊在實機 gripper_cam 畫面上，擬合前與擬合後](media/wrist_camera_fit.jpg)

**擬合什麼。**

- _只看固定夾爪。_ 它鎖在支架上，不管關節怎麼動，在 webcam 畫面裡都不會動；活動夾爪會隨開合移動，所以不納入。`check_so_follower.py` 會印出兩個夾爪尖端在感光元件上的位置：在活動夾爪左邊的就是固定夾爪。
- _評分方式。_ 把 insert 的 mesh 透過模型的相機投影，輪廓上每一點取到畫面中最近邊緣（OpenCV Canny）的距離，上限 10 px，避免桌面和線材把擬合拉走；分數是平均值。
- _兩個角度。_ `MOUNT_TURN_DEG` 是繞螺栓的角度，也是照片沒能決定的那個自由度，讓夾爪在畫面中左右移動，每度約 11 px。`OPTICS_TILT_DEG` 繞穿過鏡頭的畫面 x 軸，讓夾爪上下移動。讓 webcam 機身傾斜也能上下移動，但在 `check_so_follower.py` 裡會切進托架；webcam 內部的鏡頭或感光元件裝歪則不會，所以傾斜只加在相機座標系上。搜尋範圍是模型目前角度的 ±3 度，間隔 0.25 度。

**步驟。**

1. 用目前建好的模型渲染參考畫面：`gripper_cam` 的第 0 幀只看得到夾爪，正是擬合需要的。在本機 CPU image 跑一個 Newton 回合就夠：

   ```sh
   OUT_DIR=$PWD/dataset/sim_raw/camera_check bash scripts/newton/record_pick_place.sh --episodes 1
   PYTHONPATH=src uv run python -m data.sim_to_lerobot dataset/sim_raw/camera_check \
     --repo-id local/camera_check --root dataset/camera_check --include-failed
   ```

2. 鎖緊支架的螺栓，把夾爪打開到尖端相距約 16 mm（第 0 幀的夾爪值 9.1），讓手臂保持不動，在 `compare_camera.py` 按 `s` 存一張轉正並透過場景鏡頭重新映射的畫面：

   ```sh
   uv run scripts/real/compare_camera.py --camera <index> --key gripper_cam \
     --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset dataset/camera_check --episode 0 --frame 0
   ```

3. 擬合。程式會印出兩個角度各要改多少、改完的值，並寫出 `<畫面>_fit.png`，黃線是目前的輪廓、綠線是最佳擬合：

   ```sh
   uv run assets/robots/so_follower/fit_wrist_camera.py \
     outputs/compare_camera/<time>_gripper_cam_real_remapped.png
   ```

4. 把 `MOUNT_TURN_DEG` 和 `OPTICS_TILT_DEG` 寫進 `build_so_follower.py`，依序跑 `build_so_follower.py`、`check_so_follower.py` 和 `scripts/lightbox/build_lightbox.py`，重新渲染參考畫面（步驟 1）再擬合一次：兩個角度的最佳修正都應該是 0。

**注意事項。**

- _螺栓沒鎖緊。_ 支架只靠一根螺栓，會繞它轉。鎖緊前拍的畫面擬合出的光學傾斜，和鎖緊後差了約 6 度；請先鎖緊，並在疊圖畫面中推推支架，確認固定夾爪不會動。
- _畫面模糊。_ 模糊畫面的邊緣幾乎分不出角度：清晰度（Laplacian 的變異數）低於 150、最佳的幾組散布超過 1 度、或最佳解落在搜尋範圍邊界時，程式會警告。這裡有一張模糊畫面把最佳解擬到偏了 3 度。
- _參考畫面過期。_ 改了模型就要重新渲染參考畫面；之前渲染的資料集用的是舊相機。
- _畫面方向。_ 擁有者的 webcam 拍出的畫面和模型上下顛倒，所以要加 `--rotate-180`（見上面第 5 步）。

### 支架

以下尺寸是在 STL 上量的：

| 特徵         | 量測值                                                     |
| ------------ | ---------------------------------------------------------- |
| 固定片       | 22 × 17 × 8 mm，平面法向量 (0, 3, -2) / √13                |
| 螺栓孔       | Ø3.4，距固定片圓頭 11 mm，有 3 mm 深的沉頭孔容納螺栓頭     |
| 托架底板     | 厚 4 mm，有一個 Ø20 的鏡頭孔，底面為圓弧，和螺栓孔對齊     |
| 托架側壁     | 底部間距 27 mm，20 mm 高處為 25.4 mm：夾住 webcam 的 26 mm |
| M3 x 35 兩根 | 沿 y 方向穿過兩側壁，在底板上方 21.5 mm，越過 webcam 背面  |

支架用 Bambu Lab PLA Basic Black（10101）列印，和托盤、牌架相同，算圖也沿用它們的估計值：sRGB `#262626`，帶一點光澤。它的材質是 `/so101/Looks/PLABlack`，放在 `/so101/Materials` 之外，所以手臂的金色不會影響它，維持黑色。質量以手臂的 50 % 填充率、1240 kg/m³ 計算（見[質量](#質量)）：13.4 g。STL 有一個沒封閉的小洞，只在計算體積時補起來。

### Webcam

找不到這台 webcam 的 3D 模型；Printables 和上游上的 Vinmooog 模型都只是它的支架。這裡把它畫成 70 × 26 mm 的跑道形，深 20 mm，前後邊緣導圓角，加上 Ø19 × 3 mm 的鏡頭外框和 Ø11 的鏡片。沒有夾式底座、頸部和 USB 線。

`vinmooog_webcam.usda` 的座標系和 USD 的相機慣例相同：原點在鏡頭前緣，視線朝 -z，畫面上方為 +y。燈箱場景裡的 `gripper_cam` 就放在它的原點。

| 規格                | 數值                   | 來源                                                           |
| ------------------- | ---------------------- | -------------------------------------------------------------- |
| 機身                | 70 × 26 × 23 mm        | 商品頁圖示，23 mm 含鏡頭                                       |
| 鏡頭外框            | Ø19 × 3 mm             | 從圖示估計，並以托架核對                                       |
| 解析度              | 1920 × 1080，30 fps    | 商品頁                                                         |
| 焦距                | 3.6 mm                 | 商品頁                                                         |
| 感光元件            | 未公布                 |                                                                |
| USD aperture        | 2.71 × 2.03 mm         | 2026-10-03 在 640 × 480 下實測：焦距 850 px，水平視角 41.25 度 |
| 質量                | 18 g                   | 實際秤重，不含夾式底座                                         |
| 鏡頭在 gripper 座標 | (-5.2, 68.3, -26.0) mm | 計算值                                                         |

script 裡的 `WEBCAM_CAMERA` 是[校正](../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)出的視角；鏡頭的畸變和主點 (373, 214) 沒有模擬。

## 質量

`assets/robots/so_follower/build_so_follower.py` 從每個 link 上畫出的網格，算出它的質量、重心和慣量，取代 `so101.usda` 的數值。`so101.usda` 另外以 `newton:inertia` 給每個 link 完整的慣量張量，Newton 的 importer 會優先讀它，而不是 `physics:diagonalInertia`；build 會把它 block 掉，讓 Newton 和 PhysX 都使用下面的慣量：

- 每個列印件以 1240 kg/m³ 的 50 % 計算：擁有者用 Bambu Lab PLA Basic、50 % 填充列印手臂，密度的出處寫在燈箱的[放置托盤](../../scenes/lightbox/README_zh_hant.md#放置托盤)；
- 每顆 STS3215 以 55 g 計算，這是擁有者給的數值，均勻分布在它的網格裡；
- webcam 以秤得的 18 g 計算，視為均勻長方體（見 [Webcam](#webcam)）。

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

**對任務的影響。** 一開始，換成這些慣量後，Newton 上所有要抓牌的任務都失敗了，但原因不在慣量本身，而是它觸發了 Newton 1.6.0 的一個 bug：`SolverMuJoCo` 在 MuJoCo compile 之後改寫每個 body 的慣性座標系，MuJoCo 的碰撞 BVH 卻還留在 compile 時的座標系。`gripper` 的兩個座標系剛好差 180°，BVH 不再包住固定夾爪，MuJoCo 的 midphase 就把固定夾爪和牌的接觸丟掉了。`src/env/lightbox/newton/scene.py` 的 `Sim` 現在關閉 MuJoCo 的 midphase；追查過程見[紀錄](../../../src/env/lightbox/notes/2026-10-03-gripper-inertia-and-midphase.md)。修正後，用 `scripts/newton/benchmark_newton_tasks.sh` 的任務量測，每個任務 20 回合、seed 0，這些慣量和 `so101.usda` 的慣量成績相當：ReachSingle、ReachFixed、ReachRandom、TrayRound、TrayRect 兩者都是 20/20，Stand 12/20 對 10/20，RackOne 5/20 對 6/20，RackTwo 都是 0/20。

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

kt、R、error_gain_ratio 等是 m1 的擬合值，放在 build script 的 `BAM_M1`；error_gain 0.166 和 max_pwm 0.97 是同一個 commit 裡 `bam/feetech/actuator.py` 的 `STS3215Actuator` 常數。`newton:damping` 依照轉換器的寫法，填入以「度」為單位的 damping；其他 `newton:` 關節屬性則填入和 `mjc:` 相同的數值。`src/env/lightbox/isaaclab/env_cfg.py` 也用同一組數值設定 Isaac Lab 的 PD drive。

### 把 m1 對應到 MuJoCo

`STS3215Actuator.compute_control` 對 duty cycle 執行韌體的比例控制律，`VoltageControlledActuator.compute_torque` 則是馬達本身：

```
duty   = clip(error_gain × error_gain_ratio × P × (goal − q), ±max_pwm)
torque = kt × (12 V × duty − kt × q̇) / R
```

未飽和時，扭矩是 kp × (goal − q) − (kt² / R) × q̇，kp 如上表；飽和時是 ±max_pwm × 12 V × kt / R，也就是 forcerange。一個用這組 kp 和 forcerange、再把 kt² / R 放進關節 damping 的 MuJoCo position actuator，就是同一條控制律。

BAM 自己在 `ca3b3a3` 的 `python -m bam.to_mujoco --kp 16 --vin 12` 會給出 kp 16.94 和 forcerange 6.58，這支手臂之前用的就是這組。它的 `voltage_controlled_to_mujoco` 和上面的控制律有兩處不同：kp 多乘了 max_pwm（這是飽和上限，不是增益），又漏掉 `compute_control` 會乘上的 error_gain_ratio；forcerange 則沒有乘上 max_pwm。它的 damping、armature 和 frictionloss 是一致的。

m1 有兩個部分在 MuJoCo 裡沒有對應：韌體會把內部目標以最多 max_velocity 的速度移向指令目標，指令也要經過 command_delay 才會送達。`src/env/lightbox/newton/scene.py` 的 `Sim` 從 `customData["servo"]` 讀取這兩項並套用：速率限制在每個 substep 套用，延遲則四捨五入成整數個 substep，在 240 Hz 下是一個。m1 的 q_offset 是被擬合那顆伺服馬達的編碼器偏移，所以沒有採用。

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

2026-10-03 在 `isaaclab3-newton-cpu:c9f9e22` image 裡，用 `src/env/lightbox/newton/scene.py` 的場景和[質量](#質量)一節的質量量測。Newton 的 MuJoCo 模型套用了上面所有的數值。以零點姿勢作為目標維持 2 秒後，`shoulder_lift` 下垂 1.77°、`elbow_flex` 1.45°、`wrist_flex` 0.32°，手臂各 body 最多移動 14.5 mm：伺服馬達沒有積分項，所以會停在目標前方，差距是負載除以 kp。在實體手臂上也一樣，目標並不是手臂最後停下的位置。

scripted policy 先規劃想要到達的關節位置，再送出補償這段差距的目標，實體手臂上的 policy 也能這樣做：`scene.py` 裡的 `ServoFeedforward` 在每個目標上加上模型的重力扭矩，以及反電動勢 damping 乘以規劃速度，再除以 kp。加上它之後，手臂維持零點姿勢的誤差是 0.08 mm，低於 `env.lightbox.newton.scene --headless` 的 2 mm 上限，跟隨移動目標的誤差約為每個關節 1°。它無法得知的是摩擦的方向（最多 0.2 N m 除以 kp，約每個關節 0.6°）以及接觸負載；policy 為這些留了餘裕（見 `assets/scenes/lightbox/README_zh_hant.md`）。

作為對照，Menagerie 的 kp 998.22 直接以姿勢本身作為目標，就能把零點姿勢維持在 0.33 mm 以內，這是 P 16 的 STS3215 做不到的（2026-10-01 以 `so101.usda` 的質量量測）。

## 零點治具

兩件列印的支架在扭力關閉時，把手臂撐在模擬的零點姿勢（每個關節都是 0），讓 `scripts/real/so_follower_home.py` 在這個姿勢設定各馬達的 homing offset，並把各關節的範圍置中在這個姿勢上。它取代用尺和水平儀目測擺姿勢，後者會隨扶手臂的人而變。同一組支架適用 SO-100 和 SO-101，不論是哪一種固定夾爪，或裝了相機 insert。

```
uv run assets/robots/so_follower/fetch_so_arm.py        # 包含檢查用的 SO-100
uv run assets/robots/so_follower/build_so_follower.py
uv run assets/robots/so_follower/build_zero_jig.py      # zero_jig_rear.stl、zero_jig_front.stl
uv run assets/robots/so_follower/check_zero_jig.py --render assets/robots/so_follower/media/zero_jig.jpg
```

![SO-100 在零點姿勢、放在兩件支架上，從右側和右前方看](media/zero_jig.jpg)

![兩件支架單獨的樣子，以及在這裡建置的手臂、SO-101 原廠固定夾爪上，穿過各 pad 的剖面](media/zero_jig_detail.jpg)

### 接觸哪裡

| Pad | 決定的關節                 | 接觸的面                                                | 靠什麼保持接觸     |
| --- | -------------------------- | ------------------------------------------------------- | ------------------ |
| A   | `shoulder_pan`             | `shoulder_lift` 馬達前側大面的上方 14 mm                | 用手把肩部轉到貼平 |
| B   | `shoulder_lift`            | elbow 馬達的底面，`shoulder_lift` 軸前方 21 到 38 mm 處 | 手臂往前傾         |
| C   | `elbow_flex`               | `wrist_flex` 馬達的底面                                 | 前臂的重量         |
| D   | `wrist_flex`、`wrist_roll` | 夾爪馬達的下端面，穿過固定夾爪底部的孔                  | 夾爪的重量         |

| 支架   | 承載的 pad | 怎麼定位                           | 尺寸（mm）     | 體積    |
| ------ | ---------- | ---------------------------------- | -------------- | ------- |
| 後支架 | A、B       | 底板後緣頂住底座前方兩個凸耳的前緣 | 74 × 80 × 219  | 102 cm³ |
| 前支架 | C、D       | 細柱插進固定夾爪底部的孔           | 166 × 80 × 224 | 166 cm³ |

`gripper` 不需要 pad：活動夾爪在上方，重力會讓它閉合，正是 `so_follower_home.py` 預期的姿勢。

- _只碰伺服馬達外殼和底座。_ 兩代的連桿不同，固定夾爪也不同，STS3215 則相同。`check_zero_jig.py` 在零點姿勢比對 SO-100 和 SO-101：治具接觸的每個面都在 0.2 mm 以內，底座離桌面 8 mm 以內的輪廓也相同，兩代凸耳前緣都在 25.80 mm。例外是 `wrist_roll` 馬達，兩代相差 24 mm、轉了 10°，所以 pad D 改從再往外一顆的夾爪馬達，同時決定 `wrist_flex` 和 `wrist_roll`。後支架的底板只頂住凸耳前緣，不包覆底座。
- _避開接頭那一面。_ STS3215 的兩個接頭在舵盤對面那一面（SpotPear 的照片），在肩部、elbow 和手腕的馬達上朝左，在夾爪馬達上朝右；接線沿手臂左側和連桿上緣走（The Robot Studio 的 SO-100 照片）。所有模型都沒畫出接線。pad A 和 C 離左側面留 4 mm，兩件支架都在手臂中線的正下方。
- _靠重力，再用手輕壓。_ 扭力關閉時，`shoulder_lift`、`elbow_flex` 和 `wrist_flex` 在零點姿勢都會往前倒，所以 pad B、C、D 朝上、承接手臂的重量。一個平面繞著和 pad 平行的軸轉動時，會整面同時碰到 pad，而且正好在 pad 設計的角度，所以手臂會剛好停在那裡。pad D 跨在 `wrist_roll` 軸的兩側，所以 `wrist_roll` 往哪邊轉都會被擋住。不過重量很小：`check_zero_jig.py` 依手臂的質量算出 pad B 受 0.64 N、C 受 1.16 N、D 受 1.69 N，重力力矩分別是 0.019、0.155 和 0.143 N m，而從外面轉動減速箱可能需要更大的力矩。所以要用手把每一節輕壓到 pad 上，不要等它自己落定。
- _力把支架壓向桌面。_ 除了 A，每個 pad 都是垂直受力，所以柱子不需要斜撐。第一版設計把 pad B 放在 elbow 馬達前方，手臂會把後支架推離底座。pad A 會把後支架往前推，而擋住它的只有手：手臂放上去時，約 0.4 N 就能讓它滑動或翻倒。
- _pad A 放在較靠近軸的面。_ pad A 若有間隙，`shoulder_pan` 會轉過去補上，0.1 mm 就差 0.5°；面若凸出，只會把後支架往前推。所以 pad A 放在 SO-101 的面上；SO-100 的面多凸出 0.2 mm，會把後支架往前推這麼多，其他 pad 都不受影響。
- _兩件，各有底板。_ pad C 和 D 朝上，只有高度要準；細柱插進孔就定住了前支架，pad C 也跟著到位。兩件都站在 6 mm 厚的底板上，不論有沒有放手臂，都要傾斜超過 10° 才會翻倒：`check_zero_jig.py` 以半密度的 PLA 算出後支架 13° 和 25°、前支架 12° 和 33°。
- _細柱留間隙。_ 三種固定夾爪中 SO-101 的孔最小，放得進直徑 8.98 mm 的圓；SO-100 和 insert 的孔分別是 13.6 和 13.8 mm。細柱直徑 6.98 mm，四周離 SO-101 的孔各 1.0 mm，因為細柱和夾爪都是列印件，兩邊都有公差。
- _直立列印，不需要支撐材。_ 每件都照擺放的方向直立列印：pad 的面印成頂面或牆面，懸空的部分都是 45° 以上的斜面，`check_zero_jig.py` 會檢查。pad A 只蓋住那一面上方 14 mm：肩部支架到那一面可用區域下方 3 mm，pad A 下面的斜面要避開它。

### 使用方式

1. 兩件都用 PLA，照擺放方向直立列印，不需要支撐材，也不需要組裝。
2. 底座和兩件支架放在同一個平面上。拿掉泡棉墊：前支架底下差 0.5 mm 的高度，前臂就會傾斜 0.2°。
3. 開始 `scripts/real/so_follower_home.py`（[`experiments/mahjong`](../../../experiments/mahjong/README_zh_hant.md) 的 ReachSingle 步驟 4）。出現 "Hold the arm on the zero jig" 時：
   1. 把後支架往後推，直到底板碰到兩個凸耳，之後一隻手一直按住它；
   2. 另一隻手扶著手臂，轉動肩部，直到 `shoulder_lift` 馬達的前側大面剛好平貼 pad A；
   3. 讓手臂往前靠到 pad B 上；
   4. 扶著夾爪，把前支架放到手臂下方，再放下夾爪，讓細柱伸進固定夾爪的孔、前臂落在 pad C 上；
   5. 把夾爪、前臂和上臂分別輕壓到 pad D、C、B 上，確認每個 pad 和面之間都沒有透光、沒有接線壓在 pad 下、後支架仍然碰著凸耳、夾爪是閉合的，再按 Enter。
4. 把手臂抬起、拿走支架，繼續腳本的方向和限位檢查。

### 限制

- 還沒有列印，也還沒在實體手臂上試過。這裡的數字都是幾何計算。
- 除了細柱，依決定不考慮列印公差：pad 直接畫在面上。高度誤差每 0.1 mm 的代價：`shoulder_lift` 0.2°（pad B 離它的軸 29 mm）、`elbow_flex` 0.04°、`wrist_flex` 0.07°、`shoulder_pan` 0.25°（跨 pad A 的 23 mm），以及 `wrist_roll` 0.8°（跨細柱的 7 mm），這是最弱的一項。ReachSingle 步驟 15 的 `gripper_cam` 疊圖會把 `wrist_roll` 的誤差顯示成畫面傾斜。
- 模型沒有畫接線；接線若壓在 pad 下，會把面墊高。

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

牌架任務共用的立牌動作（`src/env/lightbox/newton/stand_tile.py`）現在已在這些範圍內完成：放開牌後，gripper 不再往手臂方向退出（那會讓 `elbow_flex` 超過 85° 並把牌撞倒），並且先轉到零點姿勢再去預備姿勢，手指就不會往下掃倒立著的牌。2026-10-03 修改後，每個任務（含 Pick、Sequence）在 seed 0 都是 20/20；seed 1 除了 RackTwo 29/30，其餘都是 30/30，那次失敗是牌架旁的一張牌兩次都沒夾到。

## 夾爪摩擦

夾爪的碰撞形狀，以及腕部相機支架的四個 box collider，都綁定 `so101.usda` 的 `/so101/Physics/PhysicsMaterial_1`。`build_so_follower.py` 的 `JAW_FRICTION` 把它設成下表的值；這些值取自 `scripts/lightbox/build_trays.py` 的 `PLA_FRICTION`，列印的托盤和牌架也用同一組（見燈箱的[模擬器注意事項](../../scenes/lightbox/README_zh_hant.md#模擬器注意事項)）：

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
夾爪、托盤和牌架都用這組值，跑 `scripts/newton/benchmark_newton_tasks.sh` 的任務，每個 20 回合、seed 0：ReachSingle、ReachFixed、ReachRandom、TrayRound、TrayRect 20/20，Stand 15/20，RackOne 3/20，RackTwo 0/20。

**限制。**

- 係數是 PLA 對鋼、負載 30 到 70 N 量到的，不是對麻將牌；夾取時的正向力也還不知道。
- 腕部相機支架的碰撞形狀共用這個材質。支架同樣是 PLA；webcam 外殼是另一種塑膠，但它很少碰到東西。
- 這組值只在 Newton 上跑過，PhysX 還沒有。

**什麼時候要實測。** 如果在實機上，牌在模擬裡夾得住的情況下，卻從夾爪間滑動或轉動，就代表實際的摩擦比 0.2 還低。那時用 [`experiments/friction`](../../../experiments/friction/README_zh_hant.md) 的斜面法量測，再依結果設定 `JAW_FRICTION`。

## 現有的模型

以下是手臂的設計者 The Robot Studio，以及三個模擬器維護者發布的 SO-100 和 SO-101 模型。這裡只抓 `newton_robotstudio_so101` 和腕部支架；其他的列出閱讀時所用的 commit。

```
Onshape CAD (The Robot Studio)
 └─ therobotstudio_so101           URDF + MJCF, generated by onshape-to-robot
     ├─ menagerie_robotstudio_so101  MJCF, cleaned up for simulation
     │   └─ newton_robotstudio_so101   USD, converted by mujoco-usd-converter   ← used here
     └─ nvidia_workshop_so101        USD, conversion steps not documented

SO-ARM100 SolidWorks URDF (The Robot Studio, older layout)
 └─ menagerie_trs_so_arm100        MJCF, simplified
therobotstudio_so100               URDF, current upstream SO-100 file
```

| 名稱                                | 上游，比較時的 commit                                                                                                                                                                                     | 維護者           | 格式       | 有抓 |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------- | ---------- | ---- |
| `therobotstudio_so101`              | [TheRobotStudio/SO-ARM100 `Simulation/SO101`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO101)                                                 | The Robot Studio | URDF, MJCF | 否   |
| `therobotstudio_so100`              | [TheRobotStudio/SO-ARM100 `Simulation/SO100`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO100)                                                 | The Robot Studio | URDF       | 否   |
| `menagerie_robotstudio_so101`       | [mujoco_menagerie `robotstudio_so101`](https://github.com/google-deepmind/mujoco_menagerie/tree/4d038b3feae26ec82b46a4d586379114012a8ac7/robotstudio_so101)                                               | Google DeepMind  | MJCF       | 否   |
| `menagerie_trs_so_arm100`           | [mujoco_menagerie `trs_so_arm100`](https://github.com/google-deepmind/mujoco_menagerie/tree/4d038b3feae26ec82b46a4d586379114012a8ac7/trs_so_arm100)                                                       | Google DeepMind  | MJCF       | 否   |
| `newton_robotstudio_so101`          | [newton-assets `robotstudio_so101`](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/robotstudio_so101)                                                      | Newton           | USD        | 是   |
| `nvidia_workshop_so101`             | [Sim-to-Real-SO-101-Workshop `assets/usd`](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop/tree/ce807d99724cb65671abec01f908a2fcb4a6eab7/source/sim_to_real_so101/assets/usd)                    | NVIDIA           | USD        | 否   |
| `therobotstudio_wrist_cam_vinmooog` | [TheRobotStudio/SO-ARM100 `Optional/Wrist_Cam_Mount_Vinmooog_Webcam`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam) | The Robot Studio | STL        | 是   |

最後一項不是機器人模型，而是 `assets/robots/so_follower/build_so_follower.py` 裝到 `newton_robotstudio_so101` 上的腕部支架。SO-101 是 SO-100 的後繼型號；The Robot Studio 已把 SO-100 的文件標為 deprecated。

### SO-100 和 SO-101

上游 README 說 SO-101「has improved wiring, is easier to assemble (no gear removal) and uses updated motors for the leader arm」。follower 的幾何是在 The Robot Studio commit `5f6d2b8` 的兩個 URDF 上量的，取各檔案的零點姿勢，用 joint frame 和 STL 頂點計算：距離是關節軸之間的距離，夾爪尖端是 gripper link 上離 `wrist_flex` 軸最遠的頂點。

|                                        | SO-100 `so100.urdf`                              | SO-101 `so101_new_calib.urdf`                         |
| -------------------------------------- | ------------------------------------------------ | ----------------------------------------------------- |
| `shoulder_pan` 軸到 `shoulder_lift` 軸 | 30.6 mm                                          | 30.4 mm                                               |
| `shoulder_lift` 軸離底座底面的高度     | 119.0 mm                                         | 119.0 mm                                              |
| `shoulder_lift` 軸到 `elbow_flex` 軸   | 116.0 mm                                         | 116.0 mm                                              |
| `elbow_flex` 軸到 `wrist_flex` 軸      | 135.0 mm                                         | 135.0 mm                                              |
| `wrist_flex` 軸到固定夾爪尖端          | 166.8 mm                                         | 165.9 mm                                              |
| 底座佔地                               | 111 × 96 mm                                      | 111 × 96 mm                                           |
| 質量，底座                             | 1.000 kg                                         | 0.147 kg                                              |
| 質量，shoulder 到活動夾爪              | 0.608 kg                                         | 0.485 kg                                              |
| 零點                                   | old calibration，例如 `shoulder_lift` 0 到 200.5 | 每個範圍的中間                                        |
| 範圍跨度，`shoulder_pan` … `gripper`   | 229.2、200.5、180.0、212.0、360.0、126.1         | 220.0、200.0、193.7、190.0、320.0、110.0              |
| limit 的 effort、velocity              | 每個關節都是 35、1                               | 每個關節都是 10、10                                   |
| 關節名稱                               | `shoulder_pan` … `gripper`                       | 相同                                                  |
| BOM 的 follower 伺服馬達               | 6 顆 STS3215，連到 7.4 V 版本                    | 6 顆 STS3215 7.4 V、1/345 減速比（C001）；12 V 為選配 |

運動鏈的差距在 1 mm 以內。質量是各檔案的估計值，不是實際秤重；`so100.urdf` 的底座是整數的 1.000 kg。範圍是各檔案的 limit；實體手臂校正後的範圍以它自己為準。

上游的 follower 用的 STS3215 有 7.4 V 版本（6 V 下 stall torque 16.5 kg cm）和 12 V 版本（30 kg cm）；SO-101 的 leader 一律是 7.4 V，混用 1/147、1/191 和 1/345 減速比。伺服參數跟著馬達版本走，和手臂是哪一代無關：12 V 的 SO-100 和 12 V 的 SO-101 用同一組參數，7.4 V 的 SO-101 則不行。

### 注意事項

- **⚠ Newton USD 落後 Menagerie。** 它是從 Menagerie commit `da76818`（2026-08-09）轉換的。Menagerie 之後加上了相機支架的 PCB（2026-09-18），並修正了 `wrist_roll` 的上限（2026-09-27），所以 USD 裡還是 ±157.2，Menagerie 則是 −157.2 到 162.8。如果這個關節對你很重要，請用 [mujoco-usd-converter](https://github.com/newton-physics/mujoco-usd-converter) 重新轉換。這裡建置的手臂反正會把 `wrist_roll` 收窄到 ±150；見[關節範圍](#關節範圍)。
- **Gripper 的單位。** LeRobot 把 gripper 回報成 0（閉合）到 100（張開）。這裡的每個模型都改用以弧度為單位的 revolute joint，所以兩者之間要自己換算；錄下來的 episode 由 `src/data/sim_to_lerobot.py` 換算。

## 資料來源

2026-09-30 閱讀；伺服馬達相關來源、SO-100 和 SO-101 的比較，以及 newton-assets 的目錄清單於 2026-10-01 閱讀。可靠度等級：1 是第一手來源（檔案本身），2 是廠商或維護者發布的資料，4 是未經上游審查的社群貢獻。除了 Amazon 商品頁（沒有複製任何內容），以及 STS3215 12 V 錄製資料和 Gregory119 的 repository（未標示授權）之外，所有來源都是 Apache-2.0。

### 手臂

| 來源                                                                                                                                                                             | 版本                                        | 用途                                                                      | 等級 |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------- | ---- |
| [newton-assets `robotstudio_so101`](https://github.com/newton-physics/newton-assets/tree/a0547548eaa966c2f5478bee496c3cfba1fa98fc/robotstudio_so101) `usd_structured/so101.usda` | commit `a054754`                            | 手臂本體（以 reference 引用）；量測螺帽槽所用的固定夾爪 mesh              | 1    |
| [現有的模型](#現有的模型)列出的模型                                                                                                                                              | 該處列出的 commit                           | 模型清單、SO-100 和 SO-101 的比較、注意事項                               | 1    |
| [SO-ARM100 `README.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/README.md)                                                     | commit `5f6d2b8`                            | SO-101 改了什麼；SO-100 的文件已標為 deprecated；follower 的伺服馬達版本  | 1    |
| [SO-ARM100 `SO100.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/SO100.md)                                                       | commit `5f6d2b8`                            | SO-100 的伺服馬達；注意：它的伺服馬達註腳不存在，版本是從連結的商品頁判斷 | 1    |
| [newton-assets](https://github.com/newton-physics/newton-assets) 的頂層目錄，用 GitHub API 列出                                                                                  | commit `a054754`，以及 2026-10-01 的 `main` | 它沒有 SO-100                                                             | 1    |
| LeRobot `lerobot/robots/so_follower/so_follower.py`、`lerobot/motors/motors_bus.py`                                                                                              | 0.6.1，已安裝的版本                         | 馬達名稱，以及 `use_degrees` 把 0 放在校正範圍的中間                      | 1    |
| 本 repository 的擁有者                                                                                                                                                           |                                             | 手臂是使用 12 V STS3215 的 SO-100 follower                                |      |

### 腕部相機

| 來源                                                                                                                                                                                                                                                                                   | 版本                | 用途                                                                                      | 等級 |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | ----------------------------------------------------------------------------------------- | ---- |
| [SO-ARM100 `Webcam_Mount_Wrist.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Webcam_Mount_Wrist.stl)                                                                                    | commit `5f6d2b8`    | 支架的 mesh，以及上面所有支架尺寸                                                         | 1    |
| [SO-ARM100 `Updated_Wrist_Camera_Insert.stl`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/stl/Updated_Wrist_Camera_Insert.stl)                                                                  | commit `5f6d2b8`    | 判斷支架鎖在 SO-101 的哪個螺帽槽；模型中沒有使用                                          | 1    |
| [SO-ARM100 支架的 `README.md`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md)                                                                                                           | commit `5f6d2b8`    | 螺絲規格，以及 SO-101 不需要 insert                                                       | 1    |
| SO-ARM100 [`media/cam_mount1.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount1.jpg)、[`cam_mount2.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/cam_mount2.jpg) | commit `5f6d2b8`    | 支架繞螺栓的角度；注意：照片裡是 SO-100                                                   | 1    |
| [Amazon 商品頁 B0BG1YJWFN](https://www.amazon.ca/dp/B0BG1YJWFN)，產品圖示與規格                                                                                                                                                                                                        | 2026-09-30 時的內容 | 機身尺寸、f = 3.6 mm、1920 × 1080；注意：這是電商商品頁，不是 datasheet，也沒標示感光元件 | 2    |
| 本 repository 的擁有者                                                                                                                                                                                                                                                                 |                     | webcam 拆掉了夾式底座並上下顛倒安裝；支架是黑色 PLA                                       |      |

這個支架是上游 README 為這台 webcam 連結的那一款；webcam 也是它指名的那一款。商品頁自己標示的「Size: 3.74 x 2.12 x 3.26 inches」包含夾式底座，所以沒有採用。

### 零點治具

| 來源                                                                                                                                                                             | 版本                | 用途                                                                                                           | 等級 |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | -------------------------------------------------------------------------------------------------------------- | ---- |
| [SO-ARM100 `Simulation/SO100`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO100) `so100.urdf` 及其 STL                 | commit `5f6d2b8`    | SO-100 的伺服馬達、底座和固定夾爪，擺在 SO-101 的零點姿勢                                                      | 1    |
| [SO-ARM100 `media/Leader_And_Follower_SO100.jpg`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/media/Leader_And_Follower_SO100.jpg) | commit `5f6d2b8`    | SO-100 follower 的接線走向；注意：只是某一位組裝者的走線方式                                                   | 2    |
| [SpotPear ST3215 Servo](https://spotpear.com/shop/Serial-UART-Bus-Magnetic-Encoder-ST3215-Servo-30kg/ST3215-Servo.html)，商品照片與 2D 圖                                        | 2026-10-03 時的內容 | 接頭在舵盤對面那一面、緊鄰軸蓋圓盤；注意：這是經銷商的 Waveshare 品牌伺服馬達商品頁，不是 Feetech 的 datasheet | 2    |
| [Waveshare ST3215 Servo wiki](https://www.waveshare.com/wiki/ST3215_Servo)                                                                                                       | 2026-10-03 時的內容 | 每顆伺服馬達有兩個可串接的接頭；沒有寫位置                                                                     | 2    |

### 伺服馬達

| 來源                                                                                                                                                                                                                                    | 版本                     | 用途                                             | 等級 |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | ------------------------------------------------ | ---- |
| [Rhoban/bam PR #20](https://github.com/Rhoban/bam/pull/20) `bam/params/feetech_sts3215_12V/m1.json`                                                                                                                                     | commit `ca3b3a3`，未合併 | 伺服參數；注意：尚未合併，由貢獻者擬合           | 4    |
| [Rhoban/bam](https://github.com/Rhoban/bam) `bam/to_mujoco.py`、`bam/feetech/actuator.py`、`bam/feetech/record.py`                                                                                                                      | commit `ca3b3a3`         | 匯出方式（照上面的指令執行）；BAM 錄製時使用 D 0 | 1    |
| [STS3215 12 V 錄製資料](https://github.com/T-K-233/bam/releases/tag/sts3215-12v-bam-data-v1)                                                                                                                                            | release `v1`             | PR #20 擬合所用的資料；這裡沒有使用              | 4    |
| LeRobot `lerobot/robots/so_follower/so_follower.py`、`config_so_follower.py`                                                                                                                                                            | 0.6.1，已安裝的版本      | P 16、I 0、D 32；gripper 的扭矩上限              | 1    |
| [SO-ARM100 `joints_properties.xml`、`so101_new_calib.xml`](https://github.com/TheRobotStudio/SO-ARM100/tree/5f6d2b876a53a4872e405b991dd925556c9e38a4/Simulation/SO101)、[PR #141](https://github.com/TheRobotStudio/SO-ARM100/pull/141) | commit `5f6d2b8`         | 沒採用的參數，以及它們的出處                     | 1    |
| [Gregory119/RBE501-RL-arm-project](https://github.com/Gregory119/RBE501-RL-arm-project) `gymnasium_env/calc_actuator_model.py`                                                                                                          | commit `58ae9dd`         | kp 998.22 的計算方式                             | 4    |
| [Open Duck Mini `docs/sim2real.md`](https://github.com/apirrone/Open_Duck_Mini/blob/b23317a/docs/sim2real.md)                                                                                                                           | commit `b23317a`         | kp 17.8 是 7.4 V 伺服馬達的 BAM 匯出結果         | 2    |

### 夾爪摩擦

| 來源                                                                                                                                                                                                                          | 版本                    | 用途                                                                                   | 可靠度 |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- | -------------------------------------------------------------------------------------- | ------ |
| [Stoimenov 等人，Static and Kinetic Friction of 3D Printed Polymers and Composites，Tribology in Industry 46(1) 97-106](https://tribology.rs/journals/2024/2024-1/9-1546.pdf)，doi:10.24874/ti.1546.08.23.10                  | 2024                    | 夾爪的靜摩擦和動摩擦；限制：PLA 對研磨過的鋼、30 到 70 N，不是對麻將牌                 | 1      |
| [MuJoCo Menagerie `robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml)                                                                                   | `main`，2026-10-03 讀取 | `so101.usda` 的 1.0 出自 `collision_gripper` 類別，沒有出處                            | 2      |
| [MuJoCo Modeling 的 Contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html)                                                                                                                                | stable                  | 接觸時採用 `priority` 較高那個 geom 的摩擦                                             | 1      |
| [PhysX 5.6.1 `PxMaterial`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxMaterial.html)、[`PxCombineMode`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/structPxCombineMode.html) | 5.6.1                   | 預設取平均，以及模式不同時取較大的模式；限制：沒有確認 Isaac Sim 6.1 附帶的 PhysX 版本 | 1      |

## 授權

這裡的每個上游都是 Apache-2.0。每個抓下來的目錄都附有上游的 `LICENSE`：newton-assets 是從模型資料夾複製，TheRobotStudio/SO-ARM100 則是從 repository 根目錄複製。本 repository 不重新散布抓下來的檔案。如果你要 commit 或發布其中任何一個，請保留該 `LICENSE` 和既有的聲明，並註明你做了哪些修改（Apache-2.0 第 4 節）。引用硬體時，請使用 TheRobotStudio/SO-ARM100 裡的 [`CITATION.cff`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/CITATION.cff)。

支架 STL 採下載方式取得而不 commit；`webcam_mount_wrist.usdc` 由它衍生（縮放成公尺），基於相同理由列入 gitignore。webcam 模型是這裡自己畫的；除了上面列出的尺寸與規格，沒有從商品頁複製任何內容。`so_follower_12v_vinmooog.usda` 只引用並 override newton-assets 的 `so101.usda`。

零點治具是這裡自己畫的：沒有複製任何幾何，只是把 pad 放在從抓下來的模型量到的面上。SO-100 的檔案是為了 `check_zero_jig.py` 才抓的，不會 commit；SpotPear 的照片沒有複製任何內容。

## 更新釘住的版本

1. 選定新的上游 commit，並閱讀它的 changelog 或 commit 歷史。
2. 把 `upstream/sources.toml` 裡的 `commit` 換成完整 40 字元的 SHA。
3. 執行 `uv run assets/robots/so_follower/fetch_so_arm.py <name>`，它只會重新下載那個目錄。
4. 用 `assets/robots/so_follower/build_so_follower.py` 和 `assets/robots/so_follower/check_so_follower.py` 重新建置並檢查手臂，也重新確認[注意事項](#注意事項)，因為那裡的 ⚠ 描述的是釘住的 commit。
