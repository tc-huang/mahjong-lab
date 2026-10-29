# 腕部相機

[English](wrist_camera.md) | 繁體中文 · [SO follower](../README_zh_hant.md)

## 支架的安裝位置

1. **用哪些零件。** 上游的 [README](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/Optional/Wrist_Cam_Mount_Vinmooog_Webcam/README.md) 列了兩個列印件：`Updated_Wrist_Camera_Insert.stl` 是帶有螺帽槽的 SO-100 固定夾爪，註明「SO-101 不需要」；`Webcam_Mount_Wrist.stl` 用一根 M3 x 12 鎖在那顆螺帽上，再用兩根 M3 x 35 固定 webcam。擁有者的手臂兩個都裝了：insert 就是它的固定夾爪。
2. **固定片鎖在哪裡。** 在 STL 上量了固定片的平面和孔位，以及 insert 唯一的螺帽槽：在 y = -24.00 mm 的外側面上，x = -5.0、z = 23.40。insert 的 STL 和 SO-101 固定夾爪（`wrist_roll_follower_so101_v1`，外側面在 y = -24.22，螺帽槽在 x = -5.0 和 3.1、z = 24.35）共用座標系。固定片的平面貼齊 insert 的外側面，孔位對準該螺帽槽的軸線。
3. **朝哪個方向。** 剩下的自由度是繞螺栓的旋轉。上游的照片（`media/cam_mount1.jpg`、`cam_mount2.jpg`，裝在 SO-100 上）顯示固定片的圓頭朝向夾爪尖端，支架臂往後朝手腕延伸，webcam 吊在 gripper 伺服馬達下方；其他任何角度都會讓鏡頭對著手腕或偏向側邊。照片只能大致決定這個角度，所以 2026-10-03 依擁有者的 `gripper_cam` 擬合：用 `scripts/real/compare_camera.py` 疊圖時，固定夾爪比模型偏右 35 到 40 px；把支架繞螺栓轉 -3.5 度（`MOUNT_TURN_DEG`）後輪廓對齊，每轉 1 度夾爪約移動 11 px。鎖緊螺栓後重新擬合，仍是這個角度；見[依實機畫面擬合支架](#依實機畫面擬合支架)。矩陣寫在 `frames()` 裡。
4. **webcam 怎麼放。** 由托架的形狀決定（見[支架](#支架)）：webcam 鏡面朝下，鏡頭外框卡進底板的孔，26 mm 的高度被錐形側壁夾住，背面壓在兩根 M3 x 35 下。商品頁標示的 23 mm 深度（含鏡頭）拆成 3 mm 的外框加 20 mm 的機身，剛好放得進去。同一次擬合發現夾爪在畫面中低了 25 到 30 px：webcam 的光學軸相對機身偏了 2.25 度，以穿過鏡頭的畫面 x 軸為軸（`OPTICS_TILT_DEG`）。機身若傾斜這麼多會切進托架，所以只有相機座標系 `camera_mount/webcam/optics` 帶著這個傾斜。這樣鏡頭的視線會偏離 gripper 軸線 36.1 度，朝向夾爪。
5. **上下顛倒。** 托架其中一側壁留有缺口給夾式底座的頸部通過，在上游的組裝方式裡這決定了 webcam 的 roll。這裡拆掉了夾式底座，模型裡的 webcam 繞鏡頭轉 180 度裝入，所以夾爪會出現在畫面下方。擁有者的 webcam 拍出的畫面方向相反，夾爪在上方，所以在軟體裡把畫面轉 180 度來配合：LeRobot 的相機設定用 `rotation: 180`，`scripts/real/compare_camera.py` 用 `--rotate-180`。內參仍是未旋轉畫面的值。
6. **放進模擬。** 支架和 webcam 掛在 `camera_mount` 底下，它原本就有連到 `gripper` 的 fixed joint。質量是以手臂的 50 % 填充率計算的列印支架（見[質量](../docs/physical_model_zh_hant.md#質量)），加上視為均勻長方體的 webcam；collider 則是 webcam、托架、固定片，以及兩者之間的支架臂各一個 box。

`assets/robots/so_follower/check_so_follower.py` 會用抓下來的 mesh 重做第 2 和第 4 步，只要建置 script 裡的任何常數偏差超過 0.01 mm 就會失敗。它也會檢查建好的手臂：支架和 webcam 不會切進固定夾爪、gripper 伺服馬達或活動夾爪；webcam 壓進錐形側壁 46 mm³（也就是夾持的部分），沒有其他重疊；兩個夾爪尖端都落在 webcam 畫面的下半部。

## 依實機畫面擬合支架

照片和量測出的零件只能讓 webcam 的位姿差到幾度以內，表現出來就是夾爪比模擬的 `gripper_cam` 畫的位置差了幾十 px。`assets/robots/so_follower/fit_wrist_camera.py` 用一張實機 webcam 的畫面擬合它。2026-10-03 擬合後，固定夾爪的輪廓到畫面邊緣的平均距離從 7.2 px 降到 4.8 px：

![固定夾爪的輪廓疊在實機 gripper_cam 畫面上，擬合前與擬合後](../media/wrist_camera_fit.jpg)

**擬合什麼。**

- _只看固定夾爪。_ 它鎖在支架上，不管關節怎麼動，在 webcam 畫面裡都不會動；活動夾爪會隨開合移動，所以不納入。`check_so_follower.py` 會印出兩個夾爪尖端在感光元件上的位置：在活動夾爪左邊的就是固定夾爪。
- _評分方式。_ 把 insert 的 mesh 透過模型的相機投影，輪廓上每一點取到畫面中最近邊緣（OpenCV Canny）的距離，上限 10 px，避免桌面和線材把擬合拉走；分數是平均值。
- _兩個角度。_ `MOUNT_TURN_DEG` 是繞螺栓的角度，也是照片沒能決定的那個自由度，讓夾爪在畫面中左右移動，每度約 11 px。`OPTICS_TILT_DEG` 繞穿過鏡頭的畫面 x 軸，讓夾爪上下移動。讓 webcam 機身傾斜也能上下移動，但在 `check_so_follower.py` 裡會切進托架；webcam 內部的鏡頭或感光元件裝歪則不會，所以傾斜只加在相機座標系上。搜尋範圍是模型目前角度的 ±3 度，間隔 0.25 度。

**步驟。**

1. 用目前建好的模型渲染參考畫面：`gripper_cam` 的第 0 幀只看得到夾爪，正是擬合需要的。在本機 CPU image 用 v1 的錄製工具跑一個 reach 回合就夠：

   ```sh
   docker run --rm -v "$PWD:/workspace:ro" -v "$PWD/dataset/camera_check_hdf5:/out" \
     -v isaaclab-cpu-cache:/root/.cache -w /workspace -e PYTHONPATH=/workspace/src \
     isaaclab3-newton-cpu:v3.0.0 /opt/IsaacLab/.venv/bin/python -m mahjong_lab.scripts.record \
     --num-tiles 1 --episodes 1 --envs 1 --chunk 1 --out /out
   PYTHONPATH=src uv run python -m data.isaaclab_to_lerobot \
     dataset/camera_check_hdf5/reach01/seed0.hdf5 \
     --repo-id local/camera_check --root dataset/camera_check --include-failed
   ```

2. 鎖緊支架的螺栓，把夾爪打開到尖端相距約 16 mm（第 0 幀的夾爪值 9.1），讓手臂保持不動，在 `compare_camera.py` 按 `s` 存一張轉正並透過場景鏡頭重新映射的畫面：

   ```sh
   uv run scripts/real/compare_camera.py --camera <index> --key gripper_cam \
     --intrinsics experiments/mahjong/results/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset dataset/camera_check --episode 0 --frame 0
   ```

3. 擬合。程式會印出兩個角度各要改多少、改完的值，並寫出 `<畫面>_fit.png`，黃線是目前的輪廓、綠線是最佳擬合：

   ```sh
   uv run assets/robots/so_follower/fit_wrist_camera.py \
     outputs/compare_camera/<time>_gripper_cam_real_remapped.png
   ```

4. 把 `MOUNT_TURN_DEG` 和 `OPTICS_TILT_DEG` 寫進 `build_so_follower.py`，依序跑 `build_so_follower.py`、`check_so_follower.py`、`scripts/mahjong/build_scene.py` 和 `check_scene.py`，重新渲染參考畫面（步驟 1）再擬合一次：兩個角度的最佳修正都應該是 0。

**注意事項。**

- _螺栓沒鎖緊。_ 支架只靠一根螺栓，會繞它轉。鎖緊前拍的畫面擬合出的光學傾斜，和鎖緊後差了約 6 度；請先鎖緊，並在疊圖畫面中推推支架，確認固定夾爪不會動。
- _畫面模糊。_ 模糊畫面的邊緣幾乎分不出角度：清晰度（Laplacian 的變異數）低於 150、最佳的幾組散布超過 1 度、或最佳解落在搜尋範圍邊界時，程式會警告。這裡有一張模糊畫面把最佳解擬到偏了 3 度。
- _參考畫面過期。_ 改了模型就要重新渲染參考畫面；之前渲染的資料集用的是舊相機。
- _畫面方向。_ 擁有者的 webcam 拍出的畫面和模型上下顛倒，所以要加 `--rotate-180`（見上面第 5 步）。

## 支架

以下尺寸是在 STL 上量的：

| 特徵         | 量測值                                                     |
| ------------ | ---------------------------------------------------------- |
| 固定片       | 22 × 17 × 8 mm，平面法向量 (0, 3, -2) / √13                |
| 螺栓孔       | Ø3.4，距固定片圓頭 11 mm，有 3 mm 深的沉頭孔容納螺栓頭     |
| 托架底板     | 厚 4 mm，有一個 Ø20 的鏡頭孔，底面為圓弧，和螺栓孔對齊     |
| 托架側壁     | 底部間距 27 mm，20 mm 高處為 25.4 mm：夾住 webcam 的 26 mm |
| M3 x 35 兩根 | 沿 y 方向穿過兩側壁，在底板上方 21.5 mm，越過 webcam 背面  |

支架用 Bambu Lab PLA Basic Black（10101）列印，和托盤、牌架相同，算圖也沿用它們的估計值：sRGB `#262626`，帶一點光澤。它的材質是 `/so101/Looks/PLABlack`，放在 `/so101/Materials` 之外，所以手臂的金色不會影響它，維持黑色。質量以手臂的 50 % 填充率、1240 kg/m³ 計算（見[質量](../docs/physical_model_zh_hant.md#質量)）：13.4 g。STL 有一個沒封閉的小洞，只在計算體積時補起來。

## Webcam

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

script 裡的 `WEBCAM_CAMERA` 是[校正](../../../../experiments/mahjong/v0_reachsingle_runbook_zh_hant.md#相機內參校正)出的視角；鏡頭的畸變和主點 (373, 214) 沒有模擬。
