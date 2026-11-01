# 實作：ReachSingle 從實體擺設到實機評估

> [!NOTE]
> 這份是中文的實驗紀錄。各實驗的摘要與索引見 [麻將實驗](README_zh_hant.md)（[English](README.md)）。

把 ReachSingle 從實體擺設一路做到實機評估。先讓模擬的參數和實機一致，再錄資料和訓練；相機或手臂模型有落差時，錄好的資料集和訓練好的 policy 都得重做。步驟 1 到 16 是驗證，有一步不通過就回頭修正擺設或模型，不要往下做。雲端步驟會計費，執行前先確認叢集與費用。[4.4](real_robot_zh_hant.md#44-實機評估尚未實作) 的程式還沒寫，實機的部分直接用 LeRobot 0.6.1 的指令，這些指令都還沒在實體手臂上跑過。

repository 的 uv 專案沒有裝 Feetech 伺服馬達的 SDK（`feetech-servo-sdk`、`pyserial`），所以接實體手臂的指令都寫成 `uv run --with 'lerobot[feetech]==0.6.1' ...`：只在 uv 的暫時環境加裝，不改 `pyproject.toml`。

## 實體擺設

1. 照[燈箱場景](../../archive/v0/assets/scenes/lightbox/README_zh_hant.md)擺設：燈箱外尺寸 90 × 55 × 61 cm、前方開口，手臂底板後緣和開口的長邊齊平，`shoulder_pan` 軸在燈箱中線、前緣後方 6.1 cm。C920 的支架照該 README「架設側面相機」的表格量好位置與俯角。拿掉牌架，鋪 A4 黑色泡棉墊（2 mm），確切位置在步驟 14 用疊圖對齊。實體擺不到模擬的位置時，改 `archive/v0/scripts/lightbox/build_lightbox.py` 的常數讓模擬遷就實體，不要放著不管。

## 關節校正

目標是讓實體手臂經 LeRobot 讀到的角度和模擬一致：兩邊的 0 度是同一個姿勢，轉向也相同。為什麼這樣做見[關節校正](real_robot_zh_hant.md#41-關節校正)。

2. 手臂接上 12 V 電源和 USB，用 `lerobot-find-port` 找出序列埠：照提示拔掉 USB 再按 Enter，它會印出消失的那個 port。再印出模擬的零點姿勢與各關節的正方向。

   ```sh
   uv run --with 'lerobot[feetech]==0.6.1' lerobot-find-port
   uv run scripts/real/so_follower_zero_pose.py
   ```

3. 印出[零點治具](../../assets/robots/so_follower/docs/zero_pose_jig_zh_hant.md)：兩件支架在扭力關閉時把手臂撐在模擬的零點姿勢，只要把各節輕壓到 pad 上，不用量角度。治具只碰伺服馬達外殼和底座凸耳的前緣，同一組適用 SO-100 和 SO-101。兩件都用 PLA 直立列印，不需要支撐材，也不需要組裝。底座和兩件支架要放在同一個平面上，先拿掉泡棉墊；前支架底下差 0.5 mm，前臂就會傾斜 0.2°。

   ```sh
   uv run assets/robots/so_follower/fetch_so_arm.py
   uv run assets/robots/so_follower/build_zero_jig.py    # assets/robots/so_follower/zero_jig_rear.stl、zero_jig_front.stl
   uv run assets/robots/so_follower/check_zero_jig.py
   ```

4. 執行 `so_follower_home.py`，取新的 `id` `so100_sim`；它不會覆蓋已存在的校正檔。腳本依序提示三件事：
   1. 照[使用方式](../../assets/robots/so_follower/docs/zero_pose_jig_zh_hant.md#使用方式)把手臂放上兩件支架，確認每個 pad 都貼平、夾爪閉合後按 Enter。這一步設定 homing offset，讓零點姿勢讀成 2047。
   2. 抬起手臂、拿走支架並扶著手臂，按 Enter。接著它逐一印出每個關節的正方向，照著轉 10° 以上，讀到了就換下一個；夾爪是把它張開。
   3. 把每個關節慢慢推到兩端的機構限位，按 Enter。推的時候看著接線，線先拉緊就停在那裡；`wrist_roll` 往兩邊轉到線拉緊，或超過 150°。

   ```sh
   uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
   ```

5. 看步驟 4 的輸出。它逐關節印出推到的限位和寫入的範圍，寫入的是[關節範圍](../../assets/robots/so_follower/docs/physical_model_zh_hant.md#關節範圍)的 ±100°、±100°、±90°、±95°、±150°，校正已經寫進馬達，也存在 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_sim.json`。
   - 出現 `note:`：實機的限位比表列範圍窄，要把 `assets/robots/so_follower/build_so_follower.py` 的 `JOINT_LIMITS_DEG` 改成同樣的值並重建，讓模擬一致。
   - 出現 "the encoder wrapped"：有關節從歸零的姿勢轉過了半圈，多半是 `wrist_roll` 轉太多，或步驟 4 按 Enter 時手臂沒放好。這時不會寫入，重做步驟 4。
   - 最後出現 `reversed:`：那些關節的轉向和模擬相反，degree 模式不能在校正檔裡反轉方向，要先停下來，在程式裡換算。

   之後連手臂一律用 `--robot.id=so100_sim`。

6. 即時讀出角度。校正在步驟 4 已經寫進馬達，連線時 LeRobot 不會再問；如果它問要不要用 `so100_sim` 的校正檔，按 Enter 寫入。接著扭力關閉，手臂會因重力垂下，先用手扶著。終端機持續印出六個關節的角度，按 Ctrl+C 結束。

   ```sh
   uv run --with 'lerobot[feetech]==0.6.1' python -c "
   import time
   from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
   robot = SOFollower(SOFollowerRobotConfig(port='<port>', id='so100_sim'))
   robot.connect()
   robot.bus.disable_torque()
   while True:
       obs = robot.get_observation()
       print('  '.join(f'{k[:-4]} {v:6.1f}' for k, v in obs.items()), end='\r')
       time.sleep(0.1)
   "
   ```

7. 開著步驟 6 的讀值檢查：把手臂放回零點治具上，五個手臂關節應讀到 0 度附近，閉合的夾爪接近 0。方向在步驟 4 已經檢查過，這裡都對，關節校正就完成了。

## 相機內參校正

目標是量出兩台相機在 640 × 480 下的視角，寫回模擬，讓資料集的畫面和實機相機看到的一樣大。模擬的相機是沒有畸變的針孔，只寫回視角；實體鏡頭的畸變和主點偏移目前沒有模擬。

兩台相機共用一塊 A4 棋盤，在 calib.io 的[棋盤格產生器](https://calib.io/pages/camera-calibration-pattern-generator)依下表產生：

| 欄位               | 值                                                   |
| ------------------ | ---------------------------------------------------- |
| Target Type        | Checkerboard                                         |
| Board Width [mm]   | 297                                                  |
| Board Height [mm]  | 210                                                  |
| Rows               | 8                                                    |
| Columns            | 11                                                   |
| Checker Width [mm] | 20                                                   |
| 存檔名稱           | `outputs/camera_calib/checkerboard_a4_11x8_20mm.pdf` |

用這個規格的理由：

- **11 × 8 格**：MathWorks 建議一邊偶數、一邊奇數，而且不要用正方形，才能在每張影像一致地判斷棋盤的方向和原點。內角點是 `calibrate_camera.py` 要找的 10 × 7 個，共 70 個，比 OpenCV 教學範例的 42 個多。
- **20 mm**：OpenCV 的 `findChessboardCorners` 需要棋盤外圍有白邊，約一格寬、越寬越好。11 × 8 格各加一格白邊要放進 A4，格寬最多 21 mm（(8 + 2) × 21 = 210）；取 20 mm，上下各留 25 mm、左右各留 38.5 mm，印表機偏移幾 mm 也不會吃掉白邊。
- **格子在畫面上夠大**：calib.io 建議棋盤正對相機時佔畫面面積一半以上，並傾斜到 ±45°。11 × 8 格佔 640 × 480 畫面的一半時，一格約 42 px，傾斜 45° 時短邊約 30 px，仍大於 `cornerSubPix(..., (11, 11), ...)` 的 23 × 23 px 搜尋視窗。格數再多，例如 13 × 10 格、16 mm，傾斜時只剩約 24 px，太接近視窗大小。這個推算只看棋盤佔畫面多少，和是哪台相機、距離多遠無關。

來源：[calib.io Calibration Best Practices](https://calib.io/blogs/knowledge-base/calibration-best-practices)、[MathWorks Calibration Patterns](https://www.mathworks.com/help/vision/ug/calibration-patterns.html)、OpenCV `calib3d.hpp` 中 `findChessboardCorners` 的說明。

8. 照上表在 calib.io 產生棋盤，勾選「Save pattern as PDF」後用表中的檔名存檔。預覽應該是橫 11 格、直 8 格；若變成 12 × 9 格，表示產生器把 Rows、Columns 當成內角點數，改填 7 和 10。列印時選「實際大小」或 100 %，不要選「符合頁面」。量一整排 11 格的總長再除以 11，得到一格的實際邊長。把紙貼在珍珠板或壓克力板這類平整的硬板上，不能翹起。

9. 找出相機的 index 並固定對焦。`lerobot-find-cameras` 會列出每台相機的 index，並把各拍到的一張圖存在 `outputs/captured_images/`，看圖就知道哪個是 `side_cam`、哪個是 `gripper_cam`；macOS 重新插拔 USB 後 index 可能改變，每次接相機都要再確認。C920 預設自動對焦，焦距會跟著對焦改變，所以校正前要用相機控制軟體關掉自動對焦，固定在約 37 cm，也就是鏡頭到墊子中央的距離。之後的評估也要維持同一個對焦；腕部 webcam 若能調焦，同樣固定。

   ```sh
   uv run lerobot-find-cameras opencv
   ```

10. 兩台相機各跑一次 `calibrate_camera.py`，`--square-mm` 填步驟 8 量到的邊長。畫面畫出棋盤角點時按 Space 存一張，存 20 到 30 張後按 `q`，程式會用存下的影像校正。拍的時候要有近有遠，近到棋盤約佔畫面一半，並傾斜到約 45°，讓棋盤碰到畫面的四邊和四角。`gripper_cam` 不用拆下來，拿棋盤在夾爪前方移動即可。

    ```sh
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \
      --camera <side_cam index> --square-mm <邊長>
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/gripper_cam \
      --camera <gripper_cam index> --square-mm <邊長>
    ```

11. 檢查結果：終端機會印出每張的重投影誤差，以及整體的 RMS、fx、fy、視角，後者也存在各目錄的 `intrinsics.json`。RMS 在 0.5 px 以下算正常（常見的經驗值）；某張誤差特別大時，刪掉那張 PNG，再不加 `--camera` 重新校正。再把 `hfov_deg`、`vfov_deg` 和模擬目前的值比較：`side_cam` 垂直 42.36°、`gripper_cam` 水平 41.25°，是 2026-10-03 校正後寫回的；換了相機或對焦後差越多，越需要重新寫回。

    ```sh
    uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam --square-mm <邊長>
    ```

12. 寫回模擬並重建 USD。`archive/v0/scripts/lightbox/build_lightbox.py` 的 `C920_VERTICAL_FOV_DEG` 改成 `side_cam` 的 `vfov_deg`；`assets/robots/so_follower/build_so_follower.py` 的 `WEBCAM_CAMERA["horizontal_aperture"]` 改成 2 × 3.6 × tan(`gripper_cam` 的 `hfov_deg` / 2)，`source` 一併註明是實測。拆掉 webcam 的夾式底座秤重，更新 `WEBCAM_MASS`。`fetch_so_arm.py` 只有第一次需要跑；改過的 script 和重建的 USD 一起 commit，之後錄的資料集才對得上。

    ```sh
    uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101 therobotstudio_wrist_cam_vinmooog
    uv run assets/robots/so_follower/build_so_follower.py
    uv run archive/v0/scripts/lightbox/build_lightbox.py
    ```

## 用小資料集驗證模擬

13. 用重建後的場景在本機錄 4 個回合的 pilot 資料集，當步驟 14、15 疊圖的參考。`compare_camera.py` 要用新場景渲染的畫面當參考，舊的資料集是用舊鏡頭渲染的，不能用。`record_reach.sh` 在 docker 的 Newton CPU image 裡跑 ReachSingle 的 scripted policy，不花錢；它和 Isaac Lab 用同一份 USD，幾何相同，所以畫面能拿來疊圖。結束時會印出每個回合是否成功，4 個都要成功。

    ```sh
    OUT_DIR=$PWD/dataset/sim_raw/reach_single_pilot bash archive/v0/scripts/newton/record_reach.sh --episodes 4
    PYTHONPATH=src uv run python -m data.sim_to_lerobot dataset/sim_raw/reach_single_pilot \
      --repo-id local/reach_single_pilot --root dataset/mahjong_newton/reach_single_pilot
    ```

    步驟 16 回放的 action 含有物理引擎依伺服模型算出的下垂補償，Newton 和 PhysX 的結果不一定相同，所以回放前改開 `isaaclab` 叢集錄同樣 4 個回合的 pilot，拉回本機。只跑一批，`isaaclab` 叢集先不要關。

    ```sh
    ACCEPT_EULA=Y archive/cloud/skypilot/isaaclab/lab.sh up
    archive/cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
      --task Mahjong-ReachSingle-SO101-v0 --num_envs 4 --episodes 4 --max_batches 1 \
      --root dataset/mahjong_isaac/reach_single_pilot --no-hdf5_compression
    archive/cloud/skypilot/isaaclab/lab.sh pull dataset/mahjong_isaac/reach_single_pilot \
      dataset/mahjong_isaac/reach_single_pilot
    ```

14. 對齊 `side_cam`：以 Newton pilot 第 0 回合第 0 幀為參考，移動實體 C920，直到墊子和牆面的邊緣疊合。疊圖時順便調整泡棉墊的位置。按鍵 `1` 混合、`2` 疊邊緣、`3` 閃爍切換，用法見[對照實機相機](../../archive/v0/src/env/lightbox/README_zh_hant.md#對照實機相機)。對齊之後相機就不要再動。

    ```sh
    uv run scripts/real/compare_camera.py --camera <side_cam index> --key side_cam \
      --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
      --dataset dataset/mahjong_newton/reach_single_pilot --episode 0 --frame 0
    ```

15. 驗證手臂的運動鏈和腕部相機：用 `hold_pose` 讓實體手臂停在 pilot 回合的最後一幀，此時夾爪正往下看二筒，再用 `compare_camera.py` 比對 `gripper_cam`。畫面疊不上時，可能是關節校正、SO-100 和 SO-101 的幾何差異，或腕部支架的位置有問題；支架的位置可以先用第 0 幀和 `fit_wrist_camera.py` 擬合，見[依實機畫面擬合支架](../../assets/robots/so_follower/docs/wrist_camera_zh_hant.md#依實機畫面擬合支架)。實拍畫面和模擬的方向相反，所以疊圖時加 `--rotate-180` 把它轉正。`hold_pose` 結束時會印出用上的修正量，也就是重力造成的下垂；模擬在零點姿勢的下垂是 `shoulder_lift` 1.93°、`elbow_flex` 1.59°（見[伺服馬達的影響](../../assets/robots/so_follower/docs/physical_model_zh_hant.md#影響)），差很多就表示伺服模型不準。

```sh
 uv run scripts/real/hold_pose.py \
   --port <port> --id so100_sim \
   --dataset dataset/mahjong_newton/reach_single_pilot --episode 0 --frame <last frame>
 uv run scripts/real/compare_camera.py --camera <gripper_cam index> --key gripper_cam \
   --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
   --dataset dataset/mahjong_newton/reach_single_pilot --episode 0 --frame <last frame>
```

16. 在實機上回放 Isaac pilot 的 action，這是訓練前最後一道關卡。先用 `side_cam` 的疊圖（步驟 14 的指令，`--dataset` 改成 `dataset/mahjong_isaac/reach_single_pilot`）把實體二筒擺到該回合第 0 幀的位置，再回放；action 已含模擬依伺服模型算出的下垂補償，所以夾爪停得準，代表運動學、校正和伺服模型都對得上。用步驟 25 的標準判斷，4 個回合都通過才往下做。`lerobot-replay` 第一步就直接送出第 0 幀的目標，先把手臂擺到接近起始姿勢，並用 `max_relative_target` 限速。

    ```sh
    uv run --with 'lerobot[feetech]==0.6.1' lerobot-replay \
      --robot.type=so100_follower --robot.port=<port> \
      --robot.id=so100_sim --robot.max_relative_target=5 \
      --dataset.repo_id=local/reach_single_pilot \
      --dataset.root=dataset/mahjong_isaac/reach_single_pilot --dataset.episode=0
    ```

## 模擬：錄資料、訓練、評估

17. 錄 60 個成功回合到 `dataset/mahjong_isaac/reach_single`（見[錄製 HDF5](v0_pipeline_zh_hant.md#13-錄製-hdf5)）。回合最長 15 秒，比 TrayRound 的 20 秒短，20 個環境應放得進 A40 的 48 GB。墊子上只有二筒，不需要做[牌面辨識的肉眼檢查](v0_setup_zh_hant.md#牌面辨識的肉眼檢查)。

    ```sh
    archive/cloud/skypilot/isaaclab/lab.sh run -m env.lightbox.isaaclab.record_dataset \
      --task Mahjong-ReachSingle-SO101-v0 --num_envs 20 --episodes 60 \
      --root dataset/mahjong_isaac/reach_single \
      --example_hdf5 dataset/mahjong_isaac/examples/reach_single.hdf5 --no-hdf5_compression
    ```

18. 把資料集拉回本機，用 Rerun 看幾個回合（見 [LeRobot 資料集](v0_pipeline_zh_hant.md#15-lerobot-資料集)）。確認夾爪最後停在二筒正上方，兩台相機的畫面也都正常。

    ```sh
    archive/cloud/skypilot/isaaclab/lab.sh pull dataset/mahjong_isaac/reach_single dataset/mahjong_isaac/reach_single
    uv run lerobot-dataset-viz --repo-id local/reach_single \
      --root dataset/mahjong_isaac/reach_single --episode-index 0
    ```

19. 在 `act-mahjong` 叢集訓練 ACT 50,000 步（見[訓練 ACT](v0_pipeline_zh_hant.md#21-訓練-act)）。TrayRound 用同樣設定約 80 分鐘、1 美元。`-i 30` 讓叢集閒置 30 分鐘才關，留時間下載 checkpoint。

    ```sh
    sky launch -c act-mahjong --secret WANDB_API_KEY \
      --env DATASET=mahjong_isaac/reach_single --env TRAIN_ARGS="--steps=50000" \
      -i 30 --down cloud/jobs/train_act.yaml
    ```

20. 下載最後一個 checkpoint，再關掉訓練叢集（見 [Checkpoint](v0_pipeline_zh_hant.md#22-checkpoint)）。之後模擬和實機評估都用同一個 `pretrained_model`。

    ```sh
    rsync -a act-mahjong:sky_workdir/outputs/lerobot/<job name>/checkpoints/050000 \
      outputs/lerobot/<job name>/checkpoints/
    sky down act-mahjong
    ```

21. 在 `isaaclab` 叢集評估 50 回合，ACT 要加 temporal ensembling（見 [lerobot-eval](v0_pipeline_zh_hant.md#31-lerobot-eval)）。結束時會自動拉回 `outputs/eval/` 並印出成功率，把它補進[評估結果](v0_eval_act_smolvla_zh_hant.md)。做完就關掉叢集。

    ```sh
    archive/v0/cloud/skypilot/isaaclab/lab.sh eval \
      outputs/lerobot/<job name>/checkpoints/050000/pretrained_model \
      Mahjong-ReachSingle-SO101-v0 --num_envs 25 --n_episodes 50 \
      --eval_arg=--policy.n_action_steps=1 --eval_arg=--policy.temporal_ensemble_coeff=0.01
    archive/cloud/skypilot/isaaclab/lab.sh down
    ```

## 實機評估

22. 墊子上只放一張二筒，正面朝上。每回合換一次牌的位置和方向，範圍以資料集裡二筒出現過的位置為準。相機和墊子維持步驟 14 對齊後的位置。

23. 先用 `base` 模式跑一個 15 秒的回合，手放在電源開關旁邊。`--robot.max_relative_target` 限制每步最多動幾度，先設小一點；相機的 key 要和資料集一樣是 `side_cam`、`gripper_cam`。手臂一有撞到燈箱、相機支架或線材的跡象，就立刻斷電。

    ```sh
    uv run --with 'lerobot[feetech]==0.6.1' lerobot-rollout --strategy.type=base \
      --policy.path=outputs/lerobot/<job name>/checkpoints/050000/pretrained_model \
      --policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01 \
      --robot.type=so100_follower --robot.port=<port> --robot.id=so100_sim \
      --robot.max_relative_target=5 \
      --robot.cameras="{side_cam: {type: opencv, index_or_path: <side_cam index>, width: 640, height: 480, fps: 30}, gripper_cam: {type: opencv, index_or_path: <gripper_cam index>, width: 640, height: 480, fps: 30, rotation: 180}}" \
      --task="Move the gripper above the 2 of dots tile." --duration=15
    ```

24. 改用 `episodic` 模式連跑 10 回合，每回合 15 秒；回合之間手臂回到起始姿勢，有 20 秒可以換牌的位置。過程錄成 LeRobot 資料集，存在 `outputs/real_eval/reach_single`，不上傳。右方向鍵提早結束回合，左方向鍵捨棄並重錄。

    ```sh
    uv run --with 'lerobot[feetech]==0.6.1' lerobot-rollout --strategy.type=episodic \
      <和步驟 23 相同的 --policy.* 與 --robot.* 參數> \
      --dataset.repo_id=local/real_reach_single --dataset.root=outputs/real_eval/reach_single \
      --dataset.single_task="Move the gripper above the 2 of dots tile." \
      --dataset.num_episodes=10 --dataset.episode_time_s=15 --dataset.reset_time_s=20 \
      --dataset.push_to_hub=false
    ```

25. 實機沒有自動的成功判定，每回合結束時照 `tile_reached()` 的標準用尺量。兩片夾墊中間的點要在二筒中心水平 12 mm 內，高度在牌面上方 11.5 到 41.5 mm（離牌中心 20 到 50 mm），二筒被推動不超過 5 mm。逐回合記下結果，和步驟 21 的模擬成功率並列比較。
