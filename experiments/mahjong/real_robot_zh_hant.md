# 實機（SO-100）：校正、相機對照與實機評估

> [!NOTE]
> 這份是中文的實驗紀錄。各實驗的摘要與索引見 [麻將實驗](README_zh_hant.md)（[English](README.md)）。

模擬和資料集用的是 SO-101，實體手臂是 SO-100（12 V、保留減速齒輪），兩者的落差還沒量過。實體設備見[機器人與設備](../../../README_zh_hant.md#機器人與設備)。

## 4.1 關節校正

讓實體手臂經 LeRobot 讀出的關節角度，和模擬手臂、資料集的角度一致，`hold_pose.py` 和之後的實機評估才能直接用資料集的數值。2026-10-10 在實體 SO-100 上用零點治具做過，結果見下面的[校正結果](#校正結果2026-10-10)。

LeRobot 0.6.1 開啟 `use_degrees` 時，0 度是校正範圍的中點。模擬手臂的零點在每個手臂關節 limit 的中間。所以 `so_follower_home.py` 取代 `lerobot-calibrate`：手臂撐在模擬的零點姿勢時，設定 homing offset 讓這個姿勢讀成 2047，再把範圍寫成以 2047 為中心、和模擬一樣寬，兩邊的 0 度就是同一個姿勢。

- **舊的校正不能用。** `my_so100_follower.json` 裡，`shoulder_lift` 和 `elbow_flex` 的範圍是 0 到 4094、0 到 4095，多半是校正時擺的姿勢離中點太遠，掃範圍時編碼器繞過了 0 和 4095，讀值在那裡會跳 360°。2026-10-10 已重新校正成 `so100_sim`，舊檔留著沒刪，但馬達裡的校正已經換成 `so100_sim` 的。
- **方向只能檢查，不能修正。** degree 模式會忽略 calibration 的 `drive_mode`。腳本會請你把每個關節往模擬的正方向轉，讀值變小的手臂關節會在最後列出來，要另外在程式裡換算。夾爪是 0 到 100 模式，`drive_mode` 有作用，腳本依張開時讀值變大或變小自己設定。
- **夾爪以閉合為準。** 模擬夾爪的下限 -10° 時，兩片夾爪尖端相距約 2 mm，所以歸零時讓實體夾爪閉合，再從那裡往張開的方向取模擬的 110°。資料集的 0 到 100 和實機就是同樣的開口角度。
- **限位只用來檢查。** 範圍取自模擬，不取自實機；但範圍同時是馬達的位置上限，實機若在到達 limit 前就被擋住，馬達會頂著限位或接線出力。所以第一次校正時要把每個關節推到兩端，實機限位比模擬窄的關節，寫入的範圍以實機為準，並印出 `note:`。同一支手臂之後重新校正，可以加 `--skip-stops` 跳過。

**相關檔案**

- `scripts/real/so_follower_zero_pose.py`：從模擬手臂的 USD 印出零點姿勢、各關節的正方向與範圍。
- `scripts/real/so_follower_home.py`：取代 `lerobot-calibrate`，歸零、檢查方向與限位，把校正寫進馬達並存成 LeRobot 的校正檔。`--leader` 改校正 leader。不會覆蓋已存在的 `--id`。
- `scripts/real/so_follower_read.py`：關閉扭力後持續印出各關節的角度，不送任何目標，手臂只會被手移動；也比對馬達裡的校正和校正檔是否一致。
- 兩個腳本都依 PEP 723 標頭用 `uv run` 執行。
- `~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json`：LeRobot 的校正檔；leader 的在 `teleoperators/so_leader/`。

**指令**

1. 印出要擺的零點姿勢，以及每個關節正方向的轉法：

   ```sh
   uv run scripts/real/so_follower_zero_pose.py
   ```

   零點姿勢是上臂往前傾約 14°、前臂和手腕朝正前方水平，夾爪轉軸接近水平、活動夾爪在上。沒有[零點治具](../../assets/robots/so_follower/docs/zero_pose_jig_zh_hant.md)時，用伺服馬達 horn 的中心當關節軸的位置，拿尺量兩個軸心的前後與高度差：

   | 關節            | 零點姿勢                                                            |
   | --------------- | ------------------------------------------------------------------- |
   | `shoulder_pan`  | 手臂朝正前方，和底座的左右對稱線平行；手臂本身在對稱線右側 18.3 mm  |
   | `shoulder_lift` | `elbow_flex` 軸心在 `shoulder_lift` 軸心前方 28.0 mm、上方 112.6 mm |
   | `elbow_flex`    | `wrist_flex` 軸心在 `elbow_flex` 軸心前方 134.9 mm、上方 5.2 mm     |
   | `wrist_flex`    | `wrist_roll` 的轉軸水平，和 `wrist_flex` 軸心同高                   |
   | `wrist_roll`    | 夾爪轉軸左右向，左端高 2.8°；活動夾爪在固定夾爪上方                 |
   | `gripper`       | 閉合                                                                |

2. 校正 follower，取一個新的 `id`。腳本依序提示：
   1. 扭力關閉後，用零點治具把手臂撐在零點姿勢、夾爪閉合，按 Enter 歸零；沒有治具時就扶住手臂維持上面的零點姿勢。
   2. 抬起手臂、拿走治具，按 Enter；接著依提示把每個關節往正方向轉 10° 以上，讀到了就會換下一個。
   3. 把每個關節推到兩端的機構限位，按 Enter。

   ```sh
   uv run scripts/real/so_follower_home.py --port <port> --id so100_sim
   ```

3. 看輸出：出現 `note:` 時照它把 `build_so_follower.py` 的 `JOINT_LIMITS_DEG` 改成同樣的值並重建；最後列出 `reversed:` 時，那些關節的轉向和模擬相反，腳本以 1 結束，校正檔仍會寫出。
4. 之後連手臂都用 `--robot.id=so100_sim`（`hold_pose.py` 是 `--id so100_sim`）。
5. 只讀檢查：把手臂放回治具，每個關節應讀到約 0°、夾爪約 0；再扶著手臂把各關節往正方向轉，讀數要變大。

   ```sh
   uv run scripts/real/so_follower_read.py --port <port> --id so100_sim
   ```

6. 用 [4.2 相機對照](#42-相機對照)驗證：讓手臂停在資料集的幾幀，看實機手臂和模擬手臂疊不疊得上。

leader 也要用同一個腳本加 `--leader` 校正，遙控錄下的實機資料才會和模擬的角度一致。零點治具是照 follower 的固定夾爪設計的，leader 末端是握把，治具和握把的零點都還沒驗證過。

### 校正結果（2026-10-10）

實體 SO-100 follower，手臂撐在零點治具上歸零，`--id so100_sim`。`so_follower_home.py` 的輸出（角度，夾爪是閉合起算的開口角度）：

| 關節            | 推到兩端的讀數  | 寫入的範圍      | 和模擬比                                    |
| --------------- | --------------- | --------------- | ------------------------------------------- |
| `shoulder_pan`  | -104.8 到 102.8 | -100.0 到 100.0 | 同模擬                                      |
| `shoulder_lift` | -96.6 到 98.9   | -96.6 到 96.6   | 比模擬的 ±100 窄，`note:`                   |
| `elbow_flex`    | -101.6 到 90.5  | -90.0 到 90.0   | 同模擬；上限離機構限位只有 0.5°             |
| `wrist_flex`    | -109.6 到 103.5 | -95.0 到 95.0   | 同模擬                                      |
| `wrist_roll`    | -179.3 到 146.9 | -146.9 到 146.9 | 比模擬的 ±150 窄，`note:`；146.9 是線材拉緊 |
| `gripper`       | 0.2 到 123.7    | 0.0 到 110.0    | 同模擬                                      |

- 沒有 `reversed:`，夾爪也不是 `drive_mode 1`：六個關節的讀值都和模擬同向。
- 兩個 `note:` 還沒照步驟 3 改 `JOINT_LIMITS_DEG`。改了會換掉之後所有模擬、錄製和訓練用的手臂，而現有的 v1 資料集與 [解凍 SigLIP 的 checkpoint](v1_pi05_reach07_v0faces_zh_hant.md) 都碰不到新的限位：訓練資料的 `shoulder_lift` 最低 -90°（起始姿勢），`wrist_roll` 在 -67 到 0°，閉環評估最遠到 -116°。
- `elbow_flex` 的起始姿勢是 +90°，正好是寫入範圍的上限，機構限位在 90.5°。歸零若差超過 0.5°，命令回到起始姿勢時肘部會頂著限位出力，第一次讓手臂動時要注意。
- `wrist_roll` 往負方向轉到 -179.3°，原始讀值 8，再 8 格就會繞過 0；重新校正時這一側不用轉這麼多。

寫進馬達與 `~/.cache/huggingface/lerobot/calibration/robots/so_follower/so100_sim.json` 的值（原始讀值）：

| 關節            | ID  | homing offset | range_min | range_max |
| --------------- | --- | ------------- | --------- | --------- |
| `shoulder_pan`  | 1   | -7            | 909       | 3185      |
| `shoulder_lift` | 2   | 1041          | 948       | 3146      |
| `elbow_flex`    | 3   | -1001         | 1023      | 3071      |
| `wrist_flex`    | 4   | 10            | 966       | 3128      |
| `wrist_roll`    | 5   | 46            | 376       | 3718      |
| `gripper`       | 6   | 1246          | 2047      | 3298      |

步驟 5 的只讀檢查（`so_follower_read.py`，扭力關閉）：

- 馬達裡的校正和校正檔相同。
- 手臂放回治具上：`shoulder_pan` -0.35 到 -0.44°、`shoulder_lift` -0.18°、`elbow_flex` -0.18°、`wrist_flex` 0.44°、`wrist_roll` 0.44°、夾爪 0.96，都在 0.5° 內（夾爪 0.96 約 1°）。
- 依序把每個關節往正方向轉：`shoulder_pan` 15 到 37°、`shoulder_lift` -1 到 46°、`elbow_flex` 約 -33 到 18°、`wrist_flex` 約 -7 到 54°、`wrist_roll` 0 到 45°、夾爪 0 到 40，都變大。轉 `shoulder_lift` 時扶著前臂，`elbow_flex` 和 `wrist_flex` 先往負的方向變，是相對角度改變，不是方向錯。

還沒做：步驟 6 讓手臂出力停到資料集的幾幀（`hold_pose.py`），這一步手臂會動。

## 4.2 相機對照

把實體的 `side_cam`（v0）、`front_cam`（v1）、`gripper_cam` 和模擬為它們渲染的畫面拿來對照，確認相機的位置和鏡頭跟資料集一致。只做比對，不會修改相機或場景。完整步驟、按鍵和驗證方式見 [archive/v0/src/env/lightbox 的「對照實機相機」](../../archive/v0/src/env/lightbox/README_zh_hant.md#對照實機相機)。

**相關檔案**

- `scripts/real/calibrate_camera.py`：在 640 × 480 下校正 webcam 的內參，依 OpenCV 的 Python 校正教學。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/compare_camera.py`：把 webcam 即時畫面透過場景的鏡頭重新映射，疊在資料集同一台相機的畫面上。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/locate_front_cam.py`：用平放在墊子上的 A4 棋盤，以 `solvePnP` 算出實機 `front_cam` 的位置與朝向，印出要怎麼移動、轉動才會和模擬一致，並在畫面上畫出角點與墊子應在的位置。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/touch_pad.py`：扭力關閉，用手把固定側夾爪的尖點碰到棋盤上的 5 個角點，從關節角度算出尖點位置，和角點比對，再算出手臂相對於墊子轉了多少、偏了多少。依 PEP 723 標頭用 `uv run` 執行。
- `scripts/real/hold_pose.py`：讓實體 follower 停在資料集某一幀的關節狀態，補上伺服馬達的下垂，最後放回原位。依 PEP 723 標頭用 `uv run` 執行。還沒在實體手臂上跑過。

**指令**

1. 內參，每台相機做一次。照[相機內參校正](v0_reachsingle_runbook_zh_hant.md#相機內參校正)的規格用 calib.io 產生棋盤格，以 100 % 比例列印並量一格的邊長，先設定好對焦再校正：

   ```sh
   uv run scripts/real/calibrate_camera.py outputs/camera_calib/side_cam \
     --camera 0 --square-mm 20.0
   ```

2. `side_cam`：把場景擺成和參考幀相同，移動實體 C920 直到墊子、牌架和牆面對齊。牌的位置每回合都隨機，以固定不動的物件對齊：

   ```sh
   uv run scripts/real/compare_camera.py --camera 0 --key side_cam \
     --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame 0
   ```

3. `gripper_cam`：選一幀夾爪往下看墊子的畫面，在一個終端機讓手臂停在該幀，在另一個終端機比對：

   ```sh
   uv run scripts/real/hold_pose.py \
     --port <port> --id <robot id> \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame <frame>
   uv run scripts/real/compare_camera.py --camera 1 --key gripper_cam \
     --intrinsics outputs/camera_calib/gripper_cam/intrinsics.json --rotate-180 \
     --dataset dataset/mahjong_isaac/tray_round --episode 0 --frame <frame>
   ```

4. v1 的 `front_cam`：照 `assets/scenes/mahjong/layout.json` 的 `cameras.front_cam.placement_in_box` 擺好 C920 和支架，泡棉墊照 `pad` 擺，再和 v1 資料集的第 0 幀比對；手臂在休息姿勢，畫面上方只露出夾爪。鏡頭讀自 `assets/scenes/mahjong/env.usda`。墊子靠鏡頭的兩個角離畫面左右邊只有約 5 px，擺歪就會被切掉。`gripper_cam` 照步驟 3 比對，資料集換成 v1 的；v1 的 `gripper_cam` 和 v0 是同一顆鏡頭。

   ```sh
   uv run scripts/real/compare_camera.py --camera 0 --key front_cam \
     --intrinsics outputs/camera_calib/front_cam/intrinsics.json \
     --dataset dataset/mahjong_v1/reach07_v0 --episode 0 --frame 0
   ```

5. v1 的 `front_cam` 用棋盤量化：把[相機內參校正](v0_reachsingle_runbook_zh_hant.md#相機內參校正)的 A4 棋盤平放在墊子上，四邊對齊墊子，長邊橫過畫面。印表機沒有以 100 % 列印時，格子和白邊不是 PDF 的 20 mm、左右 38.5 mm、上下 25 mm，量實際印出的四邊白邊（從紙邊量到棋盤最外側黑格的邊，左右上下以相機畫面為準，上是靠手臂那邊）傳給 `--margins-mm`，格寬和棋盤位置由它算出。棋盤貼在板子上時，用 `--thickness-mm` 填紙面比墊子高多少。v1 的 `front_cam` 和 v0 的 `side_cam` 是同一台 C920，內參沿用 `side_cam` 的。

   ```sh
   uv run scripts/real/locate_front_cam.py --camera 0 \
     --intrinsics outputs/camera_calib/side_cam/intrinsics.json \
     --margins-mm <左> <右> <上> <下>
   ```

   畫面上綠圈是模擬相機裡角點的位置、綠框是墊子，紅色十字是找到的角點；文字列出角點差幾 px、相機要往哪裡移幾 mm、俯角與水平轉向差幾度。移動相機直到紅色十字落在綠圈上、移動量接近 0。`s` 存下畫面和數字。2026-10-10 用合成畫面驗證：相機偏 8 mm、低 5 mm、俯角多 1.5°、轉 1° 時，算出的移動與角度和真值差 0.2 mm、0.04° 以內。

### `front_cam` 擺放結果（2026-10-10）

實體 C920（OpenCV index 0）照第 5 步調整，內參沿用 `side_cam` 的（RMS 0.27 px）。這張棋盤印成約 96.3 %，量到的白邊是左 45、右 40、上 28、下 28 mm（以相機畫面為準），所以 `--margins-mm 45 40 28 28`，格寬算成 19.27 × 19.25 mm。

| 項目                                  | 第一次量            | 最後                | 模擬   |
| ------------------------------------- | ------------------- | ------------------- | ------ |
| 角點和模擬的平均差                    | 0.9 px              | 1.1 到 1.2 px       | 0      |
| 俯角                                  | 62.18°              | 62.35°              | 62.99° |
| 水平轉向                              | 往左偏 1.44°        | 往左偏 0.93°        | 0°     |
| 滾轉                                  | +0.54°              | +0.46°              | 0°     |
| 要移到模擬的量（燈箱座標 dx、dy、dz） | −3.4、−3.8、+4.2 mm | −3.0、−2.6、+3.8 mm | 0      |

- 最後連拍三張，彼此差 0.1 mm、0.01° 以內；擬合誤差 0.17 到 0.18 px。
- 停在這裡的理由：policy 看到的墊子平面和模擬只差約 1 px。剩下的角度誤差大多被幾 mm 的位置誤差抵消，只會讓高出墊子的牌（17 mm）與手臂有很小的視差。
- 中途有一次紙轉了 180° 放，calib.io 的小字在畫面上方、上下顛倒；那時左右白邊對調，算出的位置在左右方向會差 5 mm。最後的畫面小字在左下、是正的，和 `45 40` 一致。
- 程式只量相機相對於棋盤的位置；棋盤相對於 `shoulder_pan` 轉軸的位置（靠手臂的邊在轉軸前方 12.5 cm、左右置中）沒有用程式驗證。
- 存檔：`outputs/locate_front_cam/20261010-160617_*.png`、`20261010-160621_*.png`（不進版控）。

### `gripper_cam` 比對結果（2026-10-10）

腕部 webcam（macOS 裝置名稱 `GENERAL WEBCAM`，這次是 OpenCV index 1）照第 3 步，以 `--rotate-180` 和它自己的內參（RMS 0.24 px）與 v1 資料集第 0 幀比對。手臂扭力關閉、沒有用 `hold_pose`：腕部相機固定在夾爪上，畫面裡的夾爪只隨開口改變，和手臂的姿勢無關，所以只把夾爪尖端撥開約 1.6 cm（第 0 幀的開口 9.1）。

- 換算到模擬鏡頭後，兩片夾爪的位置與間距和模擬差約 10 px（約 0.7°）以內；夾爪離鏡頭太近而失焦，邊緣只能抓個大概。視角 41.2 × 31.4°，模擬 41.3 × 31.5°。2026-10-03 擬合的支架角度不用改。
- 沒有換算的原始畫面（只轉正）裡，夾爪比模擬偏左約 50 px、偏下約 35 px：轉正後的主點在 (266, 266)，不在畫面中央 (320, 240)，再加上畸變（k1 0.14）。模擬的相機是沒有畸變、主點在中央的針孔，所以實機跑 policy 時，畫面要先換算到模擬的鏡頭。`front_cam` 的主點 (329, 245) 只偏約 9、5 px，但同樣有畸變（k1 0.13）。
- 存檔：`outputs/compare_camera/20261010-161515_gripper_cam_*.png`、`20261010-161520_gripper_cam_*.png`（不進版控）。

### 手臂與墊子的位置（碰點，2026-10-10）

`front_cam` 只能確定相機相對於墊子的位置，手臂相對於墊子要另外量。棋盤照第 5 步鋪在墊子上，扭力關閉，用手把固定側夾爪的尖點（成功判定用的那一點）依序碰到 5 個內角點：靠手臂一排的兩端、遠端一排的兩端與中間，離 `shoulder_pan` 轉軸 19 到 30 cm。每點讀 0.5 s 的關節角度取平均，用模擬手臂的運動學算出尖點位置，手臂照 `layout.json` 擺放。運動學從零點姿勢開始，由腕部往底座依序繞各關節的轉軸旋轉，轉軸與正方向沿用 `so_follower_zero_pose.py`；算出的 `shoulder_pan` 轉軸在 (−0.2138, 0) m，和 `layout.json` 相同，資料集 4 幀的尖點投影到模擬的 `front_cam` 畫面都落在固定側夾爪的尖端。擬合手臂偏移的部分，用已知的旋轉 1.5°、平移 (4, −3) mm 加 0.5 mm 雜訊驗證，算回 1.59°、(3.9, −3.3) mm。

```sh
uv run scripts/real/touch_pad.py --port <port> --id so100_sim \
  --margins-mm <左> <右> <上> <下> --thickness-mm <紙面比底座所站平面高幾 mm，減 2>
```

結果（`--margins-mm 45 40 28 28 --thickness-mm 0`，紙面比底座所站平面高 2 mm，和模擬相同）：

| 項目                     | 量到的                      | 對 policy 的影響                                    |
| ------------------------ | --------------------------- | --------------------------------------------------- |
| 繞 `shoulder_pan` 轉軸轉 | 從上方看逆時針 2.45°        | 尖點在墊子上側向偏 8 到 13 mm（離轉軸 19 到 30 cm） |
| 平移                     | 往手臂的右邊 3.5 mm，前後 0 | 各處偏 3.5 mm                                       |
| 紙面高度                 | 比運動學預期高 3.5 mm       | 懸停會低約 3.5 mm，原本在牌面上方 2 到 8 mm         |
| 擬合後的殘差             | 1.2 到 2.6 mm               | 在碰點與關節校正（0.5° 在 30 cm 約 2.6 mm）的範圍內 |

- 「轉了 2.45°」等於 `shoulder_pan` 為 0° 時手臂往它自己的左邊偏。這和 `shoulder_pan` 的零點偏了 2.45° 對尖點的效果相同，分不出來；不論是哪一個，修正方式都是繞轉軸把底座從上方看順時針轉 2.45°，再往手臂的左邊移 3.5 mm。
- 高度差沒有逐點檢查：只記下了擬合的摘要，沒有每點的 dz，所以分不出是整個平面高了（SO-100 與 SO-101 底座不同、墊高不是剛好 2 mm），還是 `shoulder_lift`、`elbow_flex` 的校正偏了。
- 擁有者決定第一次實機測試先不修正。成功率若明顯低於模擬，先修這兩項。
- 之前另有一次只碰了 2 點就中止，當時紙沒有墊高，不採用。

## 4.3 AR 預覽（實驗中）

在 iPhone 或 iPad 上用 AR Quick Look，把模擬的回合以 1:1 疊在真實燈箱裡播放，實體手臂動之前先看手臂會掃過哪裡、會不會撞到 C920 支架、燈箱牆面或線材。AR 對位只有 cm 等級，適合看碰撞和空間，不適合擺牌或對齊相機；那兩件事用 [4.2 相機對照](#42-相機對照)。

2026-10-02 用 RackOne 的一個 Newton 回合（seed 0，成功，25 秒，30 fps）做成兩個 USDZ，macOS 的 `usdchecker --arkit` 都通過；在 iPhone 上的效果還沒試：

| 檔案                  | 內容                                             | 大小   |
| --------------------- | ------------------------------------------------ | ------ |
| `rack_one_full.usdz`  | 整個燈箱場景，不含桌子、地板、燈光與相機         | 7.3 MB |
| `rack_one_ghost.usdz` | 只有手臂、牌和牌架，材質半透明，疊在真實燈箱裡看 | 7.2 MB |

- 場景是 Z 軸朝上、以 m 為單位；USDZ 改成 Y 軸朝上、以 cm 為單位，也就是 USDZ 沒讀這兩項設定時的預設值，並下移 60 cm，讓燈箱底板而不是底下的桌子落在 AR 偵測到的平面上。
- 位置要用手勢拖，以手臂底座對齊實體底座。AR Quick Look 能把模型錨定在一張實體圖片上，但這是 Apple 的 `preliminary` 擴充，沒有完整的公開規格，還沒試過。
- 只能用 Newton 錄的回合：`record.py` 目前只錄牌架類的 task（`rack --task` 的四個）。Isaac Lab 的 HDF5 和訓練出來的 policy 的 rollout 還不能轉。

**相關檔案**

- `archive/v0/src/env/lightbox/newton/record.py`：跑 scripted policy，把每個剛體每幀的位姿存成 `.npz`。
- `archive/v0/scripts/replay/build_replay_stage.py`：把 `.npz` 打包成帶動畫的 USD。
- `archive/v0/scripts/replay/replay_to_usdz.py`：把上面的 USD 轉成 AR Quick Look 用的 USDZ；`--ghost` 只留手臂、牌和牌架。依 PEP 723 標頭用 `uv run` 執行。

**指令**

1. 在本機 Newton CPU image 錄一個回合，約 10 秒：

   ```sh
   docker run --rm --cpus 4 --memory 8g -v "$PWD:/workspace:ro" \
     -v "$PWD/outputs/ar/rec:/out" -v isaaclab-cpu-cache:/root/.cache \
     -w /workspace -e PYTHONPATH=/workspace/src isaaclab3-newton-cpu:c9f9e22 \
     /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.record \
     --task rack_one --episodes 1 --seed 0 --fps 30 --out /out
   ```

2. 打包成帶動畫的 USD，再轉成 USDZ 並檢查：

   ```sh
   uv run archive/v0/scripts/replay/build_replay_stage.py --out outputs/ar/bundle \
     outputs/ar/rec/rack_one_seed0_ep0.npz
   uv run archive/v0/scripts/replay/replay_to_usdz.py outputs/ar/bundle/replay/replay.usdc \
     --out outputs/ar/rack_one_ghost.usdz --ghost
   usdchecker --arkit outputs/ar/rack_one_ghost.usdz
   ```

3. 把 USDZ AirDrop 到 iPhone 或 iPad，點開後切到「AR」，放到燈箱底板上。

## 4.4 實機評估（尚未實作）

用訓練好的 checkpoint 驅動實體 SO-100，在燈箱裡跑同樣的任務。repository 裡還沒有這部分的程式，也還沒有指令。

pi0.5 在本機 MacBook Pro（MPS）上用兩個視角推一個 chunk，bf16 約 189 ms、fp32 約 376 ms；見 [v1_pi05_mac_inference_zh_hant.md](v1_pi05_mac_inference_zh_hant.md)。2026-10-10 第一次實機測試（二筒）的經過、問題的診斷方式與修法見 [v1_pi05_real_first_test_zh_hant.md](v1_pi05_real_first_test_zh_hant.md)：實機改用同步推論，並以 `--sim-start` 讓每回合從模擬的起始姿勢開始後，3 回合都先去了二筒，剩下的失敗是撞牌。針對那次的問題 4、問題 5，錄了每回合起始姿勢偏移、懸停時推開再帶回的 twos 資料集（[錄製紀錄](v1_reach07_twos_dart_record_zh_hant.md)），並從 `pi05_base` 訓練 20,000 步（[訓練與評估紀錄](v1_pi05_reach07_twos_dart_zh_hant.md)）：模擬裡起始偏移 5° 時成功 52/84，停住之後沒有漂走，失敗都是認錯牌面。

模擬的相機是沒有畸變、主點在中央的針孔，實機 webcam 兩者都有，同一個場景在畫面上的位置不同（腕部相機的夾爪差約 50 px，見[`gripper_cam` 比對結果](#gripper_cam-比對結果2026-10-10)）。所以實機跑 policy 要用 `scripts/real/rollout_sim_lens.py`：它照原樣執行 `lerobot-rollout`、接受它所有的參數，只在 robot 的 observation 交給 policy 與錄進資料集之前，用各相機的內參把畫面換算到模擬的鏡頭，和 `compare_camera.py` 的換算相同（2026-10-10 用存下的腕部相機畫面比對，逐像素相同）。`--lens NAME=INTRINSICS` 的 `NAME` 是 `--robot.cameras` 裡的 key；相機設定了 `rotation: 180` 的，後面加 `,rotate180`。少了任一台相機的 `--lens`，或多了沒有畫面的 `--lens`，都會停下來。

```sh
uv run scripts/real/rollout_sim_lens.py \
  --lens front_cam=outputs/camera_calib/side_cam/intrinsics.json \
  --lens gripper_cam=outputs/camera_calib/gripper_cam/intrinsics.json,rotate180 \
  --inference.type=sync --policy.n_action_steps=10 --sim-start \
  <lerobot-rollout 的其他參數>
```

`--sim-start` 讓每回合都從模擬的起始姿勢開始（`SO101_REST_DEG`）。2026-10-10 的離線診斷發現，這個 checkpoint 只有在第 0 幀的 state 落在起始姿勢的 token 上時，才會看畫面、讀指令：pi0.5 把 state 依訓練資料的 q01、q99 正規化後切成 256 格寫進 prompt，而模擬的每一回合都從完全相同的姿勢開始。實機第 0 幀差幾度時，7 句指令的預測終點都擠在同一處（相差約 5 mm，和只換 noise seed 相同），模擬是約 60 mm；把 state 換成精確的起始姿勢，同樣的實機畫面上二筒的終點 7 次有 6 次落在二筒上，紅中、青發、二索也大多落在對的牌上。所以第一回合之前、以及取代上面的回起點，手臂都被帶到起始姿勢，依讀到的誤差逐步修正目標，直到每個關節的讀值都和起始姿勢產生相同的 token（`shoulder_pan` 這一格只有 0.065° 寬，比編碼器的一格還窄）；每回合第一幀的讀值若都在起始姿勢 `--snap-within`（0.5°）以內，送給 policy 與錄進資料集的就是起始姿勢本身。長期的做法是訓練時讓起始姿勢隨機偏移，或對 state 加雜訊。

它另外換掉 rollout 讓手臂回到起始姿勢的做法。LeRobot 在回合之間用固定的 1 s 拉回起點，但 `--robot.max_relative_target` 把每個目標限制在目前位置附近，1 s 結束時手臂可能還差幾十度，下一回合就從別的姿勢開始；換成以每秒 30° 移動，再持續送起點，直到每個關節都在 2° 內（最多 6 s）。用會被限速的假手臂測：LeRobot 的做法 1 s 後 `shoulder_lift` 還差 68°，新的 5 s 後差 0.6°。

推論用 `--inference.type=sync` 加評估用的 `--policy.n_action_steps=10`，每個 chunk 從第 0 個動作開始執行，和模擬評估相同；代價是每 0.33 s 停頓一次推論的時間（約 0.25 s）。不用 RTC：它依推論花的步數跳過 chunk 開頭的動作，假設手臂這段時間在執行前一個 chunk；但每回合的第一個 chunk 之前手臂是停著的，而 MPS 上第一次推論約 16 步，手臂一開始就跳到 chunk 的第 16 個動作。

**相關檔案**

- `scripts/real/rollout_sim_lens.py`：照原樣執行 `lerobot-rollout`，只把每台相機的畫面換算到模擬的鏡頭。依 PEP 723 標頭用 `uv run` 執行。
- `courses/sim-to-real-so-101/mac/so_eval_remote.py`：可以參考的實機評估程式。它在實體 SO-100 或 SO-101 上評估遠端的 GR00T policy，policy 和連線方式跟麻將不同，但以下安全機制應該沿用：
  - 沒有 `--dry_run` 時，必須設定每步的移動上限 `--robot.max_relative_target`；
  - `--dry_run` 只查詢 policy、記錄規劃的動作，手臂不動；
  - 來回延遲超過 `--max_latency_s` 的 chunk 直接丟掉，因為它是根據過時的 observation 規劃的；
  - 連續失敗 N 次時手臂回到原位；
  - 超過 `--episode_time_s` 就停止，並寫出 JSON 摘要。
- `src/data/sim_to_lerobot.py`：資料集的單位是度數、夾爪 0 到 100。`so_eval_remote.py` 要求 `--robot.use_degrees=false`，那是課程資料集的單位；麻將的 checkpoint 要用 `use_degrees=true`，跟 `hold_pose.py` 一樣。

**指令**

還沒有。

## 4.5 夾爪摩擦

夾爪對牌的摩擦原本是 μ = 1.0，沿用 MuJoCo Menagerie，沒有出處，比期刊量到的 PLA 摩擦高好幾倍。2026-10-03 起暫用 PLA 文獻值的中段：靜摩擦 0.25、動摩擦 0.2，刻意偏低，讓模擬不會比實機更夾得住；理由見 [so_follower 的夾爪摩擦](../../assets/robots/so_follower/docs/physical_model_zh_hant.md#夾爪摩擦)。還沒實測。實機上若牌在夾爪間滑動或轉動，而模擬裡同樣的動作夾得住，就用斜面法量測，步驟、道具和分析腳本見 [experiments/friction](../friction/README_zh_hant.md)。
