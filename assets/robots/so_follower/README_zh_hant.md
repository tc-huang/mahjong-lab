# SO follower，12 V，Vinmooog 腕部 webcam

[English](README.md) | 繁體中文

實體手臂是 SO-100 follower，使用 12 V 的 STS3215 伺服馬達，手腕上用 The Robot Studio 為這台 webcam 設計的支架裝了一台 Vinmooog 1080p webcam。`so_follower_12v_vinmooog.usda` 以 newton-assets 的 SO-101 USD 模擬它，`archive/v0/scripts/lightbox/build_lightbox.py` 產生的每個燈箱場景都用它。

目錄依 LeRobot 的 `so_follower` 命名：`so100_follower` 和 `so101_follower` 兩個 type 背後是同一個 robot class。檔名標出變體：伺服馬達版本和腕部相機。兩代 follower 的運動學相同，伺服參數則跟著馬達版本走；見 [SO-100 和 SO-101](docs/models_and_sources_zh_hant.md#so-100-和-so-101)。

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
| `zero_jig_rear.stl`、`zero_jig_front.stl` | [零點治具](docs/zero_pose_jig_zh_hant.md)的兩件支架，由 script 產生                      | 否       |
| `upstream/sources.toml`                   | 上游輸入，各自釘在特定 commit                                                            | 是       |
| `upstream/<name>/`                        | 抓下來的輸入                                                                             | 否       |

抓下來的檔案不 commit：大多數 mesh 超過 `check-added-large-files` 的 1 MiB 上限。`assets/robots/so_follower/fetch_so_arm.py` 會把每個檔案和釘住 commit 裡的 git blob SHA-1 比對，Git LFS 物件則和 pointer 裡的 SHA-256 比對，所以抓下來的每個檔案都和上游逐 byte 相同。只有在 `sources.toml` 裡對應的項目改變，或加上 `--force` 時，才會重新下載該目錄。每個抓下來的目錄也會有一個 `.source.json`，記錄它是用哪個項目抓的。

## 這裡使用的模型

`so_follower_12v_vinmooog.usda` 引用 `newton_robotstudio_so101` 的 `usd_structured/so101.usda` 並 override 它，保留該檔案的 prim 路徑、關節名稱、範圍和零點、link、碰撞形狀以及 MuJoCo 屬性，但不保留它的質量。

### 為什麼用 SO-101 的模型

- **只有 SO-101 有給 Newton 用的 USD。** 燈箱跑在 Isaac Lab 搭 Newton 上，載入的是 USD。newton-assets 在釘住的 commit 和 2026-10-01 的 `main` 上都只有 `robotstudio_so101`，沒有 SO-100。SO-100 的模型只有沒有 actuator 的 `so100.urdf`，以及 Menagerie 的 `trs_so_arm100` MJCF；[現有的模型](docs/models_and_sources_zh_hant.md#現有的模型)列出的來源都沒有把它們轉成 USD。
- **場景是仿照 NVIDIA 的 SO-101 workshop。** 燈箱是仿照 [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop) 的場景建立的；見 [`archive/v0/assets/scenes/lightbox`](../../../archive/v0/assets/scenes/lightbox/README_zh_hant.md)。
- **和 LeRobot 的介面一致。** LeRobot 0.6.1 用同一個 `SOFollower` class 驅動 SO-100 和 SO-101，馬達名稱是 `shoulder_pan` … `gripper`；開啟 `use_degrees` 時，0 度在每個校正範圍的中間。SO-101 模型的關節名稱相同，零點也在每個範圍的中間，所以 `src/data/sim_to_lerobot.py` 只要換算單位就能轉換錄下來的關節值。`so100.urdf` 的名稱相同，但零點是 old calibration；`trs_so_arm100` 兩者都不同。

這個替代沒有反映的部分，見 [SO-100 和 SO-101](docs/models_and_sources_zh_hant.md#so-100-和-so-101)：`so100.urdf` 的 link 比較重（0.608 kg 對 0.485 kg），關節範圍也不同。

### 改了什麼、為什麼

- **腕部相機。** `gripper` 底下的 `camera_mount` body：停用它的 Menagerie mesh 和兩個 box collider，改掛上 The Robot Studio 的 Vinmooog 支架、webcam、四個和 `so101.usda` gripper collider 相同設定方式的 box collider，以及它們的質量。它仍然固定在 `gripper` 上。原因：實體手臂裝的是這個支架上的這台 webcam，不是 Menagerie 的相機支架；這樣在模擬中訓練的 policy 看到的畫面，才會和在硬體上看到的一樣。見[腕部相機](docs/wrist_camera_zh_hant.md)。
- **固定夾爪。** 停用 `wrist_roll_follower_so101_v1` 的 mesh，改畫 SO-100 的 `Updated_Wrist_Camera_Insert.stl`（`wrist_camera_insert`），材質不變。原因：擁有者的手臂裝的是這個 insert，支架的螺帽就在它上面。它的 STL 和 SO-101 固定夾爪共用座標系，兩者只在指部以下（z < 40 mm）不同，所以沿用 SO-101 固定夾爪的 collider。
- **六個 actuator 和對應關節的伺服參數。** 原因：實體伺服馬達是 12 V 的 STS3215，以 LeRobot 的 P 16 驅動；`so101.usda` 的 kp 998.22 是從 datasheet 算出來的，不是量測值。這組數值來自 BAM 對 12 V 伺服馬達錄製資料的擬合。見[伺服馬達](docs/physical_model_zh_hant.md#伺服馬達)。
- **每個 link 的質量**，連同重心和慣量。原因：`so101.usda` 的質量是來源不明的估計值，而組裝好的手臂秤起來約 1 kg；這裡改由網格、線材密度、擁有者的 50 % 填充率和每顆伺服馬達 55 g 算出。見[質量](docs/physical_model_zh_hant.md#質量)。
- **手臂關節的範圍**，連同 actuator 的 `ctrlRange`：從 `shoulder_pan` 到 `wrist_roll` 依序是 ±100°、±100°、±90°、±95°、±150°。原因：實體手臂的校正以零點為中心，伺服馬達也停在同樣的範圍，而這些範圍都在 SO-100 和 SO-101 的機構限位以內；`so101.usda` 的 `elbow_flex` 超過了前臂碰到上臂的角度，而 `elbow_flex` 要到得了擁有者選的休息姿勢 90°。見[關節範圍](docs/physical_model_zh_hant.md#關節範圍)。
- **顏色**：十一個列印件的材質改成 Bambu Lab PLA Basic Gold（10401），`#E4BD68`；STS3215 伺服馬達維持黑色。原因：實體手臂就是用這個顏色列印的，每個場景看到的也就是同一支手臂。
- **`/so101` 上的 `simulator` variant set。** 預設的 `newton` 保留 `so101.usda` 的 MuJoCo actuator 和固定到世界的 fixed joint，讓 Newton 直接載入。`isaaclab` 停用 `/so101/Physics` 底下的六個 `MjcActuator` 和 `/so101/Geometry/base/PhysicsFixedJoint`：Isaac Lab 不論用 PhysX 或 Newton，都以自己的 PD actuator 驅動關節，並且自己把手臂放到每個 env、固定 root（`fix_root_link`）。同樣在 `/so101/Physics` 底下的碰撞物理材質則保留，兩種模擬器因此用同一組摩擦。`archive/v0/src/env/lightbox/isaaclab/env_cfg.py` 以 `variants={"simulator": "isaaclab"}` spawn 它。原因：兩種模擬器共用同一個手臂檔案，兩邊的差異也都寫在這裡，一眼就看得到。
- **夾爪的摩擦**：靜摩擦 0.25、動摩擦 0.2，取代原本的 1.0，並讓 PhysX 取兩個材質中較小的值。原因：`so101.usda` 的 1.0 沒有註明出處，又是 3D 列印 PLA 文獻值的好幾倍；模擬裡比實機更夾得住，會讓 policy 學到實機夾不住的抓法。見[夾爪摩擦](docs/physical_model_zh_hant.md#夾爪摩擦)。

沒有改的部分：SO-101 的 link 和碰撞形狀，以及夾爪的範圍。`/so101` 上的 `customData["sources"]`、`customData["servo"]`、`customData["masses"]`，以及 `/Webcam` 上的 `customData["webcam"]["source"]`，記錄了[資料來源](docs/models_and_sources_zh_hant.md#資料來源)列出的各項輸入。

## 文件

| 文件                                                                 | 內容                                                                                       |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| [腕部相機](docs/wrist_camera_zh_hant.md)                             | 支架怎麼裝到手腕上，以及怎麼依實體 webcam 的畫面校準                                       |
| [質量、伺服馬達、關節範圍與夾爪摩擦](docs/physical_model_zh_hant.md) | 各連桿的質量、STS3215 伺服模型與它在 MuJoCo 裡的對應、依硬限位定出的關節範圍，以及夾爪摩擦 |
| [零點治具](docs/zero_pose_jig_zh_hant.md)                            | 把實體手臂撐在模擬零點姿勢、用來校正的列印治具                                             |
| [現有的模型與資料來源](docs/models_and_sources_zh_hant.md)           | 上游 SO-100 與 SO-101 模型的比較，以及每個來源和版本                                       |

## 授權

這裡的每個上游都是 Apache-2.0。每個抓下來的目錄都附有上游的 `LICENSE`：newton-assets 是從模型資料夾複製，TheRobotStudio/SO-ARM100 則是從 repository 根目錄複製。本 repository 不重新散布抓下來的檔案。如果你要 commit 或發布其中任何一個，請保留該 `LICENSE` 和既有的聲明，並註明你做了哪些修改（Apache-2.0 第 4 節）。引用硬體時，請使用 TheRobotStudio/SO-ARM100 裡的 [`CITATION.cff`](https://github.com/TheRobotStudio/SO-ARM100/blob/5f6d2b876a53a4872e405b991dd925556c9e38a4/CITATION.cff)。

支架 STL 採下載方式取得而不 commit；`webcam_mount_wrist.usdc` 由它衍生（縮放成公尺），基於相同理由列入 gitignore。webcam 模型是這裡自己畫的；除了上面列出的尺寸與規格，沒有從商品頁複製任何內容。`so_follower_12v_vinmooog.usda` 只引用並 override newton-assets 的 `so101.usda`。

零點治具是這裡自己畫的：沒有複製任何幾何，只是把 pad 放在從抓下來的模型量到的面上。SO-100 的檔案是為了 `check_zero_jig.py` 才抓的，不會 commit；SpotPear 的照片沒有複製任何內容。

## 更新釘住的版本

1. 選定新的上游 commit，並閱讀它的 changelog 或 commit 歷史。
2. 把 `upstream/sources.toml` 裡的 `commit` 換成完整 40 字元的 SHA。
3. 執行 `uv run assets/robots/so_follower/fetch_so_arm.py <name>`，它只會重新下載那個目錄。
4. 用 `assets/robots/so_follower/build_so_follower.py` 和 `assets/robots/so_follower/check_so_follower.py` 重新建置並檢查手臂，也重新確認[注意事項](docs/models_and_sources_zh_hant.md#注意事項)，因為那裡的 ⚠ 描述的是釘住的 commit。
