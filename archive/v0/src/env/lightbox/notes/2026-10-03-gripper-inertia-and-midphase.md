# 2026-10-03：換成自算慣量後抓取全部失敗，以及 Newton 的 BVH 座標系 bug

這份紀錄寫一件事：手臂的連桿慣量改用 `assets/robots/so_follower/build_so_follower.py` 由網格算出的值之後，Newton 上所有要抓牌的 scripted policy 都失敗。查到最後，原因不在慣量，而是 Newton 1.6.0 的 `SolverMuJoCo` 在 MuJoCo compile 之後改寫 body 的慣性座標系，MuJoCo 的碰撞 BVH 卻還留在 compile 時的座標系，midphase 因此把真實的接觸丟掉。**已繞過**：`src/env/lightbox/newton/scene.py` 的 `Sim` 關閉 MuJoCo 的 midphase。決定不向 Newton 回報，自行繞過（見第 8 節）；當時寫好的 issue 草稿留在附錄 B。

## 0. 結果總覽

本機 Docker（`isaaclab3-newton-cpu:c9f9e22`，Newton 1.6.0、MuJoCo 3.12.0），`scripts/newton/benchmark_newton_tasks.sh` 的 8 個任務，每個 20 回合、seed 0。表中是「成功回合數 / 總回合數」：

| Task        | upstream 慣量，midphase 開（原本） | 自算慣量，midphase 開 | upstream 慣量，midphase 關 | 自算慣量，midphase 關（現在） |
| ----------- | ---------------------------------- | --------------------- | -------------------------- | ----------------------------- |
| ReachSingle | 20/20                              | 20/20                 | 20/20                      | 20/20                         |
| ReachFixed  | 20/20                              | 20/20                 | 20/20                      | 20/20                         |
| ReachRandom | 20/20                              | 20/20                 | 20/20                      | 20/20                         |
| TrayRound   | 20/20                              | 第 0 回合中止         | 20/20                      | 20/20                         |
| TrayRect    | 20/20                              | 第 0 回合中止         | 20/20                      | 20/20                         |
| Stand       | 15/20                              | 0/20                  | 10/20                      | 12/20                         |
| RackOne     | 3/20                               | 0/20                  | 6/20                       | 5/20                          |
| RackTwo     | 0/20                               | 0/20                  | 0/20                       | 0/20                          |

- 「第 0 回合中止」：`pick_place` 抓取失敗後放牌規劃找不到解，丟出 `RuntimeError: no top-down solution`，整個程式結束。用 3.1 的 harness 把這種回合算成失敗，是 0/30（upstream 慣量 30/30）。
- 關閉 midphase 後，兩種慣量的成績相當：Stand 12 對 10、RackOne 5 對 6，在這兩個任務本來就有的變動範圍內。慣量本身的物理影響很小。
- 原本的 Stand 15/20、RackOne 3/20 也受這個 bug 影響：只開關 midphase，upstream 慣量的成績就變成 10/20、6/20（見第 4 節的 1 mm 與 18 mm 錯位）。
- Stand、RackOne、RackTwo 偏低是另一個已知問題：關節範圍收窄後，立牌需要的 `elbow_flex` 和 `wrist_roll` 同時不夠（`assets/robots/so_follower/README.md` 的 Joint ranges）。

## 1. 背景

`so101.usda`（newton-assets，由 MuJoCo USD Converter 從 Menagerie 轉出）在每個連桿上寫了兩份慣量：`physics:diagonalInertia` 加 `physics:principalAxes`，以及完整張量 `newton:inertia`。`build_so_follower.py` 只覆寫了前者，而 Newton 的 USD importer 先讀 `newton:inertia`（Newton 1.6.0 `newton/_src/utils/import_usd.py:4391` 的註解：`Inertia: newton:inertia > physics:diagonalInertia + physics:principalAxes > mass computer.`）。所以 Newton 一直用自算的質量、重心，配 `so101.usda` 的慣量；PhysX 則讀自算的慣量。

commit `20dd2fc` 讓 build 把 `newton:inertia` block 掉（value block），兩個模擬器都改用自算慣量。block 之後 Newton 的 `get_attribute()` 用 `HasAuthoredValue()` 判斷（`newton/_src/usd/utils.py:70`），會退回讀 `physics:diagonalInertia`，確認過 MuJoCo 模型裡每個連桿的張量和自算值一致。

兩份慣量差多少：`gripper` 的張量在 body 座標系裡逐項差 10 % 到 15 %，主軸方向相同。其他連桿的差距也在同一個量級。每個關節都有 0.028 kg m² 的 armature，比連桿慣量（1e-5 量級）大三個數量級，所以一開始預估影響很小，後來證明這個預估只看了關節空間，沒看到碰撞偵測。

## 2. 症狀

改完後跑 `pick_place --headless --episodes 10 --seed 0`，第 0 回合就中止：

```
RuntimeError: no top-down solution at [-0.13  -0.037  0.64 ]
```

這是放牌前的 IK 規劃找不到解。印出規劃前牌在夾爪裡的位置（`_in_hand`）：

| 版本          | 夾爪角度 | 牌在夾爪座標系的位置（m）  |
| ------------- | -------- | -------------------------- |
| upstream 慣量 | 2.82°    | (0.0018, −0.0006, −0.1043) |
| 自算慣量      | −9.42°   | (−0.0142, 0.0010, −0.1410) |

夾爪幾乎閉到 −10° 的限位，牌比該在的地方低 37 mm：抓取根本沒抓到，IK 失敗只是後果。

## 3. 追查過程

### 3.1 先排除「只是剛好這一回合」

假設：這個回合本來就在成功邊緣，換慣量只是剛好翻過去。

做法：`run_headless` 遇到 `RuntimeError` 會讓整個程式結束，沒辦法算成功率。另寫一個 harness，邏輯照抄 `run_headless`，只把例外記為該回合失敗。`run_headless` 只在每回合開頭用亂數（托盤和牌的位置），所以某回合中止不會改變後面回合的情境，兩個版本面對同樣 30 個情境。

結果：upstream 慣量 30/30，自算慣量 0/30。

結論：是系統性的，不是單一回合的運氣。

### 3.2 找出是哪個連桿

做法：在 USD 的 session layer 上，把部分連桿的 `newton:inertia` 寫回 upstream 的值，其他維持自算，各跑 6 回合。

| 換回 upstream 的連桿                                  | 成功 |
| ----------------------------------------------------- | ---- |
| 全部 7 個                                             | 6/6  |
| 只有 `moving_jaw_so101_v1`                            | 0/6  |
| 只有 `gripper`                                        | 6/6  |
| `base`、`shoulder`、`upper_arm`、`lower_arm`、`wrist` | 0/6  |

結論：只跟 `gripper`（帶固定夾爪的那一節）有關。

### 3.3 逐幀看夾取

做法：在每個模擬步之後列出所有跟牌有關的 MuJoCo 接觸（`mj_data.contact`，用 `mjc_geom_to_newton_shape` 對回 shape 名稱），從下降到夾取。

結果：

- 第 176 幀以前兩個版本完全一樣，牌只碰泡棉墊。
- 第 177 幀兩個版本仍然一樣：活動夾爪碰到牌，4 個接觸點的位置和穿透深度相同，牌被推了 1.6 mm、抬起 0.7 mm。
- 第 178 幀分岔。upstream 慣量：牌碰到固定夾爪，14 個接觸，夾住。自算慣量：牌在一幀內移動 3 mm，**接觸數是 0**；之後在泡棉墊和活動夾爪之間彈跳，y 從 −124 mm 一路到 −106.8 mm，越過固定夾爪所在的 y ≈ −110 mm。

一開始讀成「牌被彈飛」。回頭看位置才發現矛盾：自算慣量那次，牌在第 178 幀比 upstream 那次更靠近固定夾爪，邊緣已經越過固定夾爪約 2 mm，卻沒有任何接觸。牌是**穿過**了固定夾爪，碰撞偵測漏了這組接觸。

### 3.4 比對兩個 MuJoCo 模型的所有陣列

做法：兩個版本各建一次 `Sim`，把 `mj_model` 所有數值陣列存下來逐一比對。

結果：不同的只有 `body_inertia`、`body_iquat`，以及由它們推出的 `body_invweight0`、`dof_invweight0`、`actuator_acc0`、`dof_M0`，還有 `bvh_aabb`、`bvh_nodeid`。

### 3.5 排除接觸求解器的數值縮放

假設：MuJoCo 的約束柔度依 `invweight0` 縮放，慣量改變讓接觸變軟或變硬。

做法：在自算慣量的模型上，只把某些陣列換成 upstream 版本的值，各跑 5 回合。先確認 Newton 在模擬步進時不會覆寫這些陣列。

| 換成 upstream 的陣列                | 成功 |
| ----------------------------------- | ---- |
| 無                                  | 0/5  |
| `body_invweight0`                   | 0/5  |
| `dof_invweight0`                    | 0/5  |
| `body_invweight0`、`dof_invweight0` | 0/5  |
| `body_inertia`、`body_iquat`        | 5/5  |

結論：不是數值縮放，跟慣量陣列本身有關。

### 3.6 排除混沌

假設：夾取本來就對任何擾動敏感，慣量只是其中一種擾動。

做法：`gripper` 的張量設成 upstream（t = 0）和自算（t = 1）之間的線性內插，以及把 upstream 張量整體縮放，各跑 4 回合。

| 設定                                | 成功 |
| ----------------------------------- | ---- |
| upstream × 0.99、0.999、1.001、1.01 | 4/4  |
| t = 0.01                            | 4/4  |
| t = 0.05                            | 0/4  |
| t = 0.2、0.4、0.6、0.8、1.0         | 0/4  |

整體縮放 1 % 和內插 5 % 的絕對變化差不多，結果卻相反。差別在整體縮放不改變主軸方向，內插會。結論：不是混沌，跟慣性座標系的**方向**有關。

### 3.7 關閉 midphase

假設：漏掉接觸的是 MuJoCo 的 midphase（碰撞前用 BVH 包圍盒篩掉不可能接觸的 geom 對）。

做法：`mj_model.opt.disableflags |= mjDSBL_MIDPHASE`，讓 MuJoCo 檢查所有 geom 對。

結果：自算慣量 5/5，upstream 慣量 5/5。

結論：問題在 midphase。

### 3.8 檢查 BVH 包圍盒

做法：對每個 body，把它每個 geom 的包圍盒角點（`geom_aabb`、`geom_pos`、`geom_quat`）轉到 body 座標系和慣性座標系（`body_ipos`、`body_iquat`），量超出 BVH 根節點包圍盒（`bvh_aabb[body_bvhadr]`）多少。

| Body           | upstream 慣量：body 座標系 | upstream 慣量：慣性座標系 | 自算慣量：慣性座標系 |
| -------------- | -------------------------- | ------------------------- | -------------------- |
| `shoulder`     | 30.1 mm                    | 1.00 mm                   | 1.00 mm              |
| `upper_arm`    | 107.3 mm                   | 0.98 mm                   | 0.99 mm              |
| `lower_arm`    | 133.8 mm                   | 1.00 mm                   | 1.00 mm              |
| `wrist`        | 25.9 mm                    | 1.00 mm                   | 1.00 mm              |
| `gripper`      | 51.0 mm                    | 0.87 mm                   | **25.39 mm**         |
| `camera_mount` | 50.9 mm                    | **18.39 mm**              | **18.39 mm**         |
| 活動夾爪       | 67.7 mm                    | 1.00 mm                   | 1.00 mm              |
| 牌             | 4.5 mm                     | 1.00 mm                   | 1.00 mm              |

讀法：

- BVH 存在慣性座標系裡（body 座標系差幾十 mm，慣性座標系只差 1 mm）。MuJoCo 3.12.0 的 `engine_collision_driver.c` 也是用 `d->xipos`、`d->ximat` 放置 BVH 節點做 OBB 檢查。
- 幾乎每個 body 都超出 1 mm：Newton compile 時把重心故意偏 1 mm（見第 4 節），compile 後再改回，BVH 沒跟著改。
- 自算慣量的 `gripper` 超出 25 mm：固定夾爪落在包圍盒外，midphase 把它和牌的接觸篩掉。
- `camera_mount` 兩個版本都超出 18 mm：它的慣量本來就是自算的（`so101.usda` 沒有給它 `newton:inertia`），腕部相機支架的碰撞一直有同樣的問題。

### 3.9 確認是座標系翻轉

做法：用 MuJoCo 的 `MjSpec` 對同一個張量（`fullinertia`）compile 一次，比較它的 `body_iquat` 和 Newton 寫進模型的 `body_iquat`。

| `gripper` 慣量 | MuJoCo compile 的 iquat      | Newton 寫入的 iquat            | 兩者夾角 | 張量相同 |
| -------------- | ---------------------------- | ------------------------------ | -------- | -------- |
| upstream       | (0.601, 0.356, 0.359, 0.62)  | (0.601, 0.356, 0.359, 0.62)    | 0°       | 是       |
| 自算           | (0.617, 0.327, 0.329, 0.636) | (−0.327, 0.617, 0.636, −0.329) | 180°     | 是       |

對角化後的慣量張量繞任一主軸轉 180° 還是同一個張量，所以兩種寫法物理上等價；但 BVH 是在 compile 的座標系裡算的，換了座標系就鏡射到另一邊。upstream 能成功，只是因為兩次特徵分解剛好挑了同一個方向；主軸稍微轉一點（3.6 的 t = 0.05），挑出來的方向就翻過去。

### 3.10 最小重現

`scripts/newton/repro_newton_bvh_frame.py` 不用這個 repository 的任何資產：一個帶 `gripper` 張量的自由 body，掛一個離重心 4 cm 的小 box 和兩個靠近重心的小 box；另一個自由 body 的 box 和它重疊 2 mm。

```
uv run scripts/newton/repro_newton_bvh_frame.py
```

```
A's box at (0.04, 0, 0): 0 contacts with the midphase, 4 without; A's geoms 33.0 mm outside its BVH; frames 180 deg apart
A's box at (0, 0.04, 0): 4 contacts with the midphase, 4 without; A's geoms 1.3 mm outside its BVH; frames 180 deg apart
A's box at (0, 0, 0.04): 0 contacts with the midphase, 4 without; A's geoms 35.4 mm outside its BVH; frames 180 deg apart
```

沿 y 偏移時接觸還在：那剛好是 180° 翻轉的旋轉軸，box 翻過去還在原處。寫這支腳本時遇到的問題見第 7 節。

## 4. 根本原因

Newton 1.6.0 `newton/_src/solvers/mujoco/solver_mujoco.py` 建 MuJoCo 模型的方式：

1. 每個有質量的 body 用 `fullinertia` 給 MuJoCo，`ipos` 故意加 1 mm（約第 6670 行，註解：`A temporary COM offset forces qM storage that remains valid after inertia edits.`）。MuJoCo compile 時對張量做特徵分解得到 `body_iquat`，並在這個慣性座標系裡算出每個 body 的 BVH（`bvh_aabb`）。
2. compile 之後，Newton 把 `body_ipos` 改回真正的重心，並用自己的 `update_body_inertia_kernel`（`kernels.py` 約第 1919 行：`wp.eig3`、依特徵值降冪排序、確保行列式為 +1）重算 `body_iquat` 寫回去。
3. MuJoCo 不會重算 `bvh_aabb`。midphase 用 `xipos`、`ximat`（新的慣性座標系）放置舊的包圍盒，於是包圍盒偏 1 mm；兩次特徵分解挑的方向不同時，整個翻轉。

MuJoCo 只在兩個 body 都有 BVH、且不是兩邊都只有一個 geom 時走 midphase（`engine_collision_driver.c`）。`gripper` 有十幾個碰撞形狀，牌也有多個 geom，所以會走到。

Isaac Lab 的 `newton_mjwarp` 用 MuJoCo-Warp，它的 broadphase 用每個 geom 自己座標系裡的 `geom_aabb`，`mujoco_warp` 套件裡沒有任何地方用到 `bvh_aabb`，所以不受影響。那邊「牌往下穿過支撐面」的問題（[2026-10-01 紀錄](2026-10-01-sts3215-and-mjwarp.md)）是另一回事。

## 5. 解法

`Sim.__init__` 建好 solver 後：

```python
self.solver.mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
```

midphase 關掉後，MuJoCo 對每一組可能碰撞的 geom 對都做 narrowphase，不再依賴錯位的包圍盒。確認過 Newton 在步進時不會把這個旗標改回去。

代價：`scene_pick.usda`（5 張牌）每幀 4 個 substep，開 midphase 0.68 ms、關 0.69 ms，接觸數一樣是 20。這個場景的 geom 少，逐對檢查很便宜。

考慮過但沒採用的做法：

| 做法                                         | 為什麼不用                                                                                          |
| -------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| 保留 `so101.usda` 的 `newton:inertia`        | 只是剛好避開翻轉，`camera_mount` 的 18 mm 和每個 body 的 1 mm 錯位還在；慣量也和質量不一致          |
| 把 `body_iquat` 改回 MuJoCo compile 時的方向 | 要在 Newton 改寫之後再拿到 compile 時的值，得自己再 compile 一次；Newton 若在執行期更新慣量又會蓋掉 |
| 自己重算 `bvh_aabb`                          | MuJoCo 沒有提供 compile 後重建 BVH 的 API，要自己算整棵樹，容易出錯                                 |
| 調整慣量的寫法，讓兩邊的特徵分解挑同一個方向 | 依賴兩邊實作細節，下一次改質量就可能又翻過去                                                        |
| 開啟 Newton 的 `enable_multiccd`             | 跟這個問題無關：multi-CCD 決定一組 geom 產生幾個接觸點，不影響 midphase 篩選                        |

根本的修正要在 Newton：改寫 `body_iquat`、`body_ipos` 之後也要讓 BVH 一致，或者寫入和 MuJoCo compile 相同的座標系。這裡不等上游修，`Sim` 的那一行會一直保留；升級 Newton 時的處理見第 8 節。

## 6. 驗證

都在 `isaaclab3-newton-cpu:c9f9e22` 裡：

- 第 0 節的 benchmark：自算慣量加上 `Sim` 裡的修正，用 repo 的程式碼重跑（不是 monkeypatch），結果和 monkeypatch 時相同。
- `python -m env.lightbox.newton.scene --headless`：PASS，靜止 2 s 手臂漂移 0.08 mm。
- `scripts/newton/repro_newton_bvh_frame.py`：在本機 macOS（uv）和 Docker image 裡結果相同。

沒有驗證：Isaac Lab 的 PhysX 和 `newton_mjwarp` 路徑沒有重跑抓取任務；依第 4 節的分析兩者都不受這個 bug 影響，但沒有實測。

## 7. 過程中遇到的其他問題

| 問題                                                                                                          | 原因                                                                                                                   | 解法                                                                                 |
| ------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| 一開始判斷慣量差異「影響約 0.1 %，不太會改變行為」                                                            | 只從關節空間的等效慣量（armature 0.028 kg m² 主導）估算，沒想到慣量會經由碰撞偵測影響結果                              | 改成實測：先跑完整 benchmark，再用 3.2 到 3.9 的實驗定位                             |
| `run_headless` 遇到規劃失敗就整個結束，算不出成功率                                                           | 規劃失敗用 `RuntimeError` 表示，沒有被當成回合失敗                                                                     | 另寫 harness 照抄 `run_headless`，把例外記為該回合失敗；repo 的程式碼沒改            |
| zsh 下 `run $D`、`for s in $S`、`run "uscale 0.99"` 都沒有拆成多個參數，docker 回 exit 127 或腳本收到錯的參數 | zsh 預設不對字串變數做 word splitting                                                                                  | 改用 shell 函式、zsh 陣列，或 `${=a}` 強制拆開                                       |
| 兩個 docker 平行跑時輸出交錯，分不出哪段屬於哪個版本                                                          | 兩個背景工作寫到同一個終端                                                                                             | 每個工作各自寫到檔案，跑完再讀                                                       |
| 8 個 container 平行跑 benchmark 時，ReachFixed 的 log 在第 13 回合突然結束，沒有錯誤訊息                      | 沒有查證；推測是 8 個各 4 GB 上限的 container 同時跑時程序被結束                                                       | 單獨重跑 ReachFixed 是 20/20                                                         |
| `gh search issues` 回 401                                                                                     | 本機 `gh` 的憑證失效                                                                                                   | 改用網路搜尋 Newton 的 issues 和 release notes；沒找到對應的 issue，1.6.0 是最新版   |
| 重現腳本第一版：包圍盒錯位 65 mm，接觸卻沒漏                                                                  | 兩個 body 都只有一個 geom 時 MuJoCo 不走 midphase                                                                      | 兩個 body 都放多個 geom                                                              |
| 重現腳本第二、三版：錯位 33 mm，52 個偏移方向都沒漏接觸                                                       | Newton `ShapeConfig` 的 `gap` 預設是 `None`，會套 builder 的預設值；margin 和 gap 會把 midphase 的包圍盒撐大，蓋過錯位 | 設 `ShapeConfig(margin=0.0, gap=0.0)`，和手臂碰撞形狀（`newton:contactGap = 0`）一致 |
| 探查重現模型時看到相距 44 mm 的 geom 也有「接觸」                                                             | 同上，是 gap 範圍內的接觸，不是錯誤                                                                                    | 同上                                                                                 |
| 本機用 uv 跑重現腳本：`ImportError: MuJoCo backend not installed`                                             | `SolverMuJoCo` 即使 `use_mujoco_cpu=True` 也會 import `mujoco_warp`                                                    | PEP 723 依賴加上 `mujoco-warp==3.12.0`                                               |

## 8. 尚未解決與待辦

- **決定不向 Newton 回報。** 繞過的方法完全在這個 repository 裡，不需要上游修改，也不用等別人回覆或合併；Newton 的版本被 `isaaclab3-newton-cpu:c9f9e22` 釘在 1.6.0，上游改版不會自己影響到這裡。附錄 B 的草稿只留作紀錄。
- **升級 Newton 時**，先跑 `uv run scripts/newton/repro_newton_bvh_frame.py`（PEP 723 標頭裡的版本要一起改）。三個偏移方向在開著 midphase 時都是 4 個接觸，就代表新版本修好了，可以拿掉 `Sim` 裡那一行；不拿掉，結果也仍然正確。
- **場景變大時**，關閉 midphase 後 MuJoCo 會檢查每一組可能碰撞的 geom 對。目前只在 5 張牌的 `scene_pick.usda` 量過，速度沒有差別；用到很多張牌時（例如 144 張的 `mahjong_144.usda`）要重新量。
- Stand、RackOne、RackTwo 的低成功率是關節範圍的問題，和這裡無關，還沒處理。
- `camera_mount` 的 18 mm 錯位在修正之前就存在，之前錄的資料集裡，腕部相機支架和環境之間可能漏過接觸；沒有回頭檢查。

## 附錄 A：相關檔案

- `src/env/lightbox/newton/scene.py`：`Sim` 裡關閉 midphase 的那一行。
- `scripts/newton/repro_newton_bvh_frame.py`：最小重現。
- `assets/robots/so_follower/README.md`：Masses 的「Effect on the tasks」、Joint ranges 的 benchmark 數字。

## 附錄 B：給 Newton 的 issue 草稿

決定不送出（見第 8 節），只留作紀錄。

```markdown
### SolverMuJoCo drops contacts: MuJoCo's BVH stays in the compiled inertial frame after body_iquat is rewritten

**Versions:** newton 1.6.0, mujoco 3.12.0, mujoco-warp 3.12.0, warp 1.17.0, CPU
(`use_mujoco_cpu=True`), macOS arm64 and Linux aarch64.

**What happens.** `SolverMuJoCo` compiles each body with `fullinertia` and an
`ipos` shifted by 1 mm, then writes the body's center of mass back and its own
eigendecomposition of the inertia (`update_body_inertia_kernel`) into
`body_ipos` and `body_iquat`. MuJoCo built the body's BVH (`bvh_aabb`) in the
compiled inertial frame and does not rebuild it, while the midphase places the
BVH with `xipos`/`ximat`. So every body's BVH is off by the 1 mm, and where
Newton's eigenvectors come out differently oriented from MuJoCo's, here 180
degrees apart (the same tensor), the BVH no longer bounds the body's geoms and
the midphase culls real contacts.

**Repro** (self-contained, `uv run` with the PEP 723 header):
<attach scripts/newton/repro_newton_bvh_frame.py>

Output:

    A's box at (0.04, 0, 0): 0 contacts with the midphase, 4 without; A's geoms 33.0 mm outside its BVH; frames 180 deg apart
    A's box at (0, 0.04, 0): 4 contacts with the midphase, 4 without; A's geoms 1.3 mm outside its BVH; frames 180 deg apart
    A's box at (0, 0, 0.04): 0 contacts with the midphase, 4 without; A's geoms 35.4 mm outside its BVH; frames 180 deg apart

**Expected:** 4 contacts with the midphase too, as the boxes overlap by 2 mm.

**Seen in practice:** an SO-101 gripper whose fixed jaw lay 25 mm outside its
BVH let a grasped object pass through the jaw; every grasp failed. Disabling
the midphase (`mjDSBL_MIDPHASE`) restored them all.

**Workaround:** `solver.mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE`.

**Possible fixes:** write MuJoCo's own compiled `body_iquat` back when the
tensor is unchanged, or pick the eigenvector signs and order MuJoCo picks; and
keep the BVH consistent with the final `body_ipos`.
```
