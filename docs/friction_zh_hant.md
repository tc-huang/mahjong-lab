# 模擬裡的摩擦

[English](friction.md) | 繁體中文

模擬給每個接觸用哪些摩擦值、兩個模擬器怎麼合併它們，以及這些值背後有哪些已發表的資料。這個專案自己的夾爪、牌、泡棉墊和托盤，摩擦都還沒有量過；每個值不是已發表的數據，就是模擬器的預設值，以下各節會註明是哪一種。

## 各個接觸用的值

| 接觸             | 靜摩擦 / 動摩擦 | 設在哪裡                                                                                                                                              | 依據                                    |
| ---------------- | --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------- |
| 夾爪與腕部支架   | 0.25 / 0.2      | `assets/robots/so_follower/build_so_follower.py` 的 `JAW_FRICTION`，在 `/so101/Physics/PhysicsMaterial_1` 上；MuJoCo `priority` 1，PhysX 合併模式 `min` | Stoimenov 等人量到的乾 PLA 對鋼的中段，見下方 |
| 托盤與牌架       | 0.25 / 0.2      | `scripts/lightbox/build_trays.py` 的 `PLA_FRICTION`；`bind_pla_physics` 綁定，並和夾爪一樣設 MuJoCo `priority` 1 與 PhysX `min`                        | 同一組數據                              |
| 牌               | 0.5 / 0.4       | `scripts/mahjong/build_mahjong.py`，在 `assets/objects/mahjong/metadata.json` 記為暫定值                                                              | 沒有；只是佔位值                        |
| 泡棉墊與燈箱     | 沒有設定        |                                                                                                                                                       | 模擬器的預設值                          |

夾爪其餘的接觸參數，扭轉摩擦 0.005、滾動摩擦 0.0005、`condim` 6、`priority` 1 和 `solref` 0.01，維持 MuJoCo Menagerie `so101.xml` 的值。

夾爪和托盤的值是 v0 用的。v1 的場景（`scripts/mahjong/scene/`）寫出手臂、牌和托盤時都不帶材質，所以那裡每個接觸都用模擬器的預設值，而且兩個模擬器不同：

| 模擬器                   | 預設摩擦                |
| ------------------------ | ----------------------- |
| Isaac Lab（PhysX）       | 靜摩擦 0.5、動摩擦 0.5  |
| Newton，搭配 MuJoCo-Warp | μ = 1.0                 |

2026-10-03 以前，夾爪用的是 Menagerie `so101.xml` 的 μ = 1.0，那個檔案的 `collision_gripper` 沒有註明來源。

## 模擬器怎麼合併兩個形狀的摩擦

**MuJoCo**（Newton 的求解器）。兩個 geom 中若有一個 `priority` 較高，就用它的摩擦係數；否則每個係數各取兩者中較大的。夾爪、托盤和牌架的 `priority` 是 1，所以碰到牌時只用它們自己的值，牌的值不會進來。

**Newton 的 USD 匯入器**只讀一個摩擦係數：形狀的 `mu` 是材質的 `physics:dynamicFriction`（Newton 1.6.0 的 `import_usd.py:3982`），所以 `physics:staticFriction` 在那裡沒有作用。沒有材質的形狀用 `ShapeConfig.mu`，預設是 1.0。

**PhysX** 同時讀 `physics:staticFriction` 和 `physics:dynamicFriction`；動摩擦若高於靜摩擦，靜摩擦會被提高到和動摩擦一樣。兩個材質的摩擦由 `PxCombineMode` 合併，預設是 `eAVERAGE`。兩個材質的模式不同時，生效的是較大的那個，列舉順序是 `eAVERAGE` 0、`eMIN` 1、`eMULTIPLY` 2、`eMAX` 3，所以設成 `min` 的夾爪會勝過維持 `average` 的牌：接觸取兩個材質中較小的摩擦。牌自己的 0.4 比夾爪的 0.2 高，所以取夾爪的，和 MuJoCo 一致。沒有 `min` 的話，PhysX 會把兩者平均成 0.3。

上面 PhysX 的結果是從文件推得的。手臂還沒有用夾爪這組值在 PhysX 跑過，Newton 則跑過。

## 0.25 和 0.2 背後的數據

Stoimenov 等人（2024）把 3D 列印的 PLA 試片壓在鋼製對偶件上，乾摩擦，負載 30 到 70 N。從圖 9 和圖 10 讀到：

| 正向力 | 靜摩擦係數 | 動摩擦係數 |
| ------ | ---------- | ---------- |
| 30 N   | 0.30       | 0.23       |
| 50 N   | 0.22       | 0.18       |
| 70 N   | 0.20       | 0.14       |

夾爪的 0.25 和 0.2 取在靜摩擦範圍 0.20 到 0.30 與動摩擦範圍 0.14 到 0.23 之內，刻意偏低：模擬若比實機更夾得住牌，會教出實機夾不起來的抓取；模擬若更夾不住，只會讓模擬裡的抓取更難。這個選擇是判斷，論文沒有給。

不能直接套用的地方：

- 對偶件是鋼，不是麻將牌。
- 試片是直徑 10 mm 的圓柱，接觸面用砂紙磨到 Ra 0.123 µm，不是夾爪那種列印出來的原始表面。
- 負載從 30 升到 70 N，兩個係數都下降。夾取時的正向力還不知道，所以該套用哪個負載也不知道。

## 來源

2026-11-01 取得。

- [MuJoCo Menagerie `robotstudio_so101/so101.xml`](https://github.com/google-deepmind/mujoco_menagerie/blob/main/robotstudio_so101/so101.xml)，可靠度第 2 級，維護者發布的模型。`collision_gripper` 的設定是 `friction="1 5e-3 5e-4"`、`condim="6"`、`priority="1"`、`solref="0.01 1"`。限制：檔案裡沒有任何註解說明摩擦的來源。
- [MuJoCo Modeling 文件的 Contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html)，第 1 級，官方文件。提供 priority 較高者優先，以及 priority 相同時逐項取最大值的規則。限制：無。
- [Stoimenov 等人，"Static and Kinetic Friction of 3D Printed Polymers and Composites"，Tribology in Industry 46(1)，97-106，2024](https://tribology.rs/journals/2024/2024-1/9-1546.pdf)，第 1 級，同儕審查期刊。限制：PLA 的數值是從圖 9 和圖 10 的長條圖讀來的，只有圖上標的兩位小數；不能直接套用的地方見上方清單。
- [PhysX 5.6.1 `PxMaterial`](https://nvidia-omniverse.github.io/PhysX/physx/5.6.1/_api_build/classPxMaterial.html) 與 [`PxMaterial.h`](https://github.com/NVIDIA-Omniverse/PhysX/blob/release/5.6.1/physx/include/PxMaterial.h)，第 1 級，官方 API 文件與標頭檔。提供 `eAVERAGE` 預設值、模式不同時取較大者的規則，以及列舉順序。限制：Isaac Sim 6.1 內建的 PhysX 可能是別的版本，沒有在那裡檢查過。
- [Newton 1.6.0 `import_usd.py`](https://github.com/newton-physics/newton/blob/v1.6.0/newton/_src/utils/import_usd.py) 與 [`builder.py`](https://github.com/newton-physics/newton/blob/v1.6.0/newton/_src/sim/builder.py)，第 1 級，程式碼本身。提供 `mu` 取自 `physics:dynamicFriction`，以及 `ShapeConfig.mu` 預設 1.0。限制：只對 1.6.0 版。
- [Isaac Lab `physics_materials_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab/isaaclab/sim/spawners/materials/physics_materials_cfg.py)，第 1 級，程式碼本身。提供預設的靜摩擦與動摩擦 0.5。限制：讀的是 `main` 分支，不是本專案固定的版本。

## 還不知道的

- PLA 夾爪對麻將牌、牌對泡棉墊、牌對黑色 PLA 托盤與牌架的摩擦。曾經草擬過用斜面量測的方案，還沒做就移除了；最後一版在 git 的 `8c1483f`，位於 `experiments/todo/friction/`。
- 如果實機上牌在夾爪間滑動或轉動，而模擬裡同樣的動作夾得住，就表示實際的摩擦低於模擬的 0.2。
- 模擬的抓取成功率怎麼隨夾爪摩擦值變化，見[夾爪摩擦](../assets/robots/so_follower/docs/physical_model_zh_hant.md#夾爪摩擦)。
