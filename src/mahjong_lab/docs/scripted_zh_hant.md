# Scripted policy 與 expert

[English](scripted.md) | 繁體中文 · [麻將模擬環境 v1](../README_zh_hant.md)

示範資料由 scripted policy 產生。它讀 env 的狀態而不是影像，並在手臂自己的 Newton 與 MuJoCo 模型上規劃，所以不管場景用哪個物理引擎，規劃都一樣。這頁是 `scripted/` 的地圖：分成哪幾層、每層能 import 什麼、policy 的兩種規劃方式，以及工具怎麼透過 expert 驅動任務。各任務的回合怎麼規劃，寫在各自的文件：[Reach](scripted_policy_zh_hant.md)、[托盤](tray_zh_hant.md#托盤的-scripted-policy)、[立牌](stand_zh_hant.md#立牌的-scripted-policy)、[牌架](rack_zh_hant.md#scripted-policy設計)。

## 分層

| 層       | 模組                                                                                                                        | Import                                                       | 做什麼                                                                      |
| -------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | --------------------------------------------------------------------------- |
| 純工具   | `trajectory.py`、`planning.py`、`perturbation.py`                                                                           | 只有 numpy，不碰模擬器（`tests/test_mahjong_isolation.py`）  | minimum-jerk 移動、移動速度與關節跳動、每個回合的亂數流、懸停時的推動       |
| 手臂工具 | `kinematics.py`、`grasp.py`、`feedforward.py`、`moves.py`                                                                   | 手臂的 Newton 與 MuJoCo 模型；不碰 Isaac Lab 和 torch        | IK、夾取時牌在夾爪裡的位置、伺服前饋、夾放規劃共用的移動與繞路              |
| Policy   | `policy.py`、`reach_policy.py`、`tray_policy.py`、`takeover.py`、`stand_policy.py`、`rack_policy.py`、`regrasp.py`          | 上面的工具；不碰 Isaac Lab、torch、expert、bridge、recording | 在手臂座標系裡用 numpy 狀態規劃每個回合，給出每個控制步的伺服目標           |
| Expert   | `expert.py`、`bridge.py`，以及每個任務一個 bridge：`reach_bridge.py`、`tray_bridge.py`、`stand_bridge.py`、`rack_bridge.py` | Isaac Lab、torch、policy                                     | 把 env 的狀態轉成 policy 的座標系、把它的目標當成動作交給 env、決定要錄什麼 |

四條規則讓各層分開：

- Policy 和工具不 import Isaac Lab、torch、expert 或 `recording.py`，所以不必跑模擬器也能測試和閱讀。
- Policy 只有在延伸另一個任務的 policy 時才 import 它：`takeover.py` 延伸托盤的 policy，`rack_policy.py` 延伸立牌的 policy。
- Expert 依賴 policy，反過來不行；任務要從規劃錄下什麼（它的 `plan_fields`）放在它的 bridge 裡。
- `tools/` 裡的工具透過 `Expert` 介面驅動任務；`recording.py` 不從 `scripted/` import 任何東西。

有兩個模組是配合訓練出來的 policy 用的，不單獨使用：`dagger.py` 決定托盤的 policy 何時接手一個回合，並寫下它做了什麼，給 `tools/dagger.py` 的模擬 DAgger 用（[托盤的 DAgger](tray_zh_hant.md#托盤的-dagger模擬)）；`regrasp.py` 在 policy 的夾爪轉了四分之一圈、夾在牌的長邊上時重新夾一次，給 `tools/serve.py --regrasp` 用。

## Policy

`ScriptedPolicy`（`policy.py`）是每個 policy 都有的東西：手臂的運動學與伺服前饋、自由移動的最高速度，以及兩個姿勢之間的自由移動和直線移動。Policy 規劃一個回合有兩種方式：

- **`PlannedPolicy[P]`** 在回合開始時就規劃好整個回合，是一張時間表 `P`（一個 `StepPlan`），`select_action` 照著它一步步走。設定成會擾動時，它還會把手臂推離規劃的懸停點：`pushed` 給的是送給伺服的目標，`select_action` 保留規劃本身的目標，也就是這一步的標籤。Reach 和托盤的 policy 用這種方式；托盤的 policy 在牌夾到手上之後會重新規劃放牌（`tray_bridge.place`）。
- **`SegmentedPolicy[S]`** 一次規劃一段，每一段都從前一段結束時 env 的狀態 `S` 開始規劃：牌放下後落在哪裡，決定了要怎麼重新夾，所以沒辦法事先規劃整個回合。它的 `episode` 是一個 generator，每一段 yield 出那段的動作，再收下一個狀態；`select_action(observe)` 在一段結束時要那個狀態；`stop(env_index, why)` 結束沒辦法繼續的回合，並記下原因。立牌和牌架的 policy 用這種方式；`episode` 是唯一的抽象方法。

```
ScriptedPolicy
├── PlannedPolicy[P]
│   ├── ReachPolicy                 reach_policy.py
│   └── TrayPolicy                  tray_policy.py
│       └── TakeoverPolicy          takeover.py
└── SegmentedPolicy[S]
    └── StandPolicy                 stand_policy.py
        └── RackingPolicy           rack_policy.py
            ├── RackPolicy          牌一開始就立著（Rack task）
            └── StandRackPolicy     牌一開始在墊子上（StandRack task）
```

Policy 的動作是一段段有名字的片段（`Moves.join`），表示時間長度的常數照它計時的片段命名：`RELEASE_S` 是 `"release"` 片段的長度，`LET_GO_S` 是 `"let go"` 片段的長度。`tray_policy.py`、`stand_policy.py`、`rack_policy.py` 裡同名的常數是同一種片段，只是各 task 的長度不同。

點的座標都在手臂座標系，關節照 `SO101_JOINTS` 的順序。每個回合從自己的亂數流抽樣，用 (seed, 環境, 回合) 當種子（`planning.policy_rng`），所以它的規劃和其他環境抽到什麼、什麼時候 reset 都無關。

## Expert

Expert 把 policy 接上 env。`Expert[P]`（`expert.py`）是每個工具驅動的介面，`P` 是 `reset` 回傳的規劃：

| 方法                      | 回傳                                                                   |
| ------------------------- | ---------------------------------------------------------------------- |
| `reset(env_ids)`          | 從 env 的狀態規劃剛開始的回合，依環境回傳它們的規劃                    |
| `select_action()`         | 這一步的目標，當成 env 的動作：示範本身的目標，也就是這一步的標籤      |
| `pushed(intended_action)` | 送給伺服的目標：`intended_action`，或 policy 擾動時被推離的目標        |
| `plan_fields(plans)`      | 錄下的回合要從 `reset` 回傳的規劃裡取什麼，也就是 HDF5 的 `plan/` 欄位 |

`PlannedExpert` 和 `SegmentedExpert` 分別為兩種 policy 實作 `select_action` 和 `pushed`；`SegmentedExpert` 還要為每一段讀 env 的狀態（`observe`），而且不推動手臂。每個任務的 bridge 放它的 expert 和讀狀態的函式：

```
Expert[P]
├── PlannedExpert[P]
│   ├── ReachExpert                 reach_bridge.py
│   └── TrayExpert                  tray_bridge.py
└── SegmentedExpert[P, S]
    ├── StandExpert                 stand_bridge.py
    └── RackingExpert[P, R]         rack_bridge.py
        ├── RackExpert
        └── StandRackExpert
```

`rack_bridge.rack_expert(env, ...)` 依 env 的 `start_standing` 選 `RackExpert` 或 `StandRackExpert`，兩者都會拒絕另一種 env。`bridge.py` 放每個 bridge 共用的東西：物理引擎、手臂的關節位置、把目標轉成動作，以及一步結束了哪些回合。

## 工具怎麼驅動任務

`tools/record.py` 和驗收用的 run（`run_scripted.py`、`run_tray.py`、`run_stand.py`、`run_rack.py`）為 env 建一個 expert，每個任務都用同樣的方式推進：

```python
expert = scripted_expert(env, options)  # record.py; the runs build theirs
env.reset()
started = list(range(env.num_envs))
while ...:
    new_plans = expert.reset(started)  # plan the episodes that began
    intended = expert.select_action()  # the demonstration's goals
    taken = expert.pushed(intended)  # what the servos are sent
    _, _, terminated, truncated, _ = env.step(taken)
    started = episodes_ended(terminated, truncated)
```

`record.py` 的 `record_step` 就是這一步再加上 recorder 的部分：在實際執行的動作旁邊記下 `intended_actions`，並為剛開始的回合記下 `plan_fields(new_plans)`（[錄製](recording_zh_hant.md)）。`tools/dagger.py` 是例外：接手之前是訓練出來的 policy 在動，所以它透過 `tray_bridge` 的函式直接驅動 `TakeoverPolicy`，不經過 expert。

## 從哪裡開始讀

1. `trajectory.py`、`planning.py`，再來是 `kinematics.py`（`top_down`、`tilted`、`solve_tilted`）：姿勢怎麼解、移動怎麼排時間。
2. `grasp.py`、`moves.py`、`perturbation.py`、`policy.py`：規劃是用什麼組起來的。
3. `reach_policy.py` 配 `reach_bridge.py`，最短的 policy 和 expert，再加上 `expert.py`。
4. `tray_policy.py`（先 `reset`，再 `place`）配 `tray_bridge.py`，然後 `takeover.py`。
5. `stand_policy.py`，先讀 `episode` 再讀輔助函式，配 `stand_bridge.py`；最後 `rack_policy.py` 配 `rack_bridge.py`。

`feedforward.py` 和 `regrasp.py` 可以單獨讀。
