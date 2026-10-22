# Scripted policy

[English](scripted_policies.md) | 繁體中文 · [燈箱場景](../README_zh_hant.md)

## Scripted pick-and-place policy

`src/env/lightbox/newton/pick_place.py` 把牌以隨機位置和 yaw 放到墊子上，再用 scripted policy 把它夾起來放進托盤。policy 從模擬器讀取牌和托盤的姿勢，輸出六個伺服馬達的目標位置，順序是 `shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`、`gripper`。

1. 在關節空間移動到墊子上方的預備姿勢，同時張開 gripper。
2. 移到牌上方 4 cm，gripper 垂直朝下，夾爪在牌中心上方 5 mm 處橫跨牌 22 mm 的寬度，然後下降並閉合。
3. 抬起，並讀取牌在手中實際的位置。
4. 把牌帶到凹槽上方 2.5 cm，轉到讓牌的長邊和凹槽對齊，降到凹槽底面下方 1.5 mm，活動夾爪往手指凹槽張開約 7 mm，再退出。

IK 是在 solver 的 MuJoCo 模型上做 damped least squares。手臂的兩個限制影響了 script 的設計：

- 在牌的高度從上往下夾時，最遠只到離 `shoulder_pan` 軸 0.25 m，懸停越高越近，因為 `wrist_flex` 會碰到極限。所以牌只在墊子離該軸 0.24 m 以內的區域取樣，大約是墊子靠近手臂的一半。托盤離軸 8 到 12 cm，需要上臂往後仰，所以在它上方懸停的高度比較低。
- 在托盤上方時，腕部相機支架如果朝向底座，會撞到肩部外殼，所以 policy 會選讓它朝外的 gripper yaw。

手臂的伺服馬達是 LeRobot 以 P 16 驅動的 STS3215（見 `assets/robots/so_follower/README_zh_hant.md` 的「伺服馬達」）：只有比例控制，kp 18.2 N m/rad，所以會停在目標前方，差距是負載除以 kp，碰到接觸時也會退讓。每個 scripted policy 都先規劃想要的關節位置，再送出經 `ServoFeedforward`（`scene.py`）補償的目標，也就是加上模型的重力扭矩和反電動勢 damping 再除以 kp，實體手臂上也能這樣做。剩下的是摩擦（每個關節最多約 0.6 度）和接觸，放牌的動作是針對這兩者設計的：

- 托盤的手指凹槽在凹槽底面上方 4 mm 處有一道 ledge，所以指尖夾牌的位置必須高於這個高度。最初的寫法在牌中心夾取，指尖只在牌底上方 2.4 mm：夾爪會先落在 ledge 上，牌懸在底面上方 1.4 mm。之前偏硬的伺服馬達則是硬把它壓了下去。
- 放牌時瞄準底面下方 1.5 mm，不論摩擦讓伺服馬達停在哪一側，都會把牌壓到底面上。
- 夾爪只張開 3 mm 時，會拖動在凹槽間隙內轉動的牌，牌卡在兩個指尖之間，加上手臂柔軟會退讓，6 個 episode 中有 5 個把牌帶出托盤。張開 7 mm（gripper 目標 0.12 和 0.14 rad 都是 6 個全部成功，採用 0.13）時，指尖就能離開牌。超過約 0.15 rad，活動夾爪會碰到手指凹槽的後牆。

`--headless` 會跑 20 個 episode，托盤姿勢也從 `tray_randomization` 取樣，並確認成功率達 90 %：

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.pick_place --headless
```

用 seed 0（20 個 episode）和 1（50 個）時，在 `rect_5x3mm` 上 70 個全部放好；用 seed 2 時，在 `round_5mm`（`--tray round_5mm`）上 20 個全部放好，每個 episode 的模擬時間是 7.3 到 9.2 秒。牌最後沿凹槽方向離中心 1.9 mm 以內、橫向 2.9 mm 以內：活動夾爪張開時，牌會跟著它往側邊移，3 mm 的間隙吸收了這段位移。viewer 模式會在 `scene.usda` 預設的托盤位置上重複播放 episode。

## 把牌立起來

`scene_stand.usda` 拿掉了托盤；它 layer 的 `customLayerData["tile_stand"]` 記錄了任務：把牌以短邊立起來，字樣正立並面向手臂，位置在墊子中線上、離 `shoulder_pan` 軸 21 cm，比墊子中心近 2.2 cm。`src/env/lightbox/newton/stand_tile.py` 和 pick-and-place 一樣，把牌牌面朝上以隨機位置和 yaw 放到墊子可觸及的區域，再用 scripted policy 把它立起來。`tile_standing()` 判定牌已立起的條件是：字樣的上方向和垂直方向相差 10 度以內，牌面朝向 `shoulder_pan` 軸的偏差在 20 度以內，中心離目標 2 cm 以內、離立起時的高度 2 mm 以內。

1. 從上往下橫跨牌的寬度夾取，夾取點從中心往字樣頂端偏 7 mm，夾爪沿牌的 +x 方向閉合，讓 gripper 裝相機支架的那一側最後朝上。
2. 平拿著牌，以手臂能到達的高度（最高到墊子上方 9 cm）移動，在目標處放下，字樣頂端朝離開手臂的方向。
3. 以靠近手臂的底邊為支點（這條邊一直貼在墊子上）把牌翻起來，直到它往遠離手臂的方向傾斜 20 度。如果牌在夾爪裡轉動、傾斜超過 24 度，就再把差的角度翻過去。
4. 慢慢把夾爪張開約 3 mm，讓 gripper 往側邊離開牌 5 mm，然後等待；牌會搖回去以短邊立住。上升，轉到零點姿勢，再回到初始姿勢。

為什麼這樣做：

- 手指保持水平時，手臂無法靠近墊子 10 cm 以內：`wrist_flex` 會碰到極限。在目標位置，翻牌最多只能解到傾斜 20 度；而以短邊立著的牌要超過約 30 度才會倒，所以 20 度時放手，它會搖回直立。
- 夾爪只在尖端附近夾住牌。在空中翻轉時，牌往下滑了約 7 mm 脫出夾爪，有時還會掉落；在墊子上翻起時，牌的重量則落在它的邊上。
- 平放時，牌比它立起來的位置往外多伸 3 cm。在墊子中心，這會超出手臂由上往下的觸及範圍，所以目標比中心近手臂 2.2 cm。
- 只有五個關節，gripper 的軸線一直在手臂的平面內，而這個平面在 `shoulder_pan` 軸側邊 1.8 cm 處，所以只能瞄準字樣的上方向；牌面朝向則由這個平面決定，和手臂方向相差幾度以內。
- 放開牌時，`elbow_flex` 接近 85 度的極限。從那裡往手臂方向退出會超過極限；停在極限時，20 回合中有 5 回合夾爪把牌撞倒，所以 gripper 只往上離開牌。從那裡直接轉到預備姿勢，手指會往下掃過立著的牌；轉向零點姿勢時，手指則是往外、往上越過它。

當牌的 +x 朝回手臂時，手腕的 roll 不夠大，無法用那種方式夾取。這時 policy 會從另一個方向夾起牌，依序嘗試轉 90、-90、135、-135、45 或 -45 度，取第一個能讓夾取進入觸及範圍的角度，把牌放回去後再重新夾取。夾取狀態會在抬起後、放平後和翻起後各檢查一次；如果發現牌脫出夾爪，就在它所在的位置重新夾起。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.stand_tile --headless
```

用 seed 0（20 個 episode）和 1（50 個）時，70 個全部成功立起，牌面朝向和手臂的偏差在 7.7 度以內，中心離目標在 5.2 mm 以內，中位數分別是 3.7 和 3.2 mm；有 12 個 episode 需要先轉向。換成 STS3215 伺服馬達並加上 `ServoFeedforward` 之後，script 不需要修改。每個 episode 都建立自己的模擬，所以同一個 seed 會重現相同結果。

## 兩張牌的手牌

`scene_hand.usda` 是 `scene_stand.usda` 再加上一張青發（`assets/objects/mahjong/tiles/dragon_green.usda`），位於 `/Scene/Mahjong2`。它的 `customLayerData["tile_hand"]` 記錄了任務：把兩張牌以立牌目標為中心立成一排，就像手牌一樣，字樣正立並面向手臂，從手臂的左邊起依 `order` 排列：紅中、青發。`src/env/lightbox/newton/hand.py` 裡的 `tiles_in_hand()` 判定這一排成立的條件是：兩張牌都如上述立起，兩張牌側面之間的間隙最多 3 mm，兩者中心在朝手臂方向上最多相差 4 mm，牌面朝向彼此相差最多 10 度，而且這一排的中心離目標在 2 cm 以內。

每個 episode 都把兩張牌牌面朝上隨機放下，彼此至少相距 4.5 cm，並且在這一排周圍 12 cm 深、14 cm 寬的範圍之外：張開的夾爪會往側邊伸出約 4 cm，在離這一排更近的地方夾牌，曾經撞倒已經立好的牌。

1. 和單張牌的任務一樣，把青發立在這一排的右半邊。
2. 回到這一排上方的預備姿勢，再把紅中立在青發實際位置左側 15 mm 處。夾爪夾住的是牌朝向相鄰牌的兩側，所以無法直接放到緊貼著它的位置；放手後 gripper 會往固定夾爪那一側（也就是左邊）移開。
3. 閉合夾爪，用固定夾爪的外側面在墊子上方 6 mm 處把紅中往右推，讓它滑動而不是翻倒，直到它停在青發左側 0.5 mm、和青發對齊。

在兩張牌之間以及推之前，手臂都以關節空間移動回到預備姿勢。如果直接移過去，gripper 轉回朝下時會掃得很低，把平放的牌推走。直角座標移動也會拒絕超過 0.3 rad 的 IK 步長（這表示 IK 跳到了手臂的另一個解），較小的步長則限制在每個控制步 0.1 rad。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.hand --headless
```

用 seed 0 時 20 個 episode 全部組好手牌，用 seed 1 時 30 個成功 28 個。在這 48 個成功的 episode 裡，間隙為 1.1 到 2.5 mm，中心在朝手臂方向上最多相差 3.2 mm，牌面朝向彼此相差 1.5 度以內。兩次失敗分別是：青發從夾爪掉出，落下時半倒，重新夾起時的姿勢手臂無法搬運；以及紅中在轉向後倒下。

## 放進牌架的手牌

`scene_rack.usda` 是 `scene_hand.usda` 再加上位於 `/Scene/Rack` 的牌架。它的 `customLayerData["tile_rack"]` 記錄了任務：兩張牌都放進牌架的凹槽，字樣面向手臂，從手臂的左邊起依 `order` 排列，先紅中再青發，第一張靠著端擋，下一張靠著第一張。`src/env/lightbox/newton/rack.py` 裡的 `tiles_in_rack()` 判定一張牌到位的條件是：傾斜角和底面的 10 度相差 4 度以內，牌面和牌架正對的偏差最多 10 度，中心離靠在底面上的高度在 1.5 mm 以內，而且牌底在兩面牆之間；判定這一排成立的條件是：以牌的中心量測，端擋和每張牌與下一張的距離都最多 2 mm。牌的放法和兩張牌的手牌相同。

依 `order` 對每張牌：

1. 和單張牌的任務一樣，在立牌目標處把它立起來。如果手臂回到預備姿勢時它已經倒了，就再立一次。
2. 從上往下夾住牌正面和背面的頂部 7 mm，固定夾爪在字樣前方 1 mm，抬起後轉到和牌架正對。
3. 把牌直立放進凹槽，位置在它的定位點右側 4 mm、底面上方 1 mm，然後以 1 cm/s 往左滑，直到碰到端擋或前一張牌（以牌的姿勢判斷）。
4. 慢慢張開夾爪；在牌後方的活動夾爪往後退，牌跟著它往後倒到底面上。上升並回到預備姿勢。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.rack --headless
```

用 seed 0 時 20 個 episode 全部組好手牌，用 seed 1 時 30 個也全部成功，花費 40 到 62 個模擬秒。在全部 50 個 episode 裡，間隙為 0.1 到 0.4 mm，牌面和正對方向相差 0.2 度以內，傾斜角和底面相差 0.2 度以內；每張牌往後倒時都會滑到後牆上靠著。有一個 episode 的紅中在立起後倒下，又被重新立起。

## 從多張牌中挑選

`scene_pick.usda` 和 `scene_sequence.usda` 是牌架任務的變形，墊子上的牌比要放進牌架的多：牌架，以及 `/Scene/Tiles` 底下來自 `assets/objects/mahjong/tiles` 的一萬、二萬、三萬、二筒和二索。干擾牌和目標牌有相同的花色或點數，所以要分辨它們必須兩者都讀。它們的 `customLayerData["tile_pick"]` 和 `["tile_sequence"]` 是 `tile_rack` 再加上 `tiles`（墊子上的每一張牌），而 `order` 只列出要放進牌架的牌，從手臂的左邊起：

| 場景                  | `order`          | 留在墊子上             |
| --------------------- | ---------------- | ---------------------- |
| `scene_pick.usda`     | 二萬             | 一萬、三萬、二筒、二索 |
| `scene_sequence.usda` | 一萬、二萬、三萬 | 二筒、二索             |

用 `python -m env.lightbox.newton.rack --task pick` 或 `--task sequence` 執行。每個 episode 都像兩張牌的手牌那樣放下全部五張牌，彼此至少相距 4.5 cm，並避開立牌目標；scripted policy 和牌架任務的相同，只是只交給它 `order` 裡的牌，因為它讀的是模擬器的姿勢，而不是字樣。當 `order` 裡的牌都滿足 `tiles_in_rack()`，而且沒有其他牌的中心停在凹槽上方時，episode 才算成功。

```
docker run --rm --cpus 2 --memory 4g -v "$PWD:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache -e PYTHONPATH=/workspace/src -w /workspace \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m env.lightbox.newton.rack --task sequence --headless
```

| 任務       | Seed 0（20） | Seed 1（30） | 模擬時間   | 間隙          |
| ---------- | ------------ | ------------ | ---------- | ------------- |
| `pick`     | 19           | 30           | 21 到 29 s | 0.2 到 0.3 mm |
| `sequence` | 18           | 28           | 60 到 83 s | 0.0 到 0.7 mm |

留在墊子上的牌沒有一張被撞進牌架。四次失敗全都出在立牌，而不是其他牌造成的：

- 有三次，立好牌後退出時 gripper 還留在牌上，回到預備姿勢的移動就把牌拖倒了：兩個任務在 seed 0 的第 6 個 episode 裡，二萬都是牌面朝下倒下，立牌動作無法再把它夾起；`sequence` 在 seed 0 第 15 個和 seed 1 第 9 個 episode 裡，牌則被抬到觸及範圍之外。
- 有一次，在 `sequence` seed 1 的第 24 個 episode，從第三張牌退出時手臂往後擺，gripper 移動 4 cm 的同時 `shoulder_lift` 從 19 度轉到 -100 度，手指把已經在第二格的二萬往前撞到前緣上。手腕在極限時，退出動作只固定夾爪的軸線，pitch 是自由的；在牌架任務裡，立牌時第二格從來不會有牌。
