# 零點治具

[English](zero_pose_jig.md) | 繁體中文 · [SO follower](../README_zh_hant.md)

兩件列印的支架在扭力關閉時，把手臂撐在模擬的零點姿勢（每個關節都是 0），讓 `scripts/real/so_follower_home.py` 在這個姿勢設定各馬達的 homing offset，並把各關節的範圍置中在這個姿勢上。它取代用尺和水平儀目測擺姿勢，後者會隨扶手臂的人而變。同一組支架適用 SO-100 和 SO-101，不論是哪一種固定夾爪，或裝了相機 insert。

```
uv run assets/robots/so_follower/fetch_so_arm.py        # 包含檢查用的 SO-100
uv run assets/robots/so_follower/build_so_follower.py
uv run assets/robots/so_follower/build_zero_jig.py      # zero_jig_rear.stl、zero_jig_front.stl
uv run assets/robots/so_follower/check_zero_jig.py --render assets/robots/so_follower/media/zero_jig.jpg
```

![SO-100 在零點姿勢、放在兩件支架上，從右側和右前方看](../media/zero_jig.jpg)

![兩件支架單獨的樣子，以及在這裡建置的手臂、SO-101 原廠固定夾爪上，穿過各 pad 的剖面](../media/zero_jig_detail.jpg)

## 接觸哪裡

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

## 使用方式

1. 兩件都用 PLA，照擺放方向直立列印，不需要支撐材，也不需要組裝。
2. 底座和兩件支架放在同一個平面上。拿掉泡棉墊：前支架底下差 0.5 mm 的高度，前臂就會傾斜 0.2°。
3. 開始 `scripts/real/so_follower_home.py`（[`experiments/mahjong`](../../../../experiments/mahjong/README_zh_hant.md) 的 ReachSingle 步驟 4）。出現 "Hold the arm on the zero jig" 時：
   1. 把後支架往後推，直到底板碰到兩個凸耳，之後一隻手一直按住它；
   2. 另一隻手扶著手臂，轉動肩部，直到 `shoulder_lift` 馬達的前側大面剛好平貼 pad A；
   3. 讓手臂往前靠到 pad B 上；
   4. 扶著夾爪，把前支架放到手臂下方，再放下夾爪，讓細柱伸進固定夾爪的孔、前臂落在 pad C 上；
   5. 把夾爪、前臂和上臂分別輕壓到 pad D、C、B 上，確認每個 pad 和面之間都沒有透光、沒有接線壓在 pad 下、後支架仍然碰著凸耳、夾爪是閉合的，再按 Enter。
4. 把手臂抬起、拿走支架，繼續腳本的方向和限位檢查。

## 限制

- 還沒有列印，也還沒在實體手臂上試過。這裡的數字都是幾何計算。
- 除了細柱，依決定不考慮列印公差：pad 直接畫在面上。高度誤差每 0.1 mm 的代價：`shoulder_lift` 0.2°（pad B 離它的軸 29 mm）、`elbow_flex` 0.04°、`wrist_flex` 0.07°、`shoulder_pan` 0.25°（跨 pad A 的 23 mm），以及 `wrist_roll` 0.8°（跨細柱的 7 mm），這是最弱的一項。ReachSingle 步驟 15 的 `gripper_cam` 疊圖會把 `wrist_roll` 的誤差顯示成畫面傾斜。
- 模型沒有畫接線；接線若壓在 pad 下，會把面墊高。
