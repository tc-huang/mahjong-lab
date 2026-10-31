# 台灣麻將 144 張資產

[English](README.md) | 繁體中文

最終規格、設計考量與驗證界線見 [最終版本設計紀錄](DESIGN.md)。

尺寸為高 29 × 寬 22 × 厚 17 mm，採使用者指定的 29 號尺寸。白色牌面層厚 5 mm，綠色背層厚 12 mm，外緣圓角半徑 1 mm。全部字樣與圖案具有真正的凹刻網格，最深 0.25 mm，槽口圓滑過渡寬 0.10 mm；窄小筆畫尖端可能較淺。這些凹刻參數為設計值，非實物量測。

整副共 144 張：萬、筒、索各 1 至 9，東南西北、中發白，合計 34 種基本牌各 4 張；梅蘭竹菊、春夏秋冬各 1 張。提供 42 種可獨立載入的牌面資產與一份完整 144 個剛體的排列場景。

42 種牌面皆直接從使用者指定的 Cangjie6 照片擷取字形與圖案，清理底色、雜點與微小反光缺口，並校正牌面比例，不再以通用字型代替。包含四瓣筒子、白孔節狀索子、紅鳥一索、黑框白板與紅綠花牌；五萬寫作「伍萬」，花牌編號為 1 梅、2 蘭、3 菊、4 竹。輪廓保留原照特徵，精細程度仍受照片解析度限制。

白色牌面 roughness 約 0.16，字漆約 0.34，皆為非金屬：依擁有者對實物的觀察，反光的是白色牌面，凹槽裡的字漆有光澤但不會被反光蓋掉顏色。顏色貼圖不烘入照片的固定白色反光，凹陷由實際幾何形成，不使用 normal 或 bump 假造深度。粗糙度是外觀設計值，非實物量測。USD 使用 raw 單通道粗糙度貼圖，Blender 使用 Non-Color，Viser 使用 glTF 綠色通道；三者皆有對應材質。接近外緣的圖案會等比微縮，讓凹槽完整落在平坦牌面內，色彩與粗糙度的 UV 同步縮放。

來源：[OpenUSD 材質規格](https://openusd.org/dev/spec_usdpreviewsurface.html)、[glTF 2.0 規格](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)，可靠度第 1 級，官方規格；限制：相同參數不保證各渲染器呈現完全相同的光澤。

背面採使用者選定的 G 色 sRGB `#6A8F50`，由前版 `#59833C` 的 sRGB 通道混入 10% 白色得到。這是數位色彩調整，不是實物顏料配方。牌面為白色 `#F3F3F1`，字漆綠色維持 `#354F30`。USD / Blender shader 使用轉換後的 linear RGB。色碼是未經校色的近似設計值，並非業界統一色碼。所有正式色彩定義集中於 `scripts/mahjong/mahjong_config.py`。

來源：[維基百科麻雀牌尺寸表](https://zh.wikipedia.org/zh-tw/麻雀牌)，可靠度第 3 級，百科彙整；限制：不同製造商的號數與尺寸可能不同，本資產固定採 29 × 22 × 17 mm。

來源：[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)，可靠度第 1 級，作者 Cangjie6 的作品與授權標示；限制：僅代表照片中的這副牌，並非所有台灣麻將的統一樣式。改作牌面遵循 CC BY-SA 4.0，詳見 [藝術資產出處與授權](ARTWORK_NOTICE.md)。

來源：[ETMall 商品照片](https://media.etmall.com.tw/nximg/00100005242/100005242942/100005242942-3_xxl.jpg?t=22284932449)，可靠度第 2 級，廠商圖片；限制：照明與白平衡未知，不代表精確實物色碼，未散布該商品照片。

## 檔案

- `mahjong_144.usda`：完整 144 張，每張為獨立剛體，18 欄 × 8 列排列。
- `mahjong_42.usda`：42 種牌面各一張的展示場景。
- `mahjong_42.blend`：42 種牌面展示模型，透過相對路徑連結 `blender_tiles/` 網格庫。
- `tiles/*.usda`：42 種可單獨使用的麻將，各自引用對應的凹刻網格。
- `recessed/*.usdc`、`blender_tiles/*.blend`：42 種凹刻幾何與材質，Blender 貼圖已內嵌，個別網格可另行載入編輯。
- `tile_base.usdc`：正式 USD 引用的共用材質與碰撞基礎，不能刪除。
- `recess_geometry.json`：各牌凹刻參數、網格統計與圖案縮放紀錄。
- `source/`：原始參考照片的無損分段與來源聲明，供離線重建。
- `test_fixtures/`：四張核准字形的遮罩，供回歸測試。
- `build_environment.json`：本次成功重建時的工具與套件版本。
- `manifest.json`：牌面 ID、中文名稱、張數、資產路徑與貼圖 SHA-256。
- `preview_all.jpg`：42 種牌面的 Blender 概覽。
- `faces_extracted.jpg`：完整 42 種擷取後牌面，無展示燈光干擾。
- `gloss_preview.jpg`：Blender Cycles CPU 的四張材質近照，顯示字漆光澤。
- `red_zhong.usdc`：供 Isaac Lab / Isaac Sim 載入的二進位 USD。
- `red_zhong.usda`：相同內容的文字 USD，方便檢查。
- `textures/*.png`：42 種牌面貼圖，加上相容舊路徑的 `red_zhong.png`。搬移資產時須保留整個資料夾結構。
- `roughness/*.png`：42 種字漆粗糙度貼圖與 `red_zhong.png` 相容路徑。
- `ink_masks/*.png`：字漆遮罩，供重建、材質調整與驗證使用。
- `red_zhong.blend`：紅中 Blender 場景，連結 `blender_tiles/dragon_red.blend`。搬移時須保留整個資產目錄。
- `preview.png`：Blender Workbench 外觀預覽，並非 Isaac Sim 的材質渲染結果。
- `metadata.json`：尺寸、暫定物理參數與網格資訊。

## 座標與物理設定

USD 使用公尺，`metersPerUnit = 1`，Z 軸朝上。模型原點位於幾何中心，X 寬 0.022 m、Y 高 0.029 m、Z 厚 0.017 m，牌面朝 +Z，字頂朝 +Y。放平於 z=0 平面時，中心高度為 0.0085 m。

`/Mahjong` 是單一動態剛體。`Visual` 是連續封閉的凹刻網格，白綠分界僅改變材質；`Collision` 是獨立的 96 頂點圓角凸網格，設定 `convexHull`，不顯示於渲染。低面數碰撞曲面會略微近似可見曲面，也不包含字槽細節，因此不能精確模擬微小探針伸入字槽的接觸。

質量 20 g，是實物秤重的量測值。靜摩擦係數 0.5、動摩擦係數 0.4、恢復係數 0 則是暫定值，不是實物量測值，v1 的場景也沒有用它們；見[模擬器裡的摩擦](#模擬器裡的摩擦)。重心與慣性由模擬器依碰撞形狀與總質量計算，相當於均勻密度假設。PhysX contact offset 設為 0.2 mm，rest offset 為 0；實際抓取與堆疊仍需在目標模擬器中驗證。

## 模擬器裡的摩擦

兩個形狀接觸時，Newton 的 MuJoCo 求解器取 MuJoCo `priority` 較高那一方的摩擦，priority 相同時取兩者中較大的；PhysX 則把兩個材質平均，除非材質指定了其他的合併方式。資產本身帶的值如下：

| 形狀           | 靜摩擦 / 動摩擦 | 由誰設定                                                                                                                                                                             |
| -------------- | --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 牌             | 0.5 / 0.4       | 這副牌，暫定值                                                                                                                                                                       |
| 夾爪與腕部支架 | 0.25 / 0.2      | `assets/robots/so_follower/build_so_follower.py` 的 `JAW_FRICTION`，取自已發表的乾 PLA 摩擦係數；見[夾爪摩擦](../../robots/so_follower/docs/physical_model_zh_hant.md#夾爪摩擦)      |
| 托盤與牌架     | 0.25 / 0.2      | `scripts/lightbox/build_trays.py` 的 `PLA_FRICTION`，由 `bind_pla_physics` 綁定，並和夾爪一樣設 MuJoCo `priority` 1 與 PhysX 的 `min` 合併方式；少了這兩項，牌自己較大的摩擦就會勝出 |
| 泡棉墊與燈箱   | 無              | 模擬器的預設值                                                                                                                                                                       |

v1 的場景把這些全部拿掉：`scripts/mahjong/scene/` 寫出手臂、牌和托盤時都不帶它們的材質，因為沒有一個是量測值，所以那裡的每個接觸都用模擬器的預設值，PhysX 是 0.5，Newton 的 MuJoCo-Warp 是 μ = 1.0（`src/mahjong_lab/docs/design_zh_hant.md` 的「牌和夾爪的摩擦」）。兩者不一致，也都沒有依據。最先要量的是泡棉墊，用 [experiments/todo/friction](../../../experiments/todo/friction/README_zh_hant.md) 斜面測試的組合 B，不需要列印道具。

## Isaac Lab 載入

在已啟動 Isaac Sim 的 Isaac Lab 程式中使用：

```python
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg

tile_cfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Mahjong",
    spawn=sim_utils.UsdFileCfg(usd_path="/absolute/path/to/assets/objects/mahjong/red_zhong.usdc"),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0085)),
)
```

將 `tile_cfg` 加入你的 scene configuration。資產已包含剛體、碰撞與材質，不需要再加 box collider 或設定毫米縮放。

可將 `usd_path` 改成 `tiles/characters_1.usda` 等路徑切換牌面。`mahjong_144.usda` 是包含多個剛體的場景，不能當成單一 `RigidObject`；應引用到 USD stage 後，以 scene configuration 或 rigid object collection 管理各牌。

來源：[Isaac Lab 2.2 剛體教學](https://isaac-sim.github.io/IsaacLab/v2.2.0/source/tutorials/01_assets/run_rigid_object.html)，可靠度第 1 級，官方文件；限制：本機未進行 Isaac Sim 執行期驗證。

## Docker Newton CPU 預覽

重用本專案的 `mahjong-newton-cpu` 映像（`docker/Dockerfile`）：

```sh
scripts/mahjong/view_tiles.sh
```

開啟 <http://localhost:8080>。右側「特寫」可選擇任一牌面；拖曳旋轉、滾輪縮放。以 Newton XPBD 在 CPU 模擬 2 秒落地後停格，供細看外觀，服務啟動 15 分鐘後自動結束。最多 2 CPU / 4 GB RAM，專案唯讀掛載。提前停止可用 `docker stop mahjong-tile-view`。

這個 viewer（`src/mahjong_lab/scripts/tile_viewer.py`）另提供 `--layout single|catalog|full` 與 `--headless`。這是映像內直接執行 Newton，不需要 Isaac Sim Kit，並非 Isaac Lab task 訓練。Viser 貼圖材質顯式設為非金屬、白色乘色，並依色彩貼圖像素雜湊對應各牌粗糙度貼圖，補上目前 Newton 貼圖匯入路徑未傳遞的粗糙度。使用既有 Viser 的 studio 環境反射；可轉動視角查看光澤。

已於既有 Docker 環境驗證全部 144 個剛體落地，中心高度約 0.008472 m，與預期 0.0085 m 相差約 0.03 mm。此環境使用 Python 3.12.14 與映像自己的套件，模擬結果僅適用於這份既有 Newton 映像；尚未驗證抓取與堆疊。

## 重建與檢查

使用既有隔離 Python 3.13 環境，套件版本記錄於 `scripts/mahjong/requirements-mahjong.txt`，
另需既有 Blender 5.2.0、含 OpenUSD `pxr` 的 Python 與 zstd 1.5.7。
入口不會下載素材、安裝套件、啟動 Docker 服務或修改系統環境。
本次使用 `main/.venv` 的 Python 3.13.13（當時根專案仍是 3.13，之後已改為 3.12）與 Blender 內建 Python。

在 `mahjong/` 執行以下入口。正式輸出預設為 `assets/objects/mahjong`，會重建其中同名產生檔案；
用 `--output /absolute/path/to/empty-output` 可在獨立空目錄驗證，不影響正式資產。
完整流程約 2～5 分鐘，Blender 限定 2 CPU。執行前依環境的 Confirmation Gate 確認。

```sh
python scripts/mahjong/rebuild_mahjong.py \
  --blender /opt/homebrew/bin/blender \
  --usd-python /Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13
```

上例工具路徑是本次 macOS 環境，其他系統請傳入已安裝的對應執行檔路徑。
重建結果不保證 Blender／USD 二進位逐位元相同，因為其內部識別資料可能改變；
驗證目標是相同貼圖內容、幾何、色彩、尺寸、碰撞與牌數。

入口依序執行：

1. `extract_mahjong_faces.py`：串接 `source/` 原照分段並驗證 SHA-256，重建 42 種貼圖與遮罩。
2. `prepare_mahjong_recess.py`：以 OpenCV、Shapely 建立凹刻網格，暫存至本次專用臨時目錄。
3. `build_mahjong_set.py`：產生全套 USD、Blender 相對路徑網格庫與展示場景。共用邏輯為 `build_mahjong.py`、`mahjong_recess_mesh.py`、`mahjong_config.py`。
4. `render_mahjong_gloss.py`：以 2 CPU、24 samples 產生字漆光澤特寫。
5. 四支 `check_mahjong*.py`：驗證貼圖、字形、USD、材質、凹刻、碰撞與 144 張配置，成功後記錄環境版本。

重建入口結束時會自動清理本次凹刻暫存網格，不把 10 MB 中間資料留在正式資產內。
獨立執行 `prepare_mahjong_recess.py` 時，預設快取在已忽略的 `build/mahjong/recess_meshes`。
較大的 Blender 庫用 zstd 無損壓縮，維持 repository 單檔 1 MiB 限制。
`preview.png` 與 `preview_all.jpg` 是 Workbench 圖，材質光澤請看 `gloss_preview.jpg`。

全套凹刻流程固定使用本次 29 × 22 × 17 mm。若改尺寸，必須連同 `scripts/mahjong/mahjong_config.py` 的常數，同步修改凹刻域、UV 與驗證程式，不能只改那些常數。

`check_mahjong.py`、`check_mahjong_set.py`、`check_mahjong_recess.py` 使用具備 `pxr` 的 Python。
`check_mahjong_textures.py` 使用 Pillow、NumPy，保留四張核准輪廓的 IoU 測試。
四支檢查程式都可用 `--output` 指定待測資產目錄。

`check_mahjong_rebuild.py` 不在入口流程內。重建到獨立目錄後，用它比對兩次建置，通常是拿正式資產當基準；
比對不受 USD 內部識別資料影響：每種牌面的貼圖、粗糙度與字漆遮罩位元組，以及顯示與碰撞網格的頂點、面、法線、UV 與材質分區。
背面顏色刻意不比，由 `check_mahjong_set.py` 檢查。同樣需要具備 `pxr` 的 Python：

```sh
/Applications/Blender.app/Contents/Resources/5.2/python/bin/python3.13 \
  scripts/mahjong/check_mahjong_rebuild.py \
  --reference assets/objects/mahjong --rebuilt /absolute/path/to/empty-output
```

### 離線重建來源：`source/`

`Mahjong_eg_TW.jpg.part-a`、`part-b`、`part-c` 是同一張原始 JPEG 的依序分段，
沒有重新編碼或改動影像。分段是為了符合 repository 單檔 1 MiB 上限。
`scripts/mahjong/extract_mahjong_faces.py` 會在記憶體中串接 a、b、c，檢查完整 SHA-256 後使用，不需要網路或 `/private/tmp` 檔案。

原檔：2811 × 2109 pixels，SHA-256：
`135ffd0c91bb5ccae3ad12da583d361854c8fd1e68827d72d1337b5302d2ffd8`。

作者 Cangjie6，2020-12-20，[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)，
授權 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。分段保留原始內容，
模型中的字形擷取、色彩與凹刻修改另見 [藝術資產授權](ARTWORK_NOTICE.md)。

### 已核准字形的回歸測試資料：`test_fixtures/`

四張灰階 PNG 保留原先核准的中、發、伍萬、東試作圖的 alpha 遮罩。
沒有重畫輪廓；正式測試會縮放至 512 × 512，檢查與重建字形的 IoU 大於 0.95。
舊版彩圖與比較圖可清理，這四張遮罩仍是驗證所需的輸入。

藝術改作自 Cangjie6 的 Mahjong_eg_TW.jpg，2020-12-20，CC BY-SA 4.0。
改作包括透視校正、輪廓擷取與去除小雜點，此處另取 alpha 通道供測試。
完整來源、授權連結與聲明見 [ARTWORK_NOTICE.md](ARTWORK_NOTICE.md)。

## 已清理的試作

已退役的配色比較、早期字型試作、兩張凹刻試作、舊字型與其專用程式不屬於正式重建流程。
清理前先保留原照、核准輪廓、正式建模邏輯及授權，再用空目錄重建驗證。
保留的 `blender_tiles/`、`recessed/`、`tiles/`、`tile_base.usdc` 和貼圖是成品的引用依賴，不是可隨意刪除的快取。

牌身基礎幾何與非藝術程式邏輯沿用 repository 的 Apache-2.0；原始照片與衍生的凹刻字形網格、貼圖、測試遮罩與預覽中的藝術內容依 CC BY-SA 4.0 散布，詳見 `ARTWORK_NOTICE.md`。退役字型及 OFL 通知一同移入備份，正式流程不再依賴字型。未變更 repository 根目錄的授權。
