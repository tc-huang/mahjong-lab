# AR 預覽（v0，實驗中）

> [!NOTE]
> 原本是 [實機紀錄](../../experiments/mahjong/real_robot_zh_hant.md) 的 4.3 節，2026-10-23 因為只能用 v0 的工具做而移到這裡，除了指回實機紀錄的連結，內容沒有改。文中的路徑是 v0 當時的位置，以 `mahjong/` 為起點；要照著做，先 checkout `c1f021e`（最後一個 v0 還在原位的 commit），再從 `mahjong/` 執行。

在 iPhone 或 iPad 上用 AR Quick Look，把模擬的回合以 1:1 疊在真實燈箱裡播放，實體手臂動之前先看手臂會掃過哪裡、會不會撞到 C920 支架、燈箱牆面或線材。AR 對位只有 cm 等級，適合看碰撞和空間，不適合擺牌或對齊相機；那兩件事用 [4.2 相機對照](../../experiments/mahjong/real_robot_zh_hant.md#42-相機對照)。

2026-10-02 用 RackOne 的一個 Newton 回合（seed 0，成功，25 秒，30 fps）做成兩個 USDZ，macOS 的 `usdchecker --arkit` 都通過；在 iPhone 上的效果還沒試：

| 檔案                  | 內容                                             | 大小   |
| --------------------- | ------------------------------------------------ | ------ |
| `rack_one_full.usdz`  | 整個燈箱場景，不含桌子、地板、燈光與相機         | 7.3 MB |
| `rack_one_ghost.usdz` | 只有手臂、牌和牌架，材質半透明，疊在真實燈箱裡看 | 7.2 MB |

- 場景是 Z 軸朝上、以 m 為單位；USDZ 改成 Y 軸朝上、以 cm 為單位，也就是 USDZ 沒讀這兩項設定時的預設值，並下移 60 cm，讓燈箱底板而不是底下的桌子落在 AR 偵測到的平面上。
- 位置要用手勢拖，以手臂底座對齊實體底座。AR Quick Look 能把模型錨定在一張實體圖片上，但這是 Apple 的 `preliminary` 擴充，沒有完整的公開規格，還沒試過。
- 只能用 Newton 錄的回合：`record.py` 目前只錄牌架類的 task（`rack --task` 的四個）。Isaac Lab 的 HDF5 和訓練出來的 policy 的 rollout 還不能轉。

**相關檔案**

- `src/env/lightbox/newton/record.py`：跑 scripted policy，把每個剛體每幀的位姿存成 `.npz`。
- `scripts/replay/build_replay_stage.py`：把 `.npz` 打包成帶動畫的 USD。
- `scripts/replay/replay_to_usdz.py`：把上面的 USD 轉成 AR Quick Look 用的 USDZ；`--ghost` 只留手臂、牌和牌架。依 PEP 723 標頭用 `uv run` 執行。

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
   uv run scripts/replay/build_replay_stage.py --out outputs/ar/bundle \
     outputs/ar/rec/rack_one_seed0_ep0.npz
   uv run scripts/replay/replay_to_usdz.py outputs/ar/bundle/replay/replay.usdc \
     --out outputs/ar/rack_one_ghost.usdz --ghost
   usdchecker --arkit outputs/ar/rack_one_ghost.usdz
   ```

3. 把 USDZ AirDrop 到 iPhone 或 iPad，點開後切到「AR」，放到燈箱底板上。
