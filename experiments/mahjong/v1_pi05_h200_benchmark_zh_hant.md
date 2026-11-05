# v1 pi0.5：H200 與 RTX PRO 6000 的 tray 訓練吞吐量與成本（2026-11-04）

## 結論

在本次 Vast.ai community 單卡 H200 NVL 的報價與設定下，**H200 batch 16 為 21.62 samples/s，對照既有 PRO 6000 batch 12 的 13.52 samples/s，快約 60%；每個 sample 的穩態運算費便宜約 13.2%**。H200 每美元可處理約 40,172 samples，PRO 6000 約 34,858。

這是訓練吞吐量 benchmark，沒有跑完整 30K、存 checkpoint、上傳模型或做 rollout。未達規劃時「省 20% 才優先切換」的門檻；也不能據此保證相同收斂品質，或把啟動、編譯與傳輸都算進去後，短任務仍較便宜。依使用者最後指示，正式比較只採用 compiled batch 16，不做 2 的次方與非 2 的次方 batch 的速度比較。

## 工作量與設定

- 資料集：`tc-huang-mahjong/mahjong_v1_tray07_twos_ovphysx_detour_vary_off5`，revision `29ba55cd1c174e7422bef6a7533a5771e6fdad00`，208,317 frames、1,000 episodes。
- 起點：`lerobot/pi05_base`，revision `22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0`。
- 專案程式碼：`620ddf54fcbb4e69c80f7a56593eb8b3e1bb1af1`；LeRobot 釘選 `38b975c5bca0db0ce11a65705419cca001c6dafa`。臨時 benchmark 的實際執行原碼另存，不宣稱已包含在該 commit。
- `front_cam` 分切為 `front_cam`、`front_cam_right`，加上 `gripper_cam`，共三張影像。`SPLIT_STRETCH=0`、`SPLIT_FIT_GRIPPER=0`、`GLOBAL_QUANTILES=0`、`RELATIVE_ACTIONS=0`。
- 全部 4,143,404,816 個參數可訓練，SigLIP 解凍；gradient checkpointing 關閉。
- 單卡、單 process，batch 16，gradient accumulation 1，不使用 DDP 或 FSDP。
- `torch.compile=true`、`mode=default`；fused AdamW；float32 權重加 bf16 autocast。runtime 有檢查 fused、bf16、compile、可訓練參數數目及凍結設定。
- PyTorch `2.11.0+cu128`，PyTorch CUDA runtime 12.8，Python 3.12，符合專案 `>=3.12,<3.13`。
- AdamW：lr `2.5e-5`、betas `[0.9, 0.95]`、eps `1e-8`、weight decay `0.01`、gradient clipping `1.0`。scheduler warmup 1,000、decay 30,000、decay lr `2.5e-6`，seed 1,000。
- DataLoader workers 4，`OMP_NUM_THREADS=4`。使用真實影片載入、解碼與前處理，不用假 tensor 代替資料。
- trainer 的 `steps=30000` 只用來保留原本的訓練與排程語意；控制器在完成 benchmark 後提早結束，並明確停用 checkpoint、Hub push、Trackio 與 eval。量測暖身 100 steps 與學習率 warmup 1,000 steps 是不同設定。

完整參數見 [train_args.json](benchmarks/h200_20261104/train_args.json)，實際 optimizer 與軟體版本見 [runtime.json](benchmarks/h200_20261104/runtime.json)。

## 主機、報價與執行成本

Vast.ai community，巴西 machine `66663`，instance `59072601`。實機為單張 **NVIDIA H200 NVL，143,771 MiB VRAM**，功率上限 420 W，driver `590.48.01`。CPU 為 AMD EPYC 9334，容器可見 16 核，實際配額約 15.4 核；主記憶體約 504 GiB。此為單卡測試，不需要卡間 NVLink。

GPU 標價 US$1.869185/h，加 220 GB 磁碟約 US$0.068311/h，整台合計 **US$1.9374957/h**；上下行各 US$0.00065104/GB，另計。這是 2026-11-04 的快照，不能當成之後仍有貨或同價的承諾，見 [pricing_snapshot.json](benchmarks/h200_20261104/pricing_snapshot.json)。

整次租用約 **32 分鐘，帳面餘額減少 US$1.0752，最後查到 US$0.5702**，在 US$1.30／35 分鐘上限內。這筆費用包含最初過大的程式封裝上傳中止、縮小封裝、容器 setup、固定版本下載、eager 容量探測，以及調整測試範圍時的重啟，不是單次 compiled batch 16 的啟動費用。

使用者明確同意將必要程式碼與 7 個 tokenizer 快取檔案（含 README、授權 notice）送至該 community 主機。未傳送 HF／GitHub credentials；base 與資料集匿名下載，tokenizer 從本機既有快取複製。此紀錄不收錄 tokenizer 本體，只保留 [檔案雜湊](benchmarks/h200_20261104/tokenizer_manifest.json)。

實測完成後已刪機，API 確認剩餘 instance 為 0。帳務最後檢查是 **2026-11-04 15:54:13 台灣時間**，帳務仍可能延遲入帳，見 [account_after.json](benchmarks/h200_20261104/account_after.json)。

## 測試過程

先關閉模型 compile，其他精度與訓練條件保持一致，對每個候選跑完整 forward、backward、gradient clipping 與 optimizer update；OOM 後重開 process，不沿用失敗狀態。

- batch 12、16 各通過 5 次更新；batch 16 的峰值 allocated 約 124.59 GiB、reserved 約 128.49 GiB。
- batch 24、20 OOM；batch 18 跑過 3 次更新後仍 OOM，不能只以第一步成功判定放得下。
- batch 17 的探測與 20 次更新確認已在「17 不用」的指示前完成，原始證據予以保留；依後續指示不再用 17 做正式速度測試，也沒有把它視為 compile 的容量上限。
- 曾規劃比較 batch 12／16 的速度，使用者將重點收斂為 H200 batch 16 對 PRO 6000，因此中止對照，只完成 compiled batch 16。

正式 compiled16 worker 從 base 重新載入，暖身 **100 steps**，最近三個 25-step 邊界的 compile graph 計數相同，且最近兩段暖身耗時差在 5% 內，才開始計時。第一步含編譯約 **210.87 秒**；它已包含在暖身，未算進正式吞吐量。正式測量 **100 steps、1,600 samples**，以 CUDA synchronize 界定計時，每 50 steps 保存精確累計秒數及結果。

容量探測只代表本次資料與設定，不保證所有輸入都不會 OOM。未完成 2 的次方與非 2 的次方 batch 的正式速度對照，因此不能斷言 16 是因為 2 的次方才較快，也未搜尋 compile 的最大 batch。

**容量判讀：batch 18 的 OOM 發生在未開 compile 的 eager 測試，不能據此推論開 compile 後也放不下。** 開 compile 的 batch 16 實測峰值 reserved 為 103.7676 GiB，低於 eager batch 16 的約 128.49 GiB，顯示本次 compiled 設定仍有記憶體餘裕。這裡的 reserved 是 PyTorch allocator 的統計，不等於整張卡的全部使用量，也不保證剩餘容量足以容納任意更大的 batch。

因此，後續若要提高吞吐量，可優先評估 **compile 開啟、gradient checkpointing 維持關閉** 的較大 batch，再決定是否需要 checkpointing。batch 20、24 只能列為待測候選；本次未測 compiled batch 大於 16，不能把 16 或 eager 的成功值當成 compiled 最大 batch，也不能將 eager 每增加一筆約 5 GiB 的增量直接套用到 compiled 模式。

## 正式結果與 PRO 6000 對比

**H200 batch 16**：100 steps 共 **74.00362697 秒**，得到 **21.62056193 samples/s**、**40,172.48836 samples/US$**。兩個 50-step 區段分別為 37.00168763、37.00193934 秒，皆約 21.62 samples/s。峰值 allocated **99.7500 GiB**、reserved **103.7676 GiB**。

**PRO 6000 batch 12**：來自 2026-11-03 的 tray 訓練歷史紀錄，模型 `tc-huang-mahjong/pi05_mahjong_v1_tray07_twos_ovphysx_detour_vary_off5_split_full`，revision `af81b2c7971e46a74bfb0198574133edef3a3f19`。採 step 2,000 至 30,000 的 141 個紀錄視窗，平均每步 **0.88777319 秒**，即 **13.51696594 samples/s**；時薪 **US$1.396/h**，得到 **34,857.50529 samples/US$**。中位數視窗吞吐量為 13.6503，主比較採總結中的平均步耗時換算。

所以 H200 吞吐量高 **59.95%**，每美元樣本數多 **15.25%**，每樣本費用低 **13.23%**。「每美元樣本數增加」與「每樣本費用降低」互為倒數，百分比不能混用。

此價位下，H200 打平門檻為 **18.7601 samples/s**；若要讓每樣本費用降低 20%，需 **23.4501 samples/s**。本次 H200 有穩態成本優勢，但未達後者。

比較限制：PRO 6000 並非本次重測，fused optimizer 欄位未知；PRO DataLoader workers 8，H200 workers 4；batch 12 與 16 不同。這是同一模型與資料的樣本處理速度比較，不是完全控制變因的硬體對照，也沒有驗證模型品質或收斂成本。

公式與全部精確值見 [comparison.json](benchmarks/h200_20261104/comparison.json)：

```text
samples/s = batch × measured_steps / measured_seconds
samples/US$ = samples/s × 3600 / 整台含磁碟時薪
每樣本費用比 = PRO samples/US$ / H200 samples/US$
```

## tray 完整訓練量換算

這是依短測穩態吞吐量外推，不是完整訓練實測；不含 setup、compile、checkpoint、傳輸與重試。

**同樣處理 360,000 samples**：原本 PRO 6000 batch 12 × 30K 約 **7 小時 24 分、US$10.33**；H200 batch 16 × 22.5K 約 **4 小時 38 分、US$8.96**。約省 **2 小時 46 分（37.48%）與 US$1.37（13.23%）**。

**若 H200 也跑 30K steps**：batch 16 共處理 480,000 samples，多 33.33%，約 **6 小時 10 分、US$11.95**。比原本快約 **1 小時 14 分**，但多花 **US$1.62**。

22.5K 與 30K 的更新次數不同，若真的改用 22.5K，必須另行決定學習率排程；同樣樣本數不保證相同品質，不能把上述 US$1.37 當成「同成功率」已驗證的省費。精確外推值見 [tray_projection.json](benchmarks/h200_20261104/tray_projection.json)。

## 證據與重現範圍

小型證據保存在 [benchmarks/h200_20261104](benchmarks/h200_20261104)，不依賴本機被忽略的 `outputs/`。包括正式結果、runtime、完整 trainer 參數、PRO 基準與設定、容量探測、價格快照、帳務、gzip 原始訓練 log，以及 benchmark 原碼。原碼使用 `.py.txt` 保存，保留實際執行位元組與 Apache-2.0 notice，不把臨時控制器當作可直接用於生產訓練的工具。

實際正式 worker 命令如下，環境與資料下載是在執行前由容器 setup 完成，這段命令本身不租機：

```bash
uv run --no-dev python benchmark_h200.py \
  --worker --phase compiled --tag compiled16 --batches 16
```

原碼 SHA-256：`f55569cdb9e239ab16e19613d5b956e1fa05646419b5744c72d5ed774349738f`。所有證據的 SHA-256 見 [sha256.json](benchmarks/h200_20261104/sha256.json)。完整模型、資料與 tokenizer 本體沒有收入版控；本次容器中的副本隨刪機移除。本機既有 tokenizer 快取未更動，包含重試的 setup log 留在本機 `outputs/h200_benchmark/`。PRO 的原始 Trackio SQLite 也留在本機 `outputs/a100_benchmark/`，這裡保存其彙整基準與原設定。

來源：本機 H200 原始 log、runtime 與 PRO 歷史紀錄為第 1 級直接證據；[Vast 官方 offers API](https://console.vast.ai/api/v0/bundles/) 與帳務 API 為第 1 級，報價只適用查詢快照，帳務可能延遲。本次未依 GPU 理論 FLOPS 或廠商 benchmark 推定速度。
