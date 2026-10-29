# vast legacy

[English](README.md) | 繁體中文

已由 [`cloud/jobs`](../../jobs/README_zh_hant.md) 的 job 與 [`cloud/vast/community.sh`](../README_zh_hant.md) 取代的腳本，留著是為了它們記下的內容，以及引用它們的實驗紀錄。不要在這裡執行：裡面的路徑仍指向 `cloud/vast/`。要照紀錄重現時，checkout 它還在 `cloud/vast/` 的最後一個 commit：下表前六支是 `784997e`，後四支是 `d81b444`。

| 腳本                 | 原本做什麼                                               | 由誰取代                                                        |
| -------------------- | -------------------------------------------------------- | --------------------------------------------------------------- |
| `record_tray.sh`     | 在 vast.ai 上驗收、錄製、檢查並上傳                      | `cloud/jobs/accept.yaml`，再來是 `cloud/jobs/record.yaml`       |
| `eval_tray.sh`       | 在 community 主機上跑主機腳本並把結果拉回本機            | `cloud/vast/community.sh`，可跑任何 job 或 `lab.yaml` 的 `CMD`  |
| `eval_tray.py`       | 評估 Hub 上的托盤模型                                    | `cloud/jobs/eval.yaml`，任何 task 都可                          |
| `accept_tray.py`     | 托盤 policy 兩種設定的驗收                               | `cloud/jobs/accept.yaml`，一次一種設定                          |
| `accept_rack.py`     | 立牌與牌架 policy 的驗收，可追蹤或重跑                   | `cloud/jobs/accept.yaml` 加 `ACCEPT_ARGS`，要跑幾次就跑幾次     |
| `dagger_tray.py`     | 托盤 task 的模擬 DAgger                                  | `cloud/jobs/dagger.yaml`                                        |
| `eval_tray_many.py`  | 在一台主機上評估多個托盤模型                             | `cloud/jobs/eval.yaml` 加 `REPO=a@rev,b@rev` 與 `TRACE=first`   |
| `eval_tray_sweep.py` | 以多組 `n_action_steps` 評估同一個托盤模型               | `cloud/jobs/eval.yaml` 加 `N_ACTION_STEPS=5,10` 與 `TRACE=none` |
| `validate_tray.py`   | 某次托盤錄製前的檢查：開啟所有選項的驗收，再評估三個模型 | 先跑 accept job、再跑 eval job，見下                            |
| `merge_datasets.py`  | 在訓練主機上合併錄製資料與其他資料集                     | 還沒有替代：從 `d81b444` 執行                                   |

它們累積的經驗都帶進了 job：OpenMP 依看到的核心數開執行緒池（`run_lab.sh`）、過濾 PhysX 的警告、驗收 128 回合至少 125 次成功且不推牌、各 `run_*` 工具接受的參數、從 Hub 接續錄製與失敗時先上傳已錄好的部分（`record.py`）、權重不留在 page cache 與 ACT 沒有 `compile_model`（`policy_checkpoint.py`、`eval.py`）、DAgger 的 seed 和錄製分開；`community.sh` 則保留了依 machine 租用（主機會重新編 offer 號碼）、從本機快取帶 gated 的 tokenizer、輪詢 `DONE`、複製失敗重試並比對檔案數。另外兩點寫進了說明：舊驗收腳本的 `EPISODES` 是平均分給各 env 的總數，accept job 的則是每個 env 的；StandRack 的驗收約需 76 分鐘。

後四支保留下來的經驗：`eval_tray_many.py` 只留每批 trace 的第一幀相機畫面（reset 後殘留的牌會在這裡出現），`eval_tray_sweep.py` 則一幀都不留，讓結果幾分鐘就能傳回本機，也就是 eval job 的 `TRACE=first` 與 `TRACE=none`。`validate_tray.py` 用下一次錄製可能開啟的所有選項驗收：起始靜止 10 步（record.py 的 `--skip-frames`）、手臂底座最多移 5 mm、3°，`front_cam` 5 mm、1°，托盤 5 mm、3°，並保留 front_cam 的畫面檢查；接著以 `--settle-steps 10` 評估模型的前幾個回合。改用 job 時，先以這些 `RECORD_ARGS`（`--start-still --skip-frames 10 --arm-shift-mm 5 --arm-turn-deg 3 --cam-shift-mm 5 --cam-turn-deg 1 --tray-shift-mm 5 --tray-turn-deg 3`，front_cam 移動時 accept job 會自己保留畫面）跑 accept job，再以 `SERVE_ARGS="--settle-steps 10" TRACE=first` 跑 eval job。`merge_datasets.py` 把錄製資料（不在 `~/datasets` 時從 Hub 的指定 revision 下載）和主機上的資料夾依序合併到 `~/datasets/OUT`，訓練 job 看到它就不再下載；同一個資料夾列兩次就合併兩次，訓練取樣時權重加倍；合併後比對回合數與幀數是否等於各部分的總和。它用的是 LeRobot 的 `aggregate_datasets`。
