# vast legacy

[English](README.md) | 繁體中文

已由 [`cloud/jobs`](../../jobs/README_zh_hant.md) 的 job 與 [`cloud/vast/community.sh`](../README_zh_hant.md) 取代的腳本，留著是為了它們記下的內容，以及引用它們的實驗紀錄。不要在這裡執行：裡面的路徑仍指向 `cloud/vast/`。要照紀錄重現時，checkout `784997e`，也就是它們還在 `cloud/vast/` 的最後一個 commit。

| 腳本             | 原本做什麼                                    | 由誰取代                                                       |
| ---------------- | --------------------------------------------- | -------------------------------------------------------------- |
| `record_tray.sh` | 在 vast.ai 上驗收、錄製、檢查並上傳           | `cloud/jobs/accept.yaml`，再來是 `cloud/jobs/record.yaml`      |
| `eval_tray.sh`   | 在 community 主機上跑主機腳本並把結果拉回本機 | `cloud/vast/community.sh`，可跑任何 job 或 `lab.yaml` 的 `CMD` |
| `eval_tray.py`   | 評估 Hub 上的托盤模型                         | `cloud/jobs/eval.yaml`，任何 task 都可                         |
| `accept_tray.py` | 托盤 policy 兩種設定的驗收                    | `cloud/jobs/accept.yaml`，一次一種設定                         |
| `accept_rack.py` | 立牌與牌架 policy 的驗收，可追蹤或重跑        | `cloud/jobs/accept.yaml` 加 `ACCEPT_ARGS`，要跑幾次就跑幾次    |
| `dagger_tray.py` | 托盤 task 的模擬 DAgger                       | `cloud/jobs/dagger.yaml`                                       |

它們累積的經驗都帶進了 job：OpenMP 依看到的核心數開執行緒池（`run_lab.sh`）、過濾 PhysX 的警告、驗收 128 回合至少 125 次成功且不推牌、各 `run_*` 工具接受的參數、從 Hub 接續錄製與失敗時先上傳已錄好的部分（`record.py`）、權重不留在 page cache 與 ACT 沒有 `compile_model`（`policy_checkpoint.py`、`eval.py`）、DAgger 的 seed 和錄製分開；`community.sh` 則保留了依 machine 租用（主機會重新編 offer 號碼）、從本機快取帶 gated 的 tokenizer、輪詢 `DONE`、複製失敗重試並比對檔案數。另外兩點寫進了說明：舊驗收腳本的 `EPISODES` 是平均分給各 env 的總數，accept job 的則是每個 env 的；StandRack 的驗收約需 76 分鐘。
