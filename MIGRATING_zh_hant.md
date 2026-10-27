# 搬移以前的 branch

[English](MIGRATING.md) | 繁體中文

2026-10-22 起，repository 根目錄裡屬於這個專案的東西，都以相同的相對路徑搬到這裡；從頭實作的 PushT 實驗搬到 [`../scratch`](../scratch)。合併還是舊結構的 branch 時，原本就有的目錄裡的檔案會跟著搬過來，但 branch 自己新建的目錄裡的檔案會留在舊路徑。這時 pre-commit 的 `check-layout` hook 會讓 merge commit 失敗並列出這些檔案；用 `git mv` 把它們逐一搬到 `mahjong/` 底下即可。

2026-10-25 套件也改名了：`src/env/mahjong/` 變成 `src/mahjong_lab/`，`env.mahjong`、`env.remote`、`env.lerobot_plugin` 這些模組變成 `mahjong_lab`、`mahjong_lab.remote`、`mahjong_lab.lerobot_plugin`。所以 hook 列出的 `src/env/mahjong/` 底下的檔案要搬到 `mahjong/src/mahjong_lab/`，不是 `mahjong/src/env/mahjong/`（那樣 hook 也會放行），再改寫它們的 import。`feat/mahjong-rack` 的 `tasks/rack/` 就是這種目錄。
