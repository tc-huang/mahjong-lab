# 離線重建來源

[English](README.md) | 繁體中文

`Mahjong_eg_TW.jpg.part-a`、`part-b`、`part-c` 是同一張原始 JPEG 的依序分段，
沒有重新編碼或改動影像。分段是為了符合 repository 單檔 1 MiB 上限。
`scripts/mahjong/extract_mahjong_faces.py` 會在記憶體中串接 a、b、c，檢查完整 SHA-256 後使用，不需要網路或 `/private/tmp` 檔案。

原檔：2811 × 2109 pixels，SHA-256：
`135ffd0c91bb5ccae3ad12da583d361854c8fd1e68827d72d1337b5302d2ffd8`。

作者 Cangjie6，2020-12-20，[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg)，
授權 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。分段保留原始內容，
模型中的字形擷取、色彩與凹刻修改另見 [藝術資產授權](../ARTWORK_NOTICE.md)。
