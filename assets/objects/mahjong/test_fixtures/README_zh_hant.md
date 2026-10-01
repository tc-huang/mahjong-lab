# 已核准字形的回歸測試資料

[English](README.md) | 繁體中文

四張灰階 PNG 保留原先核准的中、發、伍萬、東試作圖的 alpha 遮罩。
沒有重畫輪廓；正式測試會縮放至 512 × 512，檢查與重建字形的 IoU 大於 0.95。
舊版彩圖與比較圖可清理，這四張遮罩仍是驗證所需的輸入。

藝術改作自 Cangjie6 的 Mahjong_eg_TW.jpg，2020-12-20，CC BY-SA 4.0。
改作包括透視校正、輪廓擷取與去除小雜點，此處另取 alpha 通道供測試。
完整來源、授權連結與聲明見 [ARTWORK_NOTICE.md](../ARTWORK_NOTICE.md)。
