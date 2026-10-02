# Offline rebuild source

English | [繁體中文](README_zh_hant.md)

`Mahjong_eg_TW.jpg.part-a`, `part-b` and `part-c` are consecutive pieces of
one original JPEG, not re-encoded or otherwise changed. The split keeps each
file under the repository's 1 MiB limit. `scripts/mahjong/extract_mahjong_faces.py`
joins a, b and c in memory and checks the full SHA-256 before using them, so
it needs no network and no file in `/private/tmp`.

Original: 2811 × 2109 pixels, SHA-256
`135ffd0c91bb5ccae3ad12da583d361854c8fd1e68827d72d1337b5302d2ffd8`.

By Cangjie6, 2020-12-20,
[Mahjong_eg_TW.jpg](https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg),
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The
pieces keep the original content; for the glyph extraction, color and recess
changes made in the models, see the
[artwork notice](../ARTWORK_NOTICE.md) (in Traditional Chinese).
