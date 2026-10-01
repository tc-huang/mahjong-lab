# Regression fixtures for the approved glyphs

English | [繁體中文](README_zh_hant.md)

The four grayscale PNG files keep the alpha masks of the originally approved
prototypes of 中 (red dragon), 發 (green dragon), 伍萬 (5 of characters) and
東 (east wind). No outline was redrawn. The test scales them to 512 × 512 and
checks that each has an IoU above 0.95 with the rebuilt glyph. The older
color images and comparison images can be cleaned up; these four masks are
still inputs the check needs.

Artwork adapted from Cangjie6's Mahjong_eg_TW.jpg, 2020-12-20, CC BY-SA 4.0.
The adaptation covers perspective correction, outline extraction and removal
of small specks; here only the alpha channel is kept, for the test. For the
full source, license link and notices, see
[ARTWORK_NOTICE.md](../ARTWORK_NOTICE.md) (in Traditional Chinese).
