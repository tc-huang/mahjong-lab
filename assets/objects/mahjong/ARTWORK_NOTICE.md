# Artwork attribution

The face artwork is extracted and adapted from **Mahjong_eg_TW.jpg**
by **Cangjie6**, dated 2020-12-20, licensed under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).

Source: <https://commons.wikimedia.org/wiki/File:Mahjong_eg_TW.jpg>

Changes: cropped and rectified each of the 42 faces; segmented original
lettering, pips, bamboo, bird, frame and botanical outlines; removed small
photographic highlights and specks; standardized the ink palette and white
background; converted artwork to recessed geometry on 29 × 22 mm faces,
with 0.25 mm depth and 0.10 mm rounded transitions. Artwork near the outer
bevel is uniformly inset to remain within the planar face. Original glyph outlines
are retained instead of substituting a font. A separate roughness map models
glossy paint under renderer lighting, not baked photographic reflections.
The roughness values are artistic approximations, not measurements.

The adapted face artwork and crop coordinates, generated `textures/*.png`,
`roughness/*.png`, `ink_masks/*.png`, regression masks in `test_fixtures/`,
artwork-derived meshes in the rebuild cache,
`recessed/`, `blender_tiles/`, and artwork depicted
in the previews and Blender files are distributed under **CC BY-SA 4.0**.
Retain this attribution, license link and change notice when redistributing
the adapted artwork. Subsequent adaptations must use the same or a compatible
license. No endorsement by the source author is implied.

The unmodified original JPEG is retained as byte-exact chunks in `source/`,
also under CC BY-SA 4.0; chunking only accommodates the repository file-size limit.
The retired font and its OFL-1.1 notices were archived together. Production
generation no longer depends on that font or on the retired sample programs.
Base tile-body geometry and non-artwork program logic retain the repository's existing
Apache-2.0 license. This notice does not replace the repository license.

The selected G back color `#6A8F50` is an uncalibrated artistic adjustment of the
user-supplied ETMall product photograph, with 10% white mixed into the previous
`#59833C` sRGB channels at the user's request. This is not a physical pigment recipe.
That photograph is not redistributed:
<https://media.etmall.com.tw/nximg/00100005242/100005242942/100005242942-3_xxl.jpg?t=22284932449>.
