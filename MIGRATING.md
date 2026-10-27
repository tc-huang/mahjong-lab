# Branches from before the move

English | [繁體中文](MIGRATING_zh_hant.md)

On 2026-10-22 everything at the repository root that belongs to this project
moved here with the same relative paths; the from-scratch PushT work moved to
[`../scratch`](../scratch). Merging a branch that still has the old layout
moves the files of existing directories along, but leaves at their old paths
the files of directories the branch created. The `check-layout` pre-commit
hook then fails the merge commit and lists them; move each with `git mv`
under `mahjong/`.

On 2026-10-25 the package was renamed as well: `src/env/mahjong/` became
`src/mahjong_lab/`, and the modules `env.mahjong`, `env.remote` and
`env.lerobot_plugin` became `mahjong_lab`, `mahjong_lab.remote` and
`mahjong_lab.lerobot_plugin`. So a file the hook lists under
`src/env/mahjong/` goes to `mahjong/src/mahjong_lab/`, not
`mahjong/src/env/mahjong/`, which the hook would let pass; then rewrite
its imports. `feat/mahjong-rack`'s `tasks/rack/` is one such directory.
