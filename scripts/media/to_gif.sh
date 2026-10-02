#!/usr/bin/env bash
#
# Converts a recorded clip into a looping GIF small enough for the repo's
# 1 MB pre-commit limit.
#
# Usage: to_gif.sh INPUT OUTPUT.gif START_SECONDS DURATION_SECONDS [WIDTH] [FPS] [CROP] [SPEED]
#   CROP is an ffmpeg crop spec, w:h:x:y, applied before scaling; "" for none.
#   SPEED plays the clip that many times faster; DURATION_SECONDS is of the
#   clip, before the speed-up.

set -euo pipefail

in="$1"
out="$2"
start="$3"
dur="$4"
width="${5:-640}"
fps="${6:-10}"
crop="${7:-}"
speed="${8:-1}"

filters="setpts=PTS/${speed},fps=${fps}"
if [[ -n "${crop}" ]]; then
  filters="crop=${crop},${filters}"
fi
filters="${filters},scale=${width}:-1:flags=lanczos"

ffmpeg -loglevel error -y -ss "${start}" -t "${dur}" -i "${in}" \
  -vf "${filters},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
  -loop 0 "${out}"

size_kb=$(( $(wc -c < "${out}") / 1024 ))
echo "${out}: ${size_kb} KB"
