#!/usr/bin/env bash
#
# Record a Newton viewer (scripts/newton/newton_view.sh's) with headless Chromium,
# from one of its camera presets, for a README clip.
#
# Starts the viewer in the isaaclab3-newton-cpu:c9f9e22 image without
# publishing a port, with its panel docked to the right of a 1280 x 720
# canvas, records the 1604 x 720 page with scripts/media/record_page.py from a
# Playwright container on the viewer's network, then stops it. Writes
# OUT_DIR/clip.webm, OUT_DIR/still.png, and OUT_DIR/status.png: the panel's
# "第 N 回合：phase，t s" line once a second from TRIM_START on, two seconds
# per row, to find where an episode starts and how fast the simulation ran
# against the clip. Turn the clip into a WebP with scripts/media/to_webp.py
# --crop 1280:720:0:0, starting at TRIM_START plus that offset. The line's
# height on the page depends on the viewer's description: STATUS_Y=420 suits
# pick_place, 381 stand_tile; check OUT_DIR/still.png for the others.
# The video lags the page: the chosen view shows up 3 to 5 s after
# TRIM_START, so take an episode that starts later than that.
#
# Usage:
#   scripts/media/record_newton_view.sh OUT_DIR VIEW SECONDS {pick_place|stand_tile|hand|rack|reach} [args...]
#   VIEW is the panel's 視角 entry: 1 全景, 2 燈箱, 3 泡棉墊特寫, 4 托盤特寫,
#   5 Isaac Lab (the Kit viewport's view in the Isaac Lab clips).
#
# Needs the mcr.microsoft.com/playwright/python:v1.58.0-noble image and ffmpeg
# on the host.

set -euo pipefail

usage() {
  echo "Usage: $0 OUT_DIR VIEW SECONDS {pick_place|stand_tile|hand|rack|reach} [args...]" >&2
  exit 2
}

[[ $# -ge 4 ]] || usage
out_dir="$1"
view="$2"
seconds="$3"
name="$4"
shift 4
case "${name}" in
  pick_place | stand_tile | hand | rack | reach) ;;
  *) usage ;;
esac
[[ "${view}" =~ ^[1-5]$ ]] || usage

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
container="record-${name//_/-}-view"
# Points in the 1604 x 720 page: the WebGL warning's close button, the 視角
# menu, and its entries, 24.5 px apart.
menu_entry_y=$(( 113 + (view - 1) * 245 / 10 ))
clicks="288,81;1490,76;1495,${menu_entry_y}"
# Seconds the page gets to load and switch views; the clip keeps them, and
# record_page.py prints where they end as TRIM_START.
warmup=12

mkdir -p "${out_dir}"
out_dir="$(cd "${out_dir}" && pwd)"
rm -f "${out_dir}"/*.webm

docker run --detach --rm \
  --name "${container}" \
  --cpus 2 --memory 4g --pids-limit 512 \
  -v "${project_root}:/workspace:ro" \
  -v isaaclab-cpu-cache:/root/.cache \
  -w /workspace -e PYTHONPATH=/workspace/src -e VISER_CONTROL_LAYOUT=fixed \
  isaaclab3-newton-cpu:c9f9e22 \
  /opt/IsaacLab/.venv/bin/python -m "env.lightbox.newton.${name}" "$@" >/dev/null
trap 'docker stop "${container}" >/dev/null 2>&1 || true' EXIT
# The viewer builds the scene before it serves the page.
sleep 20

docker run --rm --network "container:${container}" \
  -e REC_WIDTH=1604 -e REC_HEIGHT=720 -e REC_CLICKS="${clicks}" \
  -v "${project_root}/scripts/media:/scripts:ro" -v "${out_dir}:/out" \
  mcr.microsoft.com/playwright/python:v1.58.0-noble bash -c "
    pip install -q --target /tmp/pw --break-system-packages playwright==1.58.0 >/dev/null 2>&1
    PYTHONPATH=/tmp/pw python3 /scripts/record_page.py http://localhost:8080 /out ${warmup} ${seconds}" |
  tee "${out_dir}/trim.txt"

mv "${out_dir}"/*.webm "${out_dir}/clip.webm"
trim="$(sed -n 's/^TRIM_START=//p' "${out_dir}/trim.txt")"
rows=$(( (seconds + 1) / 2 ))
ffmpeg -loglevel error -y -ss "${trim}" -i "${out_dir}/clip.webm" \
  -vf "fps=1,crop=316:22:1284:${STATUS_Y:-420},tile=2x${rows}" -frames:v 1 \
  "${out_dir}/status.png"
echo "Clip: ${out_dir}/clip.webm (TRIM_START=${trim})"
echo "Episode starts: ${out_dir}/status.png, 1 s per frame, left to right"
