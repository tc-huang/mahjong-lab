#!/bin/bash
# Copyright 2026 HUANG TZU-CHUN
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Stop this instance from inside, keeping its disk, whatever becomes of the
# machine that launched it: GRACE seconds after DONE, or at CAP (epoch
# seconds). vast.ai gives each instance a key of its own, CONTAINER_API_KEY,
# with CONTAINER_ID, in PID 1's environment, which a shell over ssh lacks.
# Without them it says so and leaves the stop to that machine's watchdog.
# Usage: self_stop.sh GRACE CAP [dry]
GRACE=$1 CAP=$2 DRY=${3:-}
ENVIRON=${ENVIRON:-/proc/1/environ}
DONE=${DONE:-$HOME/DONE}
key() { tr "\0" "\n" < "$ENVIRON" | sed -n "s/^$1=//p"; }
K=$(key CONTAINER_API_KEY)
ID=$(key CONTAINER_ID)
URL="https://console.vast.ai/api/v0/instances/$ID/"
say() { echo "$(date -u +%H:%M:%S) $*"; }
if [ -z "$K" ] || [ -z "$ID" ]; then
  say "no CONTAINER_API_KEY or CONTAINER_ID: the launching machine's watchdog stops it"
  exit 1
fi
say "watching $ID: stop ${GRACE}s after DONE or at $CAP"
if [ -n "$DRY" ]; then echo "PUT $URL"; exit 0; fi
echo $$ > "$(dirname "$DONE")/self_stop.pid"
done_at=""
while true; do
  now=$(date +%s)
  [ -z "$done_at" ] && [ -f "$DONE" ] && done_at=$now && say "DONE seen"
  if { [ -n "$done_at" ] && [ $((now - done_at)) -ge "$GRACE" ]; } || [ "$now" -ge "$CAP" ]; then
    say "stopping"
    reply=$(curl -s -m 30 -X PUT "$URL" -H "Authorization: Bearer $K" \
      -H "Content-Type: application/json" -d '{"state": "stopped"}')
    echo "$reply"
    case "$reply" in *'"success": true'* | *'"success":true'*) exit 0 ;; esac
  fi
  sleep 60
done
