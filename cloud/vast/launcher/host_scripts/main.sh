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
# setup, then run: each in its own bash, from
# ~/sky_workdir, with the task's envs and secrets. ~/DONE holds the exit code.
source ~/env.sh
source ~/secrets.sh
command -v sudo >/dev/null || { printf '#!/bin/sh\nexec "$@"\n' > /usr/local/bin/sudo; chmod +x /usr/local/bin/sudo; }
command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl; }
cd ~/sky_workdir
echo "[vast] setup $(date -u +%H:%M:%S)"
bash ~/setup.sh
rc=$?
if [ "$rc" = 0 ]; then
  echo "[vast] run $(date -u +%H:%M:%S)"
  bash ~/run.sh
  rc=$?
fi
echo "[vast] done with $rc $(date -u +%H:%M:%S)"
echo "$rc" > ~/DONE
