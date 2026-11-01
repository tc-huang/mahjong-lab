#!/bin/bash
# setup, then run, as SkyPilot runs them: each in its own bash, from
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
