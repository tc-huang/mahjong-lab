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

"""Wake an Orca automation once for an affordable community H200 offer."""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cloud" / "vast"))

from launcher import offers

MAX_HOURLY_USD = 2.0
DISK_GB = 220
MIN_LISTED_HOURS = 9
STATE = ROOT / "outputs" / "vast" / "h200_price_watch.json"


def main() -> int:
    found = offers.search(
        ["H200 NVL"],
        community=True,
        max_dph=MAX_HOURLY_USD,
        disk=DISK_GB,
        min_listed_hours=MIN_LISTED_HOURS,
    )
    eligible = [
        offer for offer in found if offers.hourly(offer, DISK_GB) < MAX_HOURLY_USD
    ]
    previous = json.loads(STATE.read_text()) if STATE.exists() else {}
    if not eligible:
        if previous.get("active_offer_id") is not None:
            STATE.write_text(json.dumps({"active_offer_id": None}) + "\n")
        return 1

    best = min(eligible, key=lambda offer: offers.hourly(offer, DISK_GB))
    if previous.get("active_offer_id") == best["id"]:
        return 1

    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(
        json.dumps(
            {
                "active_offer_id": best["id"],
                "checked_utc": datetime.now(UTC).isoformat(),
                "machine_id": best.get("machine_id"),
                "gpu_hourly_usd": best["dph_total"],
                "disk_hourly_usd": DISK_GB * best.get("storage_cost", 0) / 730,
                "total_hourly_usd": offers.hourly(best, DISK_GB),
                "location": best.get("geolocation"),
                "reliability": best.get("reliability2"),
                "disk_gb": DISK_GB,
                "min_listed_hours": MIN_LISTED_HOURS,
            },
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
