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

"""Which vast.ai offers pass the filters, and renting one."""

import argparse
import difflib
import re
import sys
import time

from launcher import api

OLD_CPUS = r"\bE[357]-\d|\bX5\d{3}"
"""The CPU names search leaves out unless told otherwise: Xeon E3, E5 and E7
and the X5000s, of 2016 or before. A tray recording on an E5-2695 v4 took
each episode 1.4 times as long as on the bench's Threadripper, and
each Stand chunk 1.6 times (experiments/mahjong/v1_tray07_twos_record_vast_ovphysx_zh_hant.md)."""
GPU_NAMES = (
    "A10",
    "A40",
    "H200 NVL",
    "L40",
    "L40S",
    "Q RTX 8000",
    "Titan RTX",
    "RTX 3090",
    "RTX 3090 Ti",
    "RTX 4090",
    "RTX 5090",
    "RTX A5000",
    "RTX A6000",
    "RTX 4500Ada",
    "RTX 5000Ada",
    "RTX 5880Ada",
    "RTX 6000Ada",
    "RTX PRO 4000",
    "RTX PRO 4500",
    "RTX PRO 5000",
    "RTX PRO 6000 Max-Q",
    "RTX PRO 6000 S",
    "RTX PRO 6000 WS",
)
"""The GPUs --gpus takes, as vast.ai names them. The RTX cards support
Isaac Lab rendering; H200 NVL is for training. The H200 pi0.5 benchmark is
in experiments/mahjong/v1_pi05_h200_benchmark_zh_hant.md."""
MAX_DPH = 2.1
DISK_GB = 220
"""pi0.5's base checkpoint, the dataset, the environment and two
checkpoints of 42 GB each."""
MIN_DRIVER = (580, 65)
RAM_GB = 64
"""The least host memory to rent; a task's preflight may ask for more."""
RENT_TRIES = 4
"""How many machines' offers launch tries: vast.ai's listing keeps offers
already taken, and renting one is refused with no_such_ask; on 2026-10-30
the two cheapest were refused that way for half an hour."""


def gpu_name(name: str) -> str:
    """--gpus' type: name, if GPU_NAMES holds it."""
    if name in GPU_NAMES:
        return name
    close = difflib.get_close_matches(name, GPU_NAMES, n=3, cutoff=0.5)
    hint = f"; did you mean {' or '.join(map(repr, close))}?" if close else ""
    raise argparse.ArgumentTypeError(
        f"{name!r} is not a GPU vast.py rents{hint}\nGPU_NAMES: {', '.join(GPU_NAMES)}"
    )


def driver_floor(envs: dict[str, str]) -> tuple[int, int]:
    """The oldest driver to rent: the task's MIN_DRIVER env, else MIN_DRIVER."""
    version = envs.get("MIN_DRIVER")
    if not version:
        return MIN_DRIVER
    major, minor = version.split(".")[:2]
    return int(major), int(minor)


def driver_ok(version: str | None, floor: tuple[int, int] = MIN_DRIVER) -> bool:
    try:
        major, minor = (int(x) for x in (version or "0.0").split(".")[:2])
    except ValueError:
        return False
    return (major, minor) >= floor


def search(
    gpus: list[str],
    community: bool = False,
    max_dph: float = MAX_DPH,
    disk: int = DISK_GB,
    ram_gb: int = RAM_GB,
    cpus: int = 8,
    driver: tuple[int, int] = MIN_DRIVER,
    min_listed_hours: float = 0,
    cpu_exclude: str = OLD_CPUS,
    max_traffic: float | None = None,
    min_inet_mbps: float | None = None,
    num_gpus: int = 1,
) -> list[dict]:
    """The offers that pass the filters, cheapest first; with
    min_listed_hours, only those whose host's listing lasts that long, and
    with cpu_exclude, none whose CPU name matches it (an empty one skips none),
    and with max_traffic, none charging more a GB [$] either way;
    min_inet_mbps replaces the listed download floor [Mb/s]; num_gpus is how
    many of gpus a machine's offer holds."""
    if min_inet_mbps is None:
        min_inet_mbps = 400 if community else 1000
    query = {
        "gpu_name": {"in": gpus},
        "num_gpus": {"eq": num_gpus},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "reliability2": {"gte": 0.98},
        "disk_space": {"gte": disk},
        "cpu_ram": {"gte": ram_gb * 1024},
        "cpu_cores_effective": {"gte": cpus},
        # Community hosts rarely have a gigabit; 400 Mb/s pulls pi0.5's
        # 17 GB in about 6 minutes.
        "inet_down": {"gte": min_inet_mbps},
        "dph_total": {"lte": max_dph},
        "order": [["dph_total", "asc"]],
        "type": "on-demand",
        "limit": 40,
    }
    if not community:
        query.update(datacenter={"eq": True}, verified={"eq": True})
    found = api.call("GET", "/bundles/", query={"q": query}).get("offers", [])
    until = time.time() + min_listed_hours * 3600
    return [
        offer
        for offer in found
        if driver_ok(offer.get("driver_version"), driver)
        and (not min_listed_hours or (offer.get("end_date") or 0) >= until)
        and not (cpu_exclude and re.search(cpu_exclude, offer.get("cpu_name") or ""))
        and (
            max_traffic is None
            or max(offer.get("inet_up_cost", 0), offer.get("inet_down_cost", 0))
            <= max_traffic
        )
    ]


def hourly(offer: dict, disk: int = DISK_GB) -> float:
    """The offer's price an hour [$], its disk's included."""
    return offer["dph_total"] + disk * offer.get("storage_cost", 0) / 730


def describe(offer: dict, disk: int = DISK_GB) -> str:
    storage = disk * offer.get("storage_cost", 0) / 730
    listed = ((offer.get("end_date") or 0) - time.time()) / 3600
    return (
        f"{offer['id']} machine {offer.get('machine_id')} {offer['gpu_name']} "
        f"${offer['dph_total']:.3f}/h + disk ${storage:.3f}/h, "
        f"driver {offer.get('driver_version')}, rel {offer.get('reliability2', 0):.3f}, "
        f"up ${offer.get('inet_up_cost', 0):.4f}/GB "
        f"down ${offer.get('inet_down_cost', 0):.4f}/GB, "
        f"{offer.get('cpu_cores_effective')} cpu ({offer.get('cpu_name')}), "
        f"{offer.get('cpu_ram', 0) / 1024:.0f} GB, "
        f"{offer.get('geolocation')}, listed {listed:.0f} h more"
    )


def rent(
    offers: list[dict], body: dict, credit: float, disk: int, max_hours: float
) -> tuple[dict, dict]:
    """Rent the first of offers whose machine is not tried yet and whose
    max_hours credit covers; the reply and the offer rented. An offer taken
    already is refused with no_such_ask, and the next is tried, up to
    RENT_TRIES machines."""
    tried: set[int] = set()
    for offer in offers:
        if offer["machine_id"] in tried or hourly(offer, disk) * max_hours > credit:
            continue
        tried.add(offer["machine_id"])
        if len(tried) > 1:
            print("offer:", describe(offer, disk))
        try:
            return api.call("PUT", f"/asks/{offer['id']}/", body), offer
        except SystemExit as e:
            if "no_such_ask" not in str(e) or len(tried) >= RENT_TRIES:
                raise
            print(f"offer {offer['id']} is taken; trying the next machine's")
    sys.exit("no offer left to rent within the credit")
