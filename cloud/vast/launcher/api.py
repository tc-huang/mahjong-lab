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

"""vast.ai's REST API, and the calls on an instance."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://console.vast.ai/api/v0"
KEY = Path.home() / ".config/vastai/vast_api_key"
TRIES = 6
TRANSIENT = frozenset({502, 503, 504})
"""Gateway errors, which clear on their own as a 429 does."""


def call(method: str, path: str, body: dict | None = None, query: dict | None = None):
    """The JSON reply to a request; exits on an error that does not pass.

    Waits out a 429: two launches polling at once ran past the rate limit,
    and a launch that exited on it left its new instance billing with nothing
    watching it. Gateway errors and dropped connections would do the same to
    a watchdog, so they are retried too, except when renting: vast.ai may have
    rented the offer before the reply was lost, and a second try would rent
    another.
    """
    url = f"{BASE}{path}"
    if query:
        url += "?" + urllib.parse.urlencode(
            {k: json.dumps(v) for k, v in query.items()}
        )
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={
            "Authorization": f"Bearer {KEY.read_text().strip()}",
            "Content-Type": "application/json",
        },
    )
    retry_transient = not path.startswith("/asks/")
    for attempt in range(TRIES):
        last = attempt == TRIES - 1
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return json.loads(reply.read() or b"{}")
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code == 429 and not last:
                try:
                    wait = float(json.loads(text).get("retry_after", 10))
                except ValueError:
                    wait = 10.0
                time.sleep(wait + attempt * 5)
            elif e.code in TRANSIENT and retry_transient and not last:
                time.sleep(10 + attempt * 5)
            else:
                raise SystemExit(f"{method} {path}: {e.code} {text[:500]}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if not retry_transient or last:
                raise SystemExit(f"{method} {path}: {e}") from e
            time.sleep(10 + attempt * 5)
    raise AssertionError("unreachable")


def instance(instance_id: int) -> dict:
    """The instance's fields from the account's list, empty once it is gone."""
    for item in call("GET", "/instances/").get("instances", []):
        if item.get("id") == instance_id:
            return item
    return {}


def attach_key(instance_id: int, public_key: Path) -> None:
    reply = call(
        "POST",
        f"/instances/{instance_id}/ssh/",
        {"ssh_key": public_key.read_text().strip()},
    )
    print(reply.get("msg"))


def destroy(instance_id: int) -> None:
    print(time.strftime("%H:%M:%S"), call("DELETE", f"/instances/{instance_id}/"))


def stop(instance_id: int) -> None:
    """Stop the instance: the GPU is released and billing drops to its disk,
    which keeps whatever the run left there."""
    reply = call("PUT", f"/instances/{instance_id}/", {"state": "stopped"})
    print(time.strftime("%H:%M:%S"), reply)
