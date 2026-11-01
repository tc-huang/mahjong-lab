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

# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
"""Fetch the pinned SO-ARM upstream inputs into assets/robots/so_follower/upstream/.

Every file is checked against the git blob SHA-1 recorded in the pinned
commit's tree, and Git LFS objects against the SHA-256 in their pointer, so a
fetched directory is byte-identical to upstream at that commit.

Usage:
    uv run assets/robots/so_follower/fetch_so_arm.py                 # all sources
    uv run assets/robots/so_follower/fetch_so_arm.py newton_robotstudio_so101
    uv run assets/robots/so_follower/fetch_so_arm.py --force         # re-download everything

Set GITHUB_TOKEN to raise the anonymous GitHub API rate limit (60 per hour).
"""

import argparse
import concurrent.futures
import fnmatch
import hashlib
import json
import os
import shutil
import tomllib
import urllib.request
from pathlib import Path, PurePosixPath

ASSET_DIR = Path(__file__).resolve().parent / "upstream"
LFS_HEADER = b"version https://git-lfs.github.com/spec/v1\n"


def _get(url, api=False):
    headers = {"User-Agent": "fetch_so_arm"}
    token = os.environ.get("GITHUB_TOKEN")
    if api and token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        return r.read()


def _blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _lfs_oid(pointer):
    fields = dict(
        line.split(" ", 1) for line in pointer.decode().splitlines() if " " in line
    )
    return fields["oid"].removeprefix("sha256:"), int(fields["size"])


def _plan(source):
    """Returns (upstream path, blob sha, destination-relative path) tuples."""
    tree = json.loads(
        _get(
            f"https://api.github.com/repos/{source['repo']}/git/trees/"
            f"{source['commit']}?recursive=1",
            api=True,
        )
    )
    if tree.get("truncated"):
        raise RuntimeError(f"{source['repo']}: tree listing was truncated")
    blobs = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}

    root = PurePosixPath(source["root"])
    patterns = source.get("include", ["*"])
    plan = []
    for path, sha in sorted(blobs.items()):
        rel = PurePosixPath(path)
        if not rel.is_relative_to(root):
            continue
        rel = rel.relative_to(root)
        if any(fnmatch.fnmatch(str(rel), p) for p in patterns):
            plan.append((path, sha, str(rel)))
    if not plan:
        raise RuntimeError(f"{source['repo']}: nothing under {root} matches")

    if "license" in source and "LICENSE" not in {rel for *_, rel in plan}:
        plan.append((source["license"], blobs[source["license"]], "LICENSE"))
    return plan


def _fetch_file(source, path, sha, dest):
    raw = f"https://raw.githubusercontent.com/{source['repo']}/{source['commit']}"
    data = _get(f"{raw}/{path}")
    if _blob_sha1(data) != sha:
        raise RuntimeError(f"{path}: blob SHA-1 mismatch")
    if data.startswith(LFS_HEADER):
        oid, size = _lfs_oid(data)
        data = _get(
            f"https://media.githubusercontent.com/media/{source['repo']}/"
            f"{source['commit']}/{path}"
        )
        if len(data) != size or hashlib.sha256(data).hexdigest() != oid:
            raise RuntimeError(f"{path}: LFS object SHA-256 mismatch")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return len(data)


def fetch(name, source, force):
    out = ASSET_DIR / name
    stamp = out / ".source.json"
    if not force and stamp.exists() and json.loads(stamp.read_text()) == source:
        print(f"{name}: up to date")
        return

    plan = _plan(source)
    staging = out.with_name(f".{name}.partial")
    shutil.rmtree(staging, ignore_errors=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        sizes = pool.map(
            lambda item: _fetch_file(source, item[0], item[1], staging / item[2]),
            plan,
        )
        total = sum(sizes)
    (staging / ".source.json").write_text(json.dumps(source, indent=2) + "\n")

    shutil.rmtree(out, ignore_errors=True)
    staging.rename(out)
    print(f"{name}: {len(plan)} files, {total / 1e6:.1f} MB")


def main():
    sources = tomllib.loads((ASSET_DIR / "sources.toml").read_text())
    parser = argparse.ArgumentParser(
        description="Fetch pinned SO-ARM robot descriptions."
    )
    parser.add_argument("names", nargs="*", help=f"any of: {', '.join(sources)}")
    parser.add_argument("--force", action="store_true", help="ignore .source.json")
    args = parser.parse_args()
    if unknown := set(args.names) - set(sources):
        parser.error(f"unknown source(s): {', '.join(sorted(unknown))}")
    for name in args.names or sources:
        fetch(name, sources[name], args.force)


if __name__ == "__main__":
    main()
