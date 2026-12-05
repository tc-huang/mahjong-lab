"""Queries an OpenAI-compatible server (oMLX) for each item.

Usage:
    python run.py --mode no_think --work-dir outputs/vlm_omlx
    python run.py --mode think --work-dir outputs/vlm_omlx --ids C_ep90,D_ep90

Appends one record per item to <work-dir>/results_<mode>.jsonl and skips ids
already there, so an interrupted run resumes. Records with an "error" field
are failed requests: delete those lines and rerun to retry them.

The API key comes from $OMLX_API_KEY, else from auth.api_key in
~/.omlx/settings.json. It is sent only in the Authorization header and is
never printed or written to disk.
"""

import argparse
import base64
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import common

DEFAULT_MODEL = "Qwen4-35B-A3B-oQ6e-mtp"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
MAX_TOKENS = {"no_think": 1024, "think": 16000}


def api_key():
    key = os.environ.get("OMLX_API_KEY")
    if key:
        return key
    path = os.path.expanduser("~/.omlx/settings.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("auth", {}).get("api_key")
    return None


def build_body(it, work_dir, model, mode):
    content = []
    if "image" in it:
        with open(os.path.join(work_dir, it["image"]), "rb") as f:
            b = base64.b64encode(f.read()).decode()
        content.append(
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}
        )
    content.append({"type": "text", "text": it["prompt"]})
    return {
        "model": model,
        "temperature": 0,
        "max_tokens": MAX_TOKENS[mode],
        "chat_template_kwargs": {"enable_thinking": mode == "think"},
        "messages": [{"role": "user", "content": content}],
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=sorted(MAX_TOKENS), required=True)
    ap.add_argument(
        "--work-dir",
        default=common.default_work_dir(),
        help="holds items.jsonl and img/",
    )
    ap.add_argument("--items", help="items file; default <work-dir>/items.jsonl")
    ap.add_argument(
        "--out", help="results file; default <work-dir>/results_<mode>.jsonl"
    )
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--ids", help="comma-separated item ids to run; default all")
    ap.add_argument("--timeout", type=float, default=1800)
    args = ap.parse_args()

    items_path = args.items or os.path.join(args.work_dir, "items.jsonl")
    out_path = args.out or os.path.join(args.work_dir, f"results_{args.mode}.jsonl")
    url = args.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    key = api_key()
    if key:
        headers["Authorization"] = "Bearer " + key

    done = (
        {r["id"] for r in common.read_jsonl(out_path)}
        if os.path.exists(out_path)
        else set()
    )
    items = [it for it in common.read_jsonl(items_path) if it["id"] not in done]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [it for it in items if it["id"] in wanted]
    print(f"{len(items)} items to run -> {out_path}", flush=True)
    lock = Lock()

    def ask(it):
        body = json.dumps(build_body(it, args.work_dir, args.model, args.mode)).encode()
        t = time.time()
        err = None
        for _ in range(3):
            try:
                req = urllib.request.Request(url, body, headers)
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    r = json.load(resp)
                break
            except Exception as e:  # noqa: BLE001
                err = repr(e)
                time.sleep(5)
        else:
            r = {"error": err}
        choice = (r.get("choices") or [{}])[0]
        m = choice.get("message", {})
        rec = {
            "id": it["id"],
            "content": m.get("content"),
            "reasoning": m.get("reasoning_content") or m.get("reasoning"),
            "finish": choice.get("finish_reason"),
            "usage": r.get("usage"),
            "error": r.get("error"),
            "sec": time.time() - t,
        }
        with lock, open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            it["id"], round(rec["sec"], 1), "ERROR" if rec["error"] else "", flush=True
        )

    with ThreadPoolExecutor(args.concurrency) as ex:
        list(ex.map(ask, items))
    print("DONE", args.mode)


if __name__ == "__main__":
    main()
