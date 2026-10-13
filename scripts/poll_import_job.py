"""Poll a persistent import job without uploading the document again."""
from __future__ import annotations

import argparse
import json
import time

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_id")
    parser.add_argument("--base", default="http://127.0.0.1:8780")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()
    url = f"{args.base.rstrip('/')}/api/imports/{args.job_id}"
    last = None
    started = time.time()
    with httpx.Client(timeout=30) as client:
        while time.time() - started < args.seconds:
            response = client.get(url)
            response.raise_for_status()
            job = response.json()
            progress = job.get("progress", {})
            state = (job.get("status"), progress.get("processedPages"), job.get("chunkCount"))
            if state != last:
                print(json.dumps({
                    "status": job.get("status"),
                    "progress": progress,
                    "chunkCount": job.get("chunkCount"),
                    "failureReason": job.get("failureReason"),
                }, ensure_ascii=False), flush=True)
                last = state
            if job.get("status") in {"ready", "failed", "cancelled"}:
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
