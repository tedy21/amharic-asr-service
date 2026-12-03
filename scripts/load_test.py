"""Submit N files at once to POST /v1/jobs, wait for all of them, and report.

    uv run python scripts/load_test.py --key amh_... --n 10 data/smoke/audio/*.wav

Phase 3 target: 10 files at once with 2 workers, 0 failures. Also checks the submit
endpoint's p95 latency against the 500 ms target. Exits 1 if any job failed.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle, islice
from pathlib import Path

import httpx


def submit(client: httpx.Client, path: Path) -> tuple[str | None, float, str]:
    t0 = time.perf_counter()
    with path.open("rb") as f:
        resp = client.post("/v1/jobs", files={"file": (path.name, f)})
    latency = time.perf_counter() - t0
    if resp.status_code != 202:
        return None, latency, f"HTTP {resp.status_code}: {resp.text[:200]}"
    return resp.json()["job_id"], latency, ""


def wait(client: httpx.Client, job_id: str, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["status"] in ("done", "failed", "expired"):
            return job
        time.sleep(1)
    return {"job_id": job_id, "status": "timeout"}


def p95(values: list[float]) -> float:
    return statistics.quantiles(values, n=20)[-1] if len(values) > 1 else values[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Load test POST /v1/jobs")
    parser.add_argument("files", nargs="+", type=Path, help="audio files (reused if fewer than N)")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--key", required=True, help="API key")
    parser.add_argument("--n", type=int, default=10, help="jobs to submit at once")
    parser.add_argument("--timeout", type=float, default=900, help="seconds to wait for all")
    args = parser.parse_args(argv)

    files = list(islice(cycle(args.files), args.n))
    total_audio = 0.0
    with httpx.Client(base_url=args.url, headers={"X-API-Key": args.key}, timeout=60) as client:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.n) as pool:
            submitted = list(pool.map(lambda p: submit(client, p), files))
        latencies = [lat for _, lat, _ in submitted]
        job_ids = [job_id for job_id, _, _ in submitted if job_id]
        with ThreadPoolExecutor(max_workers=args.n) as pool:
            jobs = list(pool.map(lambda j: wait(client, j, args.timeout), job_ids))
        wall = time.perf_counter() - t0

    print(f"{'file':<28} {'status':<8} {'audio s':>8} {'attempts':>8}  error")
    for path, (job_id, _, err) in zip(files, submitted, strict=True):
        job = next((j for j in jobs if j.get("job_id") == job_id), None)
        status = job["status"] if job else "rejected"
        audio = job.get("audio_seconds", 0) if job else 0
        total_audio += audio or 0
        error = err or (job.get("error") or "" if job else "")
        attempts = job.get("attempts", 0) if job else 0
        print(f"{path.name[:28]:<28} {status:<8} {audio:>8.1f} {attempts:>8}  {error}")

    failures = args.n - sum(1 for j in jobs if j["status"] == "done")
    print()
    print(f"Jobs: {args.n}   failures: {failures}")
    print(
        f"Submit latency: p50 {statistics.median(latencies) * 1000:.0f} ms, "
        f"p95 {p95(latencies) * 1000:.0f} ms (target < 500 ms)"
    )
    print(
        f"Wall time: {wall:.1f} s for {total_audio:.1f} s of audio "
        f"({total_audio / wall:.2f}x real time overall)"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
