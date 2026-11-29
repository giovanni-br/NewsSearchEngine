"""Load test against a running API: latency p50/p95, throughput, timeout rate.

python -m newssearch.eval.loadtest --url http://127.0.0.1:8000 --levels 1,4,8 --n 120

Queries are the fixed hand-written benchmark list (never the eval set), cycled.
Each level sends ``n`` requests with ``c`` concurrent workers after a warm-up.
Outcomes: ok (200), server_timeout (504 from the API's own deadline), client_timeout
(no answer within --client-timeout), error (anything else).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from newssearch.eval.bench_latency import QUERIES


async def _wait_healthy(client: httpx.AsyncClient, url: str, wait_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + wait_s
    while True:
        try:
            r = await client.get(f"{url}/health")
            if r.status_code == 200:
                body: dict[str, Any] = r.json()
                return body
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError(f"API at {url} not healthy after {wait_s}s")
        await asyncio.sleep(1)


async def _level(
    client: httpx.AsyncClient, url: str, concurrency: int, n: int, k: int
) -> dict[str, Any]:
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(n):
        queue.put_nowait(QUERIES[i % len(QUERIES)])
    lat_ok: list[float] = []
    outcomes: Counter[str] = Counter()

    async def worker() -> None:
        while not queue.empty():
            q = queue.get_nowait()
            t0 = time.perf_counter()
            try:
                r = await client.post(f"{url}/v1/search", json={"query": q, "k": k})
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code == 200:
                    outcomes["ok"] += 1
                    lat_ok.append(ms)
                    if r.json().get("reranked"):
                        outcomes["reranked"] += 1
                elif r.status_code == 504:
                    outcomes["server_timeout"] += 1
                else:
                    outcomes["error"] += 1
            except httpx.TimeoutException:
                outcomes["client_timeout"] += 1
            except httpx.HTTPError:
                outcomes["error"] += 1

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    lat_ok.sort()

    def pct(p: float) -> float | None:
        return round(lat_ok[int(p * (len(lat_ok) - 1))], 1) if lat_ok else None

    return {
        "concurrency": concurrency,
        "requests": n,
        "outcomes": dict(outcomes),
        "timeout_rate": round((outcomes["server_timeout"] + outcomes["client_timeout"]) / n, 4),
        "error_rate": round(outcomes["error"] / n, 4),
        "throughput_rps": round(outcomes["ok"] / wall, 2),
        "reranked_share": round(outcomes["reranked"] / outcomes["ok"], 3) if outcomes["ok"] else 0,
        "p50_ms": pct(0.5),
        "p95_ms": pct(0.95),
        "mean_ms": round(statistics.fmean(lat_ok), 1) if lat_ok else None,
        "wall_s": round(wall, 1),
    }


async def _main(args: argparse.Namespace) -> dict[str, Any]:
    timeout = httpx.Timeout(args.client_timeout)
    limits = httpx.Limits(max_connections=max(args.levels) + 2)
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        health = await _wait_healthy(client, args.url, args.wait)
        for q in QUERIES[:5]:  # warm-up
            await client.post(f"{args.url}/v1/search", json={"query": q, "k": args.k})
        rows = []
        for c in args.levels:
            rows.append(await _level(client, args.url, c, args.n, args.k))
            print(json.dumps(rows[-1]))
    return {"health": health, "k": args.k, "client_timeout_s": args.client_timeout, "levels": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--levels", type=lambda s: [int(x) for x in s.split(",")], default=[1, 4, 8])
    ap.add_argument("--n", type=int, default=120, help="requests per concurrency level")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--client-timeout", type=float, default=10.0)
    ap.add_argument("--wait", type=float, default=180.0, help="seconds to wait for /health")
    ap.add_argument("--out", type=Path, default=Path("data/bench/load.json"))
    args = ap.parse_args()
    report = asyncio.run(_main(args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
