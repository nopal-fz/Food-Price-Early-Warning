"""Small load test against a running API: N requests at fixed concurrency, latency percentiles.

    uv run python scripts/load_test.py --url http://localhost:8000 --n 2000 --concurrency 50
"""

import argparse
import asyncio
import random
import time

import httpx
import numpy as np


async def main(url: str, n: int, concurrency: int) -> None:
    paths = ["/alerts", "/alerts?min_risk=0.05&limit=100", "/health"] + [f"/risk/{p}" for p in range(1, 35)]
    sem, lat, errors = asyncio.Semaphore(concurrency), [], 0

    async with httpx.AsyncClient(base_url=url, timeout=10) as client:
        async def one() -> None:
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                r = await client.get(random.choice(paths))
                lat.append((time.perf_counter() - t) * 1000)
                errors += r.status_code >= 500

        start = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        wall = time.perf_counter() - start

    p50, p95, p99 = np.percentile(lat, [50, 95, 99])
    print(f"{n} request, konkurensi {concurrency}: {n / wall:.0f} req/s, p50 {p50:.0f} ms, p95 {p95:.0f} ms, "
          f"p99 {p99:.0f} ms, error 5xx {errors}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=50)
    a = ap.parse_args()
    asyncio.run(main(a.url, a.n, a.concurrency))
