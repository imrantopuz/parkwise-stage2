"""Small concurrent load test against POST /chat.

    python scripts/loadtest.py --url http://localhost:8000 --users 4 --requests 40 [--provider gemini]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid

import httpx

QUESTIONS = [
    "What is the height limit on the upper floors?",
    "How much is parking for 2 hours and 10 minutes?",
    "How many free spaces are there right now?",
    "Do I need to book a charger or can I just plug in?",
    "Can I cancel my day pass and get my money back?",
    "Where can I park a camper van or a minibus?",
    "Is a charger free tomorrow from 10:00 to 11:00?",
    "How much does 1 hour of charging cost? I'm not a subscriber.",
]


def pct(values: list[float], p: float) -> float:
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def worker(client: httpx.AsyncClient, queue: asyncio.Queue, results: list, provider: str | None) -> None:
    session = uuid.uuid4().hex
    while True:
        try:
            q = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        payload = {"session_id": session, "message": q, **({"provider": provider} if provider else {})}
        t0 = time.perf_counter()
        try:
            r = await client.post("/chat", json=payload)
            ok = r.status_code == 200 and not r.json().get("llm_error")
        except httpx.HTTPError:
            ok = False
        results.append({"ok": ok, "ms": (time.perf_counter() - t0) * 1000})


async def main_async(args) -> dict:
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(QUESTIONS[i % len(QUESTIONS)])
    results: list = []
    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=args.url, timeout=600) as client:
        await asyncio.gather(*(worker(client, queue, results, args.provider) for _ in range(args.users)))
    wall = time.perf_counter() - t0
    lat = [r["ms"] for r in results]
    return {"users": args.users, "requests": len(results), "errors": sum(not r["ok"] for r in results),
            "throughput_rps": round(len(results) / wall, 3), "latency_ms": {
                "mean": round(statistics.mean(lat), 1), "p50": round(pct(lat, 50), 1),
                "p95": round(pct(lat, 95), 1), "max": round(max(lat), 1)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--provider", choices=["ollama", "gemini", "openai"], default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    summary = asyncio.run(main_async(args))
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
