"""Send repeated and reworded questions through the proxy and report the savings.
Usage: python scripts/loadtest.py --requests 200 --model demo
"""
import argparse
import asyncio
import random
import statistics
import time

import httpx

TOPICS = ["Python", "Docker", "Redis", "Kubernetes", "Git", "SQL", "HTTP", "caching", "embeddings",
          "FastAPI", "Linux", "DNS", "OAuth", "TCP", "JSON", "recursion", "hashing", "queues",
          "indexing", "vectors"]
FORMS = ["What is {}?", "Explain {} to me", "Can you describe {}?", "Tell me about {}"]


def percentile(values, p):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--model", default="demo")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    gate, results = asyncio.Semaphore(args.concurrency), []

    async with httpx.AsyncClient(base_url=args.url, timeout=180) as client:
        async def one():
            question = random.choice(FORMS).format(random.choice(TOPICS))
            async with gate:
                start = time.perf_counter()
                response = await client.post("/v1/chat/completions", json={
                    "model": args.model, "messages": [{"role": "user", "content": question}]})
                status = response.headers.get("x-cache") if response.is_success else "ERROR"
                results.append((status, (time.perf_counter() - start) * 1000))

        await asyncio.gather(*(one() for _ in range(args.requests)))
        stats = (await client.get("/api/stats")).json()

    hits = sum(s == "HIT" for s, _ in results)
    print(f"Requests: {len(results)}  hits: {hits}  hit rate: {hits / len(results):.0%}  "
          f"errors: {sum(s == 'ERROR' for s, _ in results)}")
    for name in ("HIT", "MISS"):
        times = [t for s, t in results if s == name]
        if times:
            print(f"{name:4}  median {statistics.median(times):7.0f} ms   p95 {percentile(times, 95):7.0f} ms")
    print(f"All-time estimated saved: ${stats['saved']:.6f}   spent: ${stats['spent']:.6f}")


asyncio.run(main())
