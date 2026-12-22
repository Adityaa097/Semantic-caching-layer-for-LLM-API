"""Measure which threshold suits YOUR embedding model, using pairs labelled by hand.
Usage: python scripts/eval_threshold.py     (add your own pairs to PAIRS)
"""
import asyncio
import math
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config, embeddings, policies  # noqa: E402

PAIRS = [  # (question A, question B, should they share an answer?)
    ("What is Python?", "Explain Python to me", True),
    ("How do I reset my password?", "I forgot my password, how can I change it?", True),
    ("What is your refund policy?", "Can I get my money back?", True),
    ("How do I delete a git branch?", "Remove a branch in git", True),
    ("What is the capital of France?", "Which city is France's capital?", True),
    ("How do I cancel my subscription?", "I want to stop my subscription", True),
    ("What is Python?", "What is Java?", False),
    ("How do I reset my password?", "How do I reset my router?", False),
    ("How do I delete a git branch?", "How do I create a git branch?", False),
    ("What is the capital of France?", "What is the capital of Germany?", False),
    ("How do I cancel my subscription?", "How do I upgrade my subscription?", False),
    ("Convert Celsius to Fahrenheit", "Convert Fahrenheit to Celsius", False),
]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


async def main():
    async with httpx.AsyncClient(timeout=120) as client:
        scored = []
        for a, b, same in PAIRS:
            score = cosine(await embeddings.embed(client, a), await embeddings.embed(client, b))
            scored.append((score, same and policies.safe_match(a, b), same))
            print(f"{score:.3f}  {'same     ' if same else 'different'}  {a!r} / {b!r}")
    print(f"\nEmbeddings: {config.EMBEDDINGS}\nthreshold  good hits  WRONG hits")
    for t in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
        good = sum(s >= t and same for s, _, same in scored)
        wrong = sum(s >= t and not same for s, _, same in scored)
        print(f"{t:>9}  {good:>9}  {wrong:>10}")
    print("\nPick the lowest threshold with 0 wrong hits, then put it in .env.")


asyncio.run(main())
