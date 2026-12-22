import hashlib
import math
import re

import httpx

from . import config

STOP = set("a an the is are was what whats who how do does i me my you your can could would "
           "please tell explain describe give about to of in on for it s".split())


def _demo(text, dim=256):
    """Word-overlap vectors so the app runs with zero setup. Not real semantic search."""
    vector = [0.0] * dim
    words = re.findall(r"[a-z0-9]+", text.lower())
    for word in [w for w in words if w not in STOP] or words or ["empty"]:
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector]


def model_name():
    return {"demo": "demo", "ollama": "nomic-embed-text",
            "openai": "text-embedding-3-small"}[config.EMBEDDINGS]


async def embed(client: httpx.AsyncClient, text):
    if config.EMBEDDINGS == "demo":
        return _demo(text)
    if config.EMBEDDINGS == "ollama":
        url, headers = f"{config.OLLAMA_URL}/v1/embeddings", {}
    else:
        url = "https://api.openai.com/v1/embeddings"
        headers = {"Authorization": f"Bearer {config.OPENAI_API_KEY}"}
    response = await client.post(url, headers=headers,
                                 json={"model": model_name(), "input": text})
    response.raise_for_status()
    return response.json()["data"][0]["embedding"]
