import asyncio
import base64
import json
import secrets
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from . import config, embeddings, policies, providers
from .store import Log, VectorCache

REQUESTS = Counter("cache_requests_total", "Requests", ["status", "model"])
LATENCY = Histogram("cache_latency_seconds", "Total latency", ["status"],
                    buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2, 5, 10, 30))
SIMILARITY = Histogram("cache_similarity", "Nearest neighbour similarity",
                       buckets=(.5, .7, .8, .85, .88, .9, .92, .94, .96, .98, 1.0))
SAVED = Counter("cache_cost_saved_usd_total", "Estimated dollars saved")
SPENT = Counter("cache_cost_spent_usd_total", "Estimated dollars spent")
ENTRIES = Gauge("cache_entries", "Entries in the cache")
EVICTED = Counter("cache_evictions_total", "Entries evicted")


def sweep(app):
    removed, remaining = app.state.cache.evict()
    EVICTED.inc(removed)
    ENTRIES.set(remaining)


@asynccontextmanager
async def lifespan(app):
    app.state.http = httpx.AsyncClient(timeout=120)
    app.state.cache = VectorCache(embeddings.model_name())
    app.state.log = Log()

    async def sweeper():
        while True:
            sweep(app)
            await asyncio.sleep(60)

    task = asyncio.create_task(sweeper())
    yield
    task.cancel()
    await app.state.http.aclose()
    app.state.cache.client.close()
    app.state.log.db.close()


app = FastAPI(title="Semantic Cache", lifespan=lifespan)


@app.middleware("http")
async def local_guard(request: Request, call_next):
    # Stops other websites open in your browser from spending your API credits.
    origin = request.headers.get("origin")
    if request.method in ("POST", "DELETE") and origin and \
            origin.split("//")[-1] != request.headers.get("host"):
        return JSONResponse({"error": {"message": "cross-origin request refused"}}, status_code=403)
    if config.APP_PASSWORD and request.url.path not in ("/health", "/metrics") \
            and not has_password(request.headers.get("authorization", "")):
        return JSONResponse({"error": {"message": "password required"}}, status_code=401,
                            headers={"WWW-Authenticate": 'Basic realm="Semantic Cache"'})
    return await call_next(request)


def has_password(header):
    """Browsers send Basic (any username); OpenAI clients send the password as the API key."""
    scheme, _, value = header.partition(" ")
    if scheme.lower() == "basic":
        try:
            value = base64.b64decode(value).decode().partition(":")[2]
        except ValueError:
            return False
    return secrets.compare_digest(value.encode(), config.APP_PASSWORD.encode())


def sse(data):
    return f"data: {json.dumps(data)}\n\n"


class Context:
    """Everything about one request, so it can be logged and cached at the end."""

    def __init__(self, request, body):
        self.started = time.perf_counter()
        self.body, self.model = body, body["model"]
        self.provider = providers.route(self.model)
        self.log, self.cache = request.app.state.log, request.app.state.cache
        self.tag = request.headers.get("x-cache-tag", "")
        self.feature = request.headers.get("x-cache-feature", "")
        self.status, self.reason = "BYPASS", ""
        self.vector = self.similarity = self.nearest_prompt = self.threshold = None
        self.entry_id, self.kind, self.prompt, self.row_id = None, "general", "", None

    def finish(self, cost=0.0, saved=0.0):
        seconds = time.perf_counter() - self.started
        REQUESTS.labels(self.status, self.model if self.model in config.PRICES else self.provider).inc()
        LATENCY.labels(self.status).observe(seconds)
        SPENT.inc(cost)
        SAVED.inc(saved)
        self.row_id = self.log.add(
            ts=time.time(), model=self.model, type=self.kind, status=self.status,
            similarity=self.similarity, threshold=self.threshold, latency_ms=seconds * 1000,
            cost=cost, saved=saved, prompt=self.prompt[:2000], nearest=(self.nearest_prompt or "")[:2000])

    def headers(self):
        headers = {"X-Cache": self.status}
        if self.similarity is not None:
            headers["X-Cache-Similarity"] = f"{self.similarity:.4f}"
        if self.threshold is not None:
            headers["X-Cache-Threshold"] = f"{self.threshold:.3f}"
        if self.entry_id:
            headers["X-Cache-Entry"] = self.entry_id
        if self.row_id:
            headers["X-Cache-Request"] = str(self.row_id)
        if self.reason:
            headers["X-Cache-Reason"] = self.reason
        return headers

    def invalidate_old_prompt(self):
        """A named feature changed its system prompt: remove the answers made with the old one."""
        current = policies.system_hash(self.body)
        old = self.log.query("SELECT system_hash FROM features WHERE name=?", (self.feature,))
        if old and old[0]["system_hash"] != current:
            self.cache.delete([e["id"] for e in self.cache.entries() if e["feature"] == self.feature])
        self.log.query("INSERT OR REPLACE INTO features VALUES(?,?)", (self.feature, current))

    async def lookup(self, http):
        """Returns the cached payload on a hit, otherwise None."""
        self.reason = policies.bypass_reason(self.body) or ""
        if self.reason:
            return None
        self.prompt = self.body["messages"][-1]["content"]
        self.kind = policies.request_type(self.body)
        if self.feature:
            self.invalidate_old_prompt()
        try:
            self.vector = await embeddings.embed(http, self.prompt)
            found = self.cache.nearest(self.vector, policies.namespace(self.provider, self.body))
        except Exception as error:  # a broken cache must never break the app
            self.reason = f"cache unavailable: {type(error).__name__}"
            self.vector = None
            return None
        self.status, self.threshold = "MISS", self.log.threshold(self.kind)
        if not found:
            return None
        entry_id, self.similarity, payload = found
        self.nearest_prompt = payload["prompt"]
        SIMILARITY.observe(self.similarity)
        if self.similarity >= self.threshold - 1e-6:
            if policies.safe_match(self.prompt, payload["prompt"]):
                self.status, self.entry_id = "HIT", entry_id
                self.cache.touch(entry_id, payload)
                return payload
            self.reason = "safety guard: numbers, negation or word order differ"
        return None

    def store(self, content, usage, finish):
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        spent = config.cost(self.model, prompt_tokens, completion_tokens)
        if self.vector is not None and finish == "stop" and content:
            tier, seconds = policies.ttl_for(self.prompt)
            now = time.time()
            self.entry_id = self.cache.add(self.vector, {
                "namespace": policies.namespace(self.provider, self.body),
                "system_hash": policies.system_hash(self.body), "model": self.model,
                "prompt": self.prompt, "content": content, "usage": usage, "finish_reason": finish,
                "created": now, "expires": now + seconds, "last_used": now, "ttl_tier": tier,
                "hits": 0, "tag": self.tag, "feature": self.feature})
            ENTRIES.inc()
        self.finish(cost=spent)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    if "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(415, "Send Content-Type: application/json")
    body = await request.json()
    if not isinstance(body.get("model"), str) or not isinstance(body.get("messages"), list):
        raise HTTPException(400, "model and messages are required")
    ctx = Context(request, body)
    http = request.app.state.http
    cached = await ctx.lookup(http)
    wants_stream = bool(body.get("stream"))

    if cached:
        usage = cached["usage"]
        ctx.finish(saved=config.cost(ctx.model, usage.get("prompt_tokens", 0),
                                     usage.get("completion_tokens", 0)))
        if not wants_stream:
            answer = providers.completion(ctx.model, cached["content"],
                                          usage.get("prompt_tokens", 0),
                                          usage.get("completion_tokens", 0))
            return JSONResponse(answer, headers=ctx.headers())

        async def replay():
            yield sse(providers.chunk(ctx.model, {"role": "assistant", "content": cached["content"]}))
            yield sse(providers.chunk(ctx.model, {}, "stop"))
            yield "data: [DONE]\n\n"

        return StreamingResponse(replay(), media_type="text/event-stream", headers=ctx.headers())

    try:
        if not wants_stream:
            answer = await providers.complete(http, ctx.provider, body)
            choice = answer["choices"][0]
            ctx.store(choice["message"].get("content"), answer.get("usage") or {},
                      choice.get("finish_reason"))
            return JSONResponse(answer, headers=ctx.headers())

        source = providers.stream(http, ctx.provider, body)
        first = await anext(source)  # surfaces provider errors before the response starts
    except providers.ProviderError as error:
        return JSONResponse({"error": {"message": error.message}}, status_code=error.status)
    except (httpx.HTTPError, StopAsyncIteration) as error:
        return JSONResponse({"error": {"message": f"Could not reach {ctx.provider}: {error!r}. "
                                       "Is it running?"}}, status_code=502)

    async def relay():
        parts, usage, finish = [], {}, None

        async def chunks():
            yield first
            async for item in source:
                yield item

        async for item in chunks():
            usage = item.get("usage") or usage
            for choice in item.get("choices", []):
                parts.append(choice.get("delta", {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
            yield sse(item)
        # Only reached when the stream ran to the end, so partial answers are never cached.
        ctx.store("".join(parts), usage, finish)
        yield "data: [DONE]\n\n"

    return StreamingResponse(relay(), media_type="text/event-stream", headers=ctx.headers())


@app.get("/")
def home():
    return FileResponse(config.ROOT / "app" / "static" / "index.html")


@app.get("/api/config")
def settings():
    return {"embeddings": config.EMBEDDINGS, "default_model": config.DEFAULT_MODEL}


@app.get("/api/stats")
def stats(request: Request):
    log = request.app.state.log
    total = log.query("""SELECT COUNT(*) requests, SUM(status='HIT') hits, SUM(status='MISS') misses,
        SUM(status='BYPASS') bypassed, COALESCE(SUM(cost),0) spent, COALESCE(SUM(saved),0) saved,
        AVG(CASE WHEN status='HIT' THEN latency_ms END) hit_ms,
        AVG(CASE WHEN status='MISS' THEN latency_ms END) miss_ms FROM requests""")[0]
    answered = (total["hits"] or 0) + (total["misses"] or 0)
    total["hit_rate"] = (total["hits"] or 0) / answered if answered else 0
    total["entries"] = len(request.app.state.cache.entries())
    total["thresholds"] = {k: log.threshold(k) for k in config.THRESHOLDS}
    return total


@app.get("/api/entries")
def entries(request: Request):
    rows = sorted(request.app.state.cache.entries(), key=lambda r: -r["created"])[:200]
    return [{k: r[k] for k in ("id", "model", "prompt", "content", "hits", "ttl_tier",
                               "expires", "tag", "system_hash")} for r in rows]


@app.delete("/api/entries")
def invalidate(request: Request, id: str = "", model: str = "", tag: str = "",
               system_hash: str = "", prefix: str = "", all: bool = False):
    wanted = {"id": id, "model": model, "tag": tag, "system_hash": system_hash}
    wanted = {k: v for k, v in wanted.items() if v}
    if not (wanted or prefix or all):
        raise HTTPException(400, "Say what to delete: id, model, tag, system_hash, prefix or all=true")
    cache = request.app.state.cache
    ids = [e["id"] for e in cache.entries()
           if all or (all_match(e, wanted) and e["prompt"].startswith(prefix))]
    deleted = cache.delete(ids)
    ENTRIES.set(len(cache.entries()))
    return {"deleted": deleted}


def all_match(entry, wanted):
    for key, value in wanted.items():
        if entry[key] != value:
            return False
    return True


@app.get("/api/tuner")
def tuner(request: Request):
    """Replays logged similarity scores against other thresholds."""
    rows = request.app.state.log.query(
        "SELECT similarity, verdict FROM requests WHERE status IN ('HIT','MISS')")
    result = []
    for threshold in (0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.98, 0.99):
        hits = [r for r in rows if r["similarity"] is not None and r["similarity"] >= threshold - 1e-6]
        rated = [r for r in hits if r["verdict"]]
        result.append({"threshold": threshold, "hit_rate": len(hits) / len(rows) if rows else 0,
                       "rated": len(rated),
                       "wrong": sum(r["verdict"] == "wrong" for r in rated)})
    return result


@app.get("/api/near-misses")
def near_misses(request: Request):
    return request.app.state.log.query(
        """SELECT prompt, nearest, similarity, threshold FROM requests
           WHERE status='MISS' AND similarity >= threshold - 0.07 AND similarity < threshold
           ORDER BY similarity DESC LIMIT 50""")


@app.post("/api/feedback/{request_id}")
def feedback(request: Request, request_id: int, verdict: str):
    log = request.app.state.log
    row = log.query("SELECT * FROM requests WHERE id=?", (request_id,))
    if not row or row[0]["status"] != "HIT" or verdict not in ("good", "wrong"):
        raise HTTPException(400, "Feedback needs a cache hit and verdict=good or wrong")
    log.query("UPDATE requests SET verdict=? WHERE id=?", (verdict, request_id))
    kind = row[0]["type"]
    if verdict == "wrong" and row[0]["similarity"] < 0.999:
        # Adaptive threshold: be stricter than the match that gave a wrong answer.
        value = min(0.999, max(log.threshold(kind), row[0]["similarity"] + 0.005))
        log.query("INSERT OR REPLACE INTO thresholds VALUES(?,?)", (kind, value))
    return {"type": kind, "threshold": log.threshold(kind)}


@app.delete("/api/thresholds")
def reset_thresholds(request: Request):
    request.app.state.log.query("DELETE FROM thresholds")
    return {"ok": True}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    return {"ok": True}
