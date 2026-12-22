"""Vector index (Qdrant) plus a SQLite request log."""
import re
import sqlite3
import time
import uuid

from qdrant_client import QdrantClient, models

from . import config


def match(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


class VectorCache:
    def __init__(self, embedding_model):
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.client = (QdrantClient(url=config.QDRANT_URL) if config.QDRANT_URL
                       else QdrantClient(path=str(config.DATA_DIR / "qdrant")))
        self.name = "cache_" + re.sub(r"\W", "_", embedding_model)

    def _ensure(self, size):
        if not self.client.collection_exists(self.name):
            self.client.create_collection(self.name, vectors_config=models.VectorParams(
                size=size, distance=models.Distance.COSINE))

    def nearest(self, vector, namespace):
        self._ensure(len(vector))
        points = self.client.query_points(self.name, query=vector, limit=1, query_filter=models.Filter(
            must=[match("namespace", namespace),
                  models.FieldCondition(key="expires", range=models.Range(gt=time.time()))])).points
        return (points[0].id, points[0].score, points[0].payload) if points else None

    def add(self, vector, payload):
        self._ensure(len(vector))
        entry_id = str(uuid.uuid4())
        self.client.upsert(self.name, points=[models.PointStruct(id=entry_id, vector=vector, payload=payload)])
        return entry_id

    def touch(self, entry_id, payload):
        self.client.set_payload(self.name, {"hits": payload["hits"] + 1, "last_used": time.time()},
                                points=[entry_id])

    def entries(self):
        if not self.client.collection_exists(self.name):
            return []
        found, offset = [], None
        while True:
            points, offset = self.client.scroll(self.name, limit=256, offset=offset, with_payload=True)
            found += [{"id": p.id, **p.payload} for p in points]
            if offset is None:
                return found

    def delete(self, ids):
        if ids:
            self.client.delete(self.name, points_selector=models.PointIdsList(points=list(ids)))
        return len(ids)

    def evict(self):
        """Drop expired entries, then the least recently used ones above MAX_ENTRIES."""
        now = time.time()
        rows = self.entries()
        dead = [r["id"] for r in rows if r["expires"] <= now]
        live = sorted((r for r in rows if r["expires"] > now), key=lambda r: r["last_used"])
        dead += [r["id"] for r in live[:max(0, len(live) - config.MAX_ENTRIES)]]
        return self.delete(dead), len(rows) - len(dead)


class Log:
    def __init__(self):
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(config.DATA_DIR / "requests.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS requests(
              id INTEGER PRIMARY KEY, ts REAL, model TEXT, type TEXT, status TEXT,
              similarity REAL, threshold REAL, latency_ms REAL, cost REAL, saved REAL,
              prompt TEXT, nearest TEXT, verdict TEXT);
            CREATE TABLE IF NOT EXISTS thresholds(type TEXT PRIMARY KEY, value REAL);
            CREATE TABLE IF NOT EXISTS features(name TEXT PRIMARY KEY, system_hash TEXT);
        """)

    def query(self, sql, args=()):
        with self.db:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def add(self, **row):
        with self.db:
            cursor = self.db.execute(
                f"INSERT INTO requests({','.join(row)}) VALUES({','.join('?' * len(row))})",
                tuple(row.values()))
        return cursor.lastrowid

    def threshold(self, kind):
        found = self.query("SELECT value FROM thresholds WHERE type=?", (kind,))
        return found[0]["value"] if found else config.THRESHOLDS[kind]
