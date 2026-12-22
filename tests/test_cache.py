import os
import tempfile

os.environ.update(EMBEDDINGS="demo", DATA_DIR=tempfile.mkdtemp(), QDRANT_URL="",
                  THRESHOLD_GENERAL="0.92", THRESHOLD_CREATIVE="0.98")

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def ask(client, text, system="s", headers=None, **extra):
    return client.post("/v1/chat/completions", headers=headers or {}, json={
        "model": "demo", "messages": [{"role": "system", "content": system},
                                      {"role": "user", "content": text}], **extra})


def status(response):
    return response.headers["x-cache"]


def test_reworded_question_hits(client):
    first = ask(client, "What is Python?")
    second = ask(client, "Explain Python to me")
    assert (status(first), status(second)) == ("MISS", "HIT")
    assert second.json()["choices"][0]["message"] == first.json()["choices"][0]["message"]


def test_system_prompt_and_parameters_are_isolated(client):
    assert status(ask(client, "What is Python?", system="pirate")) == "MISS"
    assert status(ask(client, "What is Python?", temperature=0.1)) == "MISS"


def test_different_numbers_never_share(client):
    ask(client, "Is 7 a prime number?")
    assert status(ask(client, "Is 9 a prime number?")) == "MISS"


def test_streaming_miss_is_stored_and_replayed(client):
    first = ask(client, "What is Docker?", stream=True)
    second = ask(client, "What is Docker?", stream=True)
    assert (status(first), status(second)) == ("MISS", "HIT")
    assert first.text.endswith("data: [DONE]\n\n") and second.text.endswith("data: [DONE]\n\n")


def test_realtime_question_bypasses(client):
    assert status(ask(client, "What is the weather right now?")) == "BYPASS"


def test_feature_prompt_change_invalidates(client):
    header = {"X-Cache-Feature": "support"}
    ask(client, "What is Git?", system="v1", headers=header)
    ask(client, "What is Git?", system="v2", headers=header)
    assert status(ask(client, "What is Git?", system="v1", headers=header)) == "MISS"


def test_invalidate_and_stats(client):
    ask(client, "What is Redis?", headers={"X-Cache-Tag": "docs"})
    assert client.delete("/api/entries?tag=docs").json() == {"deleted": 1}
    assert client.delete("/api/entries").status_code == 400
    assert client.get("/api/stats").json()["hits"] >= 2
    assert "cache_requests_total" in client.get("/metrics").text


def test_other_websites_are_refused(client):
    assert ask(client, "hi", headers={"Origin": "https://evil.example"}).status_code == 403


def test_swapped_word_order_never_shares(client):
    ask(client, "Convert Celsius to Fahrenheit")
    assert status(ask(client, "Convert Fahrenheit to Celsius")) == "MISS"


def test_password(client, monkeypatch):
    from app import config
    monkeypatch.setattr(config, "APP_PASSWORD", "long-secret")
    assert client.get("/api/entries").status_code == 401
    assert client.get("/api/entries", auth=("me", "nope")).status_code == 401
    assert client.get("/api/entries", auth=("me", "long-secret")).status_code == 200
    assert ask(client, "hi", headers={"Authorization": "Bearer long-secret"}).status_code == 200
    assert client.get("/health").status_code == 200
