"""Every provider is turned into the OpenAI chat-completions shape."""
import asyncio
import json
import re
import time
import uuid

import httpx

from . import config


class ProviderError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


def route(model):
    if model.startswith("demo"):
        return "demo"
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("gpt-oss") or model.startswith("ollama/"):
        return "ollama"
    if re.match(r"(gpt|o\d|chatgpt)", model):
        return "openai"
    return "ollama"


def completion(model, content, prompt_tokens, completion_tokens, finish="stop"):
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
        "created": int(time.time()), "model": model,
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
    }


def chunk(model, delta, finish=None, usage=None):
    data = {"id": "chatcmpl-stream", "object": "chat.completion.chunk",
            "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        data["usage"] = usage
    return data


def _openai_style(provider, body):
    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise ProviderError(400, "OPENAI_API_KEY is empty. Add it to .env and restart.")
        return ("https://api.openai.com/v1/chat/completions",
                {"Authorization": f"Bearer {config.OPENAI_API_KEY}"}, body)
    return (f"{config.OLLAMA_URL}/v1/chat/completions", {},
            {**body, "model": body["model"].removeprefix("ollama/")})


def _anthropic(body):
    if not config.ANTHROPIC_API_KEY:
        raise ProviderError(400, "ANTHROPIC_API_KEY is empty. Add it to .env and restart.")
    system = "\n".join(m["content"] for m in body["messages"]
                       if m["role"] in ("system", "developer"))
    out = {"model": body["model"],
           "max_tokens": body.get("max_completion_tokens") or body.get("max_tokens") or 1024,
           "messages": [m for m in body["messages"] if m["role"] in ("user", "assistant")]}
    if system:
        out["system"] = system
    for key in ("temperature", "top_p"):
        if body.get(key) is not None:
            out[key] = body[key]
    headers = {"x-api-key": config.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01"}
    return "https://api.anthropic.com/v1/messages", headers, out


def _demo_answer(body):
    question = body["messages"][-1]["content"]
    return (f"[demo model - no real AI] Simulated answer to: {question}",
            max(1, sum(len(str(m.get("content"))) for m in body["messages"]) // 4))


FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


async def complete(client: httpx.AsyncClient, provider, body):
    model = body["model"]
    if provider == "demo":
        await asyncio.sleep(0.8)
        text, tokens = _demo_answer(body)
        return completion(model, text, tokens, len(text) // 4)
    body = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
    url, headers, payload = (_anthropic(body) if provider == "anthropic"
                             else _openai_style(provider, body))
    response = await client.post(url, headers=headers, json=payload)
    if response.status_code >= 400:
        raise ProviderError(response.status_code, response.text[:500])
    data = response.json()
    if provider != "anthropic":
        return data
    text = "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")
    return completion(model, text, data["usage"]["input_tokens"], data["usage"]["output_tokens"],
                      FINISH.get(data.get("stop_reason"), data.get("stop_reason")))


async def stream(client: httpx.AsyncClient, provider, body):
    """Yields OpenAI-style chunk dicts."""
    model = body["model"]
    if provider == "demo":
        text, tokens = _demo_answer(body)
        for word in text.split(" "):
            await asyncio.sleep(0.04)
            yield chunk(model, {"content": word + " "})
        yield chunk(model, {}, "stop", {"prompt_tokens": tokens, "completion_tokens": len(text) // 4})
        return
    if provider == "anthropic":
        url, headers, payload = _anthropic(body)
        payload["stream"] = True
    else:
        url, headers, payload = _openai_style(provider, body)
        payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    async with client.stream("POST", url, headers=headers, json=payload) as response:
        if response.status_code >= 400:
            raise ProviderError(response.status_code,
                                (await response.aread()).decode(errors="replace")[:500])
        prompt_tokens = 0
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                return
            event = json.loads(raw)
            if provider != "anthropic":
                yield event
            elif event["type"] == "message_start":
                prompt_tokens = event["message"]["usage"]["input_tokens"]
            elif event["type"] == "content_block_delta" and event["delta"]["type"] == "text_delta":
                yield chunk(model, {"content": event["delta"]["text"]})
            elif event["type"] == "message_delta":
                reason = event["delta"].get("stop_reason")
                yield chunk(model, {}, FINISH.get(reason, reason),
                            {"prompt_tokens": prompt_tokens,
                             "completion_tokens": event["usage"]["output_tokens"]})
            elif event["type"] == "error":
                raise ProviderError(502, json.dumps(event["error"]))
