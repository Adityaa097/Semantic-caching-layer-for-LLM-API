"""What may be cached, for how long, and how strict the match must be."""
import hashlib
import json
import re

# Request fields that do not change what the answer should be.
IGNORED = {"messages", "stream", "stream_options", "user", "metadata", "store"}


def text_of(message):
    content = message.get("content")
    return content if isinstance(content, str) else ""


def bypass_reason(body):
    messages = body.get("messages") or []
    if not messages or messages[-1].get("role") != "user":
        return "last message is not from the user"
    if any(not isinstance(m.get("content"), str) for m in messages):
        return "non-text content"
    if body.get("tools") or body.get("functions"):
        return "tool calling"
    if (body.get("n") or 1) > 1:
        return "n > 1"
    if re.search(r"\b(right now|stock price|current time|what time|weather)\b",
                 text_of(messages[-1]), re.I):
        return "real-time question"
    return None


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def system_hash(body):
    return digest([text_of(m) for m in body["messages"] if m.get("role") in ("system", "developer")])


def namespace(provider, body):
    """Entries are only shared when everything except the last user message is identical."""
    params = {k: v for k, v in body.items() if k not in IGNORED}
    return digest([provider, params, body["messages"][:-1]])


def request_type(body):
    text = " ".join(text_of(m) for m in body["messages"]).lower()
    if re.search(r"\b(classify|categori[sz]e|label|sentiment|yes or no)\b", text):
        return "classification"
    if re.search(r"\b(poem|story|brainstorm|creative|slogan|joke|lyrics)\b", text):
        return "creative"
    return "general"


def ttl_for(prompt):
    if re.search(r"\b(today|latest|current|currently|this (week|month|year)|news|recent|now)\b",
                 prompt, re.I):
        return "short", 3600
    return "long", 86400


def _signature(text):
    """Numbers and negations: embeddings barely notice them, but they flip the answer."""
    lower = text.lower()
    numbers = sorted(re.findall(r"\d+(?:\.\d+)?", lower))
    negations = len(re.findall(r"\b(not|no|never|without|except)\b|n't\b", lower))
    return numbers, negations % 2


def _swapped(a, b):
    """Same words, different order: "Celsius to Fahrenheit" is not "Fahrenheit to Celsius"."""
    x, y = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    return x != y and sorted(x) == sorted(y)


def safe_match(a, b):
    if _swapped(a, b):
        return False
    return _signature(a) == _signature(b)
