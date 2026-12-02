"""A minimal client for OpenAI-compatible chat endpoints (vLLM, SGLang, hosted APIs), standard library only."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request


class ContextOverflow(Exception):
    """The request does not fit the model's context window."""


class LLM:
    """`model` as the endpoint names it. The base URL and key default to $OPENAI_BASE_URL and $OPENAI_API_KEY.
    `context` (tokens) sets how much history the runtime keeps; `sampling` is merged into every request."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, context: int = 131072,
                 max_tokens: int = 8192, sampling: dict | None = None, chars_per_token: float = 2.5):
        self.model, self.max_tokens, self.sampling = model, max_tokens, sampling or {}
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.context_chars = int((context - max_tokens) * chars_per_token)

    def complete(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int | None = None) -> dict:
        """The assistant message (content, reasoning, tool_calls) with the response's finish_reason and usage."""
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens or self.max_tokens} | self.sampling
        if tools:
            body |= {"tools": tools, "tool_choice": "auto"}
        headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {self.key}"} if self.key else {})
        req = urllib.request.Request(f"{self.url}/chat/completions", json.dumps(body).encode(), headers)
        for attempt in range(30):   # rides out a restarting server (about 25 minutes)
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    out = json.load(r)
                choice = out["choices"][0]
                return choice["message"] | {"finish_reason": choice.get("finish_reason"), "usage": out.get("usage") or {}}
            except urllib.error.HTTPError as e:
                text = e.read()
                if e.code == 400 and b"context" in text.lower():
                    raise ContextOverflow() from e
                if e.code == 400:
                    raise RuntimeError(f"bad request: {text[:300]!r}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError):
                pass
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"endpoint {self.url} failed repeatedly")

    def chat(self, prompt: str, max_tokens: int = 16384) -> str:
        msg = self.complete([{"role": "user", "content": prompt}], max_tokens=max_tokens)
        content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""
        return content if "```" in content or "```" not in reasoning else f"{reasoning}\n{content}"
