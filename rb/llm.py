"""Model clients. `LLM` talks to OpenAI-compatible chat endpoints (vLLM, SGLang, hosted APIs) with the standard library;
`Claude` talks to the Anthropic API through the official SDK. Both take and return OpenAI-shaped messages, so the
runtime does not depend on the provider. `make(model, ...)` picks the client from the model name."""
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


class Claude(LLM):
    """Claude through the Anthropic API (`pip install anthropic`; the key comes from $ANTHROPIC_API_KEY).
    `sampling` is merged into every request, e.g. {"output_config": {"effort": "high"}}. Earlier thinking blocks are not
    replayed, because the runtime elides old turns to fit the context window and an edited history invalidates them.
    A request that the model declines is retried on a fallback model chosen by the API."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, context: int = 1_000_000,
                 max_tokens: int = 16000, sampling: dict | None = None, chars_per_token: float = 3.5):
        import anthropic
        super().__init__(model, base_url, api_key, context, max_tokens, sampling, chars_per_token)
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url, max_retries=10, timeout=900)

    def complete(self, messages: list[dict], tools: list[dict] | None = None, max_tokens: int | None = None) -> dict:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {"model": self.model, "max_tokens": max_tokens or self.max_tokens, "messages": _to_anthropic(messages),
                "betas": ["server-side-fallback-2026-07-01"],
                "extra_body": {"fallbacks": "default", "cache_control": {"type": "ephemeral"}} | self.sampling}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                              "input_schema": t["function"]["parameters"]} for t in tools]
        try:
            r = self.client.beta.messages.create(**body)
        except self.anthropic.BadRequestError as e:
            if "too long" in str(e) or "context" in str(e).lower():
                raise ContextOverflow() from e
            raise RuntimeError(f"bad request: {str(e)[:300]}") from e
        calls = [{"id": b.id, "type": "function", "function": {"name": b.name, "arguments": json.dumps(b.input)}}
                 for b in r.content if b.type == "tool_use"]
        return {"content": "".join(b.text for b in r.content if b.type == "text"), "tool_calls": calls,
                "finish_reason": {"max_tokens": "length", "tool_use": "tool_calls"}.get(r.stop_reason, r.stop_reason),
                "usage": {"prompt_tokens": r.usage.input_tokens, "completion_tokens": r.usage.output_tokens}}


def _to_anthropic(messages: list[dict]) -> list[dict]:
    """OpenAI-shaped turns to Anthropic messages: tool calls become tool_use blocks, tool outputs tool_result blocks
    in the next user message."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if (m.get("content") or "").strip() else []
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                        "input": json.loads(c["function"]["arguments"] or "{}")} for c in m.get("tool_calls", [])]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no output)"}]})
        elif m["role"] in ("user", "tool"):
            block = ({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"] or "(no output)"}
                     if m["role"] == "tool" else {"type": "text", "text": m["content"] or "(empty)"})
            if out and out[-1]["role"] == "user":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return out


def make(model: str, base_url: str | None = None, context: int | None = None, sampling: dict | None = None) -> LLM:
    """Claude models (claude-*) go to the Anthropic API; any other model to an OpenAI-compatible endpoint."""
    if model.startswith("claude-"):
        return Claude(model, base_url, context=context or 1_000_000, sampling=sampling)
    return LLM(model, base_url, context=context or 131072,
               sampling={"temperature": 1.0, "top_p": 0.95} if sampling is None else sampling)
