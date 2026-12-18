"""Row 2.1: one small client for any OpenAI-compatible chat endpoint (DeepSeek's hosted API, a local Ollama server, a stub in tests).

The planner talks to `chat(messages)` and never to a provider: switching providers is a config change (`llm.provider`, or the
`HEED_LLM_PROVIDER` environment variable), not a code change. Standard library only. The API key comes from the environment or
from a git-ignored `.env` file, is only ever sent in the Authorization header, and never appears in an error message, repr or log.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from ..config import REPO_ROOT, load_config


class LLMError(RuntimeError):
    """The model could not be reached or refused the request. `.status` is the HTTP status when there was one."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def load_env(path: str | Path | None = None) -> dict:
    """Read KEY=VALUE lines from a .env file (quotes and a leading `export` allowed) into os.environ without overriding what is already set."""
    p = Path(path) if path else REPO_ROOT / ".env"
    found: dict = {}
    if not p.exists():
        return found
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        found[k] = v.strip().strip("\"'").strip()
    for k, v in found.items():
        os.environ.setdefault(k, v)
    return found


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str                 # up to and including the version segment, e.g. https://api.deepseek.com/v1
    model: str
    key_env: str = ""             # environment variable that holds the key ("" = no key, e.g. Ollama)
    extra_body: dict = field(default_factory=dict)   # merged into every request (e.g. thinking off)
    timeout: float = 60.0
    price_per_mtok: tuple = (0.0, 0.0)               # (input, output) USD per million tokens, for the cost estimate only


@dataclass
class Reply:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    provider: str = ""
    cost_usd: float = 0.0


def provider_from_config(cfg: dict | None = None, name: str | None = None) -> Provider:
    cfg = cfg or load_config()
    llm = cfg["llm"]
    name = name or os.environ.get("HEED_LLM_PROVIDER") or llm["provider"]
    if name not in llm["providers"]:
        raise LLMError(f"unknown LLM provider {name!r}; the config has {sorted(llm['providers'])}")
    p = dict(llm["providers"][name])
    return Provider(name=name, base_url=p["base_url"].rstrip("/"), model=p["model"], key_env=p.get("key_env", ""),
                    extra_body=p.get("extra_body", {}), timeout=float(p.get("timeout", 60)), price_per_mtok=tuple(p.get("price_per_mtok", (0.0, 0.0))))


class LLMClient:
    """chat(messages) -> Reply. Retries rate limits and server errors with a growing pause; any other error is raised at once."""

    def __init__(self, provider: Provider, retries: int = 3, backoff: float = 2.0, opener=None):
        self.provider, self.retries, self.backoff = provider, retries, backoff
        self._open = opener or urllib.request.urlopen

    @classmethod
    def from_config(cls, cfg: dict | None = None, name: str | None = None, **kw) -> "LLMClient":
        load_env()
        return cls(provider_from_config(cfg, name), **kw)

    def __repr__(self) -> str:        # never show the key
        return f"LLMClient({self.provider.name}, {self.provider.model})"

    # ---- plumbing ------------------------------------------------------------------------
    def _key(self) -> str:
        env = self.provider.key_env
        if not env:
            return ""
        key = os.environ.get(env, "").strip().strip("\"'")
        if not key:
            raise LLMError(f"no API key: set {env} in the environment or in the .env file (provider {self.provider.name})")
        return key

    def _request(self, path: str, body: dict | None = None) -> dict:
        p = self.provider
        headers = {"Content-Type": "application/json", "User-Agent": "heed/0.1"}
        key = self._key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = None if body is None else json.dumps(body).encode()
        last: LLMError | None = None
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(p.base_url + path, data=data, headers=headers, method="GET" if body is None else "POST")
            try:
                with self._open(req, timeout=p.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = _scrub(e.read().decode("utf-8", "replace"), key)[:300]
                last = LLMError(f"{p.name} answered HTTP {e.code}: {detail}", e.code)
                if e.code not in (429, 500, 502, 503, 504):
                    raise last from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = LLMError(f"cannot reach {p.name} at {p.base_url}: {_scrub(str(getattr(e, 'reason', e)), key)}")
            if attempt < self.retries:
                time.sleep(self.backoff * (2 ** attempt))
        raise last

    # ---- API -----------------------------------------------------------------------------
    def models(self) -> list[str]:
        return [m.get("id", "") for m in self._request("/models").get("data", [])]

    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 800, json_mode: bool = False, extra_body: dict | None = None) -> Reply:
        p = self.provider
        body = {"model": p.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(p.extra_body if extra_body is None else extra_body)
        t0 = time.time()
        out = self._request("/chat/completions", body)
        try:
            text = out["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError(f"{p.name} sent a reply without a message: {str(out)[:200]}") from None
        u = out.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        cost = (pt * p.price_per_mtok[0] + ct * p.price_per_mtok[1]) / 1e6
        return Reply(text=text, model=out.get("model", p.model), prompt_tokens=pt, completion_tokens=ct,
                     seconds=round(time.time() - t0, 2), provider=p.name, cost_usd=cost)


def _scrub(text: str, key: str) -> str:
    return text.replace(key, "***") if key else text


class StubClient:
    """A scripted stand-in with the same `chat` interface, for tests: replies are returned in order (the last one repeats); calls are recorded."""

    def __init__(self, replies):
        self.replies = [replies] if isinstance(replies, (str, Exception)) else list(replies)
        self.calls: list[list[dict]] = []
        self.provider = Provider("stub", "stub://", "stub")

    def chat(self, messages, temperature: float = 0.0, max_tokens: int = 800, json_mode: bool = False, extra_body=None) -> Reply:
        self.calls.append(messages)
        r = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if isinstance(r, Exception):
            raise r
        return Reply(text=r, model="stub", provider="stub")
