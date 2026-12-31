"""One structured-output call, with a cache, a pacer, a usage log and a fallback provider.

One key per provider. Groq's limits are per organization and its policy forbids using several
accounts to get around them, so there is no key rotation here: when Groq is out of quota we either
wait, or move to a *different provider* if one is configured.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The provider said no more today, or the local daily budget is spent."""


@dataclass(frozen=True)
class Limits:
    rpm: int = 10
    tpm: int = 8000
    rpd: int = 100
    tpd: int = 200_000


@dataclass(frozen=True)
class Provider:
    name: str
    model: str
    key_env: str
    url: str
    limits: Limits = field(default_factory=Limits)
    effort: str = "low"

    @property
    def key(self) -> str | None:
        # FIRSTPASS_PROXY_AUTH=1: a proxy adds the real key to the request, so send a placeholder.
        return os.environ.get(self.key_env) or ("proxy" if os.environ.get("FIRSTPASS_PROXY_AUTH") else None)


def _limits(prefix: str) -> Limits:
    d = Limits()
    return Limits(*(int(os.environ.get(f"{prefix}_{k.upper()}", getattr(d, k))) for k in ("rpm", "tpm", "rpd", "tpd")))


def default_providers(model: str | None = None) -> list[Provider]:
    """Groq, then Gemini, then Hugging Face Inference Providers. One without a key is skipped.

    The defaults are Groq's published base limits. Raise them with GROQ_RPM, GROQ_TPD and so on.
    FIRSTPASS_PROVIDERS, such as "gemini,groq", changes the order.
    """
    model = model or os.environ.get("FIRSTPASS_MODEL", "openai/gpt-oss-120b")
    known = [
        Provider("groq", model, "GROQ_API_KEY", "https://api.groq.com/openai/v1", _limits("GROQ")),
        Provider("gemini", os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"), "GEMINI_API_KEY",
                 "https://generativelanguage.googleapis.com/v1beta", _limits("GEMINI")),
        Provider("huggingface", os.environ.get("HF_MODEL", model), "HF_TOKEN", "https://router.huggingface.co/v1", _limits("HF")),
    ]
    order = [n.strip() for n in os.environ.get("FIRSTPASS_PROVIDERS", "groq,gemini,huggingface").split(",")]
    return [p for n in order for p in known if p.name == n]


@dataclass
class Reply:
    data: dict
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    seconds: float
    cached: bool


class LLM:
    def __init__(self, providers: list[Provider] | None = None, db: str | Path = ".cache/llm.sqlite",
                 transport: httpx.BaseTransport | None = None, sleep=time.sleep, clock=time.time):
        self.providers = [p for p in (providers if providers is not None else default_providers()) if p.key]
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db, check_same_thread=False)
        self.db.executescript(
            "create table if not exists cache(key text primary key, reply text);"
            "create table if not exists usage(at real, provider text, model text, tin int, tout int, secs real);"
        )
        self.http = httpx.Client(timeout=90, transport=transport)
        self.sleep, self.clock = sleep, clock

    def ask(self, system: str, user: str, schema: dict, name: str, max_wait: float = 90) -> Reply:
        if not self.providers:
            raise LLMError("No model key is set. Add GROQ_API_KEY.")
        errors: list[str] = []
        last: Exception | None = None
        for i, p in enumerate(self.providers):
            key = hashlib.sha256(json.dumps([p.name, p.model, p.effort, system, user, schema]).encode()).hexdigest()
            row = self.db.execute("select reply from cache where key=?", (key,)).fetchone()
            if row:
                return Reply(**{**json.loads(row[0]), "cached": True})
            # Do not make a person wait on a slow primary if there is somewhere else to go.
            wait = 0.0 if i + 1 < len(self.providers) else max_wait
            try:
                reply = self._call(p, system, user, schema, name, wait)
            except (LLMError, httpx.HTTPError) as e:
                errors.append(f"{p.name}: {e}")
                last = e
                continue
            self.db.execute("insert or replace into cache values(?,?)", (key, json.dumps(reply.__dict__)))
            self.db.commit()
            return reply
        kind = QuotaExhausted if isinstance(last, QuotaExhausted) else LLMError
        raise kind("; ".join(errors))

    # -- pacing -----------------------------------------------------------------------------
    def used(self, p: Provider, seconds: float) -> tuple[int, int]:
        n, t = self.db.execute("select count(*), coalesce(sum(tin+tout),0) from usage where model=? and provider=? and at>?",
                               (p.model, p.name, self.clock() - seconds)).fetchone()
        return n, t

    def _pace(self, p: Provider, estimate: int, max_wait: float) -> None:
        n, t = self.used(p, 86400)
        if n >= p.limits.rpd or t + estimate > p.limits.tpd:
            raise QuotaExhausted(f"daily budget used ({n} requests, {t} tokens)")
        waited = 0.0
        while True:
            n, t = self.used(p, 60)
            if n < p.limits.rpm and (n == 0 or t + estimate <= p.limits.tpm):
                return
            if waited >= max_wait:
                raise LLMError("busy: per-minute limit reached")
            self.sleep(2)
            waited += 2

    def _call(self, p, system, user, schema, name, max_wait) -> Reply:
        estimate = (len(system) + len(user)) // 4 + 700
        for attempt in range(4):
            self._pace(p, estimate, max_wait)
            start = time.perf_counter()
            r = self._send(p, system, user, schema, name)
            secs = time.perf_counter() - start
            if r.status_code == 429:
                wait = _retry_after(r)
                if wait > max_wait:
                    raise QuotaExhausted(f"rate limited for {wait:.0f}s")
                self.sleep(wait + 0.5)
                continue
            if r.status_code == 402:
                raise QuotaExhausted("this account has no credits left")
            if r.status_code >= 500 and attempt < 3:
                self.sleep(2**attempt)
                continue
            if r.status_code == 400 and "json_validate_failed" in r.text and attempt < 2:
                self._log(p, estimate, 0, secs)
                continue
            if r.status_code != 200:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
            text, tin, tout = _parse(p, r.json())
            self._log(p, tin, tout, secs)
            try:
                return Reply(json.loads(text), p.name, p.model, tin, tout, secs, False)
            except json.JSONDecodeError as e:
                raise LLMError("model returned invalid JSON") from e
        raise LLMError("gave up after 4 attempts")

    def _log(self, p, tin, tout, secs):
        self.db.execute("insert into usage values(?,?,?,?,?,?)", (self.clock(), p.name, p.model, tin, tout, secs))
        self.db.commit()

    def _send(self, p, system, user, schema, name) -> httpx.Response:
        if p.name == "gemini":
            return self.http.post(f"{p.url}/models/{p.model}:generateContent", headers={"x-goog-api-key": p.key}, json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseJsonSchema": schema}})
        return self.http.post(
            f"{p.url}/chat/completions",
            headers={"Authorization": f"Bearer {p.key}"},
            json={"model": p.model, "temperature": 0, "reasoning_effort": p.effort, "max_completion_tokens": 2000,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                  "response_format": {"type": "json_schema",
                                      "json_schema": {"name": name, "strict": True, "schema": schema}}})


def _parse(p: Provider, body: dict) -> tuple[str, int, int]:
    try:
        if p.name == "gemini":
            u = body.get("usageMetadata", {})
            text = "".join(x.get("text", "") for x in body["candidates"][0]["content"]["parts"] if not x.get("thought"))
            tin = u.get("promptTokenCount", 0)
            return text, tin, u.get("totalTokenCount", tin) - tin
        u = body["usage"]
        return body["choices"][0]["message"]["content"] or "", u["prompt_tokens"], u["completion_tokens"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"unexpected {p.name} response") from e


def _retry_after(r: httpx.Response) -> float:
    try:
        return float(r.headers.get("retry-after", ""))
    except ValueError:
        m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", r.text)
        return sum(float(x or 0) * k for x, k in zip(m.groups(), (3600, 60, 1), strict=True)) if m else 20.0
