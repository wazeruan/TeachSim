"""Chat-model backends: an OpenAI-compatible client and a scripted fake for tests."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


class LLMError(RuntimeError):
    """The backend failed after all retries."""


class JSONParseError(ValueError):
    """No JSON object could be recovered from a model reply."""


@dataclass
class LLMResult:
    text: str
    model: str
    latency_s: float
    usage: dict = field(default_factory=dict)


class LLM(Protocol):
    model: str

    def chat(self, messages: list[dict], *, temperature: float, max_tokens: int) -> LLMResult: ...


class Throttle:
    """Minimum spacing between calls; share one per backend so all roles respect its rate limit."""

    def __init__(self, min_interval_s: float = 0.0, sleep: Callable[[float], None] = time.sleep) -> None:
        self.min_interval_s = min_interval_s
        self._sleep = sleep
        self._last = float("-inf")

    def wait(self) -> None:
        delay = self.min_interval_s - (time.monotonic() - self._last)
        if delay > 0:
            self._sleep(delay)
        self._last = time.monotonic()


class OpenAIChatLLM:
    """Any OpenAI-compatible /v1/chat/completions endpoint (OpenRouter, LM Studio, vLLM...).

    Retries rate limits, timeouts, 5xx and empty replies with exponential backoff, and spaces
    calls out through a shared ``Throttle`` to stay under per-minute limits.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str | None = None,
        max_retries: int = 5,
        timeout_s: float = 180.0,
        throttle: Throttle | None = None,
        extra_body: dict | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        from openai import OpenAI  # imported lazily so tests need no network stack

        key = api_key or (os.environ.get(api_key_env) if api_key_env else None)
        if not key:
            hint = f" (set the {api_key_env} environment variable)" if api_key_env else ""
            raise LLMError(f"No API key for {base_url}{hint}")
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=key, timeout=timeout_s, max_retries=0)
        self._max_retries = max_retries
        self._throttle = throttle or Throttle(0.0, sleep)
        self._extra_body = extra_body or {}
        self._sleep = sleep

    def chat(self, messages: list[dict], *, temperature: float, max_tokens: int) -> LLMResult:
        import openai

        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            self._throttle.wait()
            start = time.monotonic()
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    extra_body=self._extra_body or None,
                )
            except openai.RateLimitError as e:
                last_error = e
                self._sleep(_retry_after(e) or min(60.0, 5.0 * 2**attempt))
                continue
            except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
                last_error = e
                self._sleep(min(60.0, 2.0 * 2**attempt))
                continue
            except openai.APIStatusError as e:
                # OpenRouter reports upstream throttling of free models as other 4xx codes too.
                if e.status_code in (408, 409, 425, 429, 502, 503, 504):
                    last_error = e
                    self._sleep(_retry_after(e) or min(60.0, 5.0 * 2**attempt))
                    continue
                raise LLMError(f"{self.model}: HTTP {e.status_code}: {e.message}") from e
            text = (resp.choices[0].message.content or "") if resp.choices else ""
            if not text.strip():
                last_error = LLMError(f"empty reply ({_empty_reason(resp)})")
                # Free OpenRouter models answer 200-with-nothing when the upstream is throttled.
                self._sleep(min(60.0, 5.0 * 2**attempt))
                continue
            usage = resp.usage.model_dump() if resp.usage else {}
            return LLMResult(text=text, model=self.model, latency_s=time.monotonic() - start, usage=usage)
        raise LLMError(f"{self.model}: gave up after {self._max_retries + 1} attempts: {last_error}")


class FallbackLLM:
    """Try each model in order; move to the next when one gives up (e.g. a throttled free model).
    Each LLMResult names the model that actually answered."""

    def __init__(self, llms: list[LLM]) -> None:
        if not llms:
            raise ValueError("FallbackLLM needs at least one model")
        self._llms = llms
        self.model = llms[0].model

    def chat(self, messages: list[dict], *, temperature: float, max_tokens: int) -> LLMResult:
        errors = []
        for llm in self._llms:
            try:
                return llm.chat(messages, temperature=temperature, max_tokens=max_tokens)
            except LLMError as e:
                errors.append(str(e))
        raise LLMError("all models failed: " + " | ".join(errors))


def _empty_reason(resp) -> str:
    extra = getattr(resp, "model_extra", None) or {}
    if extra.get("error"):
        return f"error: {str(extra['error'])[:200]}"
    if not resp.choices:
        return "no choices"
    ch = resp.choices[0]
    reason = getattr(ch, "finish_reason", None)
    reasoning = (getattr(ch.message, "model_extra", None) or {}).get("reasoning") or ""
    hint = ", output went to reasoning; raise max_tokens" if reason == "length" and reasoning else ""
    return f"finish_reason={reason}{hint}"


def _retry_after(err: Exception) -> float | None:
    resp = getattr(err, "response", None)
    value = resp.headers.get("retry-after") if resp is not None else None
    try:
        return min(120.0, float(value)) if value else None
    except ValueError:
        return None


class ScriptedLLM:
    """Deterministic fake: replies come from a list (cycled) or a function of the messages."""

    def __init__(self, replies: list[str] | Callable[[list[dict]], str], model: str = "scripted") -> None:
        self.model = model
        self._replies = replies
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], *, temperature: float, max_tokens: int) -> LLMResult:
        self.calls.append(messages)
        if callable(self._replies):
            text = self._replies(messages)
        else:
            text = self._replies[(len(self.calls) - 1) % len(self._replies)]
        return LLMResult(text=text, model=self.model, latency_s=0.0, usage={})


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def parse_json(text: str) -> dict:
    """Recover the first JSON object from a reply that may have fences or prose around it."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            obj, end = _balanced_object(cand, start)
            if obj is not None:
                try:
                    value = json.loads(obj)
                except json.JSONDecodeError:
                    value = None
                if isinstance(value, dict):
                    return value
            start = cand.find("{", start + 1)
    raise JSONParseError(f"no JSON object in reply: {text[:200]!r}")


def _balanced_object(s: str, start: int) -> tuple[str | None, int]:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1], i
    return None, -1


@dataclass
class JSONCall:
    """Outcome of a structured call: the parsed object (or None) plus bookkeeping."""

    obj: dict | None
    raw: str
    attempts: int
    model: str
    latency_s: float
    usage: dict


def chat_json(
    llm: LLM,
    messages: list[dict],
    required: tuple[str, ...],
    *,
    temperature: float,
    max_tokens: int,
    parse_retries: int = 1,
) -> JSONCall:
    """Ask for a JSON object; on a malformed reply, ask once more with a correction."""
    msgs = list(messages)
    latency, usage, raw, answered_by = 0.0, {}, "", llm.model
    for attempt in range(parse_retries + 1):
        res = llm.chat(msgs, temperature=temperature, max_tokens=max_tokens)
        latency += res.latency_s
        usage = _add_usage(usage, res.usage)
        raw, answered_by = res.text, res.model
        try:
            obj = parse_json(raw)
            missing = [k for k in required if k not in obj]
            if not missing:
                return JSONCall(obj, raw, attempt + 1, res.model, latency, usage)
            problem = f"missing keys {missing}"
        except JSONParseError:
            problem = "not valid JSON"
        msgs = msgs + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": f"Your reply was {problem}. Reply again with ONLY one JSON object "
                f"containing the keys {list(required)}.",
            },
        ]
    return JSONCall(None, raw, parse_retries + 1, answered_by, latency, usage)


def _add_usage(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, (int, float)):
            out[k] = out.get(k, 0) + v
    return out
