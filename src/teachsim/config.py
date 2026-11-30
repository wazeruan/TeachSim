"""Run config: which backend and model each role uses."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from .llm import LLM, FallbackLLM, OpenAIChatLLM, Throttle

ROLES = ("teacher", "student")


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    backends, roles = cfg.get("backends") or {}, cfg.get("roles") or {}
    for role in ROLES:
        r = roles.get(role)
        if not r or "backend" not in r or "model" not in r:
            raise ConfigError(f"roles.{role} needs 'backend' and 'model'")
        if r["backend"] not in backends:
            raise ConfigError(f"roles.{role}.backend {r['backend']!r} is not defined under backends")
    for name, b in backends.items():
        if "base_url" not in b:
            raise ConfigError(f"backends.{name} needs base_url")
    return cfg


def load_env_file(path: str | Path) -> list[str]:
    """Load KEY=VALUE lines into os.environ without overriding existing values.
    Returns the names loaded (never the values)."""
    loaded = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def build_llms(cfg: dict) -> dict[str, LLM]:
    """One client per role; roles on the same backend share its throttle."""
    throttles: dict[str, Throttle] = {}
    clients: dict[tuple[str, str], LLM] = {}
    out: dict[str, LLM] = {}
    for role in ROLES:
        r = cfg["roles"][role]
        bname = r["backend"]
        b = cfg["backends"][bname]
        throttles.setdefault(bname, Throttle(float(b.get("min_interval_s", 0.0))))
        chain = []
        for model in [r["model"], *(r.get("fallbacks") or [])]:
            key = (bname, model)
            if key not in clients:
                clients[key] = OpenAIChatLLM(
                    base_url=b["base_url"],
                    model=model,
                    api_key=b.get("api_key"),
                    api_key_env=b.get("api_key_env"),
                    max_retries=int(b.get("max_retries", 5)),
                    timeout_s=float(b.get("timeout_s", 180)),
                    throttle=throttles[bname],
                    extra_body=b.get("extra_body"),
                )
            chain.append(clients[key])
        out[role] = chain[0] if len(chain) == 1 else FallbackLLM(chain)
    return out


def role_settings(cfg: dict, role: str) -> dict:
    r = cfg["roles"][role]
    return {k: r[k] for k in ("temperature", "max_tokens") if k in r}
