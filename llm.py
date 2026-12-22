"""
llm.py — chat providers for the AI Health Assistant (all free tiers, OpenAI-compatible APIs)
==========================================================================================
Set any of these keys in the hosting dashboard; only configured providers are used.

  GROQ_API_KEY        console.groq.com/keys          models: GROQ_MODELS   (comma list)
  GEMINI_API_KEY      aistudio.google.com/apikey     models: GEMINI_MODELS (comma list)
  OPENROUTER_API_KEY  openrouter.ai/keys             models: OPENROUTER_MODELS (":free" models)

LLM_PROVIDER picks the one the website chat uses (default: groq). If it fails,
the next configured provider is tried, so the assistant keeps working when one
service is down or rate-limited.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

PROVIDERS: Dict[str, Dict[str, str]] = {
    "groq": {
        "base": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "models_env": "GROQ_MODELS",
        "default_models": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b") + ",openai/gpt-oss-120b,llama-3.1-8b-instant",
    },
    "gemini": {
        "base": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "models_env": "GEMINI_MODELS",
        "default_models": "gemini-2.5-flash",
    },
    "openrouter": {
        "base": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "models_env": "OPENROUTER_MODELS",
        "default_models": "meta-llama/llama-3.3-70b-instruct:free",
    },
}


def key_for(provider: str) -> str:
    return os.getenv(PROVIDERS[provider]["key_env"], "").strip()


def models_for(provider: str) -> List[str]:
    p = PROVIDERS[provider]
    raw = os.getenv(p["models_env"], "") or p["default_models"]
    seen, out = set(), []
    for m in (x.strip() for x in raw.split(",")):
        if m and m not in seen:
            seen.add(m); out.append(m)
    return out


def configured() -> List[str]:
    return [p for p in PROVIDERS if key_for(p)]


def targets() -> List[Tuple[str, str]]:
    """Every (provider, model) pair that has a key — used by the comparison test."""
    return [(p, m) for p in configured() for m in models_for(p)]


def chat_order() -> List[Tuple[str, str]]:
    """Website chat: chosen provider's first model, then the other providers as fallback."""
    first = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    order = [first] + [p for p in PROVIDERS if p != first]
    return [(p, models_for(p)[0]) for p in order if p in PROVIDERS and key_for(p)]


async def complete(provider: str, model: str, system: str, messages: list,
                   max_tokens: int = 1400, temperature: float = 0.4, timeout: float = 45,
                   retries_on_429: int = 0) -> str:
    """retries_on_429: wait and retry when the free tier says 'rate limit' (used by the benchmark)."""
    import asyncio
    import httpx
    p = PROVIDERS[provider]
    for attempt in range(retries_on_429 + 1):
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(
                f"{p['base']}/chat/completions",
                headers={"Authorization": f"Bearer {key_for(provider)}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "system", "content": system}, *messages],
                      "max_tokens": max_tokens, "temperature": temperature},
            )
        if r.status_code == 429 and attempt < retries_on_429:
            try:
                wait = float(r.headers.get("retry-after", "10"))
            except ValueError:
                wait = 10.0
            await asyncio.sleep(min(max(wait, 2.0), 30.0))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"{provider}/{model} {r.status_code}: {r.text[:200]}")
        return r.json()["choices"][0]["message"]["content"] or ""
    raise RuntimeError(f"{provider}/{model} rate limited")


async def available_models(provider: str) -> List[str] | None:
    """Model ids this key can use (GET /models). None if the provider doesn't say."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(f"{PROVIDERS[provider]['base']}/models",
                                 headers={"Authorization": f"Bearer {key_for(provider)}"})
        if r.status_code != 200:
            return None
        ids = [m.get("id", "") for m in r.json().get("data", [])]
        return [i.split("/", 1)[1] if i.startswith("models/") else i for i in ids]
    except Exception:
        return None


async def chat(system: str, messages: list) -> Tuple[str, str]:
    """Returns (reply, 'provider/model'). Tries providers in chat_order()."""
    errors = []
    for provider, model in chat_order():
        try:
            return await complete(provider, model, system, messages), f"{provider}/{model}"
        except Exception as e:
            errors.append(str(e)[:160])
            print(f"[warn] llm {provider}/{model} failed: {e}")
    raise RuntimeError("; ".join(errors) or "no LLM provider configured")
