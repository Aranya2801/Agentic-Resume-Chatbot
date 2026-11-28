"""Chat model factory. Providers are imported lazily so you only need the
package for the one you actually use."""

from __future__ import annotations

import os


def build_llm(provider: str | None = None, model: str | None = None, temperature: float = 0.1):
    """Returns a LangChain chat model, or None for provider 'none' (extractive mode)."""
    provider = (provider or os.getenv("LLM_PROVIDER", "none")).lower()
    model = model or os.getenv("LLM_MODEL") or None

    if provider in {"none", "offline", "extractive", ""}:
        return None
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model or "claude-haiku-4-5", temperature=temperature)
    if provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=model or "llama-3.1-8b-instant", temperature=temperature)
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=model or os.getenv("OLLAMA_MODEL", "llama3.1"), temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise ValueError(f"unknown LLM provider {provider!r} (openai | anthropic | groq | ollama | none)")
