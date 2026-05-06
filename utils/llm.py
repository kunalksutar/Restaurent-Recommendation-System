"""
Shared Ollama LLM singleton.

All modules that need an LLM should import get_llm() from here
so the entire application shares one ChatOllama instance.
"""

from __future__ import annotations

import os

from langchain_ollama import ChatOllama

_llm_instance: ChatOllama | None = None


def get_llm() -> ChatOllama:
    """Return the application-wide ChatOllama instance (lazy init on first call).

    Reads OLLAMA_MODEL and OLLAMA_BASE_URL from the environment.
    Output: ChatOllama configured for the project's default reasoning model.
    """
    global _llm_instance
    if _llm_instance is None:
        model = os.getenv('OLLAMA_MODEL', 'llama3.2:3b')
        base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
        _llm_instance = ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0.7,
        )
        print(f"[LLM] ChatOllama initialised — model={model}  base_url={base_url}")
    return _llm_instance


def reset_llm() -> None:
    """Force re-creation of the LLM singleton on the next get_llm() call.

    Useful in tests that need to inject a different model or base URL.
    """
    global _llm_instance
    _llm_instance = None
