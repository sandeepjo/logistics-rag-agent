"""
Local Ollama chat model and embeddings, plus a small health check.

Environment variables (all optional):
    CHAT_MODEL        chat model with tool-calling support   (default: llama3.1:8b)
    EMBED_MODEL       embedding model                        (default: nomic-embed-text)
    OLLAMA_BASE_URL   where Ollama listens                   (default: http://localhost:11434)
"""

from __future__ import annotations

import json
import os
import re
import urllib.request

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.1:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# One Chroma collection per embedding model, so switching EMBED_MODEL can never mix
# vectors of different sizes inside the same chroma_db/ folder.
COLLECTION_NAME = "documents_" + re.sub(r"[^A-Za-z0-9._-]", "_", EMBED_MODEL).strip("._-")


def get_embeddings():
    """Ollama embeddings (nomic-embed-text by default)."""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def get_llm(model: str | None = None):
    """Ollama chat model with temperature 0 (the model must support tool calling)."""
    from langchain_ollama import ChatOllama

    return ChatOllama(model=model or CHAT_MODEL, temperature=0, base_url=OLLAMA_BASE_URL)


def ollama_status(base_url: str | None = None, timeout: float = 2.0) -> dict:
    """Ask Ollama which models are installed.

    Returns {"running": bool, "models": [names], "error": str | None}.
    """
    url = (base_url or OLLAMA_BASE_URL).rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
        return {"running": True, "models": [m["name"] for m in data.get("models", [])], "error": None}
    except Exception as exc:  # connection refused, timeout, bad JSON ...
        return {"running": False, "models": [], "error": f"{type(exc).__name__}: {exc}"}


def has_model(installed: list[str], wanted: str) -> bool:
    """True if `wanted` ('llama3.1' or 'llama3.1:8b') is among the installed model names."""
    if ":" in wanted:
        return wanted in installed
    return any(name.split(":")[0] == wanted for name in installed)
