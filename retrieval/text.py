"""
Text-based restaurant retrieval using nomic-embed-text via Ollama.

Public API
----------
embed_query_text(query)                         -> list[float]
retrieve_articles(query, k, where)              -> RetrievalResult
"""

from __future__ import annotations

import os

import numpy as np

from retrieval.store import get_article_db
from retrieval.types import RetrievalResult, unwrap_chroma


def _get_text_embedder():
    """Lazy-load the OllamaEmbeddings instance for text queries."""
    from langchain_ollama import OllamaEmbeddings  # noqa: PLC0415
    model = os.getenv('OLLAMA_TEXT_EMBEDDING_MODEL', 'nomic-embed-text')
    base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    return OllamaEmbeddings(model=model, base_url=base_url)


_text_embedder = None


def _embedder():
    global _text_embedder
    if _text_embedder is None:
        _text_embedder = _get_text_embedder()
    return _text_embedder


def embed_query_text(query: str) -> list[float]:
    """Encode a text query into a normalised 768-d vector via nomic-embed-text.

    Input : query — natural-language restaurant search query.
    Output: L2-normalised float list for Chroma query_embeddings.
    Side-effects: one Ollama embedding call on first use.
    """
    vec = _embedder().embed_query(query)
    arr = np.array(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).tolist() if norm > 1e-8 else arr.tolist()


def retrieve_articles(
    query: str,
    k: int = 5,
    where: dict | None = None,
) -> RetrievalResult:
    """Text similarity search against the restaurant_articles Chroma collection.

    Input : query — natural-language search string.
            k     — number of results to return.
            where — optional Chroma metadata filter dict
                    (e.g. {'location': 'Pasadena'}).
    Output: RetrievalResult namedtuple (ids, docs, metas, scores).
            scores are cosine similarities in [0, 1] (higher = more similar).
    Side-effects: one embedding call + one Chroma query.
    """
    db = get_article_db()
    q_vec = embed_query_text(query)

    raw = db._collection.query(
        query_embeddings=[q_vec],
        n_results=k,
        where=where,
        include=['documents', 'metadatas', 'distances'],
    )

    result = unwrap_chroma(raw)
    print(
        f"[TextRetrieval] '{query[:50]}' → {len(result.ids)} results"
        + (f" | filter={where}" if where else "")
    )
    return result
