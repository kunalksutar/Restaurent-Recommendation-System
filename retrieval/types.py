"""
Shared types and helpers for the retrieval package.

RetrievalResult  — named tuple returned by every retrieval function.
unwrap_chroma()  — flattens Chroma's nested list-of-lists into a RetrievalResult.
"""

from __future__ import annotations

from typing import NamedTuple


class RetrievalResult(NamedTuple):
    """Flat retrieval result from any Chroma query.

    ids    : document IDs.
    docs   : text content of each match.
    metas  : metadata dicts (cuisine, location, source, etc.).
    scores : cosine *similarities* in [0, 1]; higher = more similar.
             (Chroma returns distances; callers should use unwrap_chroma which
             converts them automatically.)
    """
    ids: list[str]
    docs: list[str]
    metas: list[dict]
    scores: list[float]


def unwrap_chroma(res: dict) -> RetrievalResult:
    """Flatten a Chroma query result dict into a RetrievalResult.

    Chroma wraps every field in a list-of-lists; this function unpacks the
    first (and only) batch and converts distances to similarities.

    Input : res — raw dict returned by collection.query().
    Output: RetrievalResult with flat lists.
    """
    ids   = res.get('ids',       [[]])[0]
    docs  = res.get('documents', [[]])[0]
    metas = res.get('metadatas', [[]])[0]
    dists = res.get('distances', [[]])[0]
    # Convert distance → similarity: similarity = 1 - distance
    scores = [1.0 - float(d) for d in dists]
    return RetrievalResult(ids=ids, docs=docs, metas=metas, scores=scores)
