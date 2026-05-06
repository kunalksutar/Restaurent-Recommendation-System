"""
Multimodal similarity fusion.

Retrieves candidates from both text and image modalities, normalises their
similarity scores independently to [0, 1], then merges into one ranked list
using a configurable weighted sum:

    fused_score = w_text * norm(text_sim) + w_img * norm(img_sim)

Public API
----------
fuse_rank(query, ...)  -> list[FusedResult]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from retrieval.image import retrieve_images_by_text
from retrieval.text import retrieve_articles


# ── Result model ──────────────────────────────────────────────────────────────

@dataclass
class FusedResult:
    """Single candidate in the fused ranking."""
    modality: str      # 'article' or 'image'
    doc_id: str
    cuisine: str
    location: str
    source: str
    text_score: float  # normalised text similarity (0 if not from text modality)
    img_score: float   # normalised image similarity (0 if not from image modality)
    fused: float       # weighted sum of the two normalised scores
    snippet: str       # truncated document text


# ── Score normalisation ───────────────────────────────────────────────────────

def _minmax(values: list[float]) -> list[float]:
    """Min-max normalise a list of scores to [0, 1].

    Returns [1, 1, ...] when all values are equal (no information to separate).
    Input : values — raw similarity scores within one modality.
    Output: Normalised scores in the same order.
    """
    arr = np.array(values, dtype=np.float32)
    if arr.size == 0:
        return []
    lo, hi = float(arr.min()), float(arr.max())
    if abs(hi - lo) < 1e-8:
        return [1.0] * len(values)
    return ((arr - lo) / (hi - lo)).tolist()


# ── Main fusion function ──────────────────────────────────────────────────────

def fuse_rank(
    query: str,
    k_text: int = 5,
    k_img: int = 5,
    w_text: float = 0.6,
    w_img: float = 0.4,
    where_text: dict | None = None,
    where_img: dict | None = None,
    top_n: int = 5,
) -> list[FusedResult]:
    """Retrieve from both modalities and fuse into a single ranked list.

    Input : query      — natural-language search query.
            k_text     — candidates to fetch from article DB.
            k_img      — candidates to fetch from image DB.
            w_text     — weight for normalised text score (0–1).
            w_img      — weight for normalised image score (0–1).
            where_text — metadata filter for article DB (e.g. {'location': 'LA'}).
            where_img  — metadata filter for image DB (e.g. {'source': 'recipe_image'}).
            top_n      — maximum results to return after fusion.
    Output: List of FusedResult sorted by fused score descending.
    Side-effects: two retrieval calls (text + image); print logging.
    """
    # Retrieve candidates from each modality
    text_res = retrieve_articles(query, k=k_text, where=where_text)
    img_res  = retrieve_images_by_text(query, k=k_img, where=where_img)

    # Normalise similarity scores within each modality independently
    t_norm = _minmax(list(text_res.scores))
    i_norm = _minmax(list(img_res.scores))

    rows: list[FusedResult] = []

    # Add article candidates with their weighted text score
    for j, doc_id in enumerate(text_res.ids):
        meta = text_res.metas[j] if isinstance(text_res.metas[j], dict) else {}
        norm_t = t_norm[j] if j < len(t_norm) else 0.0
        rows.append(FusedResult(
            modality='article',
            doc_id=meta.get('doc_id', doc_id),
            cuisine=meta.get('cuisine', 'N/A'),
            location=meta.get('location', 'N/A'),
            source=meta.get('source', 'N/A'),
            text_score=norm_t,
            img_score=0.0,
            fused=w_text * norm_t,
            snippet=(text_res.docs[j] or '').replace('\n', ' ').strip(),
        ))

    # Add image candidates with their weighted image score
    for j, doc_id in enumerate(img_res.ids):
        meta = img_res.metas[j] if isinstance(img_res.metas[j], dict) else {}
        norm_i = i_norm[j] if j < len(i_norm) else 0.0
        rows.append(FusedResult(
            modality='image',
            doc_id=meta.get('doc_id', doc_id),
            cuisine=meta.get('cuisine', 'N/A'),
            location='N/A',        # image records have no location
            source=meta.get('source', 'N/A'),
            text_score=0.0,
            img_score=norm_i,
            fused=w_img * norm_i,
            snippet=(img_res.docs[j] or '').replace('\n', ' ').strip(),
        ))

    # Sort descending by fused score; return top_n
    rows.sort(key=lambda r: r.fused, reverse=True)
    result = rows[:max(0, min(int(top_n), len(rows)))]

    print(
        f"[Fusion] '{query[:50]}' → {len(result)} fused results "
        f"(w_text={w_text}, w_img={w_img})"
    )
    return result
