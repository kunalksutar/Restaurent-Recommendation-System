"""
Image-based recipe retrieval using Ollama vision + mxbai-embed-large.

Pipeline
--------
image_path → moondream caption → mxbai-embed-large vector → Chroma query

Public API
----------
describe_image(image_path)                      -> str
embed_image_caption(caption)                    -> list[float]
embed_query_image(image_path)                   -> tuple[list[float], str]
retrieve_images_by_text(query, k, where)        -> RetrievalResult
retrieve_images_by_image(image_path, k, where)  -> RetrievalResult
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request

import numpy as np

from retrieval.store import get_image_db
from retrieval.types import RetrievalResult, unwrap_chroma


# ── Ollama HTTP helpers ───────────────────────────────────────────────────────

def _ollama_post(endpoint: str, payload: dict) -> dict:
    """POST JSON to the local Ollama API and return the decoded response dict.

    Input : endpoint — e.g. '/api/generate' or '/api/embed'.
            payload  — request body as a Python dict.
    Raises: RuntimeError if Ollama is unreachable.
    """
    base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')
    url = f"{base_url}{endpoint}"
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url, data=body, headers={'Content-Type': 'application/json'}, method='POST'
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"[ImageRetrieval] Ollama request failed for {url}. "
            "Is `ollama serve` running?"
        ) from exc


def _normalise(vec: list[float]) -> list[float]:
    """L2-normalise a vector so distances match the Chroma index."""
    arr = np.array(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return (arr / norm).tolist() if norm > 1e-8 else arr.tolist()


# ── Image description ─────────────────────────────────────────────────────────

def describe_image(image_path: str) -> str:
    """Use the configured Ollama vision model to generate a text caption for a food image.

    Input : image_path — absolute path to a PNG/JPG food image.
    Output: Short factual description of the dish, ingredients, and plating.
    Raises: ValueError if Ollama returns an empty description.
            RuntimeError if Ollama is unreachable.
    """
    model = os.getenv(
        'OLLAMA_IMAGE_DESCRIPTION_MODEL',
        os.getenv('OLLAMA_VISION_MODEL', 'moondream'),
    )
    with open(image_path, 'rb') as f:
        image_b64 = base64.b64encode(f.read()).decode('utf-8')

    prompt = (
        'Describe this food image for a recipe similarity search. '
        'Mention dish type, visible ingredients, cuisine hints, texture, '
        'plating, and colors. Keep it concise and factual.'
    )
    response = _ollama_post('/api/generate', {
        'model': model,
        'prompt': prompt,
        'images': [image_b64],
        'stream': False,
    })
    caption = str(response.get('response', '')).strip()
    if not caption:
        raise ValueError(
            f"[ImageRetrieval] Empty image description for '{image_path}'"
        )
    print(f"[ImageRetrieval] Caption ({len(caption)} chars): {caption[:80]}...")
    return caption


# ── Image embedding ───────────────────────────────────────────────────────────

def embed_image_caption(caption: str) -> list[float]:
    """Embed a text caption into the 1024-d mxbai-embed-large space.

    Input : caption — the text description of a food image.
    Output: L2-normalised float list for querying the food_images collection.
    """
    model = os.getenv('OLLAMA_IMAGE_EMBEDDING_MODEL', 'mxbai-embed-large')
    response = _ollama_post('/api/embed', {'model': model, 'input': [caption]})
    embeddings = response.get('embeddings')
    if not embeddings:
        raise ValueError(
            f"[ImageRetrieval] No embedding returned for model '{model}'"
        )
    return _normalise(embeddings[0])


def embed_query_image(image_path: str) -> tuple[list[float], str]:
    """Describe an image then embed the caption.

    Input : image_path — path to a food image file.
    Output: (vector, caption) — 1024-d embedding + the generated description.
    """
    caption = describe_image(image_path)
    vector = embed_image_caption(caption)
    return vector, caption


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_images_by_text(
    query: str,
    k: int = 5,
    where: dict | None = None,
) -> RetrievalResult:
    """Cross-modal retrieval: encode a text query into the image embedding space.

    Uses mxbai-embed-large (same model as the image index) so that text queries
    can retrieve semantically matching food images.

    Input : query — natural-language description (e.g. 'bowl of miso ramen').
            k     — number of results to return.
            where — optional Chroma metadata filter.
    Output: RetrievalResult with similarity scores.
    """
    from langchain_ollama import OllamaEmbeddings  # noqa: PLC0415
    model = os.getenv('OLLAMA_IMAGE_EMBEDDING_MODEL', 'mxbai-embed-large')
    base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
    embedder = OllamaEmbeddings(model=model, base_url=base_url)
    q_vec = _normalise(embedder.embed_query(query))

    db = get_image_db()
    raw = db._collection.query(
        query_embeddings=[q_vec],
        n_results=k,
        where=where,
        include=['documents', 'metadatas', 'distances'],
    )
    result = unwrap_chroma(raw)
    print(
        f"[ImageRetrieval] text→image '{query[:50]}' → {len(result.ids)} results"
        + (f" | filter={where}" if where else "")
    )
    return result


def retrieve_images_by_image(
    image_path: str,
    k: int = 5,
    where: dict | None = None,
) -> RetrievalResult:
    """Image-to-image retrieval: describe the query image, embed, then query.

    Input : image_path — path to a food image to use as the query.
            k          — number of results to return.
            where      — optional Chroma metadata filter.
    Output: RetrievalResult with similarity scores.
    """
    q_vec, caption = embed_query_image(image_path)
    db = get_image_db()
    raw = db._collection.query(
        query_embeddings=[q_vec],
        n_results=k,
        where=where,
        include=['documents', 'metadatas', 'distances'],
    )
    result = unwrap_chroma(raw)
    print(
        f"[ImageRetrieval] image→image '{image_path}' → {len(result.ids)} results"
        + (f" | filter={where}" if where else "")
    )
    return result
