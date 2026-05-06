"""
Connoisseur Companion — MCP Server

Exposes retrieval and workflow capabilities as MCP tools.
All tools delegate to the production modules under retrieval/ and workflow/.

Tools
-----
get_restaurant_info(restaurant_name)           — name-based structured lookup
recommend_by_vibe(vibe)                        — keyword vibe search
get_review(restaurant_name)                    — fetch augmented review
search_restaurants(query, k, location)         — semantic text retrieval
search_by_fusion(query, k_text, k_img, ...)    — multimodal fusion search
run_recommendation_workflow(user_input)        — full 6-agent pipeline
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import FastMCP

load_dotenv()

# ── Server init ───────────────────────────────────────────────────────────────

mcp = FastMCP("Connoisseur-Server")

# ── Static data paths ─────────────────────────────────────────────────────────

DATA_DIR             = Path(__file__).parent
CULINARY_MAP_PATH    = DATA_DIR / "California-Culinary-Map.txt"
RESTAURANT_DATA_PATH = DATA_DIR / "structured-restaurant-data.json"
REVIEW_DATA_PATH     = DATA_DIR / "augmented-user-review.json"


def _load_json(path: Path) -> list[dict]:
    """Load a JSON file and return its contents as a list. Returns [] if missing."""
    if not path.exists():
        print(f"[Server] Data file not found: {path}")
        return []
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


# ── MCP Resource ──────────────────────────────────────────────────────────────

@mcp.resource("culinary-map://california")
def get_culinary_map() -> str:
    """Full California Culinary Map text — 100+ restaurants with vibes and cuisine descriptions."""
    if not CULINARY_MAP_PATH.exists():
        return "(Culinary map not found — run Notebook 01 first.)"
    return CULINARY_MAP_PATH.read_text(encoding='utf-8')


# ── Tool 1: Name-based restaurant lookup ──────────────────────────────────────

@mcp.tool()
def get_restaurant_info(restaurant_name: str) -> str:
    """Search for a restaurant by name and return its structured details.

    Returns cuisine, rating, price range, and signature dish.
    Use a partial name (e.g. 'Iron') if the full name is unknown.
    """
    restaurants = _load_json(RESTAURANT_DATA_PATH)
    query = restaurant_name.lower().strip()
    matches = [r for r in restaurants if query in r.get('name', '').lower()]

    if not matches:
        return json.dumps({
            'status': 'not_found',
            'message': f"No restaurant found matching '{restaurant_name}'.",
            'suggestion': "Try a partial name like 'Iron' or 'Sakura'.",
        }, indent=2)

    return json.dumps({'status': 'found', 'count': len(matches), 'results': matches}, indent=2)


# ── Tool 2: Vibe-based restaurant recommendation ─────────────────────────────

@mcp.tool()
def recommend_by_vibe(vibe: str) -> str:
    """Find restaurants that match a vibe or atmosphere keyword.

    Searches both structured vibe tags and raw culinary map text.
    Example keywords: "moody", "romantic", "sun-drenched", "zen".
    """
    restaurants = _load_json(RESTAURANT_DATA_PATH)
    vibe_lower = vibe.lower().strip()

    structured = [
        {
            'name':         r['name'],
            'neighborhood': r.get('neighborhood', 'N/A'),
            'cuisine':      r.get('cuisine', 'N/A'),
            'rating':       r.get('rating', 'N/A'),
            'vibes':        r.get('vibes', []),
            'price_range':  r.get('price_range', 'N/A'),
        }
        for r in restaurants
        if vibe_lower in ' '.join(r.get('vibes', [])).lower()
        or vibe_lower in r.get('description', '').lower()
    ]

    text_excerpts: list[str] = []
    if CULINARY_MAP_PATH.exists():
        raw = CULINARY_MAP_PATH.read_text(encoding='utf-8')
        text_excerpts = [
            p.strip()[:300]
            for p in raw.split('\n\n')
            if vibe_lower in p.lower() and p.strip()
        ][:5]

    return json.dumps({
        'vibe_searched':     vibe,
        'structured_matches': structured,
        'raw_text_excerpts':  text_excerpts,
    }, indent=2)


# ── Tool 3: Review retrieval ──────────────────────────────────────────────────

@mcp.tool()
def get_review(restaurant_name: str) -> str:
    """Retrieve the full augmented review for a restaurant by name."""
    reviews = _load_json(REVIEW_DATA_PATH)
    query   = restaurant_name.lower().strip()
    match   = next(
        (r for r in reviews if query in r.get('restaurant_name', '').lower()),
        None,
    )

    if not match:
        return json.dumps({
            'status':  'not_found',
            'message': f"No review found matching '{restaurant_name}'.",
        }, indent=2)

    return json.dumps({
        'status':            'found',
        'restaurant':        match['restaurant_name'],
        'reviewer':          match.get('reviewer', 'N/A'),
        'rating':            match.get('rating', 'N/A'),
        'review_text':       match.get('review_text', ''),
        'image_description': match.get('image_description', 'N/A'),
        'visit_date':        match.get('visit_date', 'N/A'),
    }, indent=2)


# ── Tool 4: Semantic text retrieval ──────────────────────────────────────────

@mcp.tool()
def search_restaurants(
    query: str,
    k: int = 5,
    location: str = '',
) -> str:
    """Semantic similarity search against the restaurant vector database.

    Returns the top-k most relevant restaurant articles.
    Optionally filter by location (e.g. 'Pasadena', 'Oakland').

    Requires: Ollama running + Chroma DB built (Notebook 03).
    """
    try:
        from retrieval.text import retrieve_articles  # noqa: PLC0415
        where = {'location': location} if location.strip() else None
        result = retrieve_articles(query, k=k, where=where)

        hits = [
            {
                'rank':     i + 1,
                'score':    round(result.scores[i], 4),
                'cuisine':  result.metas[i].get('cuisine', 'N/A') if isinstance(result.metas[i], dict) else 'N/A',
                'location': result.metas[i].get('location', 'N/A') if isinstance(result.metas[i], dict) else 'N/A',
                'snippet':  (result.docs[i] or '')[:200],
            }
            for i in range(len(result.ids))
        ]
        return json.dumps({'query': query, 'results': hits}, indent=2)
    except Exception as exc:
        return json.dumps({'error': str(exc), 'hint': 'Ensure Ollama is running and Chroma DB exists.'}, indent=2)


# ── Tool 5: Multimodal fusion search ─────────────────────────────────────────

@mcp.tool()
def search_by_fusion(
    query: str,
    k_text: int = 5,
    k_img: int = 5,
    w_text: float = 0.6,
    w_img: float = 0.4,
    location: str = '',
    top_n: int = 5,
) -> str:
    """Multimodal fusion search combining restaurant text and food image evidence.

    Retrieves candidates from both modalities, normalises scores, and returns
    a single ranked list weighted by w_text (article) and w_img (image).

    Requires: Ollama running + Chroma DB built (Notebook 03).
    """
    try:
        from retrieval.fusion import fuse_rank  # noqa: PLC0415
        where_text = {'location': location} if location.strip() else None
        rows = fuse_rank(
            query,
            k_text=k_text, k_img=k_img,
            w_text=w_text, w_img=w_img,
            where_text=where_text,
            top_n=top_n,
        )
        results = [
            {
                'rank':       i + 1,
                'modality':   r.modality,
                'cuisine':    r.cuisine,
                'location':   r.location,
                'fused':      round(r.fused, 4),
                'text_score': round(r.text_score, 4),
                'img_score':  round(r.img_score, 4),
                'snippet':    r.snippet[:200],
            }
            for i, r in enumerate(rows)
        ]
        return json.dumps({'query': query, 'results': results}, indent=2)
    except Exception as exc:
        return json.dumps({'error': str(exc), 'hint': 'Ensure Ollama is running and Chroma DB exists.'}, indent=2)


# ── Tool 6: Full multi-agent recommendation workflow ─────────────────────────

@mcp.tool()
def run_recommendation_workflow(user_input: str) -> str:
    """Run the complete 6-agent recommendation pipeline for a user.

    Phases:
      1. Build preference profile
      2. Retrieve restaurant/recipe candidates
      3. Analyse trends, styles, nutrition (parallel)
      4. Synthesise final top-5 recommendations

    Input: user_input — free-text user activity or structured preferences.
    Returns: JSON with final_recommendations (restaurants + recipes).

    Requires: Ollama running with llama3.2:3b.
    """
    try:
        from workflow.orchestrator import run_workflow  # noqa: PLC0415
        state = run_workflow(user_input)
        return json.dumps({
            'status':               'complete',
            'workflow_step':        state['workflow_step'],
            'final_recommendations': state['final_recommendations'],
        }, indent=2)
    except Exception as exc:
        return json.dumps({'status': 'error', 'error': str(exc)}, indent=2)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("[Server] Starting Connoisseur MCP Server...")
    mcp.run()
