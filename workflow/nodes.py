"""
Workflow node functions — one per pipeline phase/agent.

Each node:
  1. Reads the fields it needs from the shared state dict.
  2. Calls the corresponding agent via call_json_agent().
  3. Writes its output back into state and returns it.

Nodes are designed to be called by the orchestrator; Phase 3 nodes
are safe to run concurrently because they only read from state and
write to their own exclusive output key.
"""

from __future__ import annotations

import json

from agents.caller import call_json_agent


# ── Phase 1 ───────────────────────────────────────────────────────────────────

def node_generate_profile(state: dict) -> dict:
    """Build a structured user preference profile from raw activity data.

    Reads  : state['user_input']
    Writes : state['user_profile'], state['workflow_step'] = 'profile_done'
    """
    print('\n[Phase 1] Generating user profile...')
    msg = (
        f"Analyse this user data and create a comprehensive profile:\n\n"
        f"{state['user_input']}\n\n"
        "Return ONLY valid JSON with keys: favorite_cuisines (list), "
        "dietary_restrictions (list), dining_occasions (list), price_range (str), "
        "adventurousness_score (1-10), flavor_preferences (list), summary (str)."
    )
    profile = call_json_agent('user_profile_generator', msg, fallback={'summary': 'default'})
    print(f"[user_profile_generator] {str(profile.get('summary', ''))[:100]}")

    state['user_profile']  = profile
    state['workflow_step'] = 'profile_done'
    return state


# ── Phase 2 ───────────────────────────────────────────────────────────────────

def node_retrieve_candidates(state: dict) -> dict:
    """Retrieve relevant restaurant and recipe candidates for the user profile.

    Reads  : state['user_profile']
    Writes : state['retrieved_restaurants'], state['retrieved_recipes'],
             state['workflow_step'] = 'retrieved'
    """
    print('\n[Phase 2] Retrieving candidates from vector database...')
    msg = (
        f"Based on this user profile:\n{json.dumps(state['user_profile'], indent=2)}\n\n"
        "Simulate retrieving the top 20 restaurants and 20 recipes from a vector database.\n"
        "Return ONLY valid JSON with two keys:\n"
        "  restaurants: list of {name, cuisine, price, rating, description}\n"
        "  recipes: list of {name, cuisine, difficulty, prep_time, description}"
    )
    data = call_json_agent('rag_retriever', msg, fallback={'restaurants': [], 'recipes': []})

    restaurants = data.get('restaurants', []) if isinstance(data, dict) else []
    recipes     = data.get('recipes', [])     if isinstance(data, dict) else []

    print(f"[rag_retriever] Restaurant candidates → {len(restaurants)}")
    print(f"[rag_retriever] Recipe candidates     → {len(recipes)}")

    state['retrieved_restaurants'] = restaurants
    state['retrieved_recipes']     = recipes
    state['workflow_step']         = 'retrieved'
    return state


# ── Phase 3a ──────────────────────────────────────────────────────────────────

def node_analyze_trends(state: dict) -> dict:
    """Identify current food trends in the retrieved candidates.

    Reads  : state['retrieved_restaurants'], state['retrieved_recipes']
    Writes : state['trend_analysis']
    Thread-safe: only writes to 'trend_analysis', a key no other Phase 3 node touches.
    """
    print('\n[Phase 3a] Analysing food trends...')
    msg = (
        "Analyse these retrieved options for current food trends:\n"
        f"Restaurants: {json.dumps(state['retrieved_restaurants'][:5], indent=2)}\n"
        f"Recipes: {json.dumps(state['retrieved_recipes'][:5], indent=2)}\n\n"
        "Identify 3-5 relevant trends and how they relate to the user's interests.\n"
        'Return ONLY valid JSON: {"trends": [{"name": str, "description": str, "relevance": str}]}'
    )
    trend_analysis = call_json_agent(
        'food_trend_analyst', msg, fallback={'trends': []}
    )
    print(f"[food_trend_analyst] {str(trend_analysis)[:100]}")

    state['trend_analysis'] = trend_analysis
    return state


# ── Phase 3b ──────────────────────────────────────────────────────────────────

def node_analyze_styles(state: dict) -> dict:
    """Analyse cuisine types and flavour profiles of the retrieved candidates.

    Reads  : state['user_profile'], state['retrieved_restaurants'],
             state['retrieved_recipes']
    Writes : state['style_analysis']
    Thread-safe: only writes to 'style_analysis'.
    """
    print('\n[Phase 3b] Analysing food styles...')
    msg = (
        "Analyse the cuisine types and flavour profiles of these options:\n"
        f"User Profile: {json.dumps(state['user_profile'], indent=2)}\n"
        f"Restaurants: {json.dumps(state['retrieved_restaurants'][:5], indent=2)}\n"
        f"Recipes: {json.dumps(state['retrieved_recipes'][:5], indent=2)}\n\n"
        'Return ONLY valid JSON: {"dominant_cuisines": [], "flavor_profiles": [], '
        '"cooking_techniques": [], "ingredient_patterns": [], '
        '"cuisine_diversity_score": 0, "summary": ""}'
    )
    style_analysis = call_json_agent(
        'food_style_expert', msg,
        fallback={'dominant_cuisines': [], 'flavor_profiles': [], 'summary': ''}
    )
    print(f"[food_style_expert] {str(style_analysis)[:100]}")

    state['style_analysis'] = style_analysis
    return state


# ── Phase 3c ──────────────────────────────────────────────────────────────────

def node_evaluate_nutrition(state: dict) -> dict:
    """Evaluate dietary compliance and nutritional fit of retrieved candidates.

    Reads  : state['user_profile'], state['retrieved_restaurants'],
             state['retrieved_recipes']
    Writes : state['nutrition_analysis']
    Thread-safe: only writes to 'nutrition_analysis'.
    """
    print('\n[Phase 3c] Evaluating nutrition...')
    msg = (
        "Evaluate the nutritional fit and dietary compliance for:\n"
        f"Profile: {json.dumps(state['user_profile'], indent=2)}\n"
        f"Restaurants: {json.dumps(state['retrieved_restaurants'][:5], indent=2)}\n"
        f"Recipes: {json.dumps(state['retrieved_recipes'][:5], indent=2)}\n\n"
        'Return ONLY valid JSON: {"compliant_items": [], "flagged_items": [], '
        '"nutritional_highlights": []}'
    )
    nutrition_analysis = call_json_agent(
        'nutrition_expert', msg,
        fallback={'compliant_items': [], 'flagged_items': [], 'nutritional_highlights': []}
    )
    print("  Nutrition evaluation complete")

    state['nutrition_analysis'] = nutrition_analysis
    return state


# ── Phase 4 ───────────────────────────────────────────────────────────────────

def node_generate_recommendations(state: dict) -> dict:
    """Synthesise all agent insights into the final top-5 recommendations.

    Reads  : all Phase 1–3 outputs from state.
    Writes : state['final_recommendations'], state['workflow_step'] = 'complete'
    """
    print('\n[Phase 4] Generating final recommendations...')
    msg = (
        "Synthesise these insights into top-5 restaurant and top-5 recipe recommendations:\n\n"
        f"User Profile:  {json.dumps(state['user_profile'], indent=2)}\n"
        f"Restaurants:   {json.dumps(state['retrieved_restaurants'][:10], indent=2)}\n"
        f"Recipes:       {json.dumps(state['retrieved_recipes'][:10], indent=2)}\n"
        f"Trends:        {json.dumps(state['trend_analysis'], indent=2)}\n"
        f"Styles:        {json.dumps(state['style_analysis'], indent=2)}\n"
        f"Nutrition:     {json.dumps(state['nutrition_analysis'], indent=2)}\n\n"
        "For each pick explain: profile match, trend alignment, style fit, nutrition.\n"
        'Return ONLY valid JSON:\n'
        '{"restaurants": [{"name": str, "reasoning": str}], '
        '"recipes": [{"name": str, "reasoning": str}]}'
    )
    recs = call_json_agent(
        'recommendation_expert', msg,
        fallback={'restaurants': [], 'recipes': []}
    )

    r_count = len(recs.get('restaurants', [])) if isinstance(recs, dict) else 0
    c_count = len(recs.get('recipes', []))     if isinstance(recs, dict) else 0
    print(f"[recommendation_expert] Restaurants → {r_count}")
    print(f"[recommendation_expert] Recipes     → {c_count}")

    state['final_recommendations'] = recs
    state['workflow_step']         = 'complete'
    return state
