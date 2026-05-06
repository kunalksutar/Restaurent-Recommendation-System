"""
Multi-agent workflow orchestrator.

Runs 4 phases in the correct order:
  Phase 1 (sequential)  → node_generate_profile
  Phase 2 (sequential)  → node_retrieve_candidates
  Phase 3 (parallel)    → node_analyze_trends
                           node_analyze_styles
                           node_evaluate_nutrition
  Phase 4 (sequential)  → node_generate_recommendations

A shared state dict flows through every node.  Phase 3 nodes receive their
own shallow copy of state so concurrent reads are safe; their exclusive
output keys are merged back after all three futures complete.

Public API
----------
run_workflow(user_input)  -> dict   fully populated state dict
INITIAL_STATE             -> dict   state template (do not mutate directly)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from workflow.nodes import (
    node_analyze_styles,
    node_analyze_trends,
    node_evaluate_nutrition,
    node_generate_profile,
    node_generate_recommendations,
    node_retrieve_candidates,
)


# ── Shared state template ─────────────────────────────────────────────────────

INITIAL_STATE: dict[str, Any] = {
    'user_input':            '',   # raw user activity / preferences string
    'user_profile':          {},   # Phase 1: structured preference profile
    'retrieved_restaurants': [],   # Phase 2: restaurant candidates
    'retrieved_recipes':     [],   # Phase 2: recipe candidates
    'trend_analysis':        {},   # Phase 3a: food trend insights
    'style_analysis':        {},   # Phase 3b: cuisine/flavour analysis
    'nutrition_analysis':    {},   # Phase 3c: dietary/nutrition evaluation
    'final_recommendations': {},   # Phase 4: top-5 restaurants + recipes
    'workflow_step':         'start',
}


# ── Orchestrator ──────────────────────────────────────────────────────────────

def run_workflow(user_input: str) -> dict[str, Any]:
    """Execute the complete 4-phase multi-agent recommendation pipeline.

    Input : user_input — raw text describing the user's dining history,
                         preferences, or a structured preference string.
    Output: Fully populated state dict; see INITIAL_STATE for field names.
    Side-effects: multiple LLM inference calls; structured print logging.
    """
    # Fresh state — never mutate INITIAL_STATE directly
    state: dict[str, Any] = {**INITIAL_STATE, 'user_input': user_input}

    # Phase 1: Build user profile sequentially
    state = node_generate_profile(state)

    # Phase 2: Retrieve candidates sequentially
    state = node_retrieve_candidates(state)

    # Phase 3: Run three analysis agents in parallel to reduce wall-clock time.
    # Each node gets a shallow copy so concurrent reads don't share a mutable reference.
    print('\n[Phase 3] Running analysis agents in parallel...')
    with ThreadPoolExecutor(max_workers=3) as executor:
        fut_trends    = executor.submit(node_analyze_trends,     dict(state))
        fut_styles    = executor.submit(node_analyze_styles,     dict(state))
        fut_nutrition = executor.submit(node_evaluate_nutrition, dict(state))

        res_trends    = fut_trends.result()
        res_styles    = fut_styles.result()
        res_nutrition = fut_nutrition.result()

    # Merge the three exclusive Phase 3 output keys back into main state
    state['trend_analysis']     = res_trends['trend_analysis']
    state['style_analysis']     = res_styles['style_analysis']
    state['nutrition_analysis'] = res_nutrition['nutrition_analysis']

    # Phase 4: Synthesise all insights into final recommendations
    state = node_generate_recommendations(state)

    print(f"\n[Workflow] Complete — step={state['workflow_step']}")
    return state
