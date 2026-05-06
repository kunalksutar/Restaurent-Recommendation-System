"""
Unit tests for workflow/nodes.py and workflow/orchestrator.py

Tests cover:
  - Each node: correct state reads, correct state writes, graceful fallback on error
  - run_workflow: phase ordering, parallel merge, complete workflow_step
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from workflow.orchestrator import INITIAL_STATE, run_workflow


# ── Shared fixtures ───────────────────────────────────────────────────────────

def _base_state(**overrides) -> dict:
    """Return a fresh copy of INITIAL_STATE with optional overrides."""
    return {**INITIAL_STATE, **overrides}


# ── node_generate_profile ─────────────────────────────────────────────────────

class TestNodeGenerateProfile:

    @patch('workflow.nodes.call_json_agent')
    def test_writes_user_profile(self, mock_agent):
        mock_agent.return_value = {
            'favorite_cuisines': ['Thai'],
            'summary': 'Spicy food lover',
        }
        from workflow.nodes import node_generate_profile
        state = _base_state(user_input='I love Thai food')
        out = node_generate_profile(state)

        assert out['user_profile']['favorite_cuisines'] == ['Thai']
        assert out['workflow_step'] == 'profile_done'

    @patch('workflow.nodes.call_json_agent')
    def test_uses_fallback_on_agent_failure(self, mock_agent):
        mock_agent.return_value = {'summary': 'default'}  # fallback value
        from workflow.nodes import node_generate_profile
        state = _base_state(user_input='test')
        out = node_generate_profile(state)

        assert 'summary' in out['user_profile']
        assert out['workflow_step'] == 'profile_done'


# ── node_retrieve_candidates ──────────────────────────────────────────────────

class TestNodeRetrieveCandidates:

    @patch('workflow.nodes.call_json_agent')
    def test_writes_restaurants_and_recipes(self, mock_agent):
        mock_agent.return_value = {
            'restaurants': [{'name': 'R1'}],
            'recipes':     [{'name': 'C1'}],
        }
        from workflow.nodes import node_retrieve_candidates
        state = _base_state(user_profile={'favorite_cuisines': ['Italian']})
        out = node_retrieve_candidates(state)

        assert out['retrieved_restaurants'] == [{'name': 'R1'}]
        assert out['retrieved_recipes']     == [{'name': 'C1'}]
        assert out['workflow_step'] == 'retrieved'

    @patch('workflow.nodes.call_json_agent')
    def test_empty_lists_on_fallback(self, mock_agent):
        mock_agent.return_value = {'restaurants': [], 'recipes': []}
        from workflow.nodes import node_retrieve_candidates
        state = _base_state(user_profile={})
        out = node_retrieve_candidates(state)

        assert out['retrieved_restaurants'] == []
        assert out['retrieved_recipes']     == []


# ── Phase 3 nodes ─────────────────────────────────────────────────────────────

class TestPhase3Nodes:

    @patch('workflow.nodes.call_json_agent')
    def test_analyze_trends_writes_trend_analysis(self, mock_agent):
        mock_agent.return_value = {'trends': [{'name': 'Plant-based'}]}
        from workflow.nodes import node_analyze_trends
        state = _base_state(
            retrieved_restaurants=[{'name': 'R'}],
            retrieved_recipes=[{'name': 'C'}],
        )
        out = node_analyze_trends(state)
        assert 'trends' in out['trend_analysis']

    @patch('workflow.nodes.call_json_agent')
    def test_analyze_styles_writes_style_analysis(self, mock_agent):
        mock_agent.return_value = {'dominant_cuisines': ['Japanese'], 'summary': 'umami'}
        from workflow.nodes import node_analyze_styles
        state = _base_state(
            user_profile={},
            retrieved_restaurants=[],
            retrieved_recipes=[],
        )
        out = node_analyze_styles(state)
        assert 'dominant_cuisines' in out['style_analysis']

    @patch('workflow.nodes.call_json_agent')
    def test_evaluate_nutrition_writes_nutrition_analysis(self, mock_agent):
        mock_agent.return_value = {
            'compliant_items': ['R1'],
            'flagged_items': [],
            'nutritional_highlights': [],
        }
        from workflow.nodes import node_evaluate_nutrition
        state = _base_state(
            user_profile={},
            retrieved_restaurants=[],
            retrieved_recipes=[],
        )
        out = node_evaluate_nutrition(state)
        assert 'compliant_items' in out['nutrition_analysis']


# ── node_generate_recommendations ────────────────────────────────────────────

class TestNodeGenerateRecommendations:

    @patch('workflow.nodes.call_json_agent')
    def test_writes_final_recommendations(self, mock_agent):
        mock_agent.return_value = {
            'restaurants': [{'name': 'Best Place', 'reasoning': 'Great food'}],
            'recipes':     [{'name': 'Easy Pasta', 'reasoning': 'Simple'}],
        }
        from workflow.nodes import node_generate_recommendations
        state = _base_state(
            user_profile={},
            retrieved_restaurants=[],
            retrieved_recipes=[],
            trend_analysis={},
            style_analysis={},
            nutrition_analysis={},
        )
        out = node_generate_recommendations(state)

        assert len(out['final_recommendations']['restaurants']) == 1
        assert out['workflow_step'] == 'complete'


# ── run_workflow (full orchestrator) ──────────────────────────────────────────

class TestRunWorkflow:

    @patch('workflow.nodes.call_json_agent')
    def test_completes_all_phases(self, mock_agent):
        """All six agent calls return stub data; workflow must reach 'complete'."""
        def _agent_stub(agent_key, *args, **kwargs):
            return {
                'user_profile_generator': {
                    'favorite_cuisines': ['Vegan'],
                    'summary': 'stub',
                },
                'rag_retriever': {'restaurants': [], 'recipes': []},
                'food_trend_analyst': {'trends': []},
                'food_style_expert':  {'dominant_cuisines': [], 'flavor_profiles': [], 'summary': ''},
                'nutrition_expert':   {'compliant_items': [], 'flagged_items': [], 'nutritional_highlights': []},
                'recommendation_expert': {'restaurants': [], 'recipes': []},
            }.get(agent_key, {})

        mock_agent.side_effect = _agent_stub

        state = run_workflow('I love vegan food')

        assert state['workflow_step'] == 'complete'
        assert 'final_recommendations' in state
        assert 'user_profile' in state

    @patch('workflow.nodes.call_json_agent')
    def test_initial_user_input_preserved(self, mock_agent):
        mock_agent.return_value = {}
        state = run_workflow('spicy Thai please')
        assert state['user_input'] == 'spicy Thai please'

    @patch('workflow.nodes.call_json_agent')
    def test_does_not_mutate_initial_state_template(self, mock_agent):
        """run_workflow must not modify the INITIAL_STATE dict."""
        mock_agent.return_value = {}
        before = dict(INITIAL_STATE)
        run_workflow('test')
        assert INITIAL_STATE == before
