"""
Unit tests for agents/configs.py and agents/caller.py

Tests cover:
  - AGENT_CONFIGS completeness and structure
  - TASK_CONFIGS completeness and agent cross-references
  - create_agent_prompt output
  - call_agent   — mocked LLM
  - call_json_agent — happy path and fallback path
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from agents.configs import (
    AGENT_CONFIGS,
    AGENT_PROMPTS,
    TASK_CONFIGS,
    create_agent_prompt,
)

# Expected registry keys — changing these is a breaking change
EXPECTED_AGENT_KEYS = {
    'user_profile_generator',
    'rag_retriever',
    'food_trend_analyst',
    'food_style_expert',
    'nutrition_expert',
    'recommendation_expert',
}

EXPECTED_TASK_KEYS = {
    'generate_profile',
    'retrieve_candidates',
    'analyze_trends',
    'analyze_styles',
    'evaluate_nutrition',
    'generate_recommendations',
}


# ── Agent config registry ─────────────────────────────────────────────────────

class TestAgentConfigs:

    def test_all_expected_agents_present(self):
        assert set(AGENT_CONFIGS.keys()) == EXPECTED_AGENT_KEYS

    def test_each_config_has_required_fields(self):
        for key, cfg in AGENT_CONFIGS.items():
            assert 'role'      in cfg, f"{key} missing 'role'"
            assert 'goal'      in cfg, f"{key} missing 'goal'"
            assert 'backstory' in cfg, f"{key} missing 'backstory'"

    def test_all_expected_tasks_present(self):
        assert set(TASK_CONFIGS.keys()) == EXPECTED_TASK_KEYS

    def test_each_task_references_valid_agent(self):
        for key, task in TASK_CONFIGS.items():
            assert task['agent'] in AGENT_CONFIGS, (
                f"Task '{key}' references unknown agent '{task['agent']}'"
            )

    def test_all_prompts_pre_built(self):
        assert set(AGENT_PROMPTS.keys()) == EXPECTED_AGENT_KEYS

    def test_prompts_contain_role(self):
        for key, prompt in AGENT_PROMPTS.items():
            role = AGENT_CONFIGS[key]['role']
            assert role in prompt, f"Prompt for '{key}' does not contain its role"


# ── create_agent_prompt ───────────────────────────────────────────────────────

class TestCreateAgentPrompt:

    def test_contains_all_three_fields(self):
        cfg = {
            'role':      'Test Role',
            'goal':      'Test goal text',
            'backstory': 'Test backstory text',
        }
        prompt = create_agent_prompt(cfg)
        assert 'Test Role'      in prompt
        assert 'Test goal text' in prompt
        assert 'Test backstory' in prompt

    def test_returns_string(self):
        cfg = {'role': 'R', 'goal': 'G', 'backstory': 'B'}
        assert isinstance(create_agent_prompt(cfg), str)


# ── call_agent ────────────────────────────────────────────────────────────────

class TestCallAgent:

    @patch('agents.caller.get_llm')
    def test_returns_llm_content(self, mock_get_llm):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='agent reply')
        mock_get_llm.return_value = fake_llm

        from agents.caller import call_agent
        result = call_agent('user_profile_generator', 'test message')
        assert result == 'agent reply'

    @patch('agents.caller.get_llm')
    def test_invoked_with_correct_message_types(self, mock_get_llm):
        from langchain_core.messages import HumanMessage, SystemMessage
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='ok')
        mock_get_llm.return_value = fake_llm

        from agents.caller import call_agent
        call_agent('rag_retriever', 'my query')

        call_args = fake_llm.invoke.call_args[0][0]
        assert isinstance(call_args[0], SystemMessage)
        assert isinstance(call_args[1], HumanMessage)
        assert 'my query' in call_args[1].content


# ── call_json_agent ───────────────────────────────────────────────────────────

class TestCallJsonAgent:

    @patch('agents.caller.get_llm')
    def test_returns_parsed_dict(self, mock_get_llm):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='{"score": 7}')
        mock_get_llm.return_value = fake_llm

        from agents.caller import call_json_agent
        result = call_json_agent('nutrition_expert', 'evaluate this')
        assert result == {"score": 7}

    @patch('agents.caller.get_llm')
    def test_returns_fallback_on_bad_json(self, mock_get_llm):
        fake_llm = MagicMock()
        # Always returns unparseable content
        fake_llm.invoke.return_value = MagicMock(content='not json at all!!!')
        mock_get_llm.return_value = fake_llm

        from agents.caller import call_json_agent
        result = call_json_agent(
            'food_trend_analyst', 'analyse trends',
            fallback={'trends': []},
            max_retries=0,
        )
        assert result == {'trends': []}
