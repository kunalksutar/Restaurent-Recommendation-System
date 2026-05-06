"""
Unit tests for chatbot/intent.py, chatbot/preferences.py, chatbot/formatter.py
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from chatbot.formatter import (
    DATABASE_REDIRECT_MESSAGE,
    HELP_MESSAGE,
    format_recommendations,
    format_workflow_error,
)
from chatbot.intent import VALID_INTENTS, classify_intent
from chatbot.preferences import build_workflow_input, extract_preferences


# ── classify_intent ───────────────────────────────────────────────────────────

class TestClassifyIntent:

    @patch('chatbot.intent.get_llm')
    def test_known_intents_pass_through(self, mock_get_llm):
        for intent in VALID_INTENTS:
            fake_llm = MagicMock()
            fake_llm.invoke.return_value = MagicMock(content=intent)
            mock_get_llm.return_value = fake_llm
            assert classify_intent('test message') == intent

    @patch('chatbot.intent.get_llm')
    def test_unknown_label_falls_back_to_clarification(self, mock_get_llm):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='unknown_garbage')
        mock_get_llm.return_value = fake_llm
        assert classify_intent('anything') == 'clarification'

    @patch('chatbot.intent.get_llm')
    def test_strips_whitespace_and_lowercases(self, mock_get_llm):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='  RESTAURANT  ')
        mock_get_llm.return_value = fake_llm
        assert classify_intent('some message') == 'restaurant'


# ── extract_preferences ───────────────────────────────────────────────────────

class TestExtractPreferences:

    @patch('chatbot.preferences.get_llm')
    def test_returns_dict_with_required_keys(self, mock_get_llm):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='''{
            "favorite_cuisines": ["Thai"],
            "dietary_restrictions": ["vegetarian"],
            "dining_occasion": "casual",
            "price_range": "$",
            "flavor_preferences": ["spicy"],
            "other_preferences": ""
        }''')
        mock_get_llm.return_value = fake_llm

        prefs = extract_preferences('I love spicy Thai food, I am vegetarian')
        assert prefs['favorite_cuisines'] == ['Thai']
        assert prefs['dietary_restrictions'] == ['vegetarian']

    @patch('utils.json_utils._repair_via_llm')
    @patch('chatbot.preferences.get_llm')
    def test_fallback_on_bad_json(self, mock_get_llm, mock_repair):
        # LLM returns bad JSON; repair also returns bad JSON so fallback triggers
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = MagicMock(content='not json at all')
        mock_get_llm.return_value = fake_llm
        mock_repair.return_value = 'still bad json'

        prefs = extract_preferences('some message')
        assert isinstance(prefs, dict)
        assert 'favorite_cuisines' in prefs


# ── build_workflow_input ──────────────────────────────────────────────────────

class TestBuildWorkflowInput:

    def test_includes_all_preference_fields(self):
        prefs = {
            'favorite_cuisines': ['Italian'],
            'dietary_restrictions': ['gluten-free'],
            'dining_occasion': 'date night',
            'price_range': '$$$',
            'flavor_preferences': ['rich', 'creamy'],
            'other_preferences': 'outdoor seating preferred',
        }
        result = build_workflow_input(prefs)
        assert 'Italian'   in result
        assert 'gluten-free' in result
        assert 'date night' in result
        assert '$$$'       in result
        assert 'creamy'    in result
        assert 'outdoor'   in result

    def test_handles_missing_keys_gracefully(self):
        result = build_workflow_input({})
        assert isinstance(result, str)
        assert len(result) > 0


# ── format_recommendations ────────────────────────────────────────────────────

class TestFormatRecommendations:

    _sample = {
        'restaurants': [{'name': 'The Green Bowl', 'reasoning': 'Vegan friendly.'}],
        'recipes':     [{'name': 'Quinoa Salad',   'reasoning': 'Light and healthy.'}],
    }

    def test_includes_restaurant_names(self):
        out = format_recommendations(self._sample)
        assert 'The Green Bowl' in out

    def test_includes_recipe_names(self):
        out = format_recommendations(self._sample)
        assert 'Quinoa Salad' in out

    def test_restaurant_only_intent(self):
        out = format_recommendations(self._sample, intent='restaurant')
        assert 'The Green Bowl' in out
        assert 'Quinoa Salad' not in out

    def test_recipe_only_intent(self):
        out = format_recommendations(self._sample, intent='recipe')
        assert 'Quinoa Salad' in out
        assert 'The Green Bowl' not in out

    def test_empty_recommendations_returns_fallback_message(self):
        out = format_recommendations({})
        # The fallback message contains either "could not", "couldn't", or "no result"
        lower = out.lower()
        assert 'could' in lower or 'no result' in lower

    def test_non_dict_input_returns_fallback(self):
        out = format_recommendations('bad input')  # type: ignore[arg-type]
        assert isinstance(out, str)

    def test_missing_reasoning_uses_default(self):
        recs = {'restaurants': [{'name': 'Place'}]}
        out  = format_recommendations(recs, intent='restaurant')
        assert 'Place' in out
        assert 'No reasoning' in out


# ── format_workflow_error ─────────────────────────────────────────────────────

class TestFormatWorkflowError:

    def test_contains_exception_message(self):
        exc = ValueError("Ollama is down")
        out = format_workflow_error(exc)
        assert 'Ollama is down' in out

    def test_contains_recovery_hint(self):
        out = format_workflow_error(RuntimeError("timeout"))
        assert 'ollama serve' in out.lower()


# ── Static message constants ──────────────────────────────────────────────────

class TestStaticMessages:

    def test_help_message_is_nonempty_string(self):
        assert isinstance(HELP_MESSAGE, str) and len(HELP_MESSAGE) > 10

    def test_database_redirect_is_nonempty_string(self):
        assert isinstance(DATABASE_REDIRECT_MESSAGE, str) and len(DATABASE_REDIRECT_MESSAGE) > 10
