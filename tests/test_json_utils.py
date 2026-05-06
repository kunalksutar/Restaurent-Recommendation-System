"""
Unit tests for utils/json_utils.py

Tests cover:
  - extract_json_text   — fence stripping
  - parse_json_with_repair — happy path + repair path
  - safe_parse_dict / safe_parse_list / safe_parse_str — typed fallbacks
  - JSONRepairError     — raised on exhausted retries
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from utils.json_utils import (
    JSONRepairError,
    extract_json_text,
    parse_json_with_repair,
    safe_parse_dict,
    safe_parse_list,
    safe_parse_str,
)


# ── extract_json_text ─────────────────────────────────────────────────────────

class TestExtractJsonText:

    def test_strips_json_fence(self):
        raw = '```json\n{"key": "value"}\n```'
        assert extract_json_text(raw) == '{"key": "value"}'

    def test_strips_plain_fence(self):
        raw = '```\n[1, 2, 3]\n```'
        assert extract_json_text(raw) == '[1, 2, 3]'

    def test_returns_raw_when_no_fence(self):
        raw = '{"key": "value"}'
        assert extract_json_text(raw) == raw

    def test_strips_surrounding_whitespace(self):
        raw = '  {"a": 1}  '
        assert extract_json_text(raw) == '{"a": 1}'

    def test_case_insensitive_json_fence(self):
        raw = '```JSON\n{"x": 1}\n```'
        assert extract_json_text(raw) == '{"x": 1}'

    def test_multiline_content_inside_fence(self):
        raw = '```json\n{\n  "a": 1,\n  "b": 2\n}\n```'
        result = extract_json_text(raw)
        assert json.loads(result) == {"a": 1, "b": 2}


# ── parse_json_with_repair — happy path ───────────────────────────────────────

class TestParseJsonWithRepairHappyPath:

    def test_plain_dict(self):
        assert parse_json_with_repair('{"a": 1}') == {"a": 1}

    def test_plain_list(self):
        assert parse_json_with_repair('[1, 2, 3]') == [1, 2, 3]

    def test_fenced_dict(self):
        assert parse_json_with_repair('```json\n{"k": "v"}\n```') == {"k": "v"}

    def test_empty_response_raises_value_error(self):
        with pytest.raises(ValueError, match="Empty response"):
            parse_json_with_repair('')

    def test_whitespace_only_raises_value_error(self):
        with pytest.raises(ValueError, match="Empty response"):
            parse_json_with_repair('   \n  ')


# ── parse_json_with_repair — LLM repair path ──────────────────────────────────

class TestParseJsonWithRepairRetry:

    @patch('utils.json_utils._repair_via_llm')
    def test_repairs_on_first_retry(self, mock_repair):
        """Bad JSON → one repair call → success."""
        mock_repair.return_value = '{"fixed": true}'
        result = parse_json_with_repair('bad json }{', max_retries=2)
        assert result == {"fixed": True}
        mock_repair.assert_called_once()

    @patch('utils.json_utils._repair_via_llm')
    def test_raises_after_exhausting_retries(self, mock_repair):
        """LLM keeps returning bad JSON → JSONRepairError after max_retries."""
        mock_repair.return_value = 'still bad json'
        with pytest.raises(JSONRepairError):
            parse_json_with_repair('bad json', max_retries=2)
        assert mock_repair.call_count == 2

    @patch('utils.json_utils._repair_via_llm')
    def test_repairs_on_second_retry(self, mock_repair):
        """Repair fails once, succeeds on second attempt."""
        mock_repair.side_effect = ['still bad', '{"repaired": "yes"}']
        result = parse_json_with_repair('bad json', max_retries=3)
        assert result == {"repaired": "yes"}
        assert mock_repair.call_count == 2


# ── safe_parse_dict / list / str ─────────────────────────────────────────────

class TestSafeWrappers:

    def test_safe_parse_dict_ok(self):
        assert safe_parse_dict('{"x": 1}') == {"x": 1}

    @patch('utils.json_utils._repair_via_llm')
    def test_safe_parse_dict_fallback(self, mock_repair):
        # Repair always returns bad JSON so all retries fail
        mock_repair.return_value = 'still not json'
        assert safe_parse_dict('not json at all!!!', max_retries=1) == {}

    def test_safe_parse_dict_wrong_type_returns_empty(self):
        # Valid JSON but not a dict → returns {} not the list
        assert safe_parse_dict('[1, 2, 3]') == {}

    def test_safe_parse_list_ok(self):
        assert safe_parse_list('[1, 2, 3]') == [1, 2, 3]

    def test_safe_parse_list_fallback(self):
        assert safe_parse_list('garbage') == []

    def test_safe_parse_list_wrong_type_returns_empty(self):
        assert safe_parse_list('{"a": 1}') == []

    def test_safe_parse_str_ok(self):
        assert safe_parse_str('"hello"') == "hello"

    def test_safe_parse_str_fallback(self):
        assert safe_parse_str('not json') == ''

    def test_safe_parse_str_wrong_type_returns_empty(self):
        assert safe_parse_str('[1, 2]') == ''
