"""
JSON parsing pipeline with LLM-based automatic repair.

Public API
----------
parse_json_with_repair(response, max_retries)  -> Any         raises JSONRepairError
safe_parse_json(response, fallback, max_retries) -> Any       returns fallback on failure
safe_parse_dict(response, max_retries)          -> dict       returns {} on failure
safe_parse_list(response, max_retries)          -> list       returns [] on failure
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage


# ── Custom exception ──────────────────────────────────────────────────────────

class JSONRepairError(Exception):
    """Raised when JSON cannot be parsed even after all LLM repair attempts."""


# ── Extraction ────────────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r'```(?:json)?\s*([\s\S]*?)\s*```', re.IGNORECASE)


def extract_json_text(text: str) -> str:
    """Strip markdown fences and return the raw JSON candidate string.

    Input : LLM response that may wrap JSON in ```json ... ``` blocks.
    Output: Inner JSON text, or the original string if no fence found.
    """
    match = _FENCE_RE.search(text)
    return match.group(1).strip() if match else text.strip()


# ── Repair prompt builder ─────────────────────────────────────────────────────

def _build_repair_prompts(candidate: str, error: str) -> tuple[str, str]:
    """Return (system_msg, user_msg) that instruct the LLM to fix malformed JSON.

    Input : candidate — the invalid JSON string.
            error     — the JSONDecodeError message describing the problem.
    Output: Two strings ready to pass to SystemMessage / HumanMessage.
    Side-effects: none.
    """
    system_msg = (
        "You are a JSON repair expert.\n"
        "Your ONLY task is to fix and return valid JSON.\n\n"
        "Rules:\n"
        "- Output ONLY valid JSON\n"
        "- No explanations, no markdown fences\n"
        "- Do NOT add new information\n"
        "- Preserve original meaning\n"
        "- Fix syntax and formatting issues only"
    )
    user_msg = (
        f"The following JSON is invalid.\n\n"
        f"Invalid JSON:\n{candidate}\n\n"
        f"Validation error:\n{error}\n\n"
        f"Fix the JSON and return ONLY valid JSON."
    )
    return system_msg, user_msg


# ── LLM repair executor ───────────────────────────────────────────────────────

def _repair_via_llm(candidate: str, error: str) -> str:
    """Call the shared LLM to repair malformed JSON.

    Input : candidate — invalid JSON string.
            error     — error description to guide the LLM.
    Output: Raw LLM response text (may or may not be valid JSON — caller retries).
    Side-effects: one LLM inference call.
    """
    # Import here to avoid circular imports; llm module uses no json_utils symbols.
    from utils.llm import get_llm  # noqa: PLC0415

    llm = get_llm()
    system_msg, user_msg = _build_repair_prompts(candidate, error)
    messages = [SystemMessage(content=system_msg), HumanMessage(content=user_msg)]
    response = llm.invoke(messages)
    
    return response.content


# ── Main parsing pipeline ─────────────────────────────────────────────────────

def parse_json_with_repair(response: str, max_retries: int = 3) -> Any:
    """Parse JSON with fence extraction and LLM-assisted retry repair.

    Attempt flow:
      1. Extract JSON from markdown fences (if present).
      2. json.loads() — succeeds → return parsed value.
      3. On JSONDecodeError: ask LLM to repair, re-attempt up to max_retries times.
      4. If all attempts fail: raise JSONRepairError (caller decides fallback).

    Input : response    — raw LLM output (may contain fences or prose).
            max_retries — number of additional repair+parse cycles after the
                          initial failure (default 3).
    Output: Parsed Python value (dict, list, str, etc.).
    Raises: ValueError       if response is empty.
            JSONRepairError  if parsing fails after all repair attempts.
    """
    if not response or not response.strip():
        raise ValueError("[JSON] Empty response — nothing to parse")

    candidate = response
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        extracted = extract_json_text(candidate)

        try:
            parsed = json.loads(extracted)
            print(f"[JSON] Parsed successfully on attempt {attempt}")
            return parsed

        except json.JSONDecodeError as exc:
            last_error = exc
            if attempt == max_retries:
                break  # no more retries

            print(
                f"[JSON] Attempt {attempt} failed — "
                f"requesting LLM repair (error: {exc.msg})"
            )
            candidate = _repair_via_llm(extracted, str(exc))

    raise JSONRepairError(
        f"[JSON] Could not parse valid JSON after {max_retries} repair(s): {last_error}"
    )


# ── Safe wrappers (return fallback instead of raising) ───────────────────────

def safe_parse_json(
    response: str,
    fallback: Any = None,
    max_retries: int = 3,
) -> Any:
    """Like parse_json_with_repair but returns fallback on any failure.

    Input : response    — raw LLM output.
            fallback    — value to return if parsing ultimately fails.
            max_retries — repair attempt limit.
    Output: Parsed value, or fallback.
    Side-effects: prints debug lines; one or more LLM calls on repair path.
    """
    try:
        return parse_json_with_repair(response, max_retries=max_retries)
    except (ValueError, JSONRepairError) as exc:
        print(f"[JSON] safe_parse_json giving up — returning fallback. Reason: {exc}")
        return fallback


def safe_parse_dict(response: str, max_retries: int = 3) -> dict:
    """Parse JSON response, return {} if parsing fails."""
    result = safe_parse_json(response, fallback={}, max_retries=max_retries)
    return result if isinstance(result, dict) else {}


def safe_parse_list(response: str, max_retries: int = 3) -> list:
    """Parse JSON response, return [] if parsing fails."""
    result = safe_parse_json(response, fallback=[], max_retries=max_retries)
    return result if isinstance(result, list) else []


def safe_parse_str(response: str, max_retries: int = 3) -> str:
    """Parse JSON response, return '' if parsing fails."""
    result = safe_parse_json(response, fallback='', max_retries=max_retries)
    return result if isinstance(result, str) else ''
