"""
Agent invocation helpers.

Public API
----------
call_agent(agent_key, user_message)              -> str   raw LLM text
call_json_agent(agent_key, user_message, ...)    -> Any   parsed JSON or fallback
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents.configs import AGENT_PROMPTS
from utils.json_utils import safe_parse_json
from utils.llm import get_llm


def call_agent(agent_key: str, user_message: str) -> str:
    """Invoke a named agent via the shared Ollama LLM.

    Input : agent_key    — key in AGENT_PROMPTS (e.g. 'food_trend_analyst').
            user_message — task instruction / query for this invocation.
    Output: Raw LLM response text.
    Side-effects: one LLM inference call; prints a short log line.
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=AGENT_PROMPTS[agent_key]),
        HumanMessage(content=user_message),
    ]
    response = llm.invoke(messages)
    print(f"[{agent_key}] Raw response received")
    return response.content


def call_json_agent(
    agent_key: str,
    user_message: str,
    fallback: Any = None,
    max_retries: int = 3,
) -> Any:
    """Call an agent and return the response parsed as JSON.

    Wraps call_agent() with the full JSON repair pipeline.
    If JSON still cannot be parsed after retries, returns fallback.

    Input : agent_key    — agent registry key.
            user_message — task instruction sent to the agent.
            fallback     — value returned when all parsing attempts fail.
            max_retries  — LLM-based repair attempts after the first failure.
    Output: Parsed Python value (dict / list / etc.), or fallback.
    Side-effects: one or more LLM calls; structured print logging.
    """
    raw = call_agent(agent_key, user_message)

    parsed = safe_parse_json(raw, fallback=fallback, max_retries=max_retries)
    if parsed is not fallback:
        print(f"[{agent_key}] Structured JSON ready")
    else:
        print(f"[{agent_key}] JSON parsing failed — returning fallback")

    return parsed
