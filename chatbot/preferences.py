"""
User preference extraction and workflow input builder.

Converts a free-text user message into a structured preference dict,
then formats that dict into a workflow-ready input string.

Public API
----------
extract_preferences(user_message)    -> dict
build_workflow_input(preferences)    -> str
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from utils.json_utils import safe_parse_dict
from utils.llm import get_llm

_SYSTEM_PROMPT = """
You are a preference extractor for a food recommendation chatbot.

Extract preferences from the user's message and return ONLY valid JSON with these keys:
- favorite_cuisines    : list of cuisines mentioned
- dietary_restrictions : list of dietary needs (vegetarian, gluten-free, etc.)
- dining_occasion      : type of dining (casual, fine dining, etc.) or "not specified"
- price_range          : "$", "$$", "$$$", "$$$$", or "not specified"
- flavor_preferences   : list of flavour descriptors (spicy, sweet, umami, etc.)
- other_preferences    : any other relevant details as a string

Use empty lists or "not specified" for missing fields.
Respond with ONLY valid JSON.
""".strip()

_FALLBACK_PREFS: dict[str, Any] = {
    'favorite_cuisines': [],
    'dietary_restrictions': [],
    'dining_occasion': 'not specified',
    'price_range': 'not specified',
    'flavor_preferences': [],
    'other_preferences': '',
}


def extract_preferences(user_message: str) -> dict[str, Any]:
    """Parse a free-text user message into a structured preference dict.

    Input : user_message — raw chat input (e.g. 'I want spicy Thai, I'm vegan').
    Output: Dict with keys from _FALLBACK_PREFS; any extraction failure
            returns the fallback dict with other_preferences = user_message.
    Side-effects: one LLM inference call; one print line.
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    raw = llm.invoke(messages).content
    prefs = safe_parse_dict(raw)

    if not prefs:
        prefs = {**_FALLBACK_PREFS, 'other_preferences': user_message}

    print(f"[Prefs] Extracted cuisines={prefs.get('favorite_cuisines')} "
          f"restrictions={prefs.get('dietary_restrictions')}")
    return prefs


def build_workflow_input(preferences: dict[str, Any]) -> str:
    """Format a preferences dict into the plain-text string expected by run_workflow().

    Input : preferences — dict as returned by extract_preferences().
    Output: Multi-line string that the user_profile_generator agent can parse.
    """
    return (
        f"Favourite cuisines: {preferences.get('favorite_cuisines', [])}\n"
        f"Dietary restrictions: {preferences.get('dietary_restrictions', [])}\n"
        f"Dining occasion: {preferences.get('dining_occasion', 'not specified')}\n"
        f"Price range: {preferences.get('price_range', 'not specified')}\n"
        f"Flavour preferences: {preferences.get('flavor_preferences', [])}\n"
        f"Other preferences: {preferences.get('other_preferences', '')}"
    )
