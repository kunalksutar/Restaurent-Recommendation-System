"""
User intent classification.

Classifies a user message into one of five intents that drive the chatbot
routing logic in app.py.

Public API
----------
classify_intent(user_message)  -> str   one of VALID_INTENTS
VALID_INTENTS                  -> frozenset
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from utils.llm import get_llm

VALID_INTENTS: frozenset[str] = frozenset({
    'restaurant',     # user wants restaurant recommendations
    'recipe',         # user wants recipe recommendations
    'both',           # user wants both
    'clarification',  # user needs help or is asking a general question
    'database',       # user wants to add/edit database entries
})

_SYSTEM_PROMPT = """
You are an intent classifier for a food recommendation chatbot.

Classify the user's message as EXACTLY ONE of:
- "restaurant"    — user wants restaurant recommendations
- "recipe"        — user wants recipe recommendations
- "both"          — user wants both restaurants and recipes
- "clarification" — user needs help or is asking a general question
- "database"      — user wants to add or edit database entries

Respond with ONLY the label — no punctuation, no explanation.
""".strip()


def classify_intent(user_message: str) -> str:
    """Classify a user message into one of five routing intents.

    Input : user_message — raw chat input from the user.
    Output: One of the VALID_INTENTS strings; defaults to 'clarification'
            if the model returns an unexpected label.
    Side-effects: one LLM inference call; one print line.
    """
    llm = get_llm()
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]
    raw = llm.invoke(messages).content.strip().lower()
    intent = raw if raw in VALID_INTENTS else 'clarification'
    print(f"[Intent] '{user_message[:60]}' → {intent}")
    return intent
