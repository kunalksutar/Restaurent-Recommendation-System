"""
Recommendation response formatter.

Converts raw recommendation dicts from the workflow into readable
markdown strings suitable for display in a Gradio chat window.

Public API
----------
format_recommendations(recommendations, intent)  -> str
format_workflow_error(exc)                       -> str
HELP_MESSAGE                                     -> str
DATABASE_REDIRECT_MESSAGE                        -> str
"""

from __future__ import annotations


# ── Static response strings ───────────────────────────────────────────────────

HELP_MESSAGE = (
    "I'm your food recommendation assistant! Tell me:\n"
    "- What cuisine you're craving\n"
    "- Any dietary restrictions (vegetarian, gluten-free, etc.)\n"
    "- Budget or occasion (casual, date night, etc.)\n\n"
    "I'll find matching restaurants and recipes just for you!"
)

DATABASE_REDIRECT_MESSAGE = (
    "To add or edit data, please use the **Add Restaurant** or **Add Recipe** "
    "tabs above.\n\nIs there anything else I can help you with?"
)

_NO_RESULTS = (
    "I couldn't generate recommendations. "
    "Please add more detail about your preferences."
)


# ── Formatter ─────────────────────────────────────────────────────────────────

def format_recommendations(
    recommendations: dict,
    intent: str = 'both',
) -> str:
    """Convert a recommendations dict into a Gradio-displayable markdown string.

    Input : recommendations — dict with 'restaurants' and/or 'recipes' lists.
                              Each item should have 'name' and 'reasoning' keys.
            intent          — 'restaurant', 'recipe', or 'both'; used to filter
                              which section is rendered.
    Output: Markdown string ready for a Gradio Chatbot component.
    """
    if not isinstance(recommendations, dict):
        return _NO_RESULTS

    restaurants = recommendations.get('restaurants', [])
    recipes     = recommendations.get('recipes', [])
    output      = ''

    if intent in {'restaurant', 'both'} and restaurants:
        output += '## Restaurant Recommendations\n\n'
        for i, r in enumerate(restaurants, start=1):
            name      = r.get('name', 'N/A')
            reasoning = r.get('reasoning', 'No reasoning provided.')
            output += f"**{i}. {name}**\n_{reasoning}_\n\n"

    if intent in {'recipe', 'both'} and recipes:
        output += '## Recipe Recommendations\n\n'
        for i, r in enumerate(recipes, start=1):
            name      = r.get('name', 'N/A')
            reasoning = r.get('reasoning', 'No reasoning provided.')
            output += f"**{i}. {name}**\n_{reasoning}_\n\n"

    return output.strip() or _NO_RESULTS


def format_workflow_error(exc: Exception) -> str:
    """Return a user-facing error message for an unhandled workflow exception.

    Input : exc — the exception that was caught.
    Output: Markdown string with error summary and recovery hint.
    """
    return (
        f"An error occurred while processing your request: `{exc}`\n\n"
        "Make sure Ollama is running (`ollama serve`) and try again."
    )
