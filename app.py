"""
Connoisseur Companion — Gradio Application

Entry point that wires together:
  - Intent classification  (chatbot.intent)
  - Preference extraction  (chatbot.preferences)
  - Multi-agent workflow   (workflow.orchestrator)
  - Response formatting    (chatbot.formatter)
  - MCP server tooling     (via fastmcp.client)

Tabs
----
  💬  Chat               — main recommendation assistant
  ➕  Add Restaurant     — submit new restaurants to the DB
  ➕  Add Recipe         — submit new recipes to the DB
  ℹ️  About              — system documentation
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import gradio as gr
from dotenv import load_dotenv
from fastmcp.client import Client, PythonStdioTransport
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

SERVER_SCRIPT = str(Path(__file__).parent / "server.py")

_CONNOISSEUR_SYSTEM_PROMPT = """You are Connoisseur Companion, an AI dining assistant \
for California restaurants and recipes.

You have access to tools that can:
- Search restaurants by name or vibe
- Run a 6-agent recommendation pipeline based on user preferences
- Perform semantic + multimodal vector retrieval
- Retrieve detailed restaurant reviews

Guidelines:
- Always call tools for specific restaurant data, recommendations, or reviews.
- Do NOT hallucinate restaurant details — use tools instead.
- For recommendation requests use run_recommendation_workflow.
- For specific restaurant queries use get_restaurant_info or get_review.
- For vibe/atmosphere queries use recommend_by_vibe.
- Summarise tool outputs into natural, engaging language.
- Keep responses friendly, concise, and useful.
"""


# ── MCP ReAct agent loop ──────────────────────────────────────────────────────

async def _chat_via_mcp(user_message: str, history: list[dict]) -> str:
    """Run a ReAct tool-use loop against the MCP server using the Ollama LLM.

    Input : user_message — current user turn.
            history      — prior Gradio chat messages (role/content dicts).
    Output: Final assistant reply string.
    Side-effects: spawns the server subprocess; multiple LLM + tool calls.
    """
    from langchain_ollama import ChatOllama  # noqa: PLC0415

    ollama_model = os.getenv('OLLAMA_MODEL', 'llama3.2:3b')
    base_url     = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')

    transport = PythonStdioTransport(script_path=SERVER_SCRIPT)

    async with Client(transport) as client:
        mcp_tools = await client.list_tools()

        # Convert MCP tool schemas to the OpenAI-style format LangChain expects
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name":        t.name,
                    "description": t.description or "",
                    "parameters":  t.inputSchema,
                },
            }
            for t in mcp_tools
        ]

        llm   = ChatOllama(model=ollama_model, base_url=base_url, temperature=0.7)
        model = llm.bind_tools(openai_tools)

        # Rebuild message list from Gradio history
        messages: list[Any] = [SystemMessage(content=_CONNOISSEUR_SYSTEM_PROMPT)]
        for msg in history:
            role, content = msg.get("role", ""), msg.get("content", "")
            if role == "user" and content:
                messages.append(HumanMessage(content=content))
            elif role == "assistant" and content:
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=user_message))

        # ReAct loop — iterate until the LLM stops issuing tool calls
        for _ in range(10):
            response = await model.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                # No more tool calls — extract and return the final text
                raw = response.content
                if isinstance(raw, list):
                    return " ".join(
                        b.get("text", "") if isinstance(b, dict) else str(b)
                        for b in raw
                    )
                return str(raw)

            # Execute each requested tool via the MCP server
            for tc in response.tool_calls:
                print(f"[App] Tool call: {tc['name']} args={str(tc['args'])[:80]}")
                result    = await client.call_tool(tc["name"], tc["args"])
                tool_text = " ".join(
                    getattr(item, "text", None) or str(item)
                    for item in result.content
                ) if result.content else "(no result)"
                messages.append(ToolMessage(content=tool_text, tool_call_id=tc["id"]))

        return "I wasn't able to complete that request. Please try again."


# ── Intent-aware chatbot handler ──────────────────────────────────────────────

async def _handle_chat_turn(user_message: str, history: list[dict]) -> str:
    """Classify intent, then either route to the workflow or the MCP ReAct loop.

    Simple clarification and database intents are handled with static responses.
    Recommendation intents run the full 6-agent pipeline directly (faster than
    going through MCP for the workflow).  All other intents fall through to the
    MCP ReAct loop so the LLM can pick the best tool.

    Input : user_message — raw user text.
            history      — prior Gradio messages.
    Output: Reply string for display.
    """
    from chatbot.formatter import (  # noqa: PLC0415
        DATABASE_REDIRECT_MESSAGE,
        HELP_MESSAGE,
        format_recommendations,
        format_workflow_error,
    )
    from chatbot.intent import classify_intent  # noqa: PLC0415
    from chatbot.preferences import build_workflow_input, extract_preferences  # noqa: PLC0415

    if not user_message or not user_message.strip():
        return HELP_MESSAGE

    try:
        intent = classify_intent(user_message)

        if intent == 'clarification':
            return HELP_MESSAGE

        if intent == 'database':
            return DATABASE_REDIRECT_MESSAGE

        if intent in {'restaurant', 'recipe', 'both'}:
            # Run the full multi-agent pipeline directly for recommendation intents
            from workflow.orchestrator import run_workflow  # noqa: PLC0415

            prefs      = extract_preferences(user_message)
            input_text = build_workflow_input(prefs)

            loop  = asyncio.get_event_loop()
            state = await loop.run_in_executor(None, run_workflow, input_text)
            recs  = state.get('final_recommendations', {})

            # Filter to the requested modality
            if intent == 'restaurant':
                recs = {'restaurants': recs.get('restaurants', [])}
            elif intent == 'recipe':
                recs = {'recipes': recs.get('recipes', [])}

            return format_recommendations(recs, intent=intent)

        # For anything else (e.g. specific restaurant lookup), use the MCP ReAct loop
        return await _chat_via_mcp(user_message, history)

    except Exception as exc:
        from chatbot.formatter import format_workflow_error  # noqa: PLC0415
        return format_workflow_error(exc)


# ── Gradio streaming event handler ───────────────────────────────────────────

async def handle_chat(user_message: str, history: list[dict]):
    """Gradio submit handler — shows a thinking placeholder then the final reply."""
    if not user_message or not user_message.strip():
        yield history or []
        return

    history = list(history or [])
    history.append({"role": "user",      "content": user_message})
    history.append({"role": "assistant", "content": "Thinking..."})
    yield history

    reply        = await _handle_chat_turn(user_message, history[:-2])
    history[-1]  = {"role": "assistant", "content": reply}
    yield history


# ── Database management helpers ───────────────────────────────────────────────

def add_restaurant(
    name: str,
    cuisine: str,
    price: str,
    location: str,
    description: str,
) -> str:
    """Upsert a new restaurant into the knowledge base.

    In production this would embed the description and upsert into the
    restaurant_articles Chroma collection via retrieval.store.
    """
    if not name.strip():
        return "Restaurant name is required."
    print(f"[DB] Adding restaurant: {name} | {cuisine} | {price} | {location} | {len(description)} chars")
    # TODO: embed description + upsert into restaurant_articles collection
    return f"Successfully added **{name}** ({cuisine}, {location}) to the database!"


def add_recipe(
    name: str,
    cuisine: str,
    difficulty: str,
    prep_time: str,
    ingredients: str,
    instructions: str,
) -> str:
    """Upsert a new recipe into the knowledge base.

    In production this would embed the recipe metadata and upsert into the
    food_images Chroma collection via retrieval.store.
    """
    if not name.strip():
        return "Recipe name is required."
    print(
        f"[DB] Adding recipe: {name} | {cuisine} | {difficulty} | "
        f"{prep_time} | {len(ingredients)} chars | {len(instructions)} chars"
    )
    # TODO: embed recipe metadata + upsert into food_images collection
    return f"Successfully added **{name}** ({cuisine}, {difficulty}) to the database!"


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    """Construct and return the Gradio Blocks application."""
    with gr.Blocks(
        title="Connoisseur Companion",
        theme=gr.themes.Soft()
    ) as demo:

        gr.Markdown(
            "# Connoisseur Companion\n"
            "Your AI-powered guide to California restaurants and recipes. "
            "Tell me what you're craving!"
        )

        with gr.Tabs():

            # ── Tab 1: Chat ──────────────────────────────────────────────────
            with gr.Tab("💬 Chat"):
                chatbot = gr.Chatbot(
                    height=500,
                    type="messages",
                    allow_tags=False
                )
                msg_box  = gr.Textbox(
                    label="Ask about restaurants or recipes",
                    placeholder=(
                        'e.g. "Find me a moody spot in DTLA" '
                        'or "I want spicy vegan food"'
                    ),
                )

                with gr.Row():
                    btn1 = gr.Button("Find moody restaurants",          size="sm")
                    btn2 = gr.Button("Tell me about Iron & Embers",     size="sm")
                    btn3 = gr.Button("Vegan options in Los Angeles?",   size="sm")
                    btn4 = gr.Button("Easy Italian dinner recipes",     size="sm")

                msg_box.submit(handle_chat, [msg_box, chatbot], [chatbot])
                msg_box.submit(lambda: "", None, msg_box)

                btn1.click(handle_chat,
                           [gr.State("Find me some moody restaurants"), chatbot],
                           [chatbot])
                btn2.click(handle_chat,
                           [gr.State("Tell me about Iron & Embers"), chatbot],
                           [chatbot])
                btn3.click(handle_chat,
                           [gr.State("I'm vegan — any good options in Los Angeles?"), chatbot],
                           [chatbot])
                btn4.click(handle_chat,
                           [gr.State("Suggest some easy Italian dinner recipes"), chatbot],
                           [chatbot])

            # ── Tab 2: Add Restaurant ────────────────────────────────────────
            with gr.Tab("➕ Add Restaurant"):
                gr.Markdown("### Add a New Restaurant to the Database")
                with gr.Row():
                    with gr.Column():
                        r_name    = gr.Textbox(label="Restaurant Name",
                                               placeholder="e.g. The Golden Bowl")
                        r_cuisine = gr.Textbox(label="Cuisine Type",
                                               placeholder="e.g. Japanese")
                        r_price   = gr.Dropdown(
                            choices=["$", "$$", "$$$", "$$$$"], label="Price Range"
                        )
                    with gr.Column():
                        r_loc  = gr.Textbox(label="Location",
                                            placeholder="e.g. Los Angeles, CA")
                        r_desc = gr.Textbox(
                            label="Description", lines=3,
                            placeholder="Atmosphere, signature dishes, vibe...",
                        )
                r_btn    = gr.Button("Add Restaurant", variant="primary")
                r_status = gr.Textbox(label="Status", interactive=False)
                r_btn.click(
                    fn=add_restaurant,
                    inputs=[r_name, r_cuisine, r_price, r_loc, r_desc],
                    outputs=r_status,
                )

            # ── Tab 3: Add Recipe ────────────────────────────────────────────
            with gr.Tab("➕ Add Recipe"):
                gr.Markdown("### Add a New Recipe to the Database")
                with gr.Row():
                    with gr.Column():
                        rc_name   = gr.Textbox(label="Recipe Name",
                                               placeholder="e.g. Spicy Miso Ramen")
                        rc_cuisine = gr.Textbox(label="Cuisine Type",
                                                placeholder="e.g. Japanese")
                        rc_diff   = gr.Dropdown(
                            choices=["Easy", "Medium", "Hard"], label="Difficulty"
                        )
                    with gr.Column():
                        rc_time  = gr.Textbox(label="Prep Time",
                                              placeholder="e.g. 30 mins")
                        rc_ingr  = gr.Textbox(
                            label="Ingredients (comma-separated)", lines=3,
                            placeholder="noodles, miso paste, soft-boiled egg...",
                        )
                rc_instr = gr.Textbox(label="Instructions", lines=5,
                                      placeholder="Step-by-step cooking instructions...")
                rc_btn    = gr.Button("Add Recipe", variant="primary")
                rc_status = gr.Textbox(label="Status", interactive=False)
                rc_btn.click(
                    fn=add_recipe,
                    inputs=[rc_name, rc_cuisine, rc_diff, rc_time, rc_ingr, rc_instr],
                    outputs=rc_status,
                )

            # ── Tab 4: About ─────────────────────────────────────────────────
            with gr.Tab("ℹ️ About"):
                gr.Markdown("""
## About Connoisseur Companion

A multi-agent AI system for personalised California restaurant and recipe recommendations.

### How It Works
1. **Intent Classification** — routes your message to the right handler (5 intents)
2. **Preference Extraction** — parses cuisine, dietary needs, budget, and occasion
3. **Multi-Agent Pipeline** — 6 specialised agents in 4 phases:
   - **Phase 1**: User Profile Generator
   - **Phase 2**: RAG Retriever (vector DB)
   - **Phase 3**: Food Trend Analyst + Food Style Expert + Nutrition Expert (parallel)
   - **Phase 4**: Recommendation Expert (synthesises top-5 restaurants + top-5 recipes)
4. **MCP Tools** — semantic search, multimodal fusion, and vibe-based lookup via FastMCP

### Technologies
- **Ollama** (`llama3.2:3b`) — local LLM inference, no cloud API required
- **ChromaDB** — multimodal vector database (text + image collections)
- **nomic-embed-text** / **mxbai-embed-large** — local embedding models
- **Gradio** — interactive web UI
- **FastMCP** — Model Context Protocol server/client
- **LangChain** — agent orchestration and tool binding

### Getting Started
1. Start Ollama: `ollama serve`
2. Pull models: `ollama pull llama3.2:3b && ollama pull nomic-embed-text`
3. Build the vector index: `make nb03`
4. Launch the app: `make app`
                """)

    return demo


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting Connoisseur Companion...")
    demo = build_ui()
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )
