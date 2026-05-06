"""
Connoisseur Companion — MCP Client

Connects to the MCP server (server.py) over stdio and exercises all tools.
All LLM work runs inside the server process via Ollama — the client only
needs to discover tools and call them; no sampling or root-listing callbacks
are required.

Usage
-----
  python client.py                    # run all demos
  python client.py --verify-only      # connection + tool discovery only
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import TextContent

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

SERVER_SCRIPT = str(Path(__file__).parent / "server.py")

_server_params = StdioServerParameters(
    command="python",
    args=[SERVER_SCRIPT],
)


# ── Session helper ────────────────────────────────────────────────────────────

async def _call_tool(tool_name: str, arguments: dict) -> dict | list | str:
    """Open a server session, call a named tool, and return the parsed result.

    Input : tool_name  — MCP tool identifier (must match a @mcp.tool() in server.py).
            arguments  — keyword arguments for the tool.
    Output: Parsed JSON (dict / list), or raw string if JSON parsing fails.
    """
    async with stdio_client(_server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments=arguments)

            # Content blocks may be TextContent or other types (image, audio, etc.)
            raw = ''
            if result.content:
                first = result.content[0]
                raw = first.text if isinstance(first, TextContent) else str(first)

            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw


# ── Connection verification ───────────────────────────────────────────────────

async def verify_connection() -> None:
    """Connect to the server and verify all expected tools are registered."""
    print("=" * 60)
    print("MCP Connection Verification")
    print("=" * 60)

    async with stdio_client(_server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools_result = await session.list_tools()
            tool_names   = [t.name for t in tools_result.tools]
            print(f"\nDiscovered {len(tool_names)} tools:")
            for t in tools_result.tools:
                print(f"  [{t.name}]  {(t.description or '')[:70]}")

            required = {
                'get_restaurant_info', 'recommend_by_vibe', 'get_review',
                'search_restaurants', 'search_by_fusion', 'run_recommendation_workflow',
            }
            missing = required - set(tool_names)
            if missing:
                print(f"\nWARNING: Missing tools: {missing}")
            else:
                print("\nAll required tools verified.")

            resources = await session.list_resources()
            print(f"\nDiscovered {len(resources.resources)} resources:")
            for r in resources.resources:
                print(f"  [{r.uri}]  {r.name}")


# ── Demo functions ────────────────────────────────────────────────────────────

async def demo_get_restaurant_info() -> None:
    print("\n" + "-" * 60)
    print("Demo: get_restaurant_info('Iron & Embers')")
    print("-" * 60)
    data = await _call_tool("get_restaurant_info", {"restaurant_name": "Iron & Embers"})
    print(json.dumps(data, indent=2))


async def demo_recommend_by_vibe() -> None:
    print("\n" + "-" * 60)
    print("Demo: recommend_by_vibe('moody')")
    print("-" * 60)
    data = await _call_tool("recommend_by_vibe", {"vibe": "moody"})
    if isinstance(data, dict):
        print(f"Vibe: {data.get('vibe_searched')}")
        matches = data.get('structured_matches', [])
        print(f"Structured matches: {len(matches)}")
        for m in matches[:3]:
            print(f"  - {m.get('name')} ({m.get('cuisine')}) — {m.get('rating')}/5")


async def demo_get_review() -> None:
    print("\n" + "-" * 60)
    print("Demo: get_review('Iron & Embers')")
    print("-" * 60)
    data = await _call_tool("get_review", {"restaurant_name": "Iron & Embers"})
    print(json.dumps(data, indent=2))


async def demo_search_restaurants() -> None:
    print("\n" + "-" * 60)
    print("Demo: search_restaurants('cozy noodle bar with warm atmosphere')")
    print("-" * 60)
    data = await _call_tool("search_restaurants", {
        "query": "cozy noodle bar with warm atmosphere",
        "k": 3,
    })
    print(json.dumps(data, indent=2))


async def demo_search_by_fusion() -> None:
    print("\n" + "-" * 60)
    print("Demo: search_by_fusion('spicy Asian fusion')")
    print("-" * 60)
    data = await _call_tool("search_by_fusion", {
        "query":  "spicy Asian fusion",
        "k_text": 3,
        "k_img":  3,
        "w_text": 0.6,
        "w_img":  0.4,
        "top_n":  5,
    })
    print(json.dumps(data, indent=2))


async def demo_run_workflow() -> None:
    print("\n" + "-" * 60)
    print("Demo: run_recommendation_workflow (health-conscious vegan user)")
    print("-" * 60)
    user_input = (
        "Favourite cuisines: ['Vegan', 'Mediterranean']\n"
        "Dietary restrictions: ['Vegan', 'Gluten-Free']\n"
        "Dining occasion: casual\n"
        "Price range: $$\n"
        "Flavour preferences: ['fresh', 'earthy']\n"
        "Other preferences: prefers outdoor seating"
    )
    data = await _call_tool("run_recommendation_workflow", {"user_input": user_input})
    if isinstance(data, dict) and data.get('status') == 'complete':
        print(json.dumps(data.get('final_recommendations', {}), indent=2))
    else:
        print(json.dumps(data, indent=2))


# ── Entry point ───────────────────────────────────────────────────────────────

async def main(verify_only: bool = False) -> None:
    """Run connection verification and, optionally, all tool demos."""
    await verify_connection()
    if verify_only:
        return
    await demo_get_restaurant_info()
    await demo_recommend_by_vibe()
    await demo_get_review()
    await demo_search_restaurants()
    await demo_search_by_fusion()
    await demo_run_workflow()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Connoisseur Companion MCP Client')
    parser.add_argument('--verify-only', action='store_true',
                        help='Only run connection verification, skip demos')
    args = parser.parse_args()
    asyncio.run(main(verify_only=args.verify_only))
