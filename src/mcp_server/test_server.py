"""Smoke test: start the server over stdio, list its capabilities, call every tool.

    python src/mcp_server/test_server.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("server.py")


def show(label: str, payload: str, limit: int = 700) -> None:
    print(f"\n{'-' * 62}\n{label}\n{'-' * 62}")
    print(payload[:limit] + ("\n… (truncated)" if len(payload) > limit else ""))


async def main() -> int:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = (await session.list_tools()).tools
            resources = (await session.list_resources()).resources
            print("--- START SCREENSHOT ---")
            print(f"Connected to Connoisseur-Server")
            print(f"Tools     : {[t.name for t in tools]}")
            print(f"Resources : {[str(r.uri) for r in resources]}")

            res = await session.read_resource("culinary-map://california")
            body = res.contents[0].text
            show("RESOURCE culinary-map://california", body, 400)

            r1 = await session.call_tool(
                "get_restaurant_info", {"restaurant_name": "Gilded"}
            )
            show("TOOL get_restaurant_info('Gilded')", r1.content[0].text)

            r2 = await session.call_tool(
                "recommend_by_vibe",
                {"vibe": "bohemian", "max_price": 4, "min_rating": 4.0},
            )
            show("TOOL recommend_by_vibe('bohemian')", r2.content[0].text, 600)

            r3 = await session.call_tool("get_review", {"restaurant_name": "Gilded"})
            show("TOOL get_review('Gilded')", r3.content[0].text, 600)

            r4 = await session.call_tool(
                "get_restaurant_info", {"restaurant_name": "Nonexistent Diner"}
            )
            show("TOOL get_restaurant_info(miss) — graceful", r4.content[0].text, 300)

            print("\n--- END SCREENSHOT ---")

            # Assertions: every call must return a parseable, non-error payload.
            for name, raw in [
                ("get_restaurant_info", r1),
                ("recommend_by_vibe", r2),
                ("get_review", r3),
                ("get_restaurant_info/miss", r4),
            ]:
                parsed = json.loads(raw.content[0].text)
                assert "status" in parsed, f"{name} returned no status field"

            assert json.loads(r1.content[0].text)["status"] == "found"
            assert json.loads(r3.content[0].text)["status"] == "found"
            assert json.loads(r4.content[0].text)["status"] == "not_found"
            assert len(body) > 1000, "resource body suspiciously short"

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
