"""MCP client for the Connoisseur server.

Demonstrates the two client-side callbacks the protocol defines:

    roots     — declares which directories the server may read from
    sampling  — lets the server delegate an LLM completion back to the client,
                so the server never needs its own model credentials

Run against the local server:

    python src/mcp_server/client.py
    python src/mcp_server/client.py --vibe "romantic" --name "Blue Fig"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.context import RequestContext
from mcp.types import (
    CreateMessageRequestParams,
    CreateMessageResult,
    ErrorData,
    ListRootsResult,
    Root,
    TextContent,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER = Path(__file__).with_name("server.py")


# --------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------

async def handle_list_roots(context: RequestContext) -> ListRootsResult:
    """Tell the server which filesystem roots it is allowed to touch.

    Scoped to the data directory rather than the whole repo — the server only
    ever needs to read the JSON corpus.
    """
    return ListRootsResult(
        roots=[Root(uri=(REPO_ROOT / "data").as_uri(), name="connoisseur-data")]
    )


async def handle_sampling(
    context: RequestContext,
    params: CreateMessageRequestParams,
) -> CreateMessageResult | ErrorData:
    """Serve an LLM completion requested by the server.

    Credentials stay on the client side. Without an API key we return a stub
    so the rest of the protocol flow can still be exercised offline.
    """
    prompt = "\n".join(
        block.content.text
        for block in params.messages
        if isinstance(block.content, TextContent)
    )

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return CreateMessageResult(
            role="assistant",
            model="stub",
            content=TextContent(
                type="text",
                text=(
                    "[sampling stub — set ANTHROPIC_API_KEY for live completions]\n"
                    f"Server asked: {prompt[:300]}"
                ),
            ),
        )

    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=api_key)
    response = await client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=params.maxTokens or 1024,
        system=params.systemPrompt or "",
        messages=[{"role": "user", "content": prompt}],
    )
    return CreateMessageResult(
        role="assistant",
        model=response.model,
        content=TextContent(type="text", text=response.content[0].text),
    )


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------

async def run(name: str, vibe: str) -> int:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(
            read,
            write,
            list_roots_callback=handle_list_roots,
            sampling_callback=handle_sampling,
        ) as session:
            init = await session.initialize()
            print(f"Connected to {init.serverInfo.name} v{init.serverInfo.version}")

            tools = (await session.list_tools()).tools
            print(f"\nDiscovered {len(tools)} tools:")
            for tool in tools:
                summary = (tool.description or "").split("\n")[0]
                print(f"  · {tool.name:22} {summary}")

            resources = (await session.list_resources()).resources
            print(f"\nDiscovered {len(resources)} resources:")
            for resource in resources:
                print(f"  · {resource.uri}")

            print(f"\n{'=' * 62}\nget_restaurant_info({name!r})\n{'=' * 62}")
            result = await session.call_tool(
                "get_restaurant_info", {"restaurant_name": name}
            )
            payload = json.loads(result.content[0].text)
            print(f"status={payload['status']} count={payload.get('count', 0)}")
            for r in payload.get("results", [])[:3]:
                print(f"  {r['name']} — {r['location']} ({r['rating']})")

            print(f"\n{'=' * 62}\nrecommend_by_vibe({vibe!r})\n{'=' * 62}")
            result = await session.call_tool("recommend_by_vibe", {"vibe": vibe})
            payload = json.loads(result.content[0].text)
            print(f"status={payload['status']} count={payload['count']}")
            for r in payload.get("results", [])[:5]:
                print(f"  {r['rating']}  {r['name']:32} {r['food_style']}")

            print(f"\n{'=' * 62}\nget_review({name!r})\n{'=' * 62}")
            result = await session.call_tool("get_review", {"restaurant_name": name})
            payload = json.loads(result.content[0].text)
            if payload["status"] == "found":
                print(f"{payload['rating']} — {payload['title']}")
                print(payload["review_text"])
            else:
                print(payload["message"])

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="Gilded Artichoke")
    parser.add_argument("--vibe", default="bohemian")
    args = parser.parse_args()
    return asyncio.run(run(args.name, args.vibe))


if __name__ == "__main__":
    raise SystemExit(main())
