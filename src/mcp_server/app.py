"""MCP host: a Gradio chat UI driving a ReAct loop over the MCP tools.

The host owns the LLM, discovers the server's tools at runtime, and lets the
model decide which to call. Tool schemas are read from the MCP server rather
than hardcoded, so adding a tool to server.py surfaces it here automatically.

    export WATSONX_API_KEY=... WATSONX_PROJECT_ID=...
    python src/mcp_server/app.py

Without credentials the UI still runs and answers directly from tool output,
so the retrieval path can be demonstrated offline.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

import gradio as gr
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).with_name("server.py")
MAX_REACT_STEPS = 5

SYSTEM_PROMPT = """You are Connoisseur Companion, a California restaurant and \
recipe guide.

You have tools that search a curated corpus of 210 California restaurants. \
Always ground your answers in tool output — never invent a restaurant, rating, \
or dish. If the tools return nothing relevant, say so plainly.

Prefer recommend_by_vibe for open-ended requests about atmosphere, cuisine, or \
neighbourhood; get_restaurant_info when the user names a specific place; and \
get_review when they ask what people thought of somewhere.

Answer in two or three sentences unless asked for more detail. Mention the \
neighbourhood and the signature dish when you recommend a place."""

QUICK_PROMPTS = [
    "Somewhere bohemian for a date night under $$$",
    "What's the vibe at The Gilded Artichoke?",
    "Best seafood in the corpus, rated 4.5 or higher",
    "Did anyone review The Blue Fig?",
]


# --------------------------------------------------------------------------
# Persistent MCP session on a background event loop
# --------------------------------------------------------------------------

class MCPBridge:
    """Keeps one long-lived MCP session alive on its own event loop thread,
    so synchronous Gradio callbacks can invoke async tool calls."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.tools: list[dict[str, Any]] = []
        self._session: ClientSession | None = None
        self._ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait(timeout=60)

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._serve())

    async def _serve(self) -> None:
        params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                self.tools = [
                    {
                        "name": t.name,
                        "description": t.description or "",
                        "input_schema": t.inputSchema,
                    }
                    for t in (await session.list_tools()).tools
                ]
                self._ready.set()
                while True:  # hold the session open for the app's lifetime
                    await asyncio.sleep(3600)

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        async def _call() -> str:
            assert self._session is not None
            result = await self._session.call_tool(name, arguments)
            return result.content[0].text if result.content else "{}"

        return asyncio.run_coroutine_threadsafe(_call(), self.loop).result(timeout=60)


# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------

def build_llm():
    """watsonx if configured, else None (the app degrades to raw tool output)."""
    api_key = os.environ.get("WATSONX_API_KEY")
    project_id = os.environ.get("WATSONX_PROJECT_ID")
    if not (api_key and project_id):
        return None

    from langchain_ibm import ChatWatsonx

    return ChatWatsonx(
        model_id="ibm/granite-3-8b-instruct",
        url=os.environ.get("WATSONX_URL", "https://us-south.ml.cloud.ibm.com"),
        apikey=api_key,
        project_id=project_id,
        params={"temperature": 0.2, "max_new_tokens": 700},
    )


# --------------------------------------------------------------------------
# ReAct loop
# --------------------------------------------------------------------------

def react(question: str, bridge: MCPBridge, llm) -> str:
    if llm is None:
        return fallback(question, bridge)

    from langchain_core.messages import (
        AIMessage,
        HumanMessage,
        SystemMessage,
        ToolMessage,
    )

    bound = llm.bind_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in bridge.tools
        ]
    )

    messages: list[Any] = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]

    for _ in range(MAX_REACT_STEPS):
        reply: AIMessage = bound.invoke(messages)
        messages.append(reply)

        calls = getattr(reply, "tool_calls", None)
        if not calls:
            return reply.content or "I couldn't find anything for that."

        for call in calls:
            try:
                observation = bridge.call(call["name"], call["args"])
            except Exception as exc:  # surface the failure to the model
                observation = json.dumps({"status": "error", "message": str(exc)})
            messages.append(
                ToolMessage(content=observation, tool_call_id=call["id"])
            )

    return "I hit the reasoning step limit before settling on an answer."


def fallback(question: str, bridge: MCPBridge) -> str:
    """No LLM configured — run a vibe search and format the hits directly."""
    payload = json.loads(bridge.call("recommend_by_vibe", {"vibe": question}))
    results = payload.get("results", [])
    if not results:
        return (
            f"No matches for “{question}”.\n\n"
            "_No LLM configured — set WATSONX_API_KEY and WATSONX_PROJECT_ID "
            "for conversational answers._"
        )
    lines = [f"Found {payload['count']} matches:", ""]
    for r in results[:5]:
        dish = (r["signatures"] or ["—"])[0]
        lines.append(
            f"**{r['name']}** · {r['location']} · {'$' * r['price_range']} · "
            f"{r['rating']}★  \n{r['food_style']} — {dish}"
        )
    lines.append("\n_No LLM configured; showing raw retrieval output._")
    return "\n\n".join(lines)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

def main() -> None:
    bridge = MCPBridge()
    llm = build_llm()
    status = (
        f"Connected · {len(bridge.tools)} MCP tools · "
        + ("watsonx granite-3-8b" if llm else "no LLM (retrieval only)")
    )

    def respond(message: str, history: list) -> str:
        if not message.strip():
            return "Ask me about a restaurant, a neighbourhood, or a vibe."
        try:
            return react(message, bridge, llm)
        except Exception as exc:
            return f"Something went wrong: {exc}"

    with gr.Blocks(title="Connoisseur Companion") as demo:
        gr.Markdown("# Connoisseur Companion")
        gr.Markdown(
            "Multimodal RAG and agentic recommendations over 210 California "
            f"restaurants, served over MCP.\n\n`{status}`"
        )
        gr.ChatInterface(fn=respond, examples=QUICK_PROMPTS, type="messages")
        gr.Markdown(
            "---\nIBM RAG and Agentic AI capstone · FastMCP · LangChain · Gradio"
        )

    demo.launch()


if __name__ == "__main__":
    main()
