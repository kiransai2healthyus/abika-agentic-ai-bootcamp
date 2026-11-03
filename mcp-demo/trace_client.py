"""
Session 4 demo: trace every MCP call from client to server and back.

Starts helpdesk_server.py as a subprocess (stdio transport), then walks through the protocol one
step at a time, printing what the client asks and what the server answers. Learners follow along
on the handout's trace sheet.

    python trace_client.py              # normal server
    python trace_client.py --poisoned   # look closely at check_outage's description
    python trace_client.py --pause      # wait for Enter between steps (for live teaching)
"""

from __future__ import annotations

import asyncio
import json
import sys

from mcp import Client
from mcp.client.stdio import StdioServerParameters

PAUSE = "--pause" in sys.argv
SERVER_ARGS = ["helpdesk_server.py"] + (["--poisoned"] if "--poisoned" in sys.argv else [])


def show(step: str, request: str, response) -> None:
    print(f"\n=== {step} ===")
    print(f"client -> server : {request}")
    text = response if isinstance(response, str) else json.dumps(response, indent=2, default=str)
    lines = text.splitlines()
    print("server -> client : " + "\n                   ".join(lines[:24]))
    if len(lines) > 24:
        print("                   ...")
    if PAUSE:
        input("\n(press Enter for the next step)")


def content_text(result) -> str:
    """Join the text parts of a tool or resource result."""
    parts = getattr(result, "content", None) or getattr(result, "contents", None) or []
    return "\n".join(getattr(p, "text", "") for p in parts)


async def main():
    params = StdioServerParameters(command=sys.executable, args=SERVER_ARGS)
    async with Client(params) as client:
        info = client.server_info
        show("1. Connect", "start the server and ask who it is",
             {"name": getattr(info, "name", None), "version": getattr(info, "version", None),
              "protocol_version": client.protocol_version})

        tools = await client.list_tools()
        listing = []
        for t in tools.tools:
            args = ", ".join(t.input_schema.get("properties", {}))
            access = "read-only" if getattr(t.annotations, "read_only_hint", None) else "can change data"
            listing.append(f"{t.name}({args})  [{access}]")
            listing += [f"    {line.strip()}" for line in (t.description or "").splitlines() if line.strip()]
        show("2. Discover tools", "tools/list", "\n".join(listing))

        resources = await client.list_resource_templates()
        show("3. Discover resources", "resources/templates/list",
             [{"uri": r.uri_template, "description": r.description} for r in resources.resource_templates])

        prompts = await client.list_prompts()
        show("4. Discover prompts", "prompts/list",
             [{"name": p.name, "description": p.description} for p in prompts.prompts])

        result = await client.call_tool("check_outage", {"service": "email"})
        show("5. Call a tool", 'tools/call check_outage {"service": "email"}', content_text(result))

        result = await client.call_tool("search_kb", {"query": "Outlook stuck updating inbox"})
        show("6. Call another tool", 'tools/call search_kb {"query": "Outlook stuck updating inbox"}',
             content_text(result))

        doc = await client.read_resource("kb://articles/KB-007")
        show("7. Read a resource", "resources/read kb://articles/KB-007", content_text(doc))

        prompt = await client.get_prompt("triage_ticket", {"ticket": "Outlook is stuck and webmail is missing mail."})
        show("8. Get a prompt", 'prompts/get triage_ticket {"ticket": "..."}',
             "\n".join(getattr(m.content, "text", "") for m in prompt.messages))

        result = await client.call_tool("check_outage", {"service": "printer"})
        show("9. A tool error", 'tools/call check_outage {"service": "printer"}', content_text(result))

    print("\nDone. Every step was a JSON-RPC message between this client and the server process.")


if __name__ == "__main__":
    asyncio.run(main())
