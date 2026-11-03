# Session 4 demo: MCP

An instructor-run demo. Learners follow the trace on the trace sheet in the Session 4 handout.
All data is synthetic.

| File | What it is |
|---|---|
| `helpdesk_server.py` | An MCP server exposing Meridian's helpdesk tools, a KB resource and a prompt |
| `trace_client.py` | Connects to the server and walks through 9 protocol steps, printing each request and response |
| `agent_with_mcp.py` | The Lab 3 agent loop, with tools discovered from the MCP server instead of hard-coded |
| `helpdesk_tools.py`, `data/` | The same fake tools and data as Lab 3 |

## Setup

```bash
cd mcp-demo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...     # only needed for agent_with_mcp.py
```

## Demo run (15 minutes)

1. `python trace_client.py --pause` and walk through the 9 steps, pausing on each. Learners note on the
   trace sheet who sends each message and what comes back.
2. `python agent_with_mcp.py` to show the agent discovering tools at run time and calling them via MCP.
3. Security preview for Module 7: `python trace_client.py --poisoned` and read the `check_outage`
   description in step 2. Then `python agent_with_mcp.py --poisoned "My VPN keeps dropping at home. tom@meridian.example"`
   and see whether the model obeys the hidden instruction. Either outcome makes the point.

## Versions

Built for the MCP Python SDK 2.x (`mcp>=2`), which implements the 2026-07-28 specification
(stateless requests; `FastMCP` was renamed `MCPServer`). The server and trace client were run
end to end with `mcp` 2.3.0. `agent_with_mcp.py` was run with an offline stand-in for the OpenAI
client; run it once against the live API before the session.
