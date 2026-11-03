"""
Lab 3, framework version: the same triage agent with the loop expressed as a LangGraph graph.

    START -> agent --(asked for tools?)--> tools -> agent -> ... -> END
                    \\--(no tools, or step limit)--> END

The tools, guardrails and approval gate are reused from triage_agent.py, so the safety controls
stay in your code whichever framework runs the loop.

Run it:
    pip install langgraph
    export OPENAI_API_KEY=sk-...
    python agent_langgraph.py T1
"""

from __future__ import annotations

import json
import sys
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import helpdesk_tools as ht
import triage_agent as ta


class AgentState(TypedDict, total=False):
    conversation: list      # everything sent to and received from the model
    pending_calls: list     # tool calls the model just asked for
    requester: str
    steps: int
    answer: str


def make_graph(client=None, approve=ta.ask_human, max_steps: int = ta.MAX_STEPS):
    client = client or ta.get_client()

    def agent_node(state: AgentState) -> AgentState:
        response = client.responses.create(model=ta.CHAT_MODEL, instructions=ta.SYSTEM_PROMPT,
                                           tools=ht.TOOLS, input=state["conversation"])
        calls = [item for item in response.output if item.type == "function_call"]
        return {"conversation": state["conversation"] + list(response.output),
                "pending_calls": calls,
                "steps": state.get("steps", 0) + 1,
                "answer": "" if calls else response.output_text}

    def tools_node(state: AgentState) -> AgentState:
        outputs = []
        for call in state["pending_calls"]:
            result = ta.run_tool(call.name, call.arguments, approve, state.get("requester"))
            print(f"  step {state['steps']}: {call.name}({call.arguments}) -> {json.dumps(result)[:120]}")
            outputs.append({"type": "function_call_output", "call_id": call.call_id,
                            "output": json.dumps(result)})
        return {"conversation": state["conversation"] + outputs, "pending_calls": []}

    def route(state: AgentState) -> str:
        if not state["pending_calls"]:
            return "done"
        if state["steps"] >= max_steps:
            return "limit"
        return "tools"

    def limit_node(state: AgentState) -> AgentState:
        return {"answer": "I couldn't resolve this automatically, so I've passed it to a human analyst."}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("limit", limit_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "limit": "limit", "done": END})
    graph.add_edge("tools", "agent")
    graph.add_edge("limit", END)
    return graph.compile()


if __name__ == "__main__":
    wanted = sys.argv[1] if len(sys.argv) > 1 else "T1"
    ticket = next(t for t in ta.load_tickets() if t["id"] == wanted)
    app = make_graph()
    message = f"Ticket from {ticket['from']}:\n{ticket['ticket']}"
    result = app.invoke({"conversation": [{"role": "user", "content": message}],
                         "requester": ticket["from"], "steps": 0},
                        {"recursion_limit": 2 * ta.MAX_STEPS + 5})
    print(f"\nAgent reply ({result['steps']} model calls):\n{result['answer']}")
