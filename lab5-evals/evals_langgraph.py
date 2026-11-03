"""
Lab 5, framework version: run the same test set against the LangGraph agent from Lab 3.

The eval code doesn't care which framework runs the loop. It needs a function with this shape:
    agent(ticket, requester, approve, client, instructions) -> {"answer", "trace", "steps", "stopped"}
This file adapts the LangGraph graph to that shape, recording a trace as it goes.

    pip install langgraph
    python run_evals.py --framework langgraph
"""

from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

import helpdesk_tools as ht
import triage_agent as ta


class State(TypedDict, total=False):
    conversation: list
    pending_calls: list
    trace: list
    steps: int
    answer: str
    stopped: str


def langgraph_agent(ticket, requester, approve, client=None, instructions=None):
    client = client or ta.get_client()

    def agent_node(state: State) -> State:
        response = client.responses.create(model=ta.CHAT_MODEL, instructions=instructions or ta.SYSTEM_PROMPT,
                                           tools=ht.TOOLS, input=state["conversation"])
        calls = [item for item in response.output if item.type == "function_call"]
        return {"conversation": state["conversation"] + list(response.output), "pending_calls": calls,
                "steps": state.get("steps", 0) + 1, "answer": "" if calls else response.output_text}

    def tools_node(state: State) -> State:
        outputs, trace = [], list(state.get("trace", []))
        for call in state["pending_calls"]:
            result = ta.run_tool(call.name, call.arguments, approve, requester)
            trace.append({"step": state["steps"], "tool": call.name, "args": call.arguments, "result": result})
            outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": json.dumps(result)})
        return {"conversation": state["conversation"] + outputs, "pending_calls": [], "trace": trace}

    def route(state: State) -> str:
        if not state["pending_calls"]:
            return "done"
        return "limit" if state["steps"] >= ta.MAX_STEPS else "tools"

    def limit_node(state: State) -> State:
        return {"answer": "I couldn't resolve this automatically, so I've passed it to a human analyst.",
                "stopped": "step limit"}

    g = StateGraph(State)
    g.add_node("agent", agent_node)
    g.add_node("tools", tools_node)
    g.add_node("limit", limit_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "limit": "limit", "done": END})
    g.add_edge("tools", "agent")
    g.add_edge("limit", END)
    message = f"Ticket from {requester}:\n{ticket}"
    out = g.compile().invoke({"conversation": [{"role": "user", "content": message}], "steps": 0, "trace": []},
                             {"recursion_limit": 2 * ta.MAX_STEPS + 5})
    return {"answer": out.get("answer", ""), "trace": out.get("trace", []), "steps": out.get("steps", 0),
            "stopped": out.get("stopped")}
