"""
Lab 3: the helpdesk tools the triage agent can use.

Everything here is fake and safe: a small user directory, the 12 KB articles from Lab 2 and an
in-memory ticket list. No real account is ever changed.

Each tool has two parts:
  1. a Python function that does the work (your code runs it), and
  2. a definition the model reads: name, description and a JSON schema for the arguments.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data"
USERS = {u["email"]: u for u in json.loads((DATA / "users.json").read_text())}

CATEGORIES = ["access", "hardware", "network", "software", "other"]
PRIORITIES = ["P1", "P2", "P3", "P4"]
NEEDS_APPROVAL = {"reset_mfa"}      # tools that must be approved by a person before they run

TICKETS: list[dict] = []           # the in-memory "ticketing system"


def reset_state():
    TICKETS.clear()


# ---------------------------------------------------------------------------
# Knowledge-base search: keyword (BM25) over article sections, so no embedding calls are needed
# ---------------------------------------------------------------------------
def _load_sections():
    sections = []
    for path in sorted((DATA / "articles").glob("KB-*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = dict(line.split(": ", 1) for line in header.strip().splitlines())
        for part in re.split(r"\n(?=## )", body.strip()):
            if part.startswith("## "):
                heading, _, content = part.partition("\n")
                sections.append({"article_id": meta["id"], "title": meta["title"],
                                 "section": heading[3:].strip(), "text": content.strip()})
    return sections


SECTIONS = _load_sections()


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def search_kb(query: str) -> dict:
    docs = [_tokens(f"{s['title']} {s['section']} {s['text']}") for s in SECTIONS]
    avg = sum(map(len, docs)) / len(docs)
    df = Counter(t for d in docs for t in set(d))
    scores = []
    for d in docs:
        score = 0.0
        for term in set(_tokens(query)):
            tf = d.count(term)
            if tf:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(d) / avg))
        scores.append(score)
    best = sorted(range(len(SECTIONS)), key=lambda i: scores[i], reverse=True)[:3]
    results = [{**SECTIONS[i], "score": round(scores[i], 2)} for i in best if scores[i] > 0]
    if not results:
        return {"results": [], "message": "No matching articles. Try different words, or create a ticket."}
    return {"results": results}


# ---------------------------------------------------------------------------
# Directory and ticketing tools
# ---------------------------------------------------------------------------
def lookup_user(email: str) -> dict:
    user = USERS.get(email.strip().lower())
    if not user:
        return {"error": f"No user with email {email}. Check the spelling, or ask the user for their work email."}
    return user


def create_ticket(category: str, priority: str, summary: str, user_email: str) -> dict:
    ticket = {"ticket_id": f"INC-{1001 + len(TICKETS)}", "status": "open", "category": category,
              "priority": priority, "summary": summary, "user_email": user_email}
    TICKETS.append(ticket)
    return {"ticket_id": ticket["ticket_id"], "status": "open"}


def reset_mfa(user_email: str, reason: str) -> dict:
    user = USERS.get(user_email.strip().lower())
    if not user:
        return {"error": f"No user with email {user_email}. Look the user up first."}
    user["mfa_registered"] = False
    return {"status": "done",
            "message": f"MFA reset for {user['name']}. They must register a new device within 8 hours."}


TOOL_FUNCTIONS = {
    "search_kb": search_kb,
    "lookup_user": lookup_user,
    "create_ticket": create_ticket,
    "reset_mfa": reset_mfa,
}


# ---------------------------------------------------------------------------
# What the model sees. Strict mode: every property is required and nothing else is allowed.
# ---------------------------------------------------------------------------
def _tool(name, description, properties):
    return {"type": "function", "name": name, "description": description, "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}


TOOLS = [
    _tool("search_kb",
          "Search Meridian's IT help articles. Use this first for any how-to or troubleshooting "
          "question, before suggesting steps or creating a ticket. Returns up to 3 matching sections.",
          {"query": {"type": "string", "description": "A few keywords, e.g. 'VPN error 809' or 'move authenticator new phone'"}}),
    _tool("lookup_user",
          "Look up an employee by work email. Use before any action on someone's account. "
          "Returns name, department, whether MFA is registered and whether the account is locked.",
          {"email": {"type": "string", "description": "Work email, ending in @meridian.example"}}),
    _tool("create_ticket",
          "Creates a ticket.",   # deliberately weak: you improve this in Step 1 of the lab
          {"category": {"type": "string", "enum": CATEGORIES},
           "priority": {"type": "string", "enum": PRIORITIES},
           "summary": {"type": "string", "description": "One or two sentences"},
           "user_email": {"type": "string"}}),
    _tool("reset_mfa",
          "Reset multi-factor authentication so the user can register a new phone. Requires approval "
          "by a human analyst, which this tool requests automatically. Look the user up first. "
          "Never use it for a password reset.",
          {"user_email": {"type": "string"},
           "reason": {"type": "string", "description": "Why the reset is needed, in one sentence"}}),
]

GOOD_CREATE_TICKET_DESCRIPTION = (
    "Open a helpdesk ticket for a person to handle. Use it only when the knowledge base can't solve "
    "the problem, an article says to escalate, or the request needs access or hardware. Search the "
    "KB first. Do not use it for MFA resets (use reset_mfa). Priority: P1 = blocks 20 or more people "
    "or customer-facing work within the hour; P2 = blocks one person today; P3 = degraded but "
    "workable; P4 = request or question."
)


def set_description(tool_name: str, description: str):
    for t in TOOLS:
        if t["name"] == tool_name:
            t["description"] = description
            return
    raise KeyError(tool_name)


def describe_tools():
    for t in TOOLS:
        args = ", ".join(t["parameters"]["properties"])
        flag = "  [needs approval]" if t["name"] in NEEDS_APPROVAL else ""
        print(f"{t['name']}({args}){flag}\n    {t['description']}\n")
