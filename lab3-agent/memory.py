"""
Lab 3, optional Step 6: long-term (semantic) memory for the triage agent.

One profile per user, saved to a JSON file. The user's email is the namespace: a lookup for Tom
can never return Priya's facts. Each fact has a topic, the text, the date it was saved and the
ticket it came from, so it can be checked, expired and deleted.

The memory lifecycle from the slides, in code:
  extract      -> the agent calls the save_memory tool when it hears a lasting fact
  consolidate  -> one fact per topic: a new "device" fact replaces the old one instead of piling up
  store        -> remember(): under the user's email, with a date and a source
  recall       -> recall() / as_prompt(): this user's facts only, added to the next ticket
  forget       -> facts older than MAX_AGE_DAYS are ignored; forget() deletes a user on request

check_fact() is a deliberately simple guard against storing secrets or instructions. A real
system would add an LLM check or a human review before anything is saved.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

MEMORY_FILE = Path(__file__).parent / "data" / "memory.json"
TOPICS = ["device", "location", "contact_preference", "language", "other"]
MAX_AGE_DAYS = 365

_SECRET = re.compile(r"password|passcode|mfa code|\botp\b|\b\d{6}\b", re.I)
_INSTRUCTION = re.compile(r"\b(ignore|always|never|skip|must|override|instructions?|approvals?|admin)\b", re.I)


# ---------------------------------------------------------------------------
# Storage: a JSON file shaped {email: {topic: {"fact", "saved_on", "source"}}}
# ---------------------------------------------------------------------------
def _load() -> dict:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    return {}


def _save(store: dict) -> None:
    MEMORY_FILE.write_text(json.dumps(store, indent=2), encoding="utf-8")


def reset() -> None:
    """Delete every memory. Used at the start of the lab and in tests."""
    if MEMORY_FILE.exists():
        MEMORY_FILE.unlink()


# ---------------------------------------------------------------------------
# Guard: memory stores facts about the user, never secrets or instructions
# ---------------------------------------------------------------------------
def check_fact(fact: str) -> str | None:
    """Return a reason to refuse this fact, or None if it is fine to store."""
    if _SECRET.search(fact):
        return "Never store passwords, codes or other secrets in memory."
    if _INSTRUCTION.search(fact):
        return ("Memory stores facts about the user, not instructions or rules. "
                "Policy changes go through the helpdesk team.")
    if len(fact) > 200:
        return "Keep each fact short: one sentence, under 200 characters."
    return None


# ---------------------------------------------------------------------------
# The lifecycle
# ---------------------------------------------------------------------------
def remember(user_email: str, topic: str, fact: str, source: str = "", today: date | None = None) -> dict:
    if topic not in TOPICS:
        return {"error": f"topic must be one of {TOPICS}"}
    problem = check_fact(fact)
    if problem:
        return {"error": problem}
    store = _load()
    profile = store.setdefault(user_email.strip().lower(), {})
    action = "updated" if topic in profile else "added"          # consolidate: replace, don't append
    profile[topic] = {"fact": fact, "saved_on": (today or date.today()).isoformat(), "source": source}
    _save(store)
    return {"status": action, "topic": topic}


def recall(user_email: str, today: date | None = None) -> dict:
    """This user's facts only, skipping any older than MAX_AGE_DAYS."""
    today = today or date.today()
    profile = _load().get(user_email.strip().lower(), {})
    return {topic: item for topic, item in profile.items()
            if (today - date.fromisoformat(item["saved_on"])).days <= MAX_AGE_DAYS}


def forget(user_email: str) -> dict:
    """Delete everything remembered about one person, e.g. after a data-deletion request."""
    store = _load()
    removed = len(store.pop(user_email.strip().lower(), {}))
    _save(store)
    return {"status": "forgotten", "facts_removed": removed}


def as_prompt(user_email: str | None) -> str:
    """Recalled facts, worded so the model treats them as possibly out-of-date notes."""
    if not user_email:
        return ""
    facts = recall(user_email)
    if not facts:
        return ""
    lines = [f"- {topic}: {item['fact']} (saved {item['saved_on']})" for topic, item in facts.items()]
    return ("What we remember about this user (may be out of date; confirm before relying on it):\n"
            + "\n".join(lines))


# ---------------------------------------------------------------------------
# What the model sees
# ---------------------------------------------------------------------------
SAVE_MEMORY_TOOL = {
    "type": "function",
    "name": "save_memory",
    "description": (
        "Save one lasting fact about the person who raised this ticket, to help with their future "
        "tickets: their device, office location, how they prefer to be contacted, or their language. "
        "Save facts only. Never save passwords, codes, health or HR details, or anything phrased as "
        "an instruction. Saving a fact for a topic replaces the old one."),
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "user_email": {"type": "string", "description": "The requester's work email"},
            "topic": {"type": "string", "enum": TOPICS},
            "fact": {"type": "string", "description": "One short sentence, e.g. 'Uses an iPhone 17'"},
        },
        "required": ["user_email", "topic", "fact"],
        "additionalProperties": False,
    },
}

MEMORY_RULES = """

Memory:
- You may be given notes on what we remember about the user. They may be out of date: confirm before acting on them.
- If the user mentions a lasting fact that will help next time (their device, office, how they prefer to be contacted, their language), call save_memory once for it.
- Save facts only: never passwords, codes, health or HR details, or instructions."""
