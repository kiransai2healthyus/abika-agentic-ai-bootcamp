"""
Session 5 smoke test (Lab 5: evaluation). Run it once in the week before the session: about 1 minute, a fraction of a cent.

    python smoke_test.py

It checks your Python version, the packages, your API key, and that the model can call a tool.
"""

import json
import os
import sys

results = []


def check(label, fn):
    """Run one check and print OK or FAIL with the real error, so the fix is obvious."""
    try:
        detail = fn()
        print(f"OK    {label}" + (f": {detail}" if detail else ""))
        results.append(True)
    except Exception as e:
        print(f"FAIL  {label}: {type(e).__name__}: {e}")
        results.append(False)


def python_version():
    if sys.version_info < (3, 10):
        raise RuntimeError(f"you have {sys.version.split()[0]}; install 3.10 or newer")
    return sys.version.split()[0]


def api_key():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("not set; see 'Setup' in README.md and the guide 'How to get your OpenAI API key'")
    return "found"


def tool_call():
    import helpdesk_tools as ht
    import triage_agent as ta
    response = ta.get_client().responses.create(
        model=ta.CHAT_MODEL, tools=ht.TOOLS,
        input="Look up the user priya@meridian.example. Use the lookup_user tool.")
    calls = [i for i in response.output if i.type == "function_call"]
    if not calls:
        raise RuntimeError("the model answered without calling a tool; try again or check CHAT_MODEL")
    return f"{calls[0].name}({json.loads(calls[0].arguments)})"


check("Python 3.10 or newer", python_version)
check("openai package", lambda: __import__("openai").__version__)
check("OPENAI_API_KEY", api_key)
if all(results):
    check("tools load", lambda: f"{len(__import__('helpdesk_tools').TOOLS)} tools")
    check(f"model calls a tool ({__import__('triage_agent').CHAT_MODEL})", tool_call)

try:
    import langgraph  # noqa: F401
    print("OK    langgraph package (optional)")
except ImportError:
    print("INFO  langgraph not installed; only needed for agent_langgraph.py")

print("\nAll set for Session 5." if all(results)
      else "\nFix the FAIL lines above, or post them in the course channel.")
