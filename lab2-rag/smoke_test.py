"""
Session 2 smoke test. Run it once in the week before the session: about 1 minute, a fraction of a cent.

    python smoke_test.py

It checks your Python version, the packages, your API key, one embedding call and one model call.
"""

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
        raise RuntimeError("not set; see 'Set your API key' in README.md")
    return "found"


check("Python 3.10 or newer", python_version)
check("openai package", lambda: __import__("openai").__version__)
check("numpy package", lambda: __import__("numpy").__version__)
check("OPENAI_API_KEY", api_key)

if all(results):
    import rag_core as rag
    client = rag.get_client()
    check("12 articles found", lambda: str(len(rag.load_articles())))
    check(f"embedding call ({rag.EMBED_MODEL})",
          lambda: f"{len(rag.embed(['hello'], client)[0])} numbers per text")
    check(f"model call ({rag.CHAT_MODEL})",
          lambda: client.responses.create(model=rag.CHAT_MODEL,
                                          input="Reply with the single word: ready").output_text.strip()[:40])

try:
    import langgraph  # noqa: F401
    print("OK    langgraph package (optional)")
except ImportError:
    print("INFO  langgraph not installed; only needed for rag_langgraph.py")

print("\nAll set for Session 2." if all(results)
      else "\nFix the FAIL lines above, or post them in the course channel.")
