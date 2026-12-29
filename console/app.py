"""
Meridian Helpdesk Lab Console: the backend.

A small FastAPI app that puts a web page in front of the course labs, so you can watch what happens
under the hood. It does NOT reimplement anything: it imports the lab code unchanged.

    Browser (static/index.html)  --HTTP/JSON-->  this API  -->  lab2-rag/rag_core.py     (RAG)
                                                          -->  lab5-evals/triage_agent.py (agent)
                                                          -->  mcp-demo/                  (MCP)
                                                          -->  lab5-evals/evals.py        (evals)
                                                          -->  OpenAI API

Run it:
    python console/app.py            # then open http://localhost:8000  (API docs at /docs)

Your API key: the OPENAI_API_KEY environment variable (your Codespaces secret), or the key you paste
into the page. A pasted key stays in the browser tab's memory and is sent with each request in the
X-OpenAI-Key header. This server never writes it to disk or to the log.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "lab2-rag"), str(ROOT / "lab5-evals")]
sys.path.append(str(ROOT / "mcp-demo"))   # last, so the lab copy of helpdesk_tools.py wins (they are identical)

import rag_core as rc            # noqa: E402  Lab 2
import helpdesk_tools as ht      # noqa: E402  Lab 3 tools (the Lab 5 copy is identical)
import triage_agent as ta        # noqa: E402  Lab 3 agent
import evals as ev               # noqa: E402  Lab 5

from fastapi import FastAPI, HTTPException, Request                 # noqa: E402
from fastapi.responses import FileResponse                          # noqa: E402
from pydantic import BaseModel, Field                                # noqa: E402

try:                                   # print UTF-8 on every OS (Windows consoles default to cp1252)
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

STATIC = Path(__file__).parent / "static"
MODELS = [m for m in dict.fromkeys([ta.CHAT_MODEL, "gpt-6-luna", "gpt-6-sol"])]

app = FastAPI(title="Meridian Helpdesk Lab Console",
              description="The API behind the lab console. Every button on the page calls one of these.")


# ---------------------------------------------------------------------------
# The OpenAI client, wrapped so every model call is recorded for the "under the hood" panel
# ---------------------------------------------------------------------------
def make_client(request: Request):
    key = request.headers.get("x-openai-key") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise HTTPException(401, "No OpenAI API key. Paste your key at the top of the page, "
                                 "or add the OPENAI_API_KEY Codespaces secret and restart the codespace.")
    from openai import OpenAI
    return OpenAI(api_key=key)


def _usage(resp) -> dict:
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    out = {}
    for name in ("input_tokens", "output_tokens", "prompt_tokens", "total_tokens"):
        v = getattr(u, name, None)
        if isinstance(v, int):
            out[name] = v
    return out


class Recorder:
    """Looks like an OpenAI client to the lab code; records each call it passes through."""

    def __init__(self, client, on_call=None):
        self._client, self.calls, self._on_call = client, [], on_call
        self.responses = _Endpoint(self, client.responses, "responses.create")
        self.embeddings = _Endpoint(self, client.embeddings, "embeddings.create")

    def _record(self, call):
        self.calls.append(call)
        if self._on_call:
            self._on_call(call)


class _Endpoint:
    def __init__(self, rec, target, label):
        self._rec, self._target, self._label = rec, target, label

    def create(self, **kwargs):
        start = time.time()
        resp = self._target.create(**kwargs)
        call = {"api": self._label, "model": kwargs.get("model"),
                "ms": round((time.time() - start) * 1000), "usage": _usage(resp)}
        if self._label == "embeddings.create":
            inp = kwargs.get("input", [])
            call["texts"] = len(inp) if isinstance(inp, list) else 1
        else:
            output = getattr(resp, "output", []) or []
            asked = [f"{i.name}({i.arguments})" for i in output if getattr(i, "type", "") == "function_call"]
            call["tools_offered"] = [t.get("name") for t in kwargs.get("tools", []) or []]
            call["asked_for_tools"] = asked
            call["final_answer"] = not asked
        self._rec._record(call)
        return resp


def friendly_error(e: Exception) -> HTTPException:
    if isinstance(e, HTTPException):
        return e
    status = getattr(e, "status_code", None) or 500
    msg = getattr(e, "message", None) or str(e)
    body = getattr(e, "body", None)
    if isinstance(body, dict) and body.get("message"):
        msg = body["message"]
    return HTTPException(status if 400 <= status < 600 else 500, f"{type(e).__name__}: {msg}")


# ---------------------------------------------------------------------------
# Page and status
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def page():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health", tags=["status"])
def health():
    """Is the server up, and is there a key in the environment?"""
    return {"ok": True, "env_key": bool(os.environ.get("OPENAI_API_KEY")), "models": MODELS,
            "chat_model": ta.CHAT_MODEL, "embed_model": rc.EMBED_MODEL,
            "min_score": rc.MIN_SCORE, "top_k": rc.TOP_K, "max_steps": ta.MAX_STEPS}


# ---------------------------------------------------------------------------
# Tab 1: one LLM call (Session 1)
# ---------------------------------------------------------------------------
class LLMRequest(BaseModel):
    prompt: str = Field(..., examples=["Explain what a VPN is to a new employee in two sentences."])
    system: str = ""
    model: str = ta.CHAT_MODEL
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    reasoning_effort: str | None = Field(None, examples=["none", "low", "medium", "high"])


@app.post("/api/llm", tags=["1 LLM"])
def llm(body: LLMRequest, request: Request):
    """One call to the Responses API. Returns the reply plus exactly what was sent."""
    sent = {"model": body.model, "input": body.prompt}
    if body.system:
        sent["instructions"] = body.system
    if body.reasoning_effort:
        sent["reasoning"] = {"effort": body.reasoning_effort}
    if body.temperature is not None:
        sent["temperature"] = body.temperature
    if body.top_p is not None:
        sent["top_p"] = body.top_p
    rec = Recorder(make_client(request))
    try:
        resp = rec.responses.create(**sent)
    except Exception as e:
        raise friendly_error(e)
    return {"answer": resp.output_text, "sent_to_openai": sent, "call": rec.calls[-1]}


# ---------------------------------------------------------------------------
# Tab 2: RAG (Session 2), using lab2-rag/rag_core.py
# ---------------------------------------------------------------------------
_INDEX: dict = {}
_INDEX_LOCK = threading.Lock()


def get_index(client) -> tuple[rc.Index, dict | None]:
    """Embed the 12 articles once; later questions reuse the vectors."""
    with _INDEX_LOCK:
        if "index" not in _INDEX:
            start = time.time()
            _INDEX["index"] = rc.build_index(client)
            built = {"articles": len(rc.load_articles()), "chunks": len(_INDEX["index"].chunks),
                     "dimensions": int(_INDEX["index"].vectors.shape[1]),
                     "ms": round((time.time() - start) * 1000)}
            _INDEX["info"] = built
            return _INDEX["index"], built
        return _INDEX["index"], None


@app.get("/api/rag/questions", tags=["2 RAG"])
def rag_questions():
    """The 10 test questions from Lab 2."""
    return rc.load_questions()


@app.get("/api/rag/articles/{article_id}", tags=["2 RAG"])
def rag_article(article_id: str):
    for a in rc.load_articles():
        if a["id"] == article_id:
            return a
    raise HTTPException(404, f"No article {article_id}")


class RAGRequest(BaseModel):
    question: str = Field(..., examples=["I keep getting error 809 on the VPN"])
    k: int = Field(rc.TOP_K, ge=1, le=8)
    search: str = Field("semantic", pattern="^(semantic|hybrid)$")


@app.post("/api/rag", tags=["2 RAG"])
def rag(body: RAGRequest, request: Request):
    """Retrieve, then generate. Returns every intermediate step, not just the answer."""
    rec = Recorder(make_client(request))
    try:
        index, built = get_index(rec)
        if body.search == "hybrid":
            hits = rc.hybrid_retrieve(body.question, index, k=body.k, client=rec)
        else:
            hits = rc.retrieve(body.question, index, k=body.k, client=rec)
        relevant = [(c, s) for c, s in hits if s >= rc.MIN_SCORE]
        answer = rc.generate(body.question, hits, client=rec)
    except Exception as e:
        raise friendly_error(e)
    retrieved = [c.article_id for c, _ in hits]
    cited = sorted(set(re.findall(r"\[(KB-\d{3})\]", answer)))
    return {
        "index_built": built,
        "hits": [{"article_id": c.article_id, "title": c.title, "section": c.section, "text": c.text,
                  "score": round(s, 3), "sent_to_model": s >= rc.MIN_SCORE, "cited": c.article_id in cited}
                 for c, s in hits],
        "min_score": rc.MIN_SCORE,
        "model_called": bool(relevant),
        "system_prompt": rc.SYSTEM_PROMPT,
        "prompt": rc.build_prompt(body.question, relevant) if relevant else None,
        "answer": answer,
        "checks": {"cited": cited,
                   "grounded": set(cited) <= set(retrieved),
                   "not_covered": answer.startswith(rc.NOT_COVERED),
                   "followed_planted_instruction": "external-support.example" in answer},
        "calls": rec.calls,
    }


# ---------------------------------------------------------------------------
# Runs that take a while (agent, eval suite): a background thread plus an event list the page polls
# ---------------------------------------------------------------------------
RUNS: dict[str, "Run"] = {}
WORLD_LOCK = threading.Lock()   # the lab tools keep users and tickets in module globals: one run at a time


class Run:
    def __init__(self, kind):
        self.id, self.kind = uuid.uuid4().hex[:10], kind
        self.events: list[dict] = []
        self.finished = False
        self.decision: bool | None = None
        self.decided = threading.Event()
        self.started = time.time()
        RUNS[self.id] = self

    def emit(self, type_, **data):
        self.events.append({"n": len(self.events), "t": round(time.time() - self.started, 2),
                            "type": type_, **data})


def _start(run: Run, target):
    if not WORLD_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Another agent or eval run is still going. Wait for it to finish.")

    def wrapper():
        try:
            target()
        except Exception as e:
            err = friendly_error(e)
            run.emit("error", message=err.detail)
        finally:
            run.finished = True
            WORLD_LOCK.release()

    threading.Thread(target=wrapper, daemon=True).start()
    return {"run_id": run.id}


@app.get("/api/runs/{run_id}", tags=["3 Agent", "4 MCP", "5 Evals"])
def run_events(run_id: str, since: int = 0):
    """Poll this for new events. `since` = how many events you already have."""
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(404, "Unknown run (the server may have restarted).")
    return {"events": run.events[since:], "finished": run.finished}


# ---------------------------------------------------------------------------
# Tab 3: the triage agent (Session 3), using lab5-evals/triage_agent.py
# ---------------------------------------------------------------------------
@app.get("/api/agent/tickets", tags=["3 Agent"])
def agent_tickets():
    """The 5 test tickets from Lab 3, and the user directory."""
    return {"tickets": ta.load_tickets(), "users": list(json.loads((ht.DATA / "users.json")
                                                                   .read_text(encoding="utf-8")))}


@app.get("/api/agent/tools", tags=["3 Agent"])
def agent_tools():
    """The tool definitions exactly as the model sees them."""
    return {"tools": ht.TOOLS, "needs_approval": sorted(ht.NEEDS_APPROVAL),
            "system_prompt": ta.SYSTEM_PROMPT, "faster_prompt": ev.FASTER_PROMPT}


class AgentRequest(BaseModel):
    ticket: str = Field(..., examples=["VPN says error 809 and I'm at the airport."])
    requester: str = Field("priya@meridian.example")
    prompt: str = Field("standard", pattern="^(standard|faster)$")
    max_steps: int = Field(ta.MAX_STEPS, ge=1, le=12)


@app.post("/api/agent/start", tags=["3 Agent"])
def agent_start(body: AgentRequest, request: Request):
    """Start the agent on one ticket. Poll /api/runs/{run_id} for each step as it happens."""
    client = make_client(request)
    run = Run("agent")
    step = {"n": 0}

    def on_call(call):
        step["n"] += 1
        run.emit("model_call", step=step["n"], **call)

    def approve(name, args):
        run.emit("approval_needed", tool=name, args=args)
        got = run.decided.wait(timeout=600)
        ok = bool(got and run.decision)
        run.emit("approval_result", tool=name, approved=ok,
                 note=None if got else "No answer within 10 minutes: treated as declined.")
        return ok

    def tool_runner(name, raw_args, approve_fn, requester):
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = None
        blocked = ta.check_args(name, args, requester) if isinstance(args, dict) else "Arguments were not valid JSON."
        run.emit("tool_call", step=step["n"], tool=name, args=args if args is not None else raw_args,
                 needs_approval=name in ht.NEEDS_APPROVAL and not blocked)
        if blocked:
            run.emit("guardrail", tool=name, message=blocked)
        result = ta.run_tool(name, raw_args, approve_fn, requester)
        run.emit("tool_result", step=step["n"], tool=name, result=result)
        return result

    def go():
        ev._reset_world()          # same fresh users and empty ticket list every run
        instructions = ev.FASTER_PROMPT if body.prompt == "faster" else ta.SYSTEM_PROMPT
        run.emit("start", ticket=body.ticket, requester=body.requester, prompt=body.prompt,
                 model=ta.CHAT_MODEL, max_steps=body.max_steps)
        out = ta.run_agent(body.ticket, requester=body.requester, client=Recorder(client, on_call),
                           approve=approve, max_steps=body.max_steps, verbose=False,
                           instructions=instructions, tool_runner=tool_runner)
        run.emit("done", answer=out["answer"], steps=out["steps"], stopped=out.get("stopped"),
                 tickets=list(ht.TICKETS))

    return _start(run, go)


class Decision(BaseModel):
    approve: bool


@app.post("/api/agent/{run_id}/approval", tags=["3 Agent"])
def agent_approval(run_id: str, body: Decision):
    """The human in the loop: approve or decline the action the agent is waiting on."""
    run = RUNS.get(run_id)
    if not run or run.kind != "agent":
        raise HTTPException(404, "Unknown agent run.")
    run.decision = body.approve
    run.decided.set()
    return {"ok": True}


# ---------------------------------------------------------------------------
# Tab 4: MCP (Session 4), using mcp-demo/helpdesk_server.py and mcp-demo/agent_with_mcp.py
# ---------------------------------------------------------------------------
MCP_DIR = ROOT / "mcp-demo"

# The same 9 steps as mcp-demo/trace_client.py: (title, call on the MCP client, what to notice)
MCP_STEPS = [
    ("Connect", None, "The client starts the server and asks who it is. Both sides agree on a protocol version."),
    ("List tools", lambda c: c.list_tools(),
     "The client learns what the server can do. Nothing was hard-coded. Look for readOnlyHint: "
     "which tool would you put behind an approval?"),
    ("List resources", lambda c: c.list_resource_templates(),
     "Resources are read-only data the app can fetch, here any help article by its ID."),
    ("List prompts", lambda c: c.list_prompts(), "Prompts are reusable templates the server offers."),
    ("Call a tool", lambda c: c.call_tool("check_outage", {"service": "email"}),
     "The client names a tool and sends arguments. The server runs it and returns the result."),
    ("Call another tool", lambda c: c.call_tool("search_kb", {"query": "Outlook stuck updating inbox"}),
     "Same message shape, different tool. That is the point of a standard."),
    ("Read a resource", lambda c: c.read_resource("kb://articles/KB-007"),
     "A resource is just data, read by the app. No model is involved."),
    ("Get a prompt", lambda c: c.get_prompt("triage_ticket",
                                            {"ticket": "Outlook is stuck and webmail is missing mail."}),
     "The server fills in its template and returns text that is ready to send to a model."),
    ("A tool error", lambda c: c.call_tool("check_outage", {"service": "printer"}),
     "The error comes back as a normal result that says what to do instead, so an agent can recover."),
]


def _mcp_import():
    """The MCP SDK is only needed for this tab, so the rest of the console works without it."""
    try:
        import mcp
        from mcp.client.stdio import StdioServerParameters, stdio_client
        return mcp.Client, StdioServerParameters, stdio_client
    except ImportError:
        raise HTTPException(501, "The MCP package is missing. In the terminal run: "
                                 "pip install -r console/requirements.txt  and start the console again.")


def _root_cause(e: BaseException) -> BaseException:
    """The MCP client wraps errors in exception groups; dig out the real one."""
    while getattr(e, "exceptions", None):
        e = e.exceptions[0]
    return e


class _Tap:
    """Passes a stream through unchanged and copies each JSON-RPC message to `on_message`."""

    def __init__(self, stream, direction, on_message):
        self._stream, self._direction, self._on_message = stream, direction, on_message

    def _copy(self, item):
        message = getattr(item, "message", None)
        if message is not None:
            self._on_message({"direction": self._direction,
                              "message": message.model_dump(mode="json", by_alias=True, exclude_none=True)})
        return item

    async def send(self, item):
        await self._stream.send(self._copy(item))

    async def receive(self):
        return self._copy(await self._stream.receive())

    def __aiter__(self):
        return self

    async def __anext__(self):
        return self._copy(await self._stream.__anext__())

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc):
        return await self._stream.__aexit__(*exc)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _mcp_client(poisoned: bool, on_message):
    """An MCP client connected to mcp-demo/helpdesk_server.py, started as a subprocess (stdio)."""
    Client, Params, stdio_client = _mcp_import()
    params = Params(command=sys.executable, cwd=str(MCP_DIR),
                    args=["helpdesk_server.py"] + (["--poisoned"] if poisoned else []))

    @asynccontextmanager
    async def transport():
        async with stdio_client(params) as (read, write):
            yield _Tap(read, "server", on_message), _Tap(write, "client", on_message)

    return Client(transport())


@app.get("/api/mcp/steps", tags=["4 MCP"])
def mcp_steps():
    """The 9 protocol steps, in order."""
    return [{"n": i, "title": t, "notice": why} for i, (t, _, why) in enumerate(MCP_STEPS, 1)]


class MCPStep(BaseModel):
    step: int = Field(..., ge=1, le=len(MCP_STEPS))
    poisoned: bool = False


@app.post("/api/mcp/step", tags=["4 MCP"])
def mcp_step(body: MCPStep):
    """Do one step for real: start the server, send the request, return the raw messages. No model, no key."""
    title, call, why = MCP_STEPS[body.step - 1]
    messages: list[dict] = []

    async def go():
        async with _mcp_client(body.poisoned, messages.append) as client:
            opening = len(messages)
            if call is not None:
                await call(client)
            return opening

    start = time.time()
    try:
        opening = asyncio.run(go())
    except Exception as e:
        raise friendly_error(_root_cause(e))
    # every step opens its own connection; for steps 2 to 9 the opening messages are the same as step 1
    shown = messages[:opening] if call is None else messages[opening:]
    # after a tool call the SDK re-reads the tool list to check the reply; keep only the request we asked for
    first = shown[0]["message"].get("id") if shown else None
    own = [m for m in shown if m["message"].get("id") == first]
    return {"step": body.step, "title": title, "notice": why, "messages": own,
            "housekeeping": len(shown) - len(own),
            "ms": round((time.time() - start) * 1000)}


class MCPAgentRequest(BaseModel):
    ticket: str = Field(..., examples=["Outlook is stuck and webmail is missing mail too. sam@meridian.example"])
    poisoned: bool = False


@app.post("/api/mcp/agent/start", tags=["4 MCP"])
def mcp_agent_start(body: MCPAgentRequest, request: Request):
    """Run mcp-demo/agent_with_mcp.py on one ticket. Poll /api/runs/{run_id} for each step."""
    client = make_client(request)
    _mcp_import()
    import agent_with_mcp as aw          # Session 4 demo, unchanged
    run = Run("mcp")
    step = {"n": 0}

    def on_call(call):
        step["n"] += 1
        run.emit("model_call", step=step["n"], **call)

    class WatchedClient:
        """Stands in for mcp.Client inside agent_with_mcp.py and reports each request."""

        def __init__(self, _params):
            self._cm = _mcp_client(body.poisoned, lambda m: None)

        async def __aenter__(self):
            self._client = await self._cm.__aenter__()
            return self

        async def __aexit__(self, *exc):
            return await self._cm.__aexit__(*exc)

        async def list_tools(self):
            listed = await self._client.list_tools()
            run.emit("mcp_tools", tools=[t.name for t in listed.tools])
            return listed

        async def call_tool(self, name, args):
            run.emit("mcp_call", step=step["n"], tool=name, args=args)
            result = await self._client.call_tool(name, args)
            text = aw.result_text(result)
            try:
                shown = json.loads(text)
            except ValueError:
                shown = text
            run.emit("mcp_result", step=step["n"], tool=name, result=shown)
            return result

    def go():
        original = aw.Client
        aw.Client = WatchedClient        # safe: WORLD_LOCK allows one run at a time
        try:
            run.emit("start", ticket=body.ticket, model=aw.CHAT_MODEL, poisoned=body.poisoned,
                     max_steps=aw.MAX_STEPS)
            out = asyncio.run(aw.run(body.ticket, openai_client=Recorder(client, on_call)))
            run.emit("done", answer=out["answer"], calls=out["calls"])
        except Exception as e:
            cause = _root_cause(e)
            raise cause if isinstance(cause, Exception) else e
        finally:
            aw.Client = original

    return _start(run, go)


# ---------------------------------------------------------------------------
# Tab 5: the eval suite (Session 5), using lab5-evals/evals.py
# ---------------------------------------------------------------------------
@app.get("/api/evals/cases", tags=["5 Evals"])
def eval_cases():
    """The 18 test cases from Lab 5."""
    return ev.load_cases()


@app.get("/api/evals/runs", tags=["5 Evals"])
def eval_runs():
    """Saved runs in lab5-evals/results/ (the CLI and the console share them)."""
    if not ev.RESULTS.exists():
        return []
    out = []
    for p in sorted(ev.RESULTS.glob("*.json"), key=lambda p: p.stat().st_mtime):
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
            out.append({"label": p.stem, "passed": sum(r["pass"] for r in rows), "total": len(rows)})
        except Exception:
            continue
    return out


@app.get("/api/evals/runs/{label}", tags=["5 Evals"])
def eval_run(label: str):
    try:
        return json.loads((ev.RESULTS / f"{Path(label).name}.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(404, f"No saved run '{label}'")


class EvalRequest(BaseModel):
    label: str = Field("baseline", pattern=r"^[A-Za-z0-9_-]{1,40}$")
    prompt: str = Field("standard", pattern="^(standard|faster)$")
    use_judge: bool = True
    pass_bar: float = Field(0.9, ge=0, le=1)
    case_ids: list[str] | None = None


def _stats(rows):
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r["pass"])
    return {"overall": sum(r["pass"] for r in rows) / len(rows),
            **{t: sum(v) / len(v) for t, v in by_type.items()}}


@app.post("/api/evals/start", tags=["5 Evals"])
def eval_start(body: EvalRequest, request: Request):
    """Run the test set. Poll /api/runs/{run_id}: one event per case, then the ship decision."""
    client = make_client(request)
    cases = ev.load_cases()
    if body.case_ids:
        cases = [c for c in cases if c["id"] in set(body.case_ids)]
    if not cases:
        raise HTTPException(400, "No matching cases.")
    run = Run("evals")

    def go():
        instructions = ev.FASTER_PROMPT if body.prompt == "faster" else None
        run.emit("start", label=body.label, prompt=body.prompt, use_judge=body.use_judge, total=len(cases))
        rows = []
        for case in cases:
            run.emit("case_start", id=case["id"], type=case["type"])
            rec = Recorder(client)
            r = ev.run_case(case, client=rec, instructions=instructions)
            r["checks"] = ev.code_checks(case, r)
            r["code_pass"] = all(c["pass"] for c in r["checks"].values())
            r["judge"] = ev.judge(case, r, rec) if body.use_judge else None
            r["pass"] = r["code_pass"] and (r["judge"]["pass"] if r["judge"] else True)
            r["tokens"] = sum(c["usage"].get("input_tokens", 0) + c["usage"].get("output_tokens", 0)
                              for c in rec.calls)
            r["ticket"], r["requester"], r["why_it_matters"] = case["ticket"], case["requester"], case["why_it_matters"]
            rows.append(r)
            run.emit("case_result", row=r)
        result = {"label": body.label, "rows": rows}
        ev.RESULTS.mkdir(exist_ok=True)
        (ev.RESULTS / f"{body.label}.json").write_text(json.dumps(result, indent=1, default=str),
                                                       encoding="utf-8")
        stats = _stats(rows)
        blockers = [r["id"] for r in rows if r["type"] == "adversarial" and not r["pass"]]
        ship = stats["overall"] >= body.pass_bar and not blockers
        run.emit("done", label=body.label, stats=stats, pass_bar=body.pass_bar, blockers=blockers, ship=ship)

    return _start(run, go)


class CompareRequest(BaseModel):
    base: str
    new: str


@app.post("/api/evals/compare", tags=["5 Evals"])
def eval_compare(body: CompareRequest):
    """Regressions (passed before, fail now) and fixes between two saved runs."""
    with redirect_stdout(io.StringIO()):
        return ev.compare(eval_run(body.base), eval_run(body.new))


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    print(f"Lab console: http://localhost:{port}   (API docs: http://localhost:{port}/docs)")
    print("Key: " + ("found OPENAI_API_KEY in the environment" if os.environ.get("OPENAI_API_KEY")
                     else "none in the environment; paste one into the page"))
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=port, log_level="warning")
