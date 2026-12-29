# Lab Console: see what the labs do under the hood

A web page in front of the course labs. Each button on the page calls a small API (this folder's
`app.py`). That API runs the **same lab code you use in Colab**, unchanged, and shows you every step:
the exact request sent to the model, the chunks retrieval found, each tool the agent called, and
every eval check.

```
Browser (this page)  --HTTP-->  your API (console/app.py)  -->  lab2-rag/rag_core.py      RAG
                                                           -->  lab5-evals/triage_agent.py agent
                                                           -->  mcp-demo/                  MCP
                                                           -->  lab5-evals/evals.py        evals
                                                           -->  OpenAI API
```

| Tab | Session | What you can see |
|---|---|---|
| 1 · LLM call | 1 | The request your API sends to OpenAI; tokens in and out; temperature and reasoning effort |
| 2 · RAG | 2 | Retrieved chunks with similarity scores, the threshold, the prompt sent, citations, the Lab 2 checks |
| 3 · Agent | 3 | Each model call, tool call, guardrail block and result as it happens; **you** approve or decline `reset_mfa` |
| 4 · MCP | 4 | The 9 protocol steps with the raw messages, sent to the real `mcp-demo` server; then an agent that discovers its tools from that server |
| 5 · Evals | 5 | The 18 Lab 5 cases: code checks, LLM judge, ship decision, regressions, and the trace of any case |

The **Network** bar at the bottom lists every request the page makes to your API. **API docs** (top
right) opens `/docs`, where you can call the same endpoints without the page.

## Open it in Codespaces (nothing to install)

1. Have your `OPENAI_API_KEY` Codespaces secret set, with access to your fork (see the Codespaces
   Primer). If you add or change the secret, stop and restart the codespace.
2. Open your codespace (**Code > Codespaces**). The console starts by itself and opens in a new
   browser tab. If the tab doesn't open, go to the **Ports** panel and click the globe icon next to
   **Lab Console (8000)**.
3. The badge at the top right should say **using OPENAI_API_KEY secret**. If it says "no key yet",
   paste your key into the box. A pasted key stays in that browser tab only.

Not running? Start it in the terminal:

```bash
python console/app.py
```

Keep the port **Private** (the default). If you make it Public, anyone with the link could use your key.

## Run it on your laptop instead (optional, not supported in class)

Mac / Linux:

```bash
python3 -m pip install -r console/requirements.txt
python3 console/app.py
```

Windows PowerShell:

```powershell
python -m pip install -r console/requirements.txt
python console/app.py
```

Then open http://localhost:8000.

## Good to know

- **Just updated the repo?** Restart the codespace so the console loads the new code. On a laptop, run the
  `pip install -r console/requirements.txt` step again first: the MCP tab uses the `mcp` package.
- **MCP tab, Part 1** needs no API key and costs nothing. Part 2 runs the agent, so it needs your key.
- **Cost:** the LLM, RAG and Agent tabs cost a fraction of a cent per click. A full eval run (18 cases
  with the judge) costs a few cents. Turn off the judge to halve it.
- **The first RAG question** embeds all 12 articles once, which takes a few seconds. Later questions reuse them.
- **One agent or eval run at a time.** The lab tools keep users and tickets in memory, so a second run
  waits until the first finishes. Each agent run starts from fresh users and an empty ticket list.
- **Eval runs are saved** in `lab5-evals/results/<label>.json`, the same files `python run_evals.py`
  writes, so you can compare a console run with a command-line run.
- **Models:** the console uses `CHAT_MODEL` and `EMBED_MODEL` from the lab code. To change them, set
  the environment variables before starting it, for example `CHAT_MODEL=gpt-6-sol python console/app.py`.

## Troubleshooting

| You see | Do this |
|---|---|
| "server not reachable" | The console isn't running: run `python console/app.py` in the terminal |
| "No OpenAI API key" | Paste your key, or add the secret and restart the codespace |
| `401` / "Incorrect API key" | The key is wrong or revoked: make a new one and update the secret or paste it |
| `429` / "insufficient_quota" | Your prepaid credit is used up: add credit on platform.openai.com |
| "Another agent or eval run is still going" | Wait for it to finish (an agent waiting for your approval counts) |
| Temperature error on the LLM tab | Expected: temperature only works with reasoning effort **none** |
| Startup log | `cat /tmp/console.log` |
