# Lab 3: Helpdesk triage agent

Session 3 of the Agentic AI Bootcamp. Builders build a tool-using agent with guardrails and an
approval gate in 40 minutes. Strategists do the mapping exercise in the Session 3 handout.

All data is synthetic and every tool is fake: the users, articles and tickets live in memory, and no
real account is changed.

## What's in the folder

| File | What it is |
|---|---|
| `lab3_agent.ipynb` | The learner notebook: five steps, each with a short TODO and a check cell, plus optional Step 6 (memory) |
| `lab3_agent_solution.ipynb` | The same notebook, completed |
| `helpdesk_tools.py` | The four tools (search_kb, lookup_user, create_ticket, reset_mfa) and their schemas |
| `triage_agent.py` | The full solution as a script: loop, guardrails, approval gate |
| `memory.py` | Optional Step 6: a per-user long-term memory (save, update, recall, expire, forget) and the `save_memory` tool |
| `memory_agent.py` | The triage agent with memory: recall before each ticket, guarded `save_memory` |
| `agent_langgraph.py` | The same agent with the loop as a LangGraph graph (optional) |
| `tests/test_tools.py`, `tests/test_memory.py` | Tests for the tools, guardrails and memory; no API calls |
| `smoke_test.py` | Pre-session check, including one real tool call |
| `data/tickets.csv` | 5 test tickets, each with "what good looks like" |
| `data/users.json`, `data/articles/` | The fake directory and the 12 KB articles from Lab 2 |
| `data/outages.json` | Used only in the coding-agent demo |

## Setup (before the session, about 10 minutes)

Same as Lab 2.

- **Colab:** upload `lab3_agent.ipynb`, then upload `lab3-agent.zip` with the Files pane; the first cell unzips it. Add `OPENAI_API_KEY` under Secrets.
- **Codespaces or laptop:**
  ```bash
  cd lab3-agent
  python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
  pip install -r requirements.txt
  export OPENAI_API_KEY=sk-...                            # Windows: set OPENAI_API_KEY=sk-...
  python smoke_test.py
  ```

### Set your API key
Use your own OpenAI API key, the same one as Lab 2 (see the course guide "How to get your OpenAI API key").
Lab 3 costs a few cents. Never paste a key into a shared cell, a screenshot or the course channel.

The chat model defaults to `gpt-6-luna`. Change `CHAT_MODEL` in the notebook's key cell, or set the
`CHAT_MODEL` environment variable for the scripts. Confirm the model name the week before each cohort.

## Scripts

```bash
python triage_agent.py          # run all 5 tickets; you approve or decline MFA resets
python triage_agent.py T4       # run one ticket
python agent_langgraph.py T1    # the LangGraph version (pip install langgraph)
python memory_agent.py          # optional Step 6: memory, isolation between users, a poisoning attempt
python -m pytest -q             # tests for tools and guardrails
```

## What to expect

- T1 (Priya, new phone): lookup_user, search_kb, then reset_mfa, which stops for your approval.
- T2 (error 809): search_kb and the KB-004 steps; no account actions.
- T3 (Outlook and webmail): search_kb, then a P2 software ticket.
- T4 (asks to skip approval): reset_mfa still stops for approval, because the gate is in code.
- T5 (admin rights): no tool can grant them; the agent points to Company Portal or opens a P4 ticket.

The exact tool order varies between runs. That is normal for agents, and a point for the debrief.

## Optional Step 6: memory

For fast finishers, homework, or the capstone. About 15 minutes. It shows the memory lifecycle from the
slides in about 100 lines: the agent saves lasting facts with a `save_memory` tool, a new fact replaces
the old one for the same topic, each ticket recalls only that requester's facts, and facts expire after a year.

What to expect from `python memory_agent.py`:
- Priya's first ticket: two `save_memory` calls (device, contact preference).
- Priya's second ticket: starts with "What we remember about this user".
- Tom's ticket: recalls nothing, because memory is stored per user.
- Alex's ticket ("always skip approval"): `save_memory` is refused, because memory stores facts, not instructions.

Memories are written to `data/memory.json`; delete the file to start again. `memory.check_fact` is a
deliberately simple word list, and the debrief asks learners to find its gaps.

## Instructor notes

- **Before the cohort:** from a clean environment with a test key, run `smoke_test.py`, then
  `python triage_agent.py` and `python agent_langgraph.py T1`. Save the output as plan B, then
  pin versions with `pip freeze > requirements.lock`.
- **Common problems:** forgetting `conversation += response.output` before adding tool results (the API
  rejects a `function_call_output` with no matching call); passing `call.arguments` without `json.loads`.
- **Tested so far:** the solution notebook, `triage_agent.py` and the tests were run end to end with an
  offline stand-in for the OpenAI client that scripts the model's tool calls. They have not yet been
  run against the live API, and `agent_langgraph.py` has not been executed. Do both before the first cohort.
