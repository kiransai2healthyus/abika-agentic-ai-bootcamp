# Agentic AI Bootcamp: course materials

Code and data for the labs. Everything here is synthetic: the users, tickets and help articles belong to a
fictional company, Meridian Group.

| Folder | When | What it is |
|---|---|---|
| `prework/` | Before Session 1 | `setup_check.ipynb`: checks your setup with one tiny model call, plus a Python warm-up |
| `lab2-rag/` | Session 2 | Build a retrieval-augmented assistant over 12 help articles |
| `lab3-agent/` | Session 3 | Build a triage agent with tools, guardrails and an approval gate (plus optional memory) |
| `mcp-demo/` | Sessions 4 and 5 | The instructor's MCP demo: a helpdesk MCP server and a trace client |
| `lab5-evals/` | Session 5 | Evaluate the Session 3 agent: test cases, code checks, an LLM judge, a regression and a ship decision |

## Start here (Codespaces)

1. Get your own OpenAI API key (see the course guide "How to get your OpenAI API key"), then add it once: GitHub **Settings > Codespaces > Secrets > New secret**, named `OPENAI_API_KEY`,
   with access to this repository. (If you skip this, Codespaces will ask for it when you create one.)
2. Click **Code > Codespaces > Create codespace on main**. The first start takes 2 to 3 minutes while
   packages install.
3. Open `prework/setup_check.ipynb`, pick the Python kernel if asked, and run the cells.
4. Stop the codespace when you're done, so it doesn't use your free hours.

Prefer Colab? Download the notebook and the lab's zip file from the course channel instead; the
pre-work pack explains how.

Never commit an API key to this repository.
