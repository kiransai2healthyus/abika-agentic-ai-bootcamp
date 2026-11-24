# Agentic AI Bootcamp: course materials

Code and data for the labs. Everything here is synthetic: the users, tickets and help articles belong to a
fictional company, Meridian Group.

| Folder | When | What it is |
|---|---|---|
| `prework/` | Before Session 1 | `setup_check.ipynb`: checks your setup with one tiny model call, plus a Python warm-up |
| `lab1-foundations/` | Session 1 | `lab1_foundations_demo.ipynb`: the live demo, which you can run along with: tokens, prompts, temperature, structured output |
| `lab2-rag/` | Session 2 | Build a retrieval-augmented assistant over 12 help articles |
| `lab3-agent/` | Session 3 | Build a triage agent with tools, guardrails and an approval gate (plus optional memory) |
| `mcp-demo/` | Sessions 4 and 5 | The instructor's MCP demo: a helpdesk MCP server and a trace client |
| `lab5-evals/` | Session 5 | Evaluate the Session 3 agent: test cases, code checks, an LLM judge, a regression and a ship decision |
| `console/` | Sessions 1, 2, 3 and 5 | The Lab Console: a web page that runs the lab code and shows each step. Opens by itself in Codespaces |

## Start here (Codespaces)

1. Click **Fork** (top right of this page), then **Create fork**. You work in your own fork for the
   whole course, so you can save your work there. Bookmark it.
2. Get your own OpenAI API key (see the course guide "How to get your OpenAI API key"), then add it once: GitHub **Settings > Codespaces > Secrets > New secret**, named `OPENAI_API_KEY`,
   with access to **your fork**. (If you skip this, Codespaces will ask for it when you create one.)
3. On your fork, click **Code > Codespaces > Create codespace on main**. The first start takes 2 to 3
   minutes while packages install. Create it once and reopen it each session from github.com/codespaces.
4. The **Lab Console** opens in a new browser tab by itself (see `console/README.md`). For the
   notebooks, open `prework/setup_check.ipynb`, pick the Python kernel if asked, and run the cells.
5. Save your work with `git add .`, `git commit -m "..."` and `git push` (to your fork), then stop the
   codespace so it doesn't use your free hours.
6. When the instructor posts updates, click **Sync fork > Update branch** on your fork's page, then run
   `git pull` in the codespace.

The GitHub Codespaces Primer from the course channel explains each step.

Prefer Colab? Download the notebook and the lab's zip file from the course channel instead; the
pre-work pack explains how.

Never commit an API key to your fork. Your key lives in the Codespaces secret, not in a file.
