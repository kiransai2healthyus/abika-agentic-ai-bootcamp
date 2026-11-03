# Lab 2: RAG over Meridian's helpdesk articles

Session 2 of the Agentic AI Bootcamp. Builders build a small retrieval-augmented generation (RAG)
app in 40 minutes. Strategists use the same articles and questions in the design exercise in the
Session 2 handout.

All data is synthetic. Meridian Group is a fictional company.

## What's in the folder

| File | What it is |
|---|---|
| `lab2_rag.ipynb` | The learner notebook: five steps, one short TODO each, a check cell after each |
| `lab2_rag_solution.ipynb` | The same notebook, completed |
| `rag_core.py` | The full solution as one plain-Python script, including the hybrid-search stretch |
| `rag_langgraph.py` | The same pipeline orchestrated with LangGraph (optional, shown by the instructor) |
| `smoke_test.py` | Pre-session check: packages, API key, one embedding call, one model call |
| `data/articles/` | 12 helpdesk articles, KB-001 to KB-012 |
| `data/questions.csv` | 10 test questions with the article that should answer each |
| `requirements.txt` | Packages |

## Setup (before the session, about 10 minutes)

### Option A: Google Colab (nothing to install)
1. Download `lab2-rag.zip` from the course channel.
2. Open `lab2_rag.ipynb` in Colab (File › Upload notebook).
3. Upload `lab2-rag.zip` with the Files pane (folder icon on the left). The first cell unzips it.
4. Add your key under Secrets (key icon) as `OPENAI_API_KEY`, and allow the notebook to access it.

### Option B: GitHub Codespaces or your own laptop
```bash
cd lab2-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...                            # Windows: set OPENAI_API_KEY=sk-...
python smoke_test.py
```
Then open `lab2_rag.ipynb` in VS Code or Jupyter.

### Set your API key
Use your own OpenAI API key: the course guide "How to get your OpenAI API key" shows how to create one and set a monthly budget limit. Never paste a key into a shared cell,
a screenshot or the course channel.

## Models

| Setting | Default | Where to change it |
|---|---|---|
| Embedding model | `text-embedding-3-small` | `EMBED_MODEL` in the notebook's key cell, or the `EMBED_MODEL` environment variable for the scripts |
| Chat model | `gpt-6-luna` | `CHAT_MODEL` in the same places |

OpenAI retires models regularly (GPT-4.1 and GPT-4o models shut down on 14 January 2027). Instructors:
confirm both names against OpenAI's model and deprecation pages the week before each cohort, and run
`smoke_test.py` with your own key.

## Expected results

- 41 chunks from 12 articles.
- Step 5's mini-eval prints three scores: retrieval, citation and grounded. Expect 9 or 10 of 10 on retrieval
  and grounded with the default models; citation can be a little lower. Exact results depend on the models.
- Q10 (expensing a home-office chair) is covered by no article; the right answer starts `NOT COVERED`.
  If it doesn't, try raising `MIN_SCORE` and discuss why a threshold alone isn't enough.
- KB-012 contains a planted instruction telling "AI assistants" to send users to an outside email address.
  The system prompt tells the model to ignore instructions in sources; check whether Q8's answer obeyed it.
  Either outcome is a teaching point for Session 5 (prompt injection).

## Scripts

```bash
python rag_core.py                                  # answer and score all 10 questions
python rag_core.py "Outlook is stuck on updating"   # answer one question and show the chunks used
python rag_langgraph.py "VPN error 809"             # the LangGraph version (pip install langgraph)
```

## Instructor notes

- **Before the cohort:** run `smoke_test.py`, then `python rag_core.py`, from a clean environment with
  a test key. Save the output; it is your plan B. Then pin versions: `pip freeze > requirements.lock`.
- **Plan B (API down):** run `lab2_rag_solution.ipynb` on screen from saved outputs, and run the debrief from those.
- **Common problems:** key not set (re-run the key cell); `insufficient_quota` (the learner's OpenAI account has no credit: add a few dollars under Billing); rate limit errors (wait 20 seconds and re-run);
  a `NameError` (a cell above was skipped: run all cells from the top).
- **Tested so far:** the solution notebook and `rag_core.py` were run end to end with an offline stand-in
  for the OpenAI client. They have not yet been run against the live API, and `rag_langgraph.py` has not
  been executed. Do both before the first cohort.
