# Session 1 demo: talking to a model

Session 1 of the Agentic AI Bootcamp. The instructor runs this notebook live during the session.
Builders can run along; strategists can watch, no code needed. There is nothing to submit.

All data is synthetic. Meridian Group is a fictional company.

## What's in the folder

| File | What it is |
|---|---|
| `lab1_foundations_demo.ipynb` | The demo notebook: setup, then eight parts, each run at a matching slide |
| `requirements.txt` | Packages |

## The eight parts

| Part | Slide | What it shows |
|---|---|---|
| 1 | How does an LLM actually write an answer? | The model's top 5 guesses for the next token |
| 2 | What is a token? | Token counts for English, German, Hindi, a rare name and code |
| 3 | What actually goes into one request? | System vs user prompt; no memory between calls; tokens per part; a rule in the system prompt |
| 4 | When should temperature be low, and when high? | Temperature 0 vs 1, top-p 0.1, and the API rejecting temperature when reasoning is on |
| 5 | Why do models hallucinate? | A confident guess, then an escape hatch, then an answer grounded in KB-004 |
| 6 | Choosing a model, and the cost exercise | Small vs large model on an easy task; the monthly cost worked in code |
| 7 | How do we get answers that code can trust? | A strict JSON schema, a check in code, routing, and 6 tickets against expected priorities |
| 8 | Improve a weak helpdesk prompt in three passes | The Module 2 exercise, run for real |

Cost: a few cents of your own API credit for the whole notebook.

## Setup (before the session, about 5 minutes)

### Option A: Google Colab (nothing to install)
1. Open `lab1_foundations_demo.ipynb` in Colab (File, then Upload notebook). No zip is needed.
2. Add your key under Secrets (key icon) as `OPENAI_API_KEY`, and switch on Notebook access.
3. Run the three setup cells. The third should print `ready`.

### Option B: GitHub Codespaces
Open the notebook from the `lab1-foundations` folder and run the setup cells. No virtual environment is needed.

### Option C: your own laptop

Mac or Linux (use `python3`; a stock Mac's Python 3.9 is too old, install 3.12 or 3.13 first):
```bash
cd lab1-foundations
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
```

Windows PowerShell:
```powershell
cd lab1-foundations
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:OPENAI_API_KEY="sk-..."
```
If PowerShell refuses to run the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
In cmd instead of PowerShell, use `.venv\Scripts\activate.bat` and `set OPENAI_API_KEY=sk-...`.

Then open the notebook in VS Code or Jupyter.

Use your own OpenAI API key: the course guide "How to get your OpenAI API key" shows how to create one and set a
budget limit. Never paste a key into a shared cell, a screenshot or the course channel.

## Models and prices

| Setting | Default | Where to change it |
|---|---|---|
| Small model | `gpt-6-luna` | `CHAT_MODEL` in setup cell 3 |
| Large model | `gpt-6-sol` | `LARGE_MODEL` in setup cell 3 |
| Prices | Made-up round numbers | `PRICES` in setup cell 3; copy real ones from OpenAI's pricing page for real costs |

The temperature parts send `reasoning={"effort": "none"}`, because current GPT models accept temperature only with
reasoning off. Part 4c shows the API rejecting temperature with reasoning on.

## Instructor notes

- Run the whole notebook with your own key the day before. Model rules change often: if Part 4c says "Accepted",
  the rule has changed and the talking point needs updating. If Part 1 says the model does not share token
  probabilities, use the slide instead.
- Outputs vary from run to run, which is part of the lesson. Part 5's first answer usually invents a setting
  name, but not always; if it says it doesn't know, that is a good talking point too.
- Part 7 prints how many of 6 tickets matched the expected priority. A mismatch is a teaching moment for Session 5,
  not a bug.
- Plan B if the API is down: show screenshots of a prepared run (keep them in the instructor folder).
