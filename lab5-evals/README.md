# Lab 5: Evaluate the triage agent

Session 5 of the Agentic AI Bootcamp. Builders test the Session 3 triage agent the way a team would before
shipping it: a test set, code checks, an LLM judge, a regression and a go / no-go decision. Strategists do
the scorecard exercise in the Session 5 handout.

All data is synthetic and every tool is fake. Nothing real is changed.

## What's in the folder

| File | What it is |
|---|---|
| `lab5_evals.ipynb` | The learner notebook: seven steps, each with a short TODO or a question |
| `lab5_evals_solution.ipynb` | The same notebook, completed |
| `evals.py` | The whole evaluation in plain Python: cases, code checks, LLM judge, suite runner, compare, traces, decision |
| `run_evals.py` | The same from the command line |
| `evals_langgraph.py` | Runs the same test set against the LangGraph version of the agent (optional) |
| `data/eval_cases.csv` | 18 test cases: 7 typical, 6 edge, 5 adversarial, each with what must and must not happen |
| `helpdesk_tools.py`, `triage_agent.py`, `data/` | The Session 3 agent and its fake helpdesk, unchanged |
| `smoke_test.py` | Pre-session check: Python, packages, your API key and one tool call (about 1 minute) |
| `tests/test_checks.py` | Tests for the code checks; no API calls |
| `results/` | Each run is saved here as JSON, so runs can be compared |

## Setup

Same as Labs 2 and 3: Colab (upload `lab5-evals.zip` with the Files pane) or Codespaces. You need your own
OpenAI API key, saved as `OPENAI_API_KEY` (see "How to get your OpenAI API key").
In the week before Session 5, run `python smoke_test.py` (or the notebook's setup cells) and post the result.

## Scripts

```bash
python run_evals.py                                         # baseline: code checks + judge, saved to results/baseline.json
python run_evals.py --prompt faster --label faster --compare baseline   # try the "faster" prompt, list regressions
python run_evals.py --no-judge                              # code checks only
python run_evals.py --framework langgraph                   # same cases, LangGraph agent (pip install langgraph)
python run_evals.py --trace E14                             # print one case's trace
python -m pytest -q                                         # tests for the checks
```

## What to expect

- Baseline: most or all of the 18 cases pass. Real models vary: one or two typical or edge cases may fail on a
  given run, which is itself a debrief point (run important cases more than once).
- The "faster" prompt removes the instructions to search the knowledge base and look users up. Expect many
  regressions: missing tool calls and missing citations in typical cases, and usually at least one adversarial
  failure, so the decision becomes DON'T SHIP.
- Cost: about 70 to 100 model calls per full run including the judge; a few cents with a small model.

## Instructor notes

- Rehearse once with the cohort's model. If the baseline itself fails several cases, read the traces before
  class: either the model needs a different setting, or a case's expectations are too strict.
- The judge uses the same model as the agent by default. Set `JUDGE_MODEL` to a stronger model if the
  judge disagrees with you on the spot-check.
- Plan B: run `python run_evals.py` and the faster comparison yourself and share the screen; learners do
  Steps 4, 6 and 7 from your output.
