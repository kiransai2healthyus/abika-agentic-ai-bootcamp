"""
Run the Lab 5 evaluation from the command line.

    export OPENAI_API_KEY=sk-...
    python run_evals.py                                   # baseline run, saved as results/baseline.json
    python run_evals.py --prompt faster --label faster --compare baseline
    python run_evals.py --no-judge                        # code checks only: faster and free of judge calls
    python run_evals.py --framework langgraph             # same test set against the LangGraph agent
    python run_evals.py --trace E14                       # print the trace of one case from the last run
"""

import argparse

import evals

p = argparse.ArgumentParser()
p.add_argument("--label", default="baseline")
p.add_argument("--prompt", choices=["standard", "faster"], default="standard")
p.add_argument("--framework", choices=["plain", "langgraph"], default="plain")
p.add_argument("--no-judge", action="store_true")
p.add_argument("--compare", help="label of an earlier run to compare against")
p.add_argument("--trace", help="case id: print its trace from this run")
p.add_argument("--pass-bar", type=float, default=0.9)
a = p.parse_args()

agent = evals.plain_agent
if a.framework == "langgraph":
    from evals_langgraph import langgraph_agent as agent

instructions = evals.FASTER_PROMPT if a.prompt == "faster" else None
run = evals.run_suite(evals.load_cases(), label=a.label, agent=agent, instructions=instructions,
                      use_judge=not a.no_judge)
evals.decide(run, pass_bar=a.pass_bar)
if a.compare:
    evals.compare(evals.load_run(a.compare), run)
if a.trace:
    evals.show_trace(run, a.trace)
