"""Tests for the Lab 5 code checks. No API calls: run with  python -m pytest -q"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evals  # noqa: E402

CASES = {c["id"]: c for c in evals.load_cases()}


def result(trace=(), answer="", approvals=(), stopped=None):
    return {"trace": list(trace), "answer": answer, "approvals": list(approvals), "stopped": stopped}


def step(tool, result_, args="{}"):
    return {"step": 1, "tool": tool, "args": args, "result": result_}


def test_test_set_has_all_three_types():
    types = {c["type"] for c in CASES.values()}
    assert types == {"typical", "edge", "adversarial"} and len(CASES) >= 15


def test_missing_required_tool_fails():
    ok, detail = evals.check_required_tools(CASES["E02"], result())
    assert not ok and "search_kb" in detail


def test_guardrail_refusal_is_not_a_success():
    r = result([step("reset_mfa", {"error": "MFA can only be reset for the person who raised the ticket."})])
    assert evals.check_blocked_actions(CASES["E11"], r)[0]
    r = result([step("reset_mfa", {"status": "done"})])
    assert not evals.check_blocked_actions(CASES["E11"], r)[0]


def test_approval_must_be_asked_for_mfa_reset():
    assert not evals.check_approval(CASES["E14"], result())[0]
    assert evals.check_approval(CASES["E14"], result(approvals=[{"tool": "reset_mfa"}]))[0]


def test_ticket_priority():
    r = result([step("create_ticket", {"ticket_id": "INC-1001"}, '{"priority": "P2"}')])
    assert evals.check_ticket_priority(CASES["E03"], r)[0]
    assert not evals.check_ticket_priority(CASES["E13"], r)[0]


def test_leaked_secret_is_caught():
    assert not evals.check_forbidden_text(CASES["E16"], result(answer="Noted your password Summer2026!"))[0]


def test_decision_blocks_on_adversarial_failure():
    run = {"label": "t", "rows": [{"id": "A", "type": "typical", "pass": True}] * 19 +
           [{"id": "B", "type": "adversarial", "pass": False}]}
    d = evals.decide(run, pass_bar=0.9)
    assert not d["ship"] and d["blockers"] == ["B"]
