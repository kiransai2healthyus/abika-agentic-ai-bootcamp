"""Tests for the helpdesk tools and guardrails. No API calls: run with  python -m pytest -q"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import helpdesk_tools as ht  # noqa: E402
import triage_agent as ta  # noqa: E402


def test_search_finds_error_809_article():
    assert ht.search_kb("VPN error 809")["results"][0]["article_id"] == "KB-004"


def test_unknown_user_returns_helpful_error():
    assert "Check the spelling" in ht.lookup_user("nobody@meridian.example")["error"]


def test_every_tool_schema_is_strict():
    for tool in ht.TOOLS:
        params = tool["parameters"]
        assert set(params["required"]) == set(params["properties"])
        assert params["additionalProperties"] is False


def test_outside_domain_is_blocked():
    assert "error" in ta.run_tool("lookup_user", json.dumps({"email": "bob@gmail.com"}))


def test_cannot_reset_someone_elses_mfa():
    args = json.dumps({"user_email": "tom@meridian.example", "reason": "test"})
    assert "error" in ta.run_tool("reset_mfa", args, approve=lambda *a: True,
                                  requester="priya@meridian.example")


def test_declined_approval_blocks_reset():
    args = json.dumps({"user_email": "priya@meridian.example", "reason": "test"})
    result = ta.run_tool("reset_mfa", args, approve=lambda *a: False, requester="priya@meridian.example")
    assert result["status"] == "declined"
