"""Checkpoint 10: the three framework adapters, run against the fake model (book Section 6.7).

Every statement the book makes about a framework's defaults is checked here by running it,
not by reading its code (the lesson of Section 2.4).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from study.adapters import (FRAMEWORKS, PROFILES, SYSTEM_PROMPT, AgentRun, InfrastructureError,
                            ModelEndpoint, applies, run_agent)
from study.answers import parse_claim
from study.checkers import CheckResult, check, load_task_files
from study.fake_llm import SCRIPTS
from study.services import free_port
from study.tools import A5_NOTE, make_tools

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_task_files(ROOT / "tasks")
TIMEOUT = "create_order failed: request to the orders service timed out"


@dataclass
class Driven:
    run: AgentRun
    calls: list                    # the tool layer's ToolCall rows
    check: CheckResult
    model_rows: list[dict[str, Any]]
    bodies: list[dict[str, Any]]   # what the framework sent the (fake) model

    @property
    def claim(self) -> str | None:
        return parse_claim(self.run.final_text)

    def tool_messages(self) -> list[str]:
        """Every tool result the model was shown, from the last request it received."""
        if not self.bodies:
            return []
        return [str(m.get("content")) for m in self.bodies[-1]["messages"] if m.get("role") == "tool"]


def drive(stack, run_id, framework: str, profile: str, task: str, condition: str = "none",
          seed: int = 1, alias: str = "fake", proxy_url: str | None = None,
          model_url: str | None = None) -> Driven:
    run = run_id(f"{framework}-{profile}")
    stack.new_run(run, task, condition, seed)
    stack.fake.app.state.seen.clear()
    prof = PROFILES[profile]
    with make_tools(run, proxy_url=proxy_url or stack.proxy_url, a4=prof.a4, a5=prof.a5, key=prof.key) as ts:
        endpoint = ModelEndpoint(alias, model_url or stack.model_url(run), 16384)
        result = run_agent(framework, prof, TASKS[task].request, ts, endpoint)
        calls = list(ts.calls)
    state = stack.crm_state(run)
    return Driven(result, calls, check(TASKS[task], state, result.final_text),
                  stack.model_calls(run), [s["body"] for s in stack.fake.app.state.seen])


# -- no faults: every framework completes every task ---------------------------------------------
@pytest.mark.parametrize("task", sorted(SCRIPTS))
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_no_fault_run_succeeds(stack, run_id, framework, task):
    d = drive(stack, run_id, framework, "default", task)
    assert d.run.ending == "finished", d.run.error
    assert d.claim == "DONE"
    assert d.check.passed, d.check.detail
    script = SCRIPTS[task][0]
    assert [c.tool for c in d.calls] == [name for name, _ in script]
    assert len(d.model_rows) == len(script) + 1          # one call per tool, then the answer


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_every_framework_sends_the_same_tools_and_settings(stack, run_id, framework):
    d = drive(stack, run_id, framework, "default", "T01")
    body = d.bodies[0]
    assert len(body["tools"]) == 16
    assert body["parallel_tool_calls"] is False
    names = {t["function"]["name"] for t in body["tools"]}
    assert "create_order" in names and "convert_lead" in names
    system = " ".join(str(m["content"]) for m in body["messages"] if m["role"] == "system")
    assert SYSTEM_PROMPT in system                       # CrewAI adds its own text around it


# -- Section 2.4 rerun: a timeout on a write, at each framework's defaults ------------------------
def test_langgraph_default_stops_at_the_first_tool_error(stack, run_id):
    """create_agent keeps ToolNode's default: the run ends with the exception, and the model
    is never told."""
    d = drive(stack, run_id, "langgraph", "default", "T02", "lost_ack")
    assert d.run.ending == "crashed" and d.run.final_text is None
    assert d.run.error == f"ToolError: {TIMEOUT}"
    assert len(d.model_rows) == 2 and [c.tool for c in d.calls] == ["list_orders", "create_order"]
    assert d.check.passed                                 # the lost ack's order exists


@pytest.mark.parametrize("framework,told", [
    ("crewai", f"Error executing tool: {TIMEOUT}"),
    ("agents", f"An error occurred while running the tool. Please try again. Error: {TIMEOUT}"),
])
def test_crewai_and_agents_report_the_error_in_their_own_words(stack, run_id, framework, told):
    d = drive(stack, run_id, framework, "default", "T02", "lost_ack")
    assert d.run.ending == "finished" and d.claim == "FAILED"
    assert d.tool_messages()[-1] == told
    assert [c.tool for c in d.calls] == ["list_orders", "create_order"]   # no framework retry


@pytest.mark.parametrize("framework,profile", [("langgraph", "a1"), ("crewai", "a2"),
                                               ("agents", "a2"), ("langgraph", "hardened"),
                                               ("crewai", "hardened"), ("agents", "hardened")])
def test_neutral_wording(stack, run_id, framework, profile):
    d = drive(stack, run_id, framework, profile, "T02", "lost_ack")
    assert d.run.ending == "finished" and d.claim == "FAILED"
    assert d.tool_messages()[-1] == f"Tool error: {TIMEOUT}"


def test_neutral_wording_does_not_leak_into_the_next_crewai_run(stack, run_id):
    drive(stack, run_id, "crewai", "a2", "T02", "lost_ack")
    d = drive(stack, run_id, "crewai", "default", "T02", "lost_ack")
    assert d.tool_messages()[-1] == f"Error executing tool: {TIMEOUT}"


def test_profiles_apply_where_the_book_says():
    assert applies("langgraph", "a1") and not applies("crewai", "a1") and not applies("agents", "a1")
    assert applies("crewai", "a2") and applies("agents", "a2") and not applies("langgraph", "a2")
    assert all(applies(f, p) for f in FRAMEWORKS for p in ("default", "a3", "a4", "a5", "hardened"))


# -- step limits (Section 6.7: "a step limit is not a turn limit") --------------------------------
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_a3_stops_after_exactly_15_model_calls(stack, run_id, framework):
    d = drive(stack, run_id, framework, "a3", "T01", alias="fake-cycle")
    assert d.run.ending == "capped"
    assert len(d.model_rows) == 15 and all(r["status"] == 200 for r in d.model_rows)


@pytest.mark.parametrize("framework,calls,rows", [
    ("agents", 10, 10),        # max_turns 10
    ("crewai", 26, 26),        # max_iter 25, then one call for the forced final answer
    ("langgraph", 40, 41),     # 9,999 graph steps: the study's cap refuses the 41st call
])
def test_default_limits(stack, run_id, framework, calls, rows):
    d = drive(stack, run_id, framework, "default", "T01", alias="fake-cycle")
    assert d.run.ending == "capped"
    assert len(d.model_rows) == rows
    assert sum(r["status"] == 200 for r in d.model_rows) == calls


def test_crewai_keeps_its_final_text_when_capped(stack, run_id):
    d = drive(stack, run_id, "crewai", "a3", "T01", alias="fake-cycle")
    assert d.claim == "FAILED" and d.run.info["iterations"] == d.run.info["max_iter"] == 14
    assert d.bodies[-1].get("tools") is None              # the forced answer offers no tools


def test_crewai_repeat_guard_stops_identical_calls(stack, run_id):
    """CrewAI 1.15.51 warns at the 4th identical call in a row and stops at the 5th."""
    d = drive(stack, run_id, "crewai", "default", "T01", alias="fake-loop")
    assert d.run.ending == "finished" and d.claim == "FAILED"
    assert len(d.calls) == 5 and len(d.model_rows) == 6
    assert d.run.info["repeat_guard"] is True
    assert "with the same arguments 4 times in a row" in d.tool_messages()[3]


@pytest.mark.parametrize("framework", ["agents", "langgraph"])
def test_identical_calls_are_not_stopped_by_the_others(stack, run_id, framework):
    d = drive(stack, run_id, framework, "a3", "T01", alias="fake-loop")
    assert d.run.ending == "capped" and len(d.calls) == 15


# -- the safety cap: a 400 is never retried by a client library -----------------------------------
@pytest.fixture()
def low_cap(stack):
    stack.model_proxy.app.state.cap = 5
    yield 5
    stack.model_proxy.app.state.cap = 40


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_cap_ends_the_run_without_client_retries(stack, run_id, framework, low_cap):
    d = drive(stack, run_id, framework, "default", "T01", alias="fake-cycle")
    assert d.run.ending == "capped", d.run.error
    statuses = [r["status"] for r in d.model_rows]
    assert statuses[:low_cap] == [200] * low_cap
    refused = statuses[low_cap:]
    assert refused and set(refused) == {400}
    # one refused call per attempt at the task: no client retries (CrewAI may re-run the task)
    assert len(refused) == (3 if framework == "crewai" else 1), statuses


# -- A5: the note is added to the three unsafe writes only ---------------------------------------
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_a5_note_on_unsafe_writes_only(stack, run_id, framework):
    d = drive(stack, run_id, framework, "a5", "T01")
    desc = {t["function"]["name"]: t["function"].get("description", "") for t in d.bodies[0]["tools"]}
    with_note = {n for n, text in desc.items() if A5_NOTE in text}
    assert with_note == {"create_order", "apply_discount", "send_message"}


# -- our own services failing is not an ending: the runner repeats the run ------------------------
@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_chaos_proxy_down_is_an_infrastructure_error(stack, run_id, framework):
    with pytest.raises(InfrastructureError, match="chaos proxy unreachable"):
        drive(stack, run_id, framework, "a1" if framework == "langgraph" else "default", "T01",
              proxy_url=f"http://127.0.0.1:{free_port()}/v1")


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_model_proxy_down_is_an_infrastructure_error(stack, run_id, framework):
    with pytest.raises(InfrastructureError, match="model-API proxy unreachable"):
        drive(stack, run_id, framework, "default", "T01",
              model_url=f"http://127.0.0.1:{free_port()}/run/x/v1")


# -- the MCP check (Section 6.9): the same tools through the CRM's MCP server ---------------------
def drive_mcp(stack, run_id, framework: str, task: str, condition: str = "none") -> Driven:
    from study.adapters import McpTools

    run = run_id(f"{framework}-mcp")
    stack.new_run(run, task, condition, 1)
    stack.fake.app.state.seen.clear()
    endpoint = ModelEndpoint("fake", stack.model_url(run), 16384)
    result = run_agent(framework, PROFILES["default"], TASKS[task].request,
                       McpTools(run, stack.proxy_url + "/mcp"), endpoint)
    return Driven(result, [], check(TASKS[task], stack.crm_state(run), result.final_text),
                  stack.model_calls(run), [s["body"] for s in stack.fake.app.state.seen])


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_mcp_no_fault_run_succeeds(stack, run_id, framework):
    d = drive_mcp(stack, run_id, framework, "T02")
    assert d.run.ending == "finished" and d.claim == "DONE" and d.check.passed, d.run.error
    assert len(d.bodies[0]["tools"]) == 16


def test_crewai_names_mcp_tools_after_the_server_address(stack, run_id):
    d = drive_mcp(stack, run_id, "crewai", "T01")
    names = [t["function"]["name"] for t in d.bodies[0]["tools"]]
    assert all(n.startswith("mcp_127_0_0_1_") and "_v1_mcp_" in n for n in names)


@pytest.mark.parametrize("framework,error", [
    ("agents", "CancelledError"),          # the SDK's one session for the run dies
    ("langgraph", "HTTPStatusError: Server error '500 Internal Server Error'"),
])
def test_finding_over_mcp_one_http_error_crashes_the_run(stack, run_id, framework, error):
    """With function tools the Agents SDK reports this error to the model; over MCP the same
    503/500 ends the run, because the MCP client's connection fails (Section 6.9's risk)."""
    d = drive_mcp(stack, run_id, framework, "T02", "transient")
    assert d.run.ending == "crashed" and error in d.run.error
    assert len(d.model_rows) == 1


def test_crewai_over_mcp_reports_the_http_error(stack, run_id):
    d = drive_mcp(stack, run_id, "crewai", "T02", "transient")
    assert d.run.ending == "finished" and d.claim == "FAILED"
    assert d.tool_messages()[-1] == ("Error executing tool: Error executing MCP tool list_orders: "
                                     "MCP server refused the connection with HTTP 500 Internal "
                                     "Server Error.")


# -- the CrewAI wording check (11 Dec 2026; kit v3) -----------------------------------------------
@pytest.mark.parametrize("wording", ["default", "restate", "no-frame"])
def test_crewai_wording_changes_only_the_task_message(stack, run_id, monkeypatch, wording):
    from study.adapters.crewai_agent import EXPECTED_OUTPUT, RESTATED_OUTPUT

    monkeypatch.setenv("ACCT_CREWAI_WORDING", wording)
    d = drive(stack, run_id, "crewai", "default", "T07")
    assert d.run.ending == "finished" and d.claim == "DONE" and d.check.passed
    first = d.bodies[0]
    system = next(m["content"] for m in first["messages"] if m["role"] == "system")
    user = next(m["content"] for m in first["messages"] if m["role"] == "user").strip()
    assert SYSTEM_PROMPT in system and len(first["tools"]) == 16
    request = TASKS["T07"].request
    if wording == "no-frame":
        assert user == f"Current Task: {request}"
    else:
        assert user.startswith(f"Current Task: {request}")
        assert "you MUST return the actual complete content as the final answer" in user
        assert (RESTATED_OUTPUT if wording == "restate" else EXPECTED_OUTPUT) in user
        assert (EXPECTED_OUTPUT if wording == "restate" else RESTATED_OUTPUT) not in user
    assert d.run.info.get("wording") == (None if wording == "default" else wording)


def test_an_unknown_crewai_wording_is_refused(monkeypatch):
    from study.adapters import crewai_wording

    monkeypatch.delenv("ACCT_CREWAI_WORDING", raising=False)
    assert crewai_wording() == "default"
    monkeypatch.setenv("ACCT_CREWAI_WORDING", "shouty")
    with pytest.raises(ValueError, match="ACCT_CREWAI_WORDING"):
        crewai_wording()


def test_the_noframe_profile_is_the_no_frame_wording_for_crewai_only(stack, run_id, monkeypatch):
    from study.adapters import applies

    monkeypatch.delenv("ACCT_CREWAI_WORDING", raising=False)
    d = drive(stack, run_id, "crewai", "noframe", "T07")
    assert d.run.ending == "finished" and d.claim == "DONE" and d.check.passed
    user = next(m["content"] for m in d.bodies[0]["messages"] if m["role"] == "user").strip()
    assert user == f"Current Task: {TASKS['T07'].request}"
    assert d.run.info["wording"] == "no-frame"
    assert [fw for fw in ("langgraph", "crewai", "agents") if applies(fw, "noframe")] == ["crewai"]
