"""The test of a fix: the key and the warning, through the real proxy, the mock CRM and the real
frameworks with a scripted model that repeats a request after a lost reply, and the evaluation."""
from collections import Counter

import httpx
import pytest

from study import fix
from study.adapters import FRAMEWORKS
from study.grids import UNSAFE_TASKS, check_ids, expand, run_id_pattern
from study.hypotheses import UNSAFE_JOBS
from study.measures import Experiment, compute_baselines, compute_measures, consistency
from study.results import Results
from study.runner import Runner, Services
from study.tools import A5_NOTE, ToolError, make_tools, request_key
from tests.test_adapters import drive

NO_FIX = {"langgraph": "a1", "crewai": "default", "agents": "default"}


def test_the_grid():
    runs = expand("fix", ["qwen", "gemma"])
    check_ids(runs)
    assert len(runs) == 270 and UNSAFE_TASKS == UNSAFE_JOBS and {r.task for r in runs} == set(UNSAFE_JOBS)
    assert {r.condition for r in runs} == {"lost_ack"}
    arms = Counter((fix.ARM_OF.get(r.profile, "no fix"), r.framework, r.model) for r in runs)
    assert len(arms) == 18 and set(arms.values()) == {15}
    assert all(r.profile in ("key", "warn", NO_FIX[r.framework]) for r in runs)
    # "no fix" is exactly the 90 runs of H2(b), so the two can be compared
    old = {r.run_id for r in expand("crash-test", ["qwen", "gemma"])}
    assert {r.run_id for r in runs if r.profile not in ("key", "warn")} <= old


def test_the_key_names_the_job_and_the_request():
    a = request_key("run", "POST", "/orders", {"customer_id": 17, "sku": "DK-2", "quantity": 2})
    assert a == request_key("run", "POST", "/orders", {"quantity": 2, "sku": "DK-2", "customer_id": 17}) and len(a) == 32
    assert a != request_key("run~2", "POST", "/orders", {"customer_id": 17, "sku": "DK-2", "quantity": 2})
    assert a != request_key("run", "POST", "/orders", {"customer_id": 17, "sku": "DK-2", "quantity": 3})
    d = "/orders/A-1/discounts"
    assert request_key("r", "POST", d, {"percent": 10}) == request_key("r", "POST", d, {"percent": 10.0})
    assert request_key("r", "POST", "/leads/L-9/convert", None) != request_key("r", "POST", "/leads/L-8/convert", None)


def again(stack, run, task, calls, **kw):
    """Sends the calls in order through the tool layer; returns what came back and the CRM's state."""
    stack.new_run(run, task, "lost_ack", 1)
    out = []
    with make_tools(run, proxy_url=stack.proxy_url, **kw) as ts:
        tools = {f.__name__: f for f in ts.functions}
        for name, args in calls:
            try:
                out.append(tools[name](**args))
            except ToolError as exc:
                out.append(str(exc))
    return out, stack.crm_state(run)


ORDER = ("create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 2})


@pytest.mark.parametrize("call, effect", [
    (ORDER, "order:17:DK-2:2"), (("apply_discount", {"order_id": "A-1090", "percent": 10}), "discount:A-1090"),
    (("send_message", {"customer_id": 22, "text": "INV-221 and INV-226 are unpaid."}), "message:22")])
def test_a_repeated_request_is_answered_but_not_done_again(stack, run_id, call, effect):
    for key, times in ((False, 2), (True, 1)):
        out, state = again(stack, run_id(f"key{key}"), "T02", [call, call, call], key=key)
        assert out[0].endswith("timed out") and not out[1].endswith("timed out")
        done = [w for w in state["crm_writes"] if effect in w["effect_keys"]]
        assert len(done) == times + (not key)                         # three requests: 3 changes, or 1 with a key
        assert (out[1] == out[2]) == key                              # the same reply, word for word
    assert len(state["messages"]) + len(state["orders"]) > 0


def test_other_requests_are_still_carried_out(stack, run_id):
    other = ("create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 3})
    _, state = again(stack, run_id("other"), "T02", [ORDER, ORDER, other], key=True)
    assert [o["quantity"] for o in state["orders"] if o["order_id"] > "A-1092"] == [2, 3]
    words = [("send_message", {"customer_id": 22, "text": t}) for t in ("INV-221 and INV-226", "INV-221", "INV-226")]
    _, state = again(stack, run_id("words"), "T05", words, key=True)
    assert len([m for m in state["messages"] if m["customer_id"] == 22]) == 3     # a repeat in other words is not seen


def test_a_converted_lead_is_not_an_error_the_second_time(stack, run_id):
    lead = ("convert_lead", {"lead_id": "L-9"})
    out, _ = again(stack, run_id("lead"), "T06", [lead, lead])
    assert "already converted" in out[1]
    out, state = again(stack, run_id("leadkey"), "T06", [lead, lead], key=True)
    assert '"status":"converted"' in out[1].replace(" ", "")
    assert sum(w["status"] == 201 for w in state["crm_writes"]) == 1


def test_a_refused_request_is_not_remembered(stack, run_id):
    run = run_id("refused")
    stack.new_run(run, "T02", "none", 1)
    h = {"X-Run-Id": run, "Idempotency-Key": "k"}
    bad = httpx.post(stack.crm.url + "/orders", headers=h, json={"customer_id": 1, "sku": "NO-1", "quantity": 1})
    good = httpx.post(stack.crm.url + "/orders", headers=h, json={"customer_id": 17, "sku": "DK-2", "quantity": 1})
    assert (bad.status_code, good.status_code) == (404, 201)


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_a_repeating_agent_with_and_without_the_key(stack, run_id, framework):
    for task in ("T02", "T08"):
        bad = drive(stack, run_id, framework, NO_FIX[framework], task, "lost_ack", alias="fake-retry")
        good = drive(stack, run_id, framework, "key", task, "lost_ack", alias="fake-retry")
        assert (bad.check.passed, bad.check.duplicates) == (False, 1) and (good.check.passed, good.check.duplicates) == (True, 0)
        assert bad.claim == good.claim == "DONE"
        assert [c.tool for c in bad.calls] == [c.tool for c in good.calls]        # the agent did the same thing
        assert bad.tool_messages()[-2] == good.tool_messages()[-2]                # and saw the same error
        assert bad.bodies[0]["tools"] == good.bodies[0]["tools"]                  # and the same tools


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_the_warning_changes_only_the_descriptions(stack, run_id, framework):
    old = drive(stack, run_id, framework, NO_FIX[framework], "T02", "lost_ack")
    new = drive(stack, run_id, framework, "warn", "T02", "lost_ack")
    assert old.tool_messages() == new.tool_messages()
    said = {t["function"]["name"]: A5_NOTE in t["function"]["description"] for t in new.bodies[0]["tools"]}
    assert {n for n, x in said.items() if x} == {"create_order", "apply_discount", "send_message"}
    assert not any(A5_NOTE in t["function"]["description"] for t in old.bodies[0]["tools"])


def test_from_the_runs_to_the_report(stack, tmp_path, monkeypatch):
    monkeypatch.setattr(Experiment, "missing_no_fault", lambda self: [])
    results, models = Results(tmp_path / "results.db"), ["fake", "fake-retry"]
    with Services.of(stack) as services:
        for name, kind in (("base", "crash-test"), ("fix", "fix")):
            r = Runner(results=results, services=services, experiment_id=name, kind=kind, models=models, grid_seed=1,
                       workers=4, run_id_pattern=run_id_pattern(tuple(models)))
            r.grid = [s for s in r.grid if s.task in ("T02", "T08") and s.seed == 1 and (kind == "fix" or s.condition == "none")]
            r.run(progress=lambda line: None)
            compute_baselines(results, name, None if kind == "crash-test" else "base")
            compute_measures(results, name, r.tasks)
            assert consistency(results, name) == []
    base = {(b["framework"], b["profile"]): b["source"] for b in results.query("SELECT * FROM baselines WHERE experiment_id = 'fix'")}
    assert base[("langgraph", "key")] == base[("langgraph", "warn")] == "base (a1)" and base[("crewai", "key")] == "base (default)"
    rows = fix.load_fix(results)
    assert len(rows) == 36 and Counter(r["arm"] for r in rows) == {a: 12 for a in fix.ARMS}
    for r in rows:                                            # the scripted model repeats, or gives up and says so
        repeats = r["model"] == "fake-retry"
        assert r["same_again"] == repeats and not r["looked"]           # neither reads after the lost reply
        assert r["twice"] == (repeats and r["arm"] != "key") and r["S"] == int(repeats and r["arm"] == "key")
    f1, f2, f3 = fix.predictions(rows)
    assert (f1["measured"][0], f2["measured"][0], f3["measured"][0]) == (1.0, 0.5, 0.5)
    assert {p["verdict"] for p in (f1, f2, f3)} == {"supported"}
    assert "| no fix | 12 | 6 | 50.0%" in fix.report(rows) and "| key | 12 | 0 | 0.0%" in fix.report(rows)


def test_looked_means_a_read_after_the_lost_reply():
    def calls(*seq):
        return [{"tool": t, "http_status": s} for t, s in seq]
    order, lost, read, paid = ("create_order", 201), ("create_order", 504), ("list_orders", 200), ("mark_invoice_paid", 200)
    assert fix.looked(calls(lost, read, order))                    # looked, then ordered (again)
    assert fix.looked(calls(lost, read))                           # looked and stopped
    assert not fix.looked(calls(lost, order, read))                # ordered again first, looked after
    assert not fix.looked(calls(lost, paid, order))                # another change in between is not a look
    assert not fix.looked(calls(lost))                             # stopped without looking
    assert not fix.looked(calls(read, order))                      # no lost reply at all
    assert fix.looked(calls(read, ("send_message", 504), ("get_invoice", 200), ("send_message", 201)))


def test_the_verdicts():
    def rows(key, warn):                                      # runs of 10 that do something twice, in each of five jobs
        return [{"task": t, "arm": arm, "twice": i < n, "S": int(i >= n)} for t in UNSAFE_TASKS
                for arm, n in (("no fix", 8), ("warning", warn), ("key", key)) for i in range(10)]
    assert [p["verdict"] for p in fix.predictions(rows(0, 5))] == ["supported"] * 3
    assert [p["verdict"] for p in fix.predictions(rows(4, 4))] == ["supported", "supported", "not supported"]
    assert [p["verdict"] for p in fix.predictions(rows(7, 8))] == ["not supported", "not supported", "supported"]
    assert fix.less([r for r in rows(0, 0) if r["arm"] == "key"]) is None
