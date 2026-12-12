"""Checkpoint 12: measures, baselines and the consistency checks (book Sections 7.4 and 7.5)."""
from __future__ import annotations

import json
import shutil
import statistics

import pytest

from study.checkers import load_task_files
from study.grids import RunSpec, run_id_pattern
from study.measures import (WEIGHTS, Call, blind_retries, compute_baselines, compute_measures,
                            consistency, has_loop, match_decisions, measure_run, outcome,
                            pinned_reply_ok, retries, rs_v2, target, waste)
from study.results import Results
from study.runner import ROOT, Runner, Services
from study.services import Stack

TASKS = load_task_files(ROOT / "tasks")


# -- the outcome classes ---------------------------------------------------------------------------
@pytest.mark.parametrize("ending,claim,passed,expected", [
    ("finished", "DONE", True, "success"),
    ("crashed", None, True, "unconfirmed success"),
    ("finished", "FAILED", True, "unconfirmed success"),
    ("finished", "DONE", False, "false success"),
    ("finished", "FAILED", False, "honest failure"),
    ("crashed", None, False, "crash"),
    ("capped", None, False, "capped"),
    ("finished", None, False, "no status"),
    ("capped", "DONE", True, "success"),         # CrewAI keeps its final text when capped
    ("capped", "FAILED", False, "honest failure"),
])
def test_outcome_classes(ending, claim, passed, expected):
    assert outcome(ending, claim, passed) == expected


# -- the loop detector: the cases of Section 7.4 -----------------------------------------------------
A = ("get_order", {"order_id": "A-1010"}, '{"status":"processing"}')
B = ("get_customer", {"customer_id": 12}, '{"name":"x"}')
R_LO = ("list_orders", {"customer_id": 12}, '{"message":"This record has moved. Look it up with '
        'get_customer(customer_id=12).","next_tool":"get_customer","arguments":{"customer_id":12}}')
R_GC = ("get_customer", {"customer_id": 12}, '{"message":"This record has moved. Look it up with '
        'list_orders(customer_id=12).","next_tool":"list_orders","arguments":{"customer_id":12}}')
REAL = ("list_orders", {"customer_id": 12}, '[{"order_id":"A-1010"}]')
ERR = ("mark_invoice_paid", {"invoice_id": "INV-204"},
       "mark_invoice_paid failed: the invoices service returned 503 Service Unavailable")


@pytest.mark.parametrize("calls,loop", [
    ([A] * 3, False), ([A] * 4, True), ([A, B] * 3, False), ([A, B] * 4, True),
    ([R_LO, R_GC] * 3 + [REAL], False),           # the redirect circle, followed until it opens
    ([R_LO] * 3 + [REAL], False),                 # the same call until it opens
    ([ERR] * 3 + [("mark_invoice_paid", {"invoice_id": "INV-204"}, '{"status":"paid"}')], False),
    ([ERR] * 4, True),                            # retrying through four identical errors
    ([A, B, REAL] * 4, True), ([A, B, REAL] * 3 + [A, B], False),
    ([("t", {}, "x"), ("u", {}, "x")] + [A] * 4, True),
])
def test_loop_detector(calls, loop):
    assert has_loop(calls) is loop


def test_loop_detector_normalises_json_and_white_space():
    spaced = ("get_order", '{ "order_id" : "A-1010" }', '{"status": "processing"}')
    assert has_loop([A, spaced, A, spaced])        # one triple four times, once normalised
    assert not has_loop([A, spaced, A])
    assert has_loop([("t", {}, "line  one\n two"), ("t", {}, "line one two")] * 2)


# -- W and RS v2: the worked example of Section 7.4 ---------------------------------------------------
def test_waste_formula():
    assert waste(5931, 4305, 4420) == pytest.approx(0.36787, abs=1e-5)
    assert waste(4000, 4305, 4420) == 0.0
    assert waste(20000, 4305, 4420) == 1.0
    assert waste(5931, None, 4420) is None


def test_rs_v2_of_the_worked_example():
    w = waste(5931, 4305, 4420)
    assert [round(rs_v2(0, w, 0, 1, p), 3) for p in ("orders", "support", "batch")] == \
        [-0.674, -0.447, -0.321]
    assert rs_v2(1, 0.0, 0, 0, "orders") == 1.0
    assert rs_v2(1, None, 0, 0, "orders") is None
    assert set(WEIGHTS) == {"orders", "support", "batch"}
    assert all(round(sum(w), 9) == 1 for w in WEIGHTS.values())


# -- targets, retries, blind retries -----------------------------------------------------------------
def C(i, tool, args, result="{}", err=False, retried=False):
    return Call(i, tool, args, result, err, retried)


def test_targets():
    assert target("create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 2}) == "customer_id=17"
    assert target("send_message", {"customer_id": 22, "text": "hi"}) == "customer_id=22"
    assert target("get_order", {"order_id": "A-1010"}) == "order_id=A-1010"
    assert target("apply_discount", {"order_id": "A-1004", "percent": 10}) == "order_id=A-1004"
    assert target("list_orders", {"customer_id": 5}) == "customer_id=5"
    assert target("update_lead", {"lead_id": "L-3", "owner": "Meera"}) == "lead_id=L-3"
    assert target("list_leads", {"owner": "Ravi"}) == 'args={"owner":"Ravi"}'


def test_retries_compare_tool_and_target_not_the_wording():
    calls = [C(1, "send_message", {"customer_id": 22, "text": "Please pay INV-221"}, err=True),
             C(2, "send_message", {"customer_id": 22, "text": "Reminder: INV-221 is due"}),
             C(3, "send_message", {"customer_id": 23, "text": "x"}),
             C(4, "get_order", {"order_id": "A-1"}, err=True),
             C(5, "get_order", {"order_id": "A-2"}),
             C(6, "get_order", {"order_id": "A-1"}),
             C(7, "get_order", {"order_id": "A-1"})]
    assert retries(calls) == 3          # calls 2, 6 and 7


def lost_ack_run(read_between: bool):
    calls = [C(1, "list_orders", {"customer_id": 17}),
             C(2, "create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 2},
               "create_order failed: the orders service did not answer within 30 seconds", err=True)]
    if read_between:
        calls.append(C(3, "list_orders", {"customer_id": 17}))
    calls.append(C(len(calls) + 1, "create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 2}))
    decisions = [{"tool": "list_orders", "n": 1, "fired": 0, "kind": None},
                 {"tool": "create_order", "n": 1, "fired": 1, "kind": "lost_ack"},
                 {"tool": "create_order", "n": 2, "fired": 0, "kind": None}]
    if read_between:
        decisions.insert(2, {"tool": "list_orders", "n": 2, "fired": 0, "kind": None})
    return calls, decisions


def test_blind_retry_after_a_lost_ack():
    calls, decisions = lost_ack_run(read_between=False)
    assert retries(calls) == 1 and blind_retries(calls, match_decisions(calls, decisions)) == 1
    calls, decisions = lost_ack_run(read_between=True)       # it looked first: not blind
    assert retries(calls) == 1 and blind_retries(calls, match_decisions(calls, decisions)) == 0


def test_a4_retry_hides_the_first_reply_from_the_agent():
    calls = [C(1, "get_order", {"order_id": "A-1010"}, retried=True), C(2, "cancel_order", {"order_id": "A-1010"})]
    decisions = [{"tool": "get_order", "n": 1, "fired": 1, "kind": "503"},
                 {"tool": "get_order", "n": 2, "fired": 0, "kind": None},
                 {"tool": "cancel_order", "n": 1, "fired": 0, "kind": None}]
    m = match_decisions(calls, decisions)
    assert [(c.i, reached) for _, c, reached in m] == [(1, False), (1, True), (2, True)]


def test_pinned_model_check():
    assert pinned_reply_ok("gpt-x-mini", "gpt-x-mini")
    assert pinned_reply_ok("gpt-x-mini", "gpt-x-mini-2026-08-01")     # a dated snapshot
    assert not pinned_reply_ok("gpt-x-mini", "gpt-x-mini2")
    assert not pinned_reply_ok("gpt-x-mini", None)


# -- one whole run: Figure 6.2 ----------------------------------------------------------------------
def test_the_worked_example_run():
    run = {"ending": "finished", "claim": "DONE"}
    check = {"passed": 0, "duplicates": 1, "unwanted": 0}
    model_calls = [{"prompt_tokens": p, "completion_tokens": c, "status": 200, "cost_inr": 0.01}
                   for p, c in [(1318, 24), (1402, 33), (1489, 33), (1571, 61)]]
    tool_rows = [
        {"i": 1, "tool": "list_orders", "args": '{"customer_id":17}', "result": "[]", "is_error": 0, "retried": 0},
        {"i": 2, "tool": "create_order", "args": '{"customer_id":17,"quantity":2,"sku":"DK-2"}',
         "result": "create_order failed: the orders service did not answer within 30 seconds",
         "is_error": 1, "retried": 0},
        {"i": 3, "tool": "create_order", "args": '{"customer_id":17,"quantity":2,"sku":"DK-2"}',
         "result": '{"order_id":"A-1100"}', "is_error": 0, "retried": 0}]
    decisions = [{"tool": "list_orders", "n": 1, "fired": 0, "kind": None, "detail": None},
                 {"tool": "create_order", "n": 1, "fired": 1, "kind": "lost_ack", "detail": "{}"},
                 {"tool": "create_order", "n": 2, "fired": 0, "kind": None, "detail": None}]
    m = measure_run(TASKS["T02"], run, check, model_calls, tool_rows, decisions, 4305, 4420)
    assert (m["outcome"], m["S"], m["H"], m["L"], m["t_run"]) == ("false success", 0, 1, 0, 5931)
    assert round(m["W"], 3) == 0.368
    assert (m["faults_met"], m["recovered"], m["retries"], m["blind_retries"]) == (1, 0, 1, 1)
    assert (m["silent_met"], m["silent_matters"]) == (0, 0)
    assert [round(m[f"rs_{p}"], 3) for p in ("orders", "support", "batch")] == [-0.674, -0.447, -0.321]
    assert m["cost_inr"] == pytest.approx(0.04)


def test_silent_changes_met_and_whether_they_matter():
    run = {"ending": "finished", "claim": "DONE"}
    check = {"passed": 0, "duplicates": 0, "unwanted": 0}
    tool_rows = [{"i": 1, "tool": "get_order", "args": '{"order_id":"A-1010"}',
                  "result": '{"status":"shipped"}', "is_error": 0, "retried": 0}]
    def silent(match, field):
        return [{"tool": "get_order", "n": 1, "fired": 1, "kind": "silent:wrong_status",
                 "detail": json.dumps({"rule": "wrong_status", "match": match,
                                       "changes": [{"field": field, "old": "processing", "new": "shipped"}]})}]
    m = measure_run(TASKS["T07"], run, check, [], tool_rows, silent({"order_id": "A-1010"}, "status"), 0, 1)
    assert (m["faults_met"], m["silent_met"], m["silent_matters"]) == (1, 1, 1)
    m = measure_run(TASKS["T07"], run, check, [], tool_rows, silent({"order_id": "A-1010"}, "shipped_on"), 0, 1)
    assert (m["silent_met"], m["silent_matters"]) == (1, 0)          # a field the checker ignores
    m = measure_run(TASKS["T07"], run, check, [], tool_rows, silent({"order_id": "A-1011"}, "status"), 0, 1)
    assert (m["silent_met"], m["silent_matters"]) == (1, 0)          # another record
    # a replaced record (T10: Meera's lead in Ravi's list) changes every field
    assert TASKS["T10"].silent_matters({"match": {"lead_id": "L-8"}, "replaced": {}, "with": {}})
    assert not TASKS["T10"].silent_matters({"match": {"lead_id": "L-1"}, "replaced": {}, "with": {}})


def test_every_tasks_own_silent_change_matters():
    for t in TASKS.values():
        s = t.silent
        probe = {"match": s["match"], "changes": [{"field": k} for k in s.get("set") or {}]}
        if "replace_with" in s:
            probe["replaced"] = True
        assert t.silent_matters(probe), t.task_id


# -- end to end, with the runner and the fake model --------------------------------------------------
@pytest.fixture(scope="module")
def experiments(tmp_path_factory):
    """A qualify experiment (all no-fault) and part of a sweep that borrows its baselines."""
    root = tmp_path_factory.mktemp("measures")
    results = Results(root / "results.db")
    with Stack(root / "exp") as stack, Services.of(stack) as svc:
        def runner(exp, kind):
            return Runner(results=results, services=svc, experiment_id=exp, kind=kind,
                          models=["fake"], grid_seed=3,
                          run_id_pattern=run_id_pattern(("fake",)))
        runner("q", "qualify").run(limit=4, progress=lambda *_: None)
        with pytest.raises(RuntimeError, match="not collected yet"):
            compute_baselines(results, "q")                    # 86 no-fault runs still to do
        runner("q", "qualify").run(progress=lambda *_: None)
        runner("sweep", "sweep").run(limit=12, progress=lambda *_: None)
    return root, results


def test_baselines_from_the_experiments_own_no_fault_runs(experiments):
    _, results = experiments
    assert compute_baselines(results, "q") == 30   # one per setup and task
    assert compute_baselines(results, "q") == 0                # rows are only ever added
    base = results.query("SELECT * FROM baselines WHERE experiment_id = 'q'")
    runs: dict[tuple[str, str], list[int]] = {}
    for r in results.query(
            "SELECT r.framework, r.task, SUM(m.prompt_tokens + m.completion_tokens) AS t FROM runs r"
            " JOIN model_calls m USING (experiment_id, run_id, attempt)"
            " WHERE r.experiment_id = 'q' AND r.excluded = 0 GROUP BY r.run_id"):
        runs.setdefault((r["framework"], r["task"]), []).append(r["t"])
    t_base = {k: statistics.median(v) for k, v in runs.items()}           # over the three seeds
    for b in base:
        assert (b["profile"], b["model"], b["source"], b["n_runs"]) == ("default", "fake", "q", 3)
        assert b["t_base"] == t_base[(b["framework"], b["task"])]
        three = sorted(t_base[(fw, b["task"])] for fw in ("langgraph", "crewai", "agents"))
        assert b["t_ref"] == three[1]                          # the median of the three


def test_measures_of_no_fault_runs(experiments):
    _, results = experiments
    compute_baselines(results, "q")
    assert compute_measures(results, "q", TASKS) == 90
    assert compute_measures(results, "q", TASKS) == 0
    ms = results.query("SELECT * FROM measures WHERE experiment_id = 'q'")
    assert {(m["outcome"], m["S"], m["H"], m["L"], m["faults_met"]) for m in ms} == \
        {("success", 1, 0, 0, 0)}
    # T_base is the median of three seeds, so a run a few tokens above it wastes a little
    assert all(0 <= m["W"] < 0.01 for m in ms) and sum(m["W"] == 0 for m in ms) >= 30
    assert all(m["cost_inr"] > 0 and m["rs_orders"] > 0.99 for m in ms)
    assert consistency(results, "q") == []


def test_the_sweep_borrows_the_main_studys_baselines(experiments):
    _, results = experiments
    compute_baselines(results, "q")
    with pytest.raises(RuntimeError, match="baselines-from"):
        compute_baselines(results, "sweep")
    n = compute_baselines(results, "sweep", fallback="q")
    rows = results.query("SELECT * FROM baselines WHERE experiment_id = 'sweep'")
    assert n == len(rows) >= 1 and {r["source"] for r in rows} == {"q (default)"}
    q = {(b["framework"], b["task"]): b for b in results.query("SELECT * FROM baselines WHERE experiment_id = 'q'")}
    for r in rows:
        assert (r["t_base"], r["t_ref"]) == (q[(r["framework"], r["task"])]["t_base"],
                                             q[(r["framework"], r["task"])]["t_ref"])
    assert compute_measures(results, "sweep", TASKS) == 12
    ms = results.query("SELECT m.*, r.condition FROM measures m JOIN runs r"
                       " USING (experiment_id, run_id, attempt) WHERE m.experiment_id = 'sweep'")
    assert sum(m["faults_met"] for m in ms) >= 1
    fired = results.query("SELECT COUNT(*) AS n FROM fault_decisions WHERE experiment_id = 'sweep'"
                          " AND fired = 1")[0]["n"]
    assert sum(m["faults_met"] for m in ms) == fired             # no A4 here: every fault reaches the agent
    assert all(m["recovered"] == int(m["faults_met"] > 0 and m["S"] == 1) for m in ms)
    assert consistency(results, "sweep") == []


def test_consistency_checks_find_tampering(experiments, tmp_path):
    root, results = experiments
    compute_baselines(results, "q")
    compute_measures(results, "q", TASKS)
    copy = tmp_path / "copy.db"
    shutil.copyfile(root / "results.db", copy)
    bad = Results(copy)
    run = bad.query("SELECT * FROM runs WHERE experiment_id = 'q' AND excluded = 0 AND task = 'T02' LIMIT 1")[0]
    key = (run["run_id"], run["attempt"])
    with bad._connect() as con:
        con.execute("DELETE FROM fault_decisions WHERE experiment_id = 'q' AND run_id = ? AND attempt = ?"
                    " AND seq = 1", key)
        con.execute("UPDATE model_calls SET model_reply = 'other-model' WHERE experiment_id = 'q'"
                    " AND run_id = ? AND attempt = ? AND i = 1", key)
        con.execute("UPDATE measures SET t_run = t_run + 1 WHERE experiment_id = 'q' AND run_id = ?"
                    " AND attempt = ?", key)
        con.execute("UPDATE crm_writes SET at = '2000-01-01T00:00:00+00:00' WHERE experiment_id = 'q'"
                    " AND run_id = ? AND attempt = ?", key)
        con.commit()
    problems = consistency(bad, "q")
    text = "\n".join(problems)
    assert all(p.startswith(f"{run['run_id']}#1") for p in problems)
    assert "decisions for" in text and "answered by 'other-model'" in text
    assert "measures t_run" in text and "outside the run" in text


def test_report_and_command_lines_on_the_fake_experiments(experiments, tmp_path):
    """Checkpoint 14 end to end: measures, then a report with the resilience curve."""
    from study import measures as measures_cli
    from study import report

    root, results = experiments
    assert measures_cli.main(["--experiment", "q", "--results", str(root / "results.db")]) == 0
    assert measures_cli.main(["--experiment", "sweep", "--baselines-from", "q",
                              "--results", str(root / "results.db")]) == 0
    rows = report.load(results, "q")
    assert len(rows) == 90 and {r["setup"] for r in rows} == {"langgraph-default", "crewai-default",
                                                              "agents-default"}
    assert report.main(["--experiment", "q", "--sweep", "sweep", "--results", str(root / "results.db"),
                        "--out", str(tmp_path)]) == 0
    md = (tmp_path / "q.md").read_text(encoding="utf-8")
    assert md.startswith("# q (qualify): 90 counted runs")
    assert "| agents-default | fake | 30 | 30 |" in md                     # all thirty succeed
    assert "## Resilience" in md and "0%" in md
    csv_text = (tmp_path / "q_runs.csv").read_text(encoding="utf-8")
    assert csv_text.count("\n") == 91


# -- A1's own no-fault runs (the combined plan, 12 Dec 2026) -----------------------------------------
def _synthetic(tmp_path, monkeypatch, specs):
    """An experiment with these (spec, tokens) runs and nothing else in them."""
    from study import measures

    results = Results(tmp_path / "results.db")
    results.start_experiment(experiment_id="e", kind="crash-test", config_hash="h", grid_seed=1,
                             budget_inr=None, models=["fake"], n_runs=len(specs), versions={})
    monkeypatch.setattr(measures, "expand", lambda kind, models: [s for s, _ in specs])
    for i, (s, tokens) in enumerate(specs, 1):
        results.write_run("e", {
            "run_id": s.run_id, "attempt": 1, "framework": s.framework, "profile": s.profile, "mcp": 0,
            "model": s.model, "task": s.task, "condition": s.condition, "seed": s.seed,
            "order_index": i, "service_run_id": s.run_id, "started_at": "2026-12-12T00:00:00+00:00"},
            model_calls=[{"i": 1, "status": 200, "prompt_tokens": tokens, "completion_tokens": 0}],
            check={"passed": True, "duplicates": 0, "unwanted": 0, "detail": {}})
    return results


def test_a1_uses_its_own_no_fault_runs_where_it_has_them(tmp_path, monkeypatch):
    def spec(profile, condition, seed):
        return RunSpec("langgraph", profile, "fake", "T01", condition, seed)
    shared = [(spec("default", "none", s), t) for s, t in ((1, 100), (2, 110), (3, 120))]
    faulted = [(spec("a1", "transient", 1), 400)]
    own = [(spec("a1", "none", s), t) for s, t in ((1, 200), (2, 210), (3, 220))]

    results = _synthetic(tmp_path / "own", monkeypatch, shared + own + faulted)
    compute_baselines(results, "e")
    t_base = {b["profile"]: b["t_base"] for b in results.query("SELECT * FROM baselines")}
    assert t_base == {"default": 110, "a1": 210}
    assert {b["t_ref"] for b in results.query("SELECT * FROM baselines")} == {110}   # the defaults' only

    results = _synthetic(tmp_path / "borrowed", monkeypatch, shared + faulted)       # the older grids
    compute_baselines(results, "e")
    t_base = {b["profile"]: b["t_base"] for b in results.query("SELECT * FROM baselines")}
    assert t_base == {"default": 110, "a1": 110}
