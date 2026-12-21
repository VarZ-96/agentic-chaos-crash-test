"""Checkpoint 11: grids, the run ID, results.db and the runner (book Sections 3.7, 7.2, 7.5)."""
from __future__ import annotations

import json
from collections import Counter

import httpx
import pytest

from study.grids import (KINDS, RUN_ID, RunSpec, check_ids, expand, run_id_pattern, shuffled)
from study.results import TABLES, Results
from study.runner import Runner, Services, mcp_tool_calls, service_run_id
from study.services import Stack

TEST_IDS = run_id_pattern(("fake", "fake-cycle", "fake-down"))


# -- grids: the sizes of Section 3.7 ----------------------------------------------------------------
def test_grid_sizes_match_the_book():
    three = ["local", "oa-small", "haiku"]
    sizes = {"qualify": len(expand("qualify", three)), "pilot": len(expand("pilot", ["oa-small"])),
             "main": len(expand("main", three)), "ablation": len(expand("ablation", ["oa-small"])),
             "sweep": len(expand("sweep", ["oa-small"])), "mcp": len(expand("mcp", ["oa-small"]))}
    assert sizes == {"qualify": 270, "pilot": 198, "main": 2610, "ablation": 792, "sweep": 162,
                     "mcp": 144}
    assert sum(sizes.values()) == 4176          # src/calc/ch3_power.py, with 3 qualify seeds
    assert len(expand("pilot-extra", ["oa-small"])) == 198


def test_the_wording_check_and_requalify_grids():
    w = expand("wording", ["local"])
    assert len(w) == 9 and {r.framework for r in w} == {"crewai"}
    assert {r.task for r in w} == {"T05", "T07", "T09"} and {r.seed for r in w} == {1, 2, 3}
    rq = expand("requalify", ["local"])
    assert len(rq) == 90 and {r.seed for r in rq} == {4, 5, 6}
    assert not {r.run_id for r in rq} & {r.run_id for r in expand("qualify", ["local"])}
    with pytest.raises(ValueError, match="one model"):
        expand("wording", ["local", "haiku"])


def test_the_combined_plans_grids():
    """The 1,950 runs of 12 Dec 2026: entry test 180, trial 210, crash test 1,560; or 1,080
    with one model."""
    two = ["mistral", "gpt-oss"]
    trial, main = expand("trial", two[:1]), expand("crash-test", two)
    assert (len(expand("qualify", two)), len(trial), len(main)) == (180, 210, 1560)
    assert 90 + 210 + len(expand("crash-test", two[:1])) == 1080
    by = Counter((r.framework, r.profile) for r in main)
    assert by == {("langgraph", "default"): 420, ("crewai", "default"): 420, ("agents", "default"): 420,
                  ("langgraph", "a1"): 240, ("crewai", "noframe"): 60}
    a1 = {r.condition for r in main if r.profile == "a1"}
    assert a1 == {"none", "transient", "rate_limit", "lost_ack"}        # its own no-fault runs
    assert {r.condition for r in main if r.profile == "noframe"} == {"none"}
    cells = {(r.framework, r.task, r.condition) for r in trial}
    assert len(cells) == 210 and not {r.run_id for r in trial} & {r.run_id for r in main}
    with pytest.raises(ValueError, match="one model"):
        expand("trial", two)


def test_the_noframe_profile_refuses_a_second_wording(monkeypatch, tmp_path):
    monkeypatch.setenv("ACCT_CREWAI_WORDING", "restate")
    with Services("http://x", "http://x/v1", "http://x", tmp_path, {}) as services, \
            pytest.raises(RuntimeError, match="ACCT_CREWAI_WORDING"):
        Runner(results=Results(tmp_path / "r.db"), services=services, experiment_id="e",
               kind="crash-test", models=["mistral"], grid_seed=1)


def test_the_crewai_wording_is_part_of_the_settings(monkeypatch):
    from study.results import config_hash, versions

    monkeypatch.delenv("ACCT_CREWAI_WORDING", raising=False)
    base = config_hash()
    assert versions({}, [])["crewai:wording"] == "default"
    monkeypatch.setenv("ACCT_CREWAI_WORDING", "default")
    assert config_hash() == base                   # the study's own runs keep their hash
    monkeypatch.setenv("ACCT_CREWAI_WORDING", "restate")
    assert config_hash() != base                   # so a resume cannot mix two wordings
    assert versions({}, [])["crewai:wording"] == "restate"


def test_ablation_parts():
    by = Counter((r.profile, r.condition == "none") for r in expand("ablation", ["oa-small"]))
    assert by[("a2", False)] == 72 and by[("a3", False)] == 54 and by[("a4", False)] == 108
    assert by[("a5", False)] == 54 and by[("hardened", False)] == 324
    assert by[("a5", True)] + by[("hardened", True)] == 180


@pytest.mark.parametrize("kind", KINDS)
def test_every_grid_passes_the_run_id_check(kind):
    models = ["local", "oa-small", "haiku"] if kind in ("qualify", "main") else ["haiku"]
    if kind == "crash-test":
        models = ["mistral", "gpt-oss"]
    check_ids(expand(kind, models))


def test_run_id_check_refuses_unknown_values():
    assert RUN_ID.match("agents-default__haiku__T02__lost_ack__s1")
    assert RUN_ID.match("langgraph-default+mcp__oa-small__T10__transient@0.3__s3")
    for bad in ("agents-default__gpt4__T02__none__s1", "agents-default__haiku__T11__none__s1",
                "agents-a6__haiku__T02__none__s1", "agents-default__haiku__T02__none__s1~2",
                "agents-default__fake__T02__none__s1"):
        assert not RUN_ID.match(bad), bad
    with pytest.raises(ValueError, match="run IDs fail"):
        check_ids([RunSpec("agents", "default", "fake", "T01", "none", 1)])


def test_shuffle_is_fixed_by_the_grid_seed():
    runs = expand("pilot", ["oa-small"])
    a, b = shuffled(runs, 7), shuffled(list(reversed(runs)), 7)
    assert [r.run_id for r in a] == [r.run_id for r in b]
    assert [r.run_id for r in shuffled(runs, 8)] != [r.run_id for r in a]


def test_one_model_kinds_refuse_several_models():
    with pytest.raises(ValueError, match="one model"):
        expand("pilot", ["oa-small", "haiku"])


# -- results.db -----------------------------------------------------------------------------------
def test_results_has_the_ten_tables(tmp_path):
    r = Results(tmp_path / "results.db")
    names = {row["name"] for row in r.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert set(TABLES) <= names and len(TABLES) == 10


def test_a_failed_write_leaves_nothing(tmp_path):
    r = Results(tmp_path / "results.db")
    run = {"run_id": "x", "attempt": 1, "framework": "agents", "profile": "default", "mcp": 0,
           "model": "fake", "task": "T01", "condition": "none", "seed": 1, "order_index": 1,
           "service_run_id": "x", "started_at": "t"}
    with pytest.raises(KeyError):
        r.write_run("e", run, tool_calls=[{"i": 1}])        # a broken row, after the runs row
    assert r.query("SELECT * FROM runs") == []


def test_mcp_tool_calls_from_the_proxys_replies():
    ok = json.dumps({"jsonrpc": "2.0", "id": 3, "result": {
        "content": [{"type": "text", "text": '{"order_id":"A-1001"}'}], "isError": False}})
    err = json.dumps({"jsonrpc": "2.0", "id": 4, "result": {
        "content": [{"type": "text", "text": "Error executing tool get_order: ..."}], "isError": True}})
    rows = mcp_tool_calls([
        {"tool": "get_order", "args": {"order_id": "A-1001"}, "status": 200, "body": ok},
        {"tool": "get_order", "args": {"order_id": "A-9"}, "status": 200, "body": err},
        {"tool": "list_orders", "args": {"customer_id": 17, "status": None}, "status": 503,
         "body": '{"error":"Service Unavailable"}'}])
    assert [(r["result"], r["is_error"]) for r in rows] == [
        ('{"order_id":"A-1001"}', False), ("Error executing tool get_order: ...", True),
        ('{"error":"Service Unavailable"}', True)]
    assert rows[2]["args"] == '{"customer_id":17}' and rows[2]["source"] == "proxy"


def test_budget_needs_prices(tmp_path):
    with Services("http://x", "http://x/v1", "http://x", tmp_path,
                  {"haiku": {"model": "claude-haiku-5-5", "price_usd_per_million":
                             {"input": 0.1, "output": 0.5}}, "usd_inr": None}) as services:
        runner = Runner(results=Results(tmp_path / "r.db"), services=services, experiment_id="e",
                        kind="pilot", models=["haiku"], grid_seed=1, budget_inr=100)
        with pytest.raises(RuntimeError, match="no price for"):
            runner.start()


# -- the runner, against the fake model ----------------------------------------------------------
@pytest.fixture()
def fresh(tmp_path):
    """Each experiment has its own data folder and services (Section 7.1)."""
    with Stack(tmp_path / "data" / "exp") as stack:
        stack.clients = []
        yield stack, Results(tmp_path / "data" / "results.db")
        for c in stack.clients:
            c.__exit__()


def make_runner(stack, results, *, kind="qualify", models=("fake",), **kw) -> Runner:
    services = Services.of(stack)
    stack.clients.append(services)
    return Runner(results=results, services=services, experiment_id="exp", kind=kind,
                  models=list(models), grid_seed=7, run_id_pattern=TEST_IDS, **kw)


def rows(results, table, **where):
    sql = f"SELECT * FROM {table}" + (" WHERE " + " AND ".join(f"{k} = ?" for k in where) if where else "")
    return results.query(sql, tuple(where.values()))


def test_qualify_grid_runs_resumes_and_finishes(fresh):
    stack, results = fresh
    runner = make_runner(stack, results)
    out = runner.run(limit=6, progress=lambda *_: None)
    assert out == Counter(finished=6)
    done = rows(results, "runs")
    assert len(done) == 6 and {r["order_index"] for r in done} == set(range(1, 7))
    assert all(r["claim"] == "DONE" and r["excluded"] == 0 for r in done)
    assert all(c["passed"] == 1 for c in rows(results, "checks"))
    assert rows(results, "experiments")[0]["finished_at"] is None

    # resume: a new runner skips the six and does the other 84, in the same order
    out = make_runner(stack, results).run(progress=lambda *_: None)
    assert sum(out.values()) == 84
    assert len(rows(results, "runs")) == 90 and len(rows(results, "checks")) == 90
    assert rows(results, "experiments")[0]["finished_at"] is not None
    assert make_runner(stack, results).pending() == []

    # every per-run table has rows, all keyed to complete runs
    one = done[0]
    key = dict(experiment_id="exp", run_id=one["run_id"], attempt=1)
    assert len(rows(results, "model_calls", **key)) == one["steps"] >= 2
    assert len(rows(results, "tool_calls", **key)) == one["steps"] - 1
    assert len(rows(results, "fault_decisions", **key)) == one["steps"] - 1
    versions = {v["item"]: v["version"] for v in rows(results, "versions")}
    assert versions["installed:crewai"] == "1.15.51" and versions["model:fake"] == "fake"


def test_resume_refused_if_the_settings_changed(fresh, monkeypatch):
    stack, results = fresh
    make_runner(stack, results).run(limit=1, progress=lambda *_: None)
    monkeypatch.setattr("study.runner.config_hash", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="config_hash"):
        make_runner(stack, results).run(progress=lambda *_: None)


def test_a_half_run_is_excluded_and_redone_as_attempt_2(fresh):
    stack, results = fresh
    runner = make_runner(stack, results)
    runner.start()
    first = runner.grid[0]
    runner.services.create(first.run_id, first.task, first.condition, first.seed)  # then "stopped"
    todo = runner.pending()
    assert todo[0][1] == first and todo[0][2] == 2
    runner.run(limit=1, progress=lambda *_: None)
    attempts = rows(results, "runs", run_id=first.run_id)
    assert [(a["attempt"], a["excluded"], a["reason"]) for a in attempts] == [
        (1, 1, "runner stopped"), (2, 0, None)]
    assert attempts[1]["service_run_id"] == first.run_id + "~2"
    assert rows(results, "checks", run_id=first.run_id)[0]["attempt"] == 2


def test_a_provider_error_is_repeated_once(fresh):
    stack, results = fresh
    runner = make_runner(stack, results, models=("fake-down",))
    out = runner.run(limit=1, progress=lambda *_: None)
    assert out == Counter(excluded=1)
    attempts = rows(results, "runs")
    assert [(a["attempt"], a["ending"], a["excluded"]) for a in attempts] == [
        (1, "provider_error", 1), (2, "provider_error", 1)]
    assert runner.pending()[0][1].run_id != attempts[0]["run_id"]   # done: not tried a third time


@pytest.mark.parametrize("kind,limit", [("qualify", 0.3), ("mcp", 0.8)])  # MCP setup takes ~0.5 s
def test_the_time_limit_caps_the_run_and_it_is_still_collected(fresh, kind, limit):
    stack, results = fresh
    services = Services.of(stack)
    stack.clients.append(services)
    # The limit has to fall after the first model call and tool call, and before the model
    # proxy's cap of 40 calls. LangGraph has no step limit of its own below that cap (the Agents
    # SDK's 10 turns could end first), so with fake:cycle it is still going. A busy machine, or a
    # fresh environment, can take longer over the first call (double the limit) or finish all 40
    # calls before the timer on a fast runner (halve the limit), up to three retries.
    for attempt in range(1, 5):
        eid = f"exp{attempt}"
        runner = Runner(results=results, services=services, experiment_id=eid, kind=kind,
                        models=["fake-cycle"], grid_seed=7, run_id_pattern=TEST_IDS,
                        time_limit_s=limit)
        runner.start()
        idx, spec = next((i, s) for i, s in enumerate(runner.grid, 1)
                         if s.framework == "langgraph" and s.condition == "none")
        o = runner.execute(idx, spec, attempt)
        [run] = rows(results, "runs", experiment_id=eid)
        calls = rows(results, "model_calls", experiment_id=eid)
        hit_cap = bool(calls and calls[-1]["error"] == "cap")
        if (run["steps"] and rows(results, "tool_calls", experiment_id=eid) and not hit_cap) or attempt == 4:
            break
        limit = limit / 2 if hit_cap else limit * 2
    assert (o.status, o.ending) == ("done", "capped")
    assert run["error"] == f"runner time limit of {limit:g} s" and run["excluded"] == 0
    calls = rows(results, "model_calls", experiment_id=eid)
    assert calls[-1]["error"] == "closed" and calls[-1]["status"] == 400
    assert run["steps"] == len(calls) - 1 >= 1
    tools = rows(results, "tool_calls", experiment_id=eid)
    assert len(tools) == len(rows(results, "fault_decisions", experiment_id=eid)) >= 1
    if kind == "mcp":
        assert {t["source"] for t in tools} == {"proxy"}
    # the run is forgotten at the chaos proxy: a late tool call cannot reach the CRM
    sid = service_run_id(spec.run_id, attempt)
    assert httpx.get(f"{stack.proxy_url}/chaos/runs/{sid}").status_code == 404


def test_budget_guard_stops_new_runs(fresh):
    stack, results = fresh
    runner = make_runner(stack, results, budget_inr=1e-9)
    out = runner.run(limit=3, progress=lambda *_: None)
    assert out == Counter(finished=1, skipped=2)
    assert rows(results, "experiments")[0]["finished_at"] is None


def test_mcp_runs_record_tool_calls_from_the_proxy(fresh):
    stack, results = fresh
    runner = make_runner(stack, results, kind="mcp")
    runner.run(limit=3, progress=lambda *_: None)
    done = rows(results, "runs")
    assert len(done) == 3 and all(r["mcp"] == 1 for r in done)
    for r in done:
        calls = rows(results, "tool_calls", run_id=r["run_id"])
        decisions = rows(results, "fault_decisions", run_id=r["run_id"])
        assert len(calls) == len(decisions) >= 1 and {c["source"] for c in calls} == {"proxy"}


def test_service_run_ids():
    assert service_run_id("agents-default__haiku__T02__lost_ack__s1", 1) == \
        "agents-default__haiku__T02__lost_ack__s1"
    assert service_run_id("agents-default__haiku__T02__lost_ack__s1", 2).endswith("~2")


def test_a_kit_without_git_is_named_by_its_manifest(tmp_path):
    import hashlib

    from study.results import kit_identity

    code, old_yaml = b"x = 1\n", b"local: {model: null}\n"
    (tmp_path / "a.py").write_bytes(code)
    (tmp_path / "models.yaml").write_bytes(b"local: {model: acct-qwen}\n")   # set-model changed it
    sha = {name: hashlib.sha256(b).hexdigest() for name, b in (("a.py", code), ("models.yaml", old_yaml))}
    (tmp_path / "MANIFEST.txt").write_text(
        "ACCT local kit, built 2026-12-11 15:32\nbranch research-build, HEAD " + "a" * 40 + "\n\n"
        "sha256  file\n" + "".join(f"{h}  {n}\n" for n, h in sha.items()), encoding="utf-8")
    ids = kit_identity(tmp_path)
    assert ids["git:commit"] == "kit built from " + "a" * 40
    assert ids["kit:files_changed"] == "models.yaml" and len(ids["kit:manifest_sha256"]) == 64
    assert kit_identity(tmp_path / "elsewhere") == {"git:commit": "unknown"}


def test_one_models_part_of_the_grid(fresh):
    """Each model may run on a computer of its own; the parts are merged afterwards."""
    stack, results = fresh
    runner = make_runner(stack, results, models=("fake", "fake-cycle"))
    runner.run(limit=3, progress=lambda *_: None, only_model="fake")
    done = rows(results, "runs")
    assert len(done) == 3 and {r["model"] for r in done} == {"fake"}
    assert rows(results, "experiments")[0]["n_runs"] == 180 and len(runner.pending()) == 177
    with pytest.raises(ValueError, match="not one of"):
        runner.run(only_model="haiku")
    runner.run(limit=2, progress=lambda *_: None, only_model="fake-cycle", only_seeds=[2])
    assert [(r["model"], r["seed"]) for r in rows(results, "runs")][3:] == [("fake-cycle", 2)] * 2
    with pytest.raises(ValueError, match="the grid has"):
        runner.run(only_seeds=[2, 9])


def test_no_run_starts_after_the_session_is_over(fresh):
    """A borrowed computer is there for some hours only: the rest stays to do, nothing is spoiled."""
    stack, results = fresh
    runner, said = make_runner(stack, results), []
    assert runner.run(progress=said.append, stop_after_s=0) == {"skipped": 90}
    assert len(said) == 1 and len(runner.pending()) == 90 and not rows(results, "runs")
    assert runner.run(limit=2, progress=said.append, stop_after_s=600) == {"finished": 2}
    runner.run(limit=1, progress=said.append)                 # and without a limit, as before
    assert len(rows(results, "runs")) == 3
