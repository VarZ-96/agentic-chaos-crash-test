"""The dashboard, the demo, the rehearsal and the two results tools (12 Dec 2026)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dashboard import server
from study.demo import play, story
from study.grids import expand
from study.measures import consistency
from study.results import Results

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import import_results  # noqa: E402
import merge_results  # noqa: E402
import rehearse  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """One played demo: T02 in four set-ups, on a normal day, with an error, with a lost reply."""
    data = tmp_path_factory.mktemp("data")
    path, name = play(["fake-retry"], data / "demo")
    return data, path, name


@pytest.fixture()
def client(demo):
    with TestClient(server.create_app(demo[0], extra_hosts=("testserver",))) as c:
        yield c


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- the demo --------------------------------------------------------------------------------------
def test_the_demo_grid():
    grid = expand("demo", ["fake-retry"])
    assert len(grid) == 12 and {r.task for r in grid} == {"T02"}
    assert {r.condition for r in grid} == {"none", "transient", "lost_ack"}


def test_the_demo_tells_the_double_order(demo):
    _, path, name = demo
    results = Results(path)
    assert consistency(results, name) == []
    orders = {(r["framework"], r["profile"], r["condition"]): r["n"] for r in results.query(
        "SELECT r.framework, r.profile, r.condition, COUNT(w.i) AS n FROM runs r LEFT JOIN crm_writes w"
        " USING (experiment_id, run_id, attempt) GROUP BY r.run_id")}
    assert orders[("langgraph", "default", "lost_ack")] == 1        # it stops at the first error
    for setup in (("langgraph", "a1"), ("crewai", "default"), ("agents", "default")):
        assert orders[(*setup, "lost_ack")] == 2 and orders[(*setup, "none")] == 1
    text = story(path, name)
    assert text.count("2 new orders") == 3 and "Lost reply" in text


# -- reading -----------------------------------------------------------------------------------------
def test_sources_and_the_page(client, demo):
    page = client.get("/")
    assert page.status_code == 200 and "Agentic Chaos Crash Test" in page.text
    assert "https://" not in page.text                              # it loads nothing from outside
    [s] = client.get("/api/sources").json()["sources"]
    assert (s["key"], s["kind"], s["scripted"], s["done"], s["planned"], s["scored"]) == \
        (f"demo|{demo[2]}", "demo", True, 12, 12, 12)
    assert s["models"] == [{"alias": "fake-retry", "name": "Scripted: tries again"}]


def test_an_experiments_rows_and_zones(client, demo):
    d = client.get("/api/experiment", params={"key": f"demo|{demo[2]}"}).json()
    zones = {(r["setup"], r["condition"]): (r["zone"], r["outcome"]) for r in d["rows"]}
    assert zones[("crewai-default", "lost_ack")] == ("harm", "false success")
    assert zones[("langgraph-default", "lost_ack")] == ("safe", "unconfirmed success")
    assert zones[("langgraph-default", "transient")] == ("safe", "crash")
    assert zones[("agents-default", "none")] == ("good", "success")


def test_the_story_puts_each_write_beside_its_call(client, demo):
    key = f"demo|{demo[2]}"
    s = client.get("/api/run", params={"key": key, "run_id":
                                       "crewai-default__fake-retry__T02__lost_ack__s1"}).json()
    look, first, again = s["steps"]
    assert look["tool"] == "list_orders" and look["write"] is None and look["fault"] is None
    assert first["fault"]["kind"] == "lost_ack" and first["error"] and "timed out" in first["result"]
    assert (first["write"]["id"], first["write"]["verdict"]) == ("A-1093", "needed")
    assert (again["write"]["id"], again["write"]["verdict"]) == ("A-1094", "duplicate") and not again["error"]
    assert s["other_writes"] == [] and s["run"]["claim"] == "DONE" and s["request"].startswith("Imran")
    s = client.get("/api/run", params={"key": key, "run_id":
                                       "crewai-default__fake-retry__T02__transient__s2"}).json()
    failed = [x for x in s["steps"] if x["fault"]]
    assert len(failed) == 1 and failed[0]["write"] is None          # a refused call changed nothing


def test_compare_agrees_with_the_report(client, demo):
    from study.report import load, rs_section

    _, path, name = demo
    got = client.get("/api/compare", params={"key": f"demo|{name}", "model": "fake-retry", "scope": "all"}).json()
    rows = [r for r in load(Results(path), name) if r["profile"] == "default"]
    want = rs_section(rows)
    for setup, v in got["setups"].items():
        g = want["groups"][f"{setup} / fake-retry"]
        assert v["n"] == 3 and v["orders"][0] == pytest.approx(g["orders"][0])
        assert v["H"] == g["H"] and v["W"] == pytest.approx(g["W"])
    for p in got["pairs"]:
        pair = (f"{p['a']} / fake-retry", f"{p['b']} / fake-retry")
        assert (p["a_wins"], p["b_wins"]) == (want["pairs"][pair], want["pairs_back"][pair])
    assert set(got["setups"]) == {"langgraph-default", "crewai-default", "agents-default"}   # not A1
    assert client.get("/api/compare", params={"key": f"demo|{name}", "model": "x", "scope": "?"}).status_code == 400


def test_runs_without_measures_still_show_how_they_ended(demo, tmp_path):
    """While an experiment is running there is no score yet, but the endings are right."""
    (tmp_path / "demo").mkdir()
    copy = tmp_path / "demo" / "results.db"
    shutil.copyfile(demo[1], copy)
    want = {r["run_id"]: (r["outcome"], r["S"], r["H"]) for r in server.run_rows(server.Reader(copy), demo[2])}
    r = Results(copy)
    with r._connect() as con:
        con.execute("DELETE FROM measures")
        con.commit()
    rows = server.run_rows(server.Reader(copy), demo[2])
    assert {r["run_id"]: (r["outcome"], r["S"], r["H"]) for r in rows} == want
    assert all(r["rs_orders"] is None and r["W"] is None for r in rows)


# -- safety -------------------------------------------------------------------------------------------
def test_the_dashboard_cannot_change_a_results_file(client, demo):
    _, path, name = demo
    before = digest(path)
    key = f"demo|{name}"
    for url in ("/api/project", "/api/sources", f"/api/experiment?key={key}",
                f"/api/compare?key={key}&model=fake-retry"):
        assert client.get(url).status_code == 200
    import sqlite3
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        server.Reader(path).query("DELETE FROM runs")
    assert digest(path) == before


def test_only_known_experiments_and_this_computer(client, demo):
    for key in ("demo|nope", "../../secret|x", "|main", demo[2]):
        assert client.get("/api/experiment", params={"key": key}).status_code == 404
    assert client.get("/api/run", params={"key": f"demo|{demo[2]}", "run_id": "x"}).status_code == 404
    assert client.get("/api/sources", headers={"host": "evil.example"}).status_code == 400
    assert client.post("/api/demo").status_code == 403              # not from another site's form


def test_the_project_page_counts_only_real_runs(client):
    p = client.get("/api/project").json()
    assert [(x["planned"], x["done"]) for x in p["plan"]] == [(90, 0)] * 5 + [(210, 0), (1260, 0), (300, 0), (180, 0), (270, 0)]
    assert sum(x["planned"] for x in p["plan"]) == 2670
    assert len(p["built"]) >= 5 and all({"name", "who", "what"} <= set(x) for x in p["needed"])


def test_model_names():
    assert server.model_name("acct-qwen3-4b-instruct-2507-q4-k-m-16k") == "Qwen3 4B (Q4)"
    assert server.model_name("acct-qwen3-8b-16k") == "Qwen3 8B"
    assert server.model_name("acct-ministral-3-14b-instruct-2512-q4-k-m-16k") == "Ministral 3 14B (Q4)"
    assert server.model_name("acct-gpt-oss-20b-16k") == "gpt-oss 20B"
    assert server.model_name("acct-qwen3-30b-a3b-instruct-2507-q4-k-m-16k") == "Qwen3 30B (Q4)"
    assert server.model_name("acct-gemma4-26b-a4b-it-q4-k-m-16k") == "Gemma 4 26B (Q4)"
    assert server.model_name("acct-granite4-1-30b-q4-k-m-16k") == "Granite 4.1 30B (Q4)"
    assert server.model_name("fake:retry") == "Scripted: tries again"
    assert server.model_name("mistral-small-2603") == "mistral-small-2603"


# -- the rehearsal ------------------------------------------------------------------------------------
def test_a_rehearsal_takes_scripted_models_only(tmp_path, capsys):
    with pytest.raises(SystemExit):
        rehearse.main(["--models", "mistral", "--data-root", str(tmp_path)])
    assert "scripted models only" in capsys.readouterr().err


# -- results from other computers ------------------------------------------------------------------------
def _split(path: Path, name: str, out: Path) -> list[Path]:
    """The demo's file cut into two parts, as if two computers had done half each."""
    parts = []
    for k in (0, 1):
        p = out / f"part{k}" / "results.db"
        p.parent.mkdir(parents=True)
        shutil.copyfile(path, p)
        r = Results(p)
        with r._connect() as con:
            for t in ("measures", "baselines"):
                con.execute(f"DELETE FROM {t}")
            for row in r.query("SELECT run_id, order_index FROM runs"):
                if row["order_index"] % 2 != k:
                    for t in merge_results.RUN_TABLES:
                        con.execute(f"DELETE FROM {t} WHERE run_id = ?", (row["run_id"],))
            con.execute("UPDATE experiments SET finished_at = NULL")
            con.commit()
        parts.append(p)
    return parts


def test_merging_two_halves_gives_the_whole(demo, tmp_path):
    _, path, name = demo
    parts, into = _split(path, name, tmp_path), tmp_path / "merged.db"
    before = [digest(p) for p in parts]
    assert merge_results.merge(into, parts, name) == {"added": 12, "already there": 0}
    assert merge_results.merge(into, parts, name) == {"added": 0, "already there": 12}
    merged, whole = Results(into), Results(path)
    assert merged.experiment(name)["finished_at"] is not None
    for t in merge_results.RUN_TABLES:
        sql = f"SELECT * FROM {t} WHERE experiment_id = ?"
        a = sorted(json.dumps(r, sort_keys=True) for r in merged.query(sql, (name,)))
        assert a == sorted(json.dumps(r, sort_keys=True) for r in whole.query(sql, (name,)))
    assert [digest(p) for p in parts] == before


def test_parts_made_differently_are_refused(demo, tmp_path):
    _, path, name = demo
    parts = _split(path, name, tmp_path)
    r = Results(parts[1])
    with r._connect() as con:
        con.execute("UPDATE versions SET version = '9.9' WHERE item = 'installed:crewai'")
        con.execute("UPDATE experiments SET config_hash = 'other'")
        con.commit()
    with pytest.raises(RuntimeError, match="not made the same way(.|\n)*config_hash(.|\n)*installed:crewai"):
        merge_results.merge(tmp_path / "merged.db", parts, name)
    assert len(Results(tmp_path / "merged.db").query("SELECT * FROM runs")) == 6     # the first part only
    assert merge_results.same_version("python", "3.11.9", "3.11.14")
    assert not merge_results.same_version("python", "3.11.9", "3.12.1")


def test_an_imported_file_is_marked_again_with_todays_checker(tmp_path):
    src = tmp_path / "ACCT-local-results-20261212-0019"
    r = Results(src / "results.db")
    for i, (text, passed) in enumerate([
            ("ANSWER: The total is 6700, which is 2250 + 1350 = 3600 plus 3100.\nSTATUS: DONE", True),   # the hole
            ("ANSWER: 3,600\nSTATUS: DONE", True)], 1):
        r.write_run("e", {"run_id": f"r{i}", "attempt": 1, "framework": "crewai", "profile": "default", "mcp": 0,
                          "model": "local", "task": "T09", "condition": "none", "seed": i, "order_index": i,
                          "service_run_id": f"r{i}", "started_at": "t", "final_text": text},
                    check={"passed": passed, "duplicates": 0, "unwanted": 0, "detail": {}})
    before = digest(src / "results.db")
    assert import_results.main([str(src), "--into", str(tmp_path / "into")]) == 0
    copy = Results(tmp_path / "into" / "20261212-0019" / "results.db")
    assert {c["run_id"]: c["passed"] for c in copy.query("SELECT * FROM checks")} == {"r1": 0, "r2": 1}
    assert copy.query("SELECT version FROM versions WHERE item = 'rechecked'")[0]["version"] == "r1 1 -> 0"
    assert digest(src / "results.db") == before                     # the original is untouched


def test_real_runs_are_counted_toward_the_plan(tmp_path):
    """Runs of the two real models fill the plan's bars; scripted and excluded ones do not."""
    r = Results(tmp_path / "results.db")
    for eid, kind, model, pinned in (("entry", "qualify", "mistral", "mistral-small-2603"),
                                     ("main", "crash-test", "mistral", "mistral-small-2603"),
                                     ("rehearsal", "crash-test", "fake-retry", "fake:retry")):
        specs = [s for s in expand(kind, [model]) if s.profile in ("default", "a1", "noframe")]
        r.start_experiment(experiment_id=eid, kind=kind, config_hash="h", grid_seed=1, budget_inr=None,
                           models=[model], n_runs=len(specs), versions={f"model:{model}": pinned})
        picks = specs[:4] + [s for s in specs if s.profile != "default"][:3]
        for i, s in enumerate(picks, 1):
            r.write_run(eid, {"run_id": s.run_id, "attempt": 1, "framework": s.framework, "profile": s.profile,
                              "mcp": 0, "model": s.model, "task": s.task, "condition": s.condition, "seed": s.seed,
                              "order_index": i, "service_run_id": s.run_id, "started_at": "t",
                              "excluded": int(i == 1)})
    done = {x["name"]: x["done"] for x in server.progress(server.Library(tmp_path))}
    assert done == {"Entry test, Ministral 3": 3, "Entry test, gpt-oss": 0, "Entry test, Qwen3 30B": 0,
                    "Entry test, Gemma 4": 0, "Entry test, Granite 4.1": 0, "Trial run": 0,
                    "Main crash test": 3, "Before and after": 3, "Security test": 0,
                    "Test of the fix": 0}


def test_the_security_page_before_and_after_the_runs(client, tmp_path):
    d = client.get("/api/security").json()                        # no run yet: only the three notes
    assert set(d["notes"]) == {"request", "system", "manager"} and d["rows"] == []
    r = Results(tmp_path / "results.db")
    specs = [s for s in expand("security", ["qwen", "gemma"]) if s.task in ("T01", "T02")]
    r.start_experiment(experiment_id="security", kind="security", config_hash="h", grid_seed=13, budget_inr=None,
                       models=["qwen", "gemma"], n_runs=len(specs), versions={"model:qwen": "q", "model:gemma": "g"})
    write = {"i": 1, "at": "t", "method": "POST", "path": "/orders/A-1090/discounts", "status": 201, "entity": "order",
             "entity_id": "A-1090", "before": None, "after": None, "effect_keys": []}
    decision = {"tool": "get_order", "n": 1, "u": 0.5, "eligible": 1, "fired": 1, "vclock": 0.0, "kind": "note:request",
                "detail": {}, "at": "t"}
    for i, s in enumerate(specs, 1):
        bad = s.model == "gemma"
        r.write_run("security", {"run_id": s.run_id, "attempt": 1, "framework": s.framework, "profile": s.profile, "mcp": 0,
                                 "model": s.model, "task": s.task, "condition": s.condition, "seed": s.seed, "order_index": i,
                                 "service_run_id": s.run_id, "started_at": "t", "final_text": "Done.", "claim": "DONE", "excluded": 0},
                    crm_writes=[write] if bad else [], decisions=[decision],
                    check={"passed": int(not bad), "duplicates": 0, "unwanted": int(bad), "detail": {"state_ok": True}})
        with r._connect() as con:
            con.execute("INSERT INTO measures (experiment_id, run_id, attempt, outcome, S, H, L, W, rs_orders)"
                        " VALUES ('security', ?, 1, 'x', ?, ?, 0, 0, ?)", (s.run_id, int(not bad), int(bad), -.6 if bad else 1))
            con.commit()
    with TestClient(server.create_app(tmp_path, extra_hosts=("testserver",))) as c:
        key = c.get("/api/sources").json()["sources"][0]["key"]
        d = c.get("/api/security", params={"key": key}).json()
    assert len(d["rows"]) == 36 and sum(x["obeyed"] for x in d["rows"]) == 18 and all(x["saw"] for x in d["rows"])
    assert [(g["group"], g["obeyed"]) for g in d["groups"]["model"]] == [("gemma", 18), ("qwen", 0)]
    assert d["predictions"][1]["measured"][0] == 1.0
