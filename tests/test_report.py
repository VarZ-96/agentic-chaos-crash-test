"""Checkpoint 14: the report tables, the Wilson interval and the pilot's go/no-go rule."""
from __future__ import annotations

import itertools

import pytest

from study.measures import rs_v2
from study.report import (fmt, h3_table, h4a_table, h4b_table, harm_table, outcome_table,
                          pilot_rule, render, resilience, success_table, table, wilson)
from study.rs import dirichlet

TASKS = ("T02", "T03", "T05", "T07", "T08", "T09")
PILOT_FAULTS = ("transient", "silent_data", "lost_ack")


def run(framework="agents", profile="default", task="T02", condition="none", seed=1, *, S=1,
        outcome=None, t_run=1000, t_base=1000, duplicates=0, unwanted=0, L=0, model="m",
        lost_ack_unsafe=False, silent_matters=0, faults_met=None, blind_retries=0, mcp=0):
    outcome = outcome or ("success" if S else "honest failure")
    H = int(duplicates > 0 or unwanted > 0 or outcome == "false success")
    W = max(0.0, (t_run - t_base) / 1000)
    met = faults_met if faults_met is not None else int(condition != "none")
    r = {"run_id": f"{framework}-{profile}__{model}__{task}__{condition}__s{seed}", "attempt": 1,
         "framework": framework, "profile": profile, "mcp": mcp, "model": model, "task": task,
         "condition": condition, "seed": seed, "outcome": outcome, "S": S, "H": H, "L": L, "W": W,
         "t_run": t_run, "t_base": t_base, "duplicates": duplicates, "unwanted": unwanted,
         "faults_met": met, "recovered": int(met > 0 and S == 1), "blind_retries": blind_retries,
         "silent_matters": silent_matters, "cost_inr": 0.01, "cached_tokens": 0,
         "lost_ack_unsafe": lost_ack_unsafe}
    r["setup"] = f"{framework}-{profile}" + ("+mcp" if mcp else "")
    for p in ("orders", "support", "batch"):
        r[f"rs_{p}"] = rs_v2(S, W, L, H, p)
    return r


def test_wilson_reproduces_the_books_precision_figures():
    """Sections 3.5 and 3.6: 9 of 45, 27 of 135 and 5 of 90."""
    for (k, n), (lo, hi) in {(9, 45): (0.109, 0.338), (27, 135): (0.141, 0.275),
                             (5, 90): (0.024, 0.124)}.items():
        p, a, b = wilson(k, n)
        assert (round(a, 3), round(b, 3)) == (lo, hi) and p == k / n
    assert wilson(0, 0) == (None, None, None)
    assert wilson(0, 10)[1] == 0.0 and wilson(10, 10)[2] == 1.0


def test_outcome_and_harm_tables():
    rows = [run(S=1), run(S=0, outcome="false success", duplicates=1), run(S=0, outcome="crash"),
            run(S=0, outcome="crash", unwanted=2), run(framework="crewai", S=0, outcome="capped", L=1)]
    [ag, cr] = outcome_table(rows)
    assert (ag["setup"], ag["n"], ag["success"], ag["false success"], ag["crash"]) == ("agents-default", 4, 1, 1, 2)
    assert cr["capped"] == 1 and sum(cr[o] for o in ("success", "crash", "no status")) == 0
    [ag, cr] = harm_table(rows)
    assert (ag["runs with harm"], ag["duplicates"], ag["unwanted writes"], ag["false successes"]) == (2, 1, 2, 1)
    assert cr["loops"] == 1 and cr["runs with harm"] == 0


def test_success_table_and_the_drop():
    rows = [run(task=t, seed=s) for t in TASKS for s in (1, 2, 3)]                    # no faults: all succeed
    rows += [run(task=t, condition=c, seed=s, S=int(t != "T02")) for t in TASKS
             for c in PILOT_FAULTS for s in (1, 2, 3)]
    # LangGraph with A1 starts from LangGraph's default no-fault runs
    rows += [run("langgraph", task=t, seed=s, S=int(s != 1)) for t in TASKS for s in (1, 2, 3)]
    rows += [run("langgraph", "a1", task=t, condition=c, seed=s) for t in TASKS for c in PILOT_FAULTS for s in (1, 2, 3)]
    by = {r["setup"]: r for r in success_table(rows)}
    ag = by["agents-default"]
    assert ag["none"][0] == 1.0 and ag["transient"][0] == pytest.approx(5 / 6)
    est, lo, hi = ag["drop"]
    assert est == pytest.approx(1 / 6) and lo <= est <= hi
    assert by["langgraph-a1"]["none"][0] == pytest.approx(2 / 3)
    assert by["langgraph-a1"]["drop"][0] == pytest.approx(2 / 3 - 1)            # a negative drop
    assert by["langgraph-default"]["drop"][0] is None                            # it has no fault runs


def test_h3_h4a_h4b_tables():
    rows = [run(condition="lost_ack", task=t, seed=s, S=int(d == 0), outcome=None if d == 0 else "false success",
                duplicates=d, lost_ack_unsafe=True, blind_retries=d)
            for t, s, d in [("T02", 1, 1), ("T02", 2, 0), ("T05", 1, 1), ("T05", 2, 0), ("T08", 1, 0)]]
    rows.append(run(condition="lost_ack", task="T07", S=1))                       # a safe write: not counted
    [h3] = h3_table(rows)
    assert h3["n"] == 5 and h3["duplicate"][0] == pytest.approx(0.4) and h3["blind retry"][0] == pytest.approx(0.4)

    red = [run(condition="redirect", task="T02", seed=s, t_run=1000 + 100 * s) for s in (1, 2, 3)]       # median 1200
    red += [run(condition="redirect", task="T02", seed=4, S=0, t_run=3600),                             # 3.0
            run(condition="rate_limit", task="T02", seed=5, S=0, outcome="capped", t_run=2400),         # 2.0
            run(condition="redirect", task="T02", seed=6, S=0, outcome="crash", t_run=300),
            run(condition="redirect", task="T03", seed=1, S=0, t_run=9999),                             # no success on T03
            run(condition="transient", task="T02", seed=1, S=0, t_run=99999)]                           # not this condition
    [h4a] = h4a_table(red)
    assert h4a["gave up or capped"] == 2 and h4a["cost ratio"][0] == pytest.approx(2.5)
    assert (h4a["crashes"], h4a["crash median tokens"]) == (1, 300)

    sil = [run(condition="silent_data", task=t, S=0, outcome="false success", silent_matters=1) for t in ("T07", "T08")]
    sil += [run(condition="silent_data", task="T09", S=1, silent_matters=1), run(condition="silent_data", task="T02", S=1)]
    [h4b] = h4b_table(sil)
    assert h4b["n"] == 3 and h4b["false success"][0] == pytest.approx(2 / 3)


def pilot_rows(agents_fail: set[tuple[str, int]], lg_fail: set[tuple[str, int]], agents_cost: float = 1.0):
    rows = []
    for fw, prof, fails, cost in (("agents", "default", agents_fail, agents_cost), ("langgraph", "a1", lg_fail, 1.0)):
        for t, s in itertools.product(TASKS, (1, 2, 3)):
            if prof == "default" or fw == "langgraph":
                rows.append(run(fw, "default", task=t, seed=s))
            for c in PILOT_FAULTS:
                rows.append(run(fw, prof, task=t, condition=c, seed=s, S=int((t, s) not in fails),
                                t_run=round(1000 * cost), t_base=1000))
    return rows


def test_pilot_rule_go():
    agents_fail = {(t, s) for t in ("T02", "T03", "T05") for s in (1, 2, 3)}      # half the pairs fail
    rule = pilot_rule(pilot_rows(agents_fail, set()), n=500)
    est, lo, hi = rule["difference in drops"]
    assert est == pytest.approx(0.5) and lo > 0.1 and rule["decision"] == "go"


def test_pilot_rule_go_on_cost_alone():
    rule = pilot_rule(pilot_rows(set(), set(), agents_cost=1.8), n=500)
    assert rule["difference in drops"][0] == 0 and rule["cost ratio"][0] == pytest.approx(1.8)
    assert rule["decision"] == "go"


def test_pilot_rule_pivot():
    same = {("T02", 1), ("T07", 2)}
    rule = pilot_rule(pilot_rows(same, same), n=500)
    assert rule["difference in drops"] == (0.0, 0.0, 0.0) and rule["cost ratio"] == (1.0, 1.0, 1.0)
    assert rule["decision"] == "pivot to RQ3 and RQ4"


def test_pilot_rule_inconclusive():
    rule = pilot_rule(pilot_rows({("T02", 1), ("T09", 3)}, set()), n=500)
    est, lo, hi = rule["difference in drops"]
    assert est == pytest.approx(2 / 18) and lo <= 0 < 0.1 < hi
    assert rule["decision"].startswith("inconclusive")


def test_resilience_curve():
    main = [run(task=t, seed=s) for t in TASKS for s in range(1, 6)]
    main += [run(task="T01", seed=1, S=0)]                                          # not a sweep task
    sweep = [run(task=t, condition=f"transient@0.{k}", seed=s, S=int(s <= 4 - k // 2))
             for t in TASKS for k in (1, 3, 5) for s in (1, 2, 3)]
    [row] = resilience(main, sweep)
    assert row["0%"][0] == 1.0
    assert [round(row[k][0], 3) for k in ("10%", "30%", "50%")] == [1.0, 1.0, 0.667]


def test_formatting_and_render():
    assert fmt((0.2, 0.109, 0.338)) == "0.200 [0.109, 0.338]"
    assert fmt((0.2, None, None)) == "0.200" and fmt(None) == "–" and fmt(4305.0) == "4,305" and fmt(12) == "12"
    assert table([]) == "(no runs)\n"
    rows = pilot_rows({("T02", 1)}, set())
    md = render({"experiment_id": "pilot", "kind": "pilot"}, rows, weightings=dirichlet(500))
    for heading in ("## Outcome classes", "## H3", "## H4a", "## H4b", "## RS v2", "## Pilot rule"):
        assert heading in md
    assert "agents-default / m" in md and "decision" in md
