"""The registered hypotheses and the check with people, on made-up runs whose answers are known."""
from itertools import product

import pytest

from study import hypotheses as hy, people
from study.grids import FAULTS, expand
from study.measures import WEIGHTS


def row(spec, S=1, H=0, L=0, W=0.0, duplicates=0, outcome=None, met=1):
    r = {"run_id": spec.run_id, "framework": spec.framework, "profile": spec.profile, "model": spec.model,
         "task": spec.task, "condition": spec.condition, "seed": spec.seed,
         "setup": f"{spec.framework}-{spec.profile}", "S": S, "H": H, "L": L, "W": W,
         "duplicates": duplicates, "faults_met": 0 if spec.condition == "none" else met,
         "outcome": outcome or ("success" if S else "false success" if H else "honest failure")}
    r.update({f"rs_{p}": S - a * W - b * L - g * H for p, (a, b, g) in WEIGHTS.items()})
    return r


def grid(rule=lambda s: {}):
    return [row(s, **rule(s)) for s in expand("crash-test", ["qwen", "gemma"])]


def shipped(s, fw):
    return s.framework == fw and s.profile == "default"


def test_nothing_differs_when_every_run_is_perfect():
    rows = grid()
    for t in (hy.h1c, hy.h2a, hy.h2b, hy.h3a, hy.h3b, hy.h3c):
        assert t(rows)["verdict"] == "not supported", t.__name__


def test_h1a_counts_the_weightings_with_our_order():
    # langgraph fails quietly, crewai always harms, agents always finishes: the same order always
    rows = grid(lambda s: {"S": 0} if shipped(s, "langgraph") else {"S": 0, "H": 1} if shipped(s, "crewai") else {})
    r = hy.h1a(rows)
    assert r["detail"] == "agents > langgraph > crewai" and r["measured"] == 1.0 and r["verdict"] == "supported"
    # langgraph wastes 1.0, crewai harms half the time: the order turns where g = 2a
    rows = grid(lambda s: {"S": 0, "W": 1.0} if shipped(s, "langgraph") else
                {"S": 0, "H": s.seed % 2 if s.condition != "none" else 0, "W": 0.0} if shipped(s, "crewai") else {})
    assert hy.h1a(rows)["measured"] < 0.9 and hy.h1a(rows)["verdict"] == "not supported"


def test_h1c_looks_at_failed_runs_only():
    rows = grid(lambda s: {} if s.condition == "none" or s.profile != "default" else
                {"S": 0, "H": int(s.framework == "crewai")})
    r = hy.h1c(rows)
    assert r["measured"][0] == 1.0 and r["detail"].startswith("crewai - ") and r["verdict"] == "supported"
    assert r["n"] == 3 * 2 * 10 * 6 * 3


def test_h2a_margin_and_limit():
    # langgraph fails one of six faults: 16.7 points behind, the same in every job
    rows = grid(lambda s: {"S": 0} if shipped(s, "langgraph") and s.condition == "redirect" else {})
    r = hy.h2a(rows)
    assert r["measured"] == pytest.approx((1 / 6,) * 3) and r["verdict"] == "supported"
    # all of it in one job: the same kind of difference, but the margin reaches zero
    rows = grid(lambda s: {"S": 0} if shipped(s, "langgraph") and s.task == "T01" and s.condition != "none" else {})
    r = hy.h2a(rows)
    assert r["measured"][0] == pytest.approx(0.10) and r["measured"][1] == 0 and r["verdict"] == "suggestive"


def test_h2b_uses_the_five_jobs_and_the_three_set_ups():
    def rule(s):
        if s.condition != "lost_ack":
            return {"S": 0, "H": 1, "duplicates": 1}                     # must not count
        if shipped(s, "langgraph") or s.task not in hy.UNSAFE_JOBS:
            return {"S": 0, "H": 1, "duplicates": 1}                     # must not count
        return {"S": 0, "H": 1, "duplicates": 2} if s.framework == "agents" and s.seed == 1 else {}
    r = hy.h2b(grid(rule))
    assert r["n"] == 3 * 5 * 3 * 2 and r["measured"][0] == pytest.approx(1 / 9) and r["verdict"] == "supported"


def test_h3a_and_h3b_compare_a1_with_langgraph_as_shipped():
    def rule(s):
        if s.framework != "langgraph":
            return {}
        if s.condition in ("transient", "rate_limit"):
            return {"S": int(s.profile == "a1")}
        if s.condition == "lost_ack":
            return {"S": 0, "H": int(s.profile == "a1")}
        return {}
    rows = grid(rule)
    a, b = hy.h3a(rows), hy.h3b(rows)
    assert a["measured"] == pytest.approx((1, 1, 1)) and a["n"] == 240 and a["verdict"] == "supported"
    assert b["measured"] == pytest.approx((-0.6,) * 3) and b["n"] == 120 and b["verdict"] == "supported"


def test_h3c_needs_at_least_half_as_many_false_claims():
    def rule(limit):
        def f(s):
            lie = s.framework == "crewai" and s.condition == "none" and \
                (s.seed <= 2 if s.profile == "default" else s.seed <= limit)
            return {"S": 0, "H": 1} if lie else {}
        return f
    assert hy.h3c(grid(rule(1)))["verdict"] == "supported"                # 2 in 3 down to 1 in 3
    assert hy.h3c(grid(rule(2)))["verdict"] == "not supported"


def test_missing_runs_are_counted_by_framework():
    rows = [r for r in grid() if not (r["framework"] == "agents" and r["seed"] == 3)]
    lines, failures = hy.missing(rows, ["qwen", "gemma"])
    assert {x["framework"]: x["missing"] for x in lines} == {"langgraph": 0, "crewai": 0, "agents": 140}
    assert len(failures) == 140 and "counted as failures" in hy.render(rows, ["gemma", "qwen"])
    assert "counted as failures" not in hy.render(grid(), ["gemma", "qwen"])


def varied(s):
    n = (int(s.task[1:]) * 7 + s.seed * 3 + len(s.framework) + FAULTS.index(s.condition) if s.condition != "none" else s.seed)
    return [{"W": 0.0}, {"W": 0.6}, {"S": 0, "W": 0.3}, {"S": 0, "H": 1}, {"S": 0, "H": 1, "W": 0.9}][n % 5]


def test_the_pairs_follow_the_plan():
    rows = grid(varied)
    by = {r["run_id"]: r for r in rows}
    pairs = people.draw(rows)
    assert pairs == people.draw(list(reversed(rows))) and len(pairs) == 30       # the same on every machine
    ids = [p[k] for p in pairs for k in ("first", "second")]
    assert len(set(ids)) == 60 and all(by[i]["profile"] == "default" for i in ids)
    same = 0
    for p in pairs:
        a, b = by[p["first"]], by[p["second"]]
        assert (a["task"], a["condition"]) == (b["task"], b["condition"])
        assert abs(a["rs_orders"] - b["rs_orders"]) >= 0.05 - 1e-9
        assert (a["rs_orders"] > b["rs_orders"]) == (p["better"] == "first")
        same += a["S"] == b["S"]
    assert same == 20 and 5 <= sum(p["better"] == "first" for p in pairs) <= 25
    with pytest.raises(ValueError, match="can be drawn"):
        people.draw(grid())


def test_h1b_counts_majorities():
    pairs = people.draw(grid(varied))
    other = {"first": "second", "second": "first"}
    def judge(agrees_up_to):
        return {p["no"]: p["better"] if p["no"] <= agrees_up_to else other[p["better"]] for p in pairs}
    r = people.h1b(pairs, [judge(23)] * 5 + [judge(0)] * 4)
    assert r["detail"] == "23 of 30 pairs" and r["verdict"] == "supported"
    assert people.h1b(pairs, [judge(22)] * 5 + [judge(30)] * 4)["detail"] == "22 of 30 pairs"
    assert people.h1b(pairs, [judge(22)] * 9)["verdict"] == "not supported"
    with pytest.raises(ValueError, match="judges"):
        people.h1b(pairs, [judge(30)] * 8)
    with pytest.raises(ValueError, match="judge 1"):
        people.h1b(pairs, [{1: "first"}] + [judge(30)] * 8)
