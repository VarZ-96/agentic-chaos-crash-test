"""Checkpoint 13: RS v2 summaries and the robustness check (companion book Sections 5.3-5.6)."""
from __future__ import annotations

import random

import pytest

from study.measures import WEIGHTS, rs_v2, waste
from study.rs import Means, cluster_bootstrap, dirichlet, mean_rs, means, share_beats, summary

# The companion book's four runs (Section 5.4): baseline 4,000 tokens, reference 4,000.
BOOK = {"A": (1, 5000, 0, 0), "B": (0, 6000, 0, 0), "D": (0, 4800, 0, 1), "C": (0, 20000, 1, 1)}


def book_means(name: str) -> Means:
    S, t, L, H = BOOK[name]
    return Means(S, waste(t, 4000, 4000), L, H, 1)


def test_the_four_runs_under_the_three_profiles():
    """Companion book Section 5.5, table of profiles."""
    expected = {"orders": [0.95, -0.10, -0.64, -1.00], "support": [0.90, -0.20, -0.38, -1.00],
                "batch": [0.85, -0.30, -0.22, -1.00]}
    for p, values in expected.items():
        got = [round(book_means(r).rs(*WEIGHTS[p]), 2) for r in "ABDC"]
        assert got == values, p


def test_robustness_shares_of_the_book():
    """Section 5.6: A beats B and D beats C under every weighting; B beats D under 76.7% of
    the 10,000 sampled weightings (exactly 10/13 = 76.9%, because B wins when g > 0.3a)."""
    ws = dirichlet()
    assert len(ws) == 10_000 and all(abs(sum(w) - 1) < 1e-12 and min(w) >= 0 for w in ws)
    assert share_beats(book_means("A"), book_means("B"), ws) == 1.0
    assert share_beats(book_means("D"), book_means("C"), ws) == 1.0
    assert round(share_beats(book_means("B"), book_means("D"), ws), 3) == 0.767
    exact = sum(g > 0.3 * a for a, _, g in ws) / len(ws)
    assert share_beats(book_means("B"), book_means("D"), ws) == exact
    assert abs(exact - 10 / 13) < 0.01                    # sampling error around the exact share


def test_the_draw_is_uniform_over_the_simplex():
    ws = dirichlet()
    for k in range(3):                                    # each weight averages 1/3
        assert abs(sum(w[k] for w in ws) / len(ws) - 1 / 3) < 0.01
    assert sum(w[2] > 0.5 for w in ws) / len(ws) == pytest.approx(0.25, abs=0.015)   # (1-x)^2 at x=.5
    assert dirichlet(10, seed=1) == dirichlet(10, seed=1) != dirichlet(10, seed=2)


def test_a_success_never_scores_below_a_failure():
    """Companion book Section 5.3: whatever the weights, a success scores >= 0 >= a failure."""
    rng = random.Random(5)
    for a, b, g in dirichlet(2000, seed=3):
        w, L = rng.random(), rng.randint(0, 1)
        assert rs_v2(1, w, L, 0, "orders") >= 0 and Means(1, w, L, 0, 1).rs(a, b, g) >= -1e-12
        assert Means(0, rng.random(), rng.randint(0, 1), rng.randint(0, 1), 1).rs(a, b, g) <= 0


def test_ties_count_for_neither_side():
    x = Means(0.5, 0.2, 0.0, 0.1, 10)
    assert share_beats(x, x) == 0.0
    y = Means(0.4, 0.2, 0.0, 0.1, 10)
    assert share_beats(x, y) == 1.0 and share_beats(y, x) == 0.0


def rows_for(task_effects: dict[str, float], n_per_task: int = 6, seed: int = 1):
    rng = random.Random(seed)
    rows = []
    for task, p in task_effects.items():
        for _ in range(n_per_task):
            S = int(rng.random() < p)
            H = 0 if S else int(rng.random() < 0.3)
            W = round(rng.random() * 0.5, 3)
            r = {"task": task, "S": S, "W": W, "L": 0, "H": H}
            for prof in WEIGHTS:
                r[f"rs_{prof}"] = rs_v2(S, W, 0, H, prof)
            rows.append(r)
    return rows


def test_task_bootstrap_interval():
    rows = rows_for({f"T{i:02d}": 0.2 + 0.07 * i for i in range(1, 11)})
    est, lo, hi = cluster_bootstrap(rows, mean_rs("orders"))
    assert lo < est < hi and est == pytest.approx(sum(r["rs_orders"] for r in rows) / len(rows))
    assert cluster_bootstrap(rows, mean_rs("orders")) == (est, lo, hi)       # fixed seed
    assert cluster_bootstrap(rows[:6], mean_rs("orders"))[1:] == (None, None)   # one task: no interval
    # resampling whole tasks gives a wider interval than resampling runs when tasks differ
    _, rlo, rhi = cluster_bootstrap(rows, mean_rs("orders"), cluster=lambda r: id(r))
    assert hi - lo > rhi - rlo


def test_summary_of_two_groups():
    good = [{**r, "framework": "x"} for r in rows_for({f"T{i:02d}": 0.9 for i in range(1, 7)}, seed=2)]
    bad = [{**r, "framework": "y"} for r in rows_for({f"T{i:02d}": 0.2 for i in range(1, 7)}, seed=3)]
    s = summary(good + bad, key=lambda r: r["framework"], weightings=dirichlet(2000))
    assert set(s["groups"]) == {"x", "y"} and s["groups"]["x"]["n"] == 36
    est, lo, hi = s["groups"]["x"]["orders"]
    assert lo <= est <= hi and est > s["groups"]["y"]["orders"][0]
    assert s["pairs"][("x", "y")] > 0.95 and s["pairs_back"][("x", "y")] < 0.05
    assert s["pairs"][("x", "y")] + s["pairs_back"][("x", "y")] <= 1


def test_means_refuses_runs_without_waste():
    with pytest.raises(ValueError, match="baselines"):
        means([{"S": 1, "W": None, "L": 0, "H": 0}])
    with pytest.raises(ValueError):
        means([])
