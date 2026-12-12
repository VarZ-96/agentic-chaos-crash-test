"""RS v2 summaries and the robustness check (book Section 7.4; companion book 5.3-5.6;
checkpoint 13).

    RS v2 = S - a*W - b*L - g*H,   a + b + g = 1,   a, b, g >= 0

Each run's RS v2 under the three fixed profiles is in its measures row. This module summarises
them (averages with intervals from a bootstrap that resamples whole tasks, Section 3.7) and
asks whether a comparison depends on the weights: it draws 10,000 weightings evenly over every
(a, b, g) with a + b + g = 1 (Dirichlet(1, 1, 1)) and reports the share under which one group
beats another. RS v2 is linear in the weights, so a group's average under any weighting is
S - a*W - b*L - g*H of its average S, W, L and H; no run needs rescoring.
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from study.measures import WEIGHTS

N_WEIGHTINGS = 10_000
WEIGHT_SEED = 7            # the companion book's Figure 5.2 uses the same draw


def dirichlet(n: int = N_WEIGHTINGS, seed: int = WEIGHT_SEED) -> list[tuple[float, float, float]]:
    """n weightings (a, b, g), uniform over the simplex: three Gamma(1) draws, normalised."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        x = [rng.gammavariate(1, 1) for _ in range(3)]
        s = sum(x)
        out.append((x[0] / s, x[1] / s, x[2] / s))
    return out


@dataclass(frozen=True)
class Means:
    """A group's average S, W, L and H, and how many runs it has."""

    S: float
    W: float
    L: float
    H: float
    n: int

    def rs(self, a: float, b: float, g: float) -> float:
        return self.S - a * self.W - b * self.L - g * self.H


def means(rows: Sequence[dict[str, Any]]) -> Means:
    """Runs without a W (no baseline) cannot be scored and must not be passed here."""
    if not rows:
        raise ValueError("no runs in the group")
    if any(r["W"] is None for r in rows):
        raise ValueError("a run without W: compute the baselines and measures first")
    n = len(rows)
    return Means(*(sum(r[k] for r in rows) / n for k in ("S", "W", "L", "H")), n)


def share_beats(a: Means, b: Means, weightings: Iterable[tuple[float, float, float]] | None = None
                ) -> float:
    """The share of weightings under which group a's average RS v2 is above group b's."""
    ws = list(weightings) if weightings is not None else dirichlet()
    dS, dW, dL, dH = a.S - b.S, a.W - b.W, a.L - b.L, a.H - b.H
    return sum(dS - x * dW - y * dL - z * dH > 0 for x, y, z in ws) / len(ws)


# -- intervals: resample whole tasks ------------------------------------------------------------------
def cluster_bootstrap(rows: Sequence[dict[str, Any]], stat: Callable[[list[dict[str, Any]]], float | None],
                      cluster: Callable[[dict[str, Any]], Any] = lambda r: r["task"],
                      n: int = 2000, level: float = 0.95, seed: int = 11
                      ) -> tuple[float | None, float | None, float | None]:
    """(estimate, low, high): a percentile interval from resampling whole clusters (tasks by
    default) with replacement. Resamples where the statistic is undefined are skipped."""
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[cluster(r)].append(r)
    keys = sorted(groups, key=repr)
    est = stat(list(rows))
    if est is None or len(keys) < 2:
        return est, None, None
    rng = random.Random(seed)
    draws = []
    for _ in range(n):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in groups[k]]
        v = stat(sample)
        if v is not None:
            draws.append(v)
    if not draws:
        return est, None, None
    draws.sort()
    lo = draws[int((1 - level) / 2 * (len(draws) - 1))]
    hi = draws[int((1 + level) / 2 * (len(draws) - 1))]
    return est, lo, hi


def mean_rs(profile: str) -> Callable[[list[dict[str, Any]]], float | None]:
    col = f"rs_{profile}"
    return lambda rows: (sum(r[col] for r in rows) / len(rows)) if rows else None


# -- the summary a report prints ----------------------------------------------------------------------
def summary(rows: Sequence[dict[str, Any]], key: Callable[[dict[str, Any]], str],
            weightings: list[tuple[float, float, float]] | None = None) -> dict[str, Any]:
    """Per group: n, average S/W/L/H, average RS v2 with a task-bootstrap 95% interval under
    each profile; and for every pair of groups (x, y), the shares of weightings under which x
    beats y ("pairs") and y beats x ("pairs_back"). A tie counts for neither."""
    ws = weightings if weightings is not None else dirichlet()
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["W"] is not None:
            groups[key(r)].append(r)
    out: dict[str, Any] = {"groups": {}, "pairs": {}, "pairs_back": {}}
    m = {g: means(rs) for g, rs in sorted(groups.items())}
    for g, rs in sorted(groups.items()):
        out["groups"][g] = {"n": len(rs), "S": m[g].S, "W": m[g].W, "L": m[g].L, "H": m[g].H,
                            **{p: cluster_bootstrap(rs, mean_rs(p)) for p in WEIGHTS}}
    names = sorted(groups)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            out["pairs"][(x, y)] = share_beats(m[x], m[y], ws)
            out["pairs_back"][(x, y)] = share_beats(m[y], m[x], ws)
    return out
