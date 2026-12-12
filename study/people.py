"""The check with people, H1(b): 30 pairs of runs, nine judges. The rules were written on
12 December 2026, before any result of the main runs had been seen.

The registered plan: a pair is two runs of the same job with the same fault and different scores,
drawn at random with a fixed seed from the main test; in at least 20 of the 30 pairs both runs
finished the job or both failed. Fixed here, before the results:

* 20 pairs in which both finished or both failed, and 10 in which one finished and one failed.
* The scores of a pair differ by at least 0.05. A smaller difference is a few tokens, which
  nobody can see in a description.
* No run is in two pairs. The jobs take turns, so no job fills the list.
* Which run is shown first is drawn too, so the better one is not always on the same side.
"""
from __future__ import annotations

import random
from collections import Counter
from itertools import combinations
from typing import Any, Sequence

from study.report import Row, wilson

PAIRS, SAME_END, JUDGES = 30, 20, 9
MIN_GAP = 0.05
SEED = 30
SCORE = "rs_orders"


def draw(rows: Sequence[Row], seed: int = SEED) -> list[dict[str, Any]]:
    """The 30 pairs: {"no", "first", "second", "better"}, better being "first" or "second"."""
    rng = random.Random(seed)
    main = sorted((r for r in rows if r["profile"] == "default"), key=lambda r: r["run_id"])
    pools: dict[bool, dict[str, list[tuple[Row, Row]]]] = {True: {}, False: {}}
    for a, b in combinations(main, 2):
        if (a["task"], a["condition"]) == (b["task"], b["condition"]) and abs(a[SCORE] - b[SCORE]) >= MIN_GAP - 1e-9:
            pools[a["S"] == b["S"]].setdefault(a["task"], []).append((a, b))
    used: set[str] = set()
    out: list[tuple[Row, Row]] = []
    for same, want in ((True, SAME_END), (False, PAIRS - SAME_END)):
        pool = {t: rng.sample(ps, len(ps)) for t, ps in sorted(pools[same].items())}
        got: list[tuple[Row, Row]] = []
        while len(got) < want and pool:
            for t in rng.sample(sorted(pool), len(pool)):                 # one pair a job, in turns
                while pool[t] and {r["run_id"] for r in pool[t][-1]} & used:
                    pool[t].pop()
                if not pool[t]:
                    del pool[t]
                elif len(got) < want:
                    pair = pool[t].pop()
                    used |= {r["run_id"] for r in pair}
                    got.append(pair)
        if len(got) < want:
            raise ValueError(f"only {len(got)} of {want} pairs "
                             f"{'with the same end' if same else 'with one finished run'} can be drawn")
        out += got
    rng.shuffle(out)
    pairs = []
    for no, (a, b) in enumerate(out, 1):
        first, second = (a, b) if rng.random() < 0.5 else (b, a)
        pairs.append({"no": no, "first": first["run_id"], "second": second["run_id"],
                      "better": "first" if first[SCORE] > second[SCORE] else "second"})
    return pairs


def h1b(pairs: Sequence[dict[str, Any]], answers: Sequence[dict[int, str]]) -> Row:
    """answers: one dict per judge, pair number -> "first" or "second"."""
    if len(answers) != JUDGES:
        raise ValueError(f"{len(answers)} judges, the plan has {JUDGES}")
    for i, a in enumerate(answers, 1):
        if set(a) != {p["no"] for p in pairs} or not set(a.values()) <= {"first", "second"}:
            raise ValueError(f"judge {i}: an answer is missing or not 'first' or 'second'")
    agree = sum(Counter(a[p["no"]] for a in answers)[p["better"]] > JUDGES / 2 for p in pairs)
    share, lo, hi = wilson(agree, len(pairs))
    return {"hypothesis": "H1(b) people agree with the score", "needed": "at least 75% of the pairs",
            "measured": (share, lo, hi), "detail": f"{agree} of {len(pairs)} pairs", "n": len(pairs),
            "verdict": "supported" if share is not None and share >= 0.75 - 1e-9 else "not supported"}
