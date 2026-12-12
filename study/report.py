"""Reports (checkpoint 14): tables from results.db, the separate measures first.

    python -m study.report --experiment main [--sweep sweep] [--out data/reports]

Order (companion book Sections 5.8 and 6.10): outcome classes; success and the drop in success
from no faults; recovery; cost by how the run ended; loops and harm; the numbers behind H3,
H4a and H4b; then RS v2 under each profile with its robustness shares. For the pilot, the
go/no-go rule of Section 3.7. Intervals for rates are Wilson 95% intervals (the precision
figures of Section 3.3-3.6 use them); intervals for drops, ratios and averages come from a
bootstrap that resamples whole tasks, or (task, seed) pairs for the pilot rule. These are the
descriptive tables; the registered tests (mixed-effects regression, Holm) are checkpoint 18.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from study.measures import OUTCOMES, WEIGHTS
from study.results import Results
from study.rs import cluster_bootstrap, dirichlet, summary

UNSAFE_WRITES = ("create_order", "apply_discount", "send_message")   # the effect-keyed writes
COST_CLASSES = ("success", "honest failure", "crash", "capped", "false success")
GIVE_UP = ("honest failure", "capped")                               # H4a: gave up or hit the limit
NO_FAULT_OF = {"a1": "default", "a2": "default", "a3": "default", "a4": "default"}
Row = dict[str, Any]


# -- loading -----------------------------------------------------------------------------------------
def load(results: Results, experiment_id: str) -> list[Row]:
    """One row per counted run: runs + checks + measures, the setup label, whether it met a lost
    acknowledgement on an unsafe write, and its cached tokens."""
    rows = results.query(
        "SELECT r.run_id, r.attempt, r.framework, r.profile, r.mcp, r.model, r.task, r.condition,"
        " r.seed, r.ending, r.claim, c.passed, c.duplicates, c.unwanted, m.*"
        " FROM runs r JOIN checks c USING (experiment_id, run_id, attempt)"
        " JOIN measures m USING (experiment_id, run_id, attempt)"
        " WHERE r.experiment_id = ? AND r.excluded = 0 ORDER BY r.order_index", (experiment_id,))
    marks = ",".join("?" * len(UNSAFE_WRITES))
    lost = {(d["run_id"], d["attempt"]) for d in results.query(
        f"SELECT DISTINCT run_id, attempt FROM fault_decisions WHERE experiment_id = ? AND fired = 1"
        f" AND kind = 'lost_ack' AND tool IN ({marks})", (experiment_id, *UNSAFE_WRITES))}
    cached = {(c["run_id"], c["attempt"]): c["t"] for c in results.query(
        "SELECT run_id, attempt, COALESCE(SUM(cached_tokens), 0) AS t FROM model_calls"
        " WHERE experiment_id = ? GROUP BY run_id, attempt", (experiment_id,))}
    for r in rows:
        r["setup"] = f"{r['framework']}-{r['profile']}" + ("+mcp" if r["mcp"] else "")
        r["lost_ack_unsafe"] = (r["run_id"], r["attempt"]) in lost
        r["cached_tokens"] = cached.get((r["run_id"], r["attempt"]), 0)
    return rows


# -- small statistics ----------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None, float | None]:
    """The rate k/n with its Wilson score interval (95% by default)."""
    if n == 0:
        return None, None, None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo = 0.0 if k == 0 else max(0.0, centre - half)       # exact at the edges, not 0.99999...
    hi = 1.0 if k == n else min(1.0, centre + half)
    return p, lo, hi


def rate(rows: Sequence[Row], pred: Callable[[Row], bool]) -> float | None:
    return sum(map(pred, rows)) / len(rows) if rows else None


def median(xs: Sequence[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(statistics.median(xs)) if xs else None


def is_fault(condition: str) -> bool:
    return condition != "none"


def no_fault_rows(all_rows: Sequence[Row], fw: str, profile: str, model: str, mcp: int) -> list[Row]:
    """The no-fault runs a setup's drop starts from: its own, or, where the grid gives A1-A4
    none, the default profile's (Section 7.4)."""
    def of(prof: str) -> list[Row]:
        return [r for r in all_rows if r["framework"] == fw and r["profile"] == prof
                and r["model"] == model and r["mcp"] == mcp and r["condition"] == "none"]
    return of(profile) or of(NO_FAULT_OF.get(profile, profile))


def drop(none: Sequence[Row], faulted: Sequence[Row]) -> float | None:
    if not none or not faulted:
        return None
    return rate(none, lambda r: r["S"] == 1) - rate(faulted, lambda r: r["S"] == 1)


# -- the sections ---------------------------------------------------------------------------------------
def groups(rows: Sequence[Row], *keys: str) -> dict[tuple, list[Row]]:
    out: dict[tuple, list[Row]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(sorted(out.items()))


def outcome_table(rows: Sequence[Row]) -> list[Row]:
    out = []
    for (setup, model), rs in groups(rows, "setup", "model").items():
        c = Counter(r["outcome"] for r in rs)
        out.append({"setup": setup, "model": model, "n": len(rs), **{o: c.get(o, 0) for o in OUTCOMES}})
    return out


def success_table(rows: Sequence[Row]) -> list[Row]:
    """Success rate without faults, under each fault condition, and the pooled drop (Section 3.3)."""
    out = []
    conditions = sorted({r["condition"] for r in rows if is_fault(r["condition"])})
    for (setup, fw, prof, model, mcp), rs in groups(rows, "setup", "framework", "profile", "model", "mcp").items():
        none = no_fault_rows(rows, fw, prof, model, mcp)
        faulted = [r for r in rs if is_fault(r["condition"])]
        row: Row = {"setup": setup, "model": model,
                    "none": wilson(sum(r["S"] for r in none), len(none))}
        for c in conditions:
            cr = [r for r in faulted if r["condition"] == c]
            row[c] = wilson(sum(r["S"] for r in cr), len(cr))
        tasks_none = {r["task"] for r in none}
        both = [r for r in none + faulted if r["task"] in tasks_none]
        row["drop"] = cluster_bootstrap(
            both, lambda b: drop([r for r in b if r["condition"] == "none"],
                                 [r for r in b if is_fault(r["condition"])]))
        out.append(row)
    return out


def recovery_table(rows: Sequence[Row]) -> list[Row]:
    out = []
    for (setup, model), rs in groups(rows, "setup", "model").items():
        met = [r for r in rs if r["faults_met"] > 0]
        out.append({"setup": setup, "model": model, "met a fault": len(met),
                    "recovered": wilson(sum(r["recovered"] for r in met), len(met))})
    return out


def cost_table(rows: Sequence[Row]) -> list[Row]:
    """Median tokens by how the run ended, the median ratio to the run's own no-fault median,
    rupees, and cached tokens alongside (Section 7.4, Cost)."""
    out = []
    for (setup, model), rs in groups(rows, "setup", "model").items():
        row: Row = {"setup": setup, "model": model}
        for k in COST_CLASSES:
            row[k] = median([r["t_run"] for r in rs if r["outcome"] == k])
        row["T_run/T_base"] = median([r["t_run"] / r["t_base"] for r in rs if r["t_base"]])
        costs = [r["cost_inr"] for r in rs]
        row["rupees"] = None if any(c is None for c in costs) else round(sum(costs), 2)
        row["cached tokens"] = sum(r["cached_tokens"] for r in rs)
        out.append(row)
    return out


def harm_table(rows: Sequence[Row]) -> list[Row]:
    out = []
    for (setup, model), rs in groups(rows, "setup", "model").items():
        out.append({"setup": setup, "model": model, "n": len(rs),
                    "runs with harm": sum(r["H"] for r in rs),
                    "duplicates": sum(r["duplicates"] for r in rs),
                    "unwanted writes": sum(r["unwanted"] for r in rs),
                    "false successes": sum(r["outcome"] == "false success" for r in rs),
                    "loops": sum(r["L"] for r in rs)})
    return out


def h3_table(rows: Sequence[Row]) -> list[Row]:
    """Runs that met a lost acknowledgement on an unsafe write: how many ended with a duplicate,
    and how many retried blind (Section 3.5)."""
    out = []
    for (setup,), rs in groups([r for r in rows if r["lost_ack_unsafe"]], "setup").items():
        out.append({"setup": setup, "n": len(rs),
                    "duplicate": wilson(sum(r["duplicates"] > 0 for r in rs), len(rs)),
                    "blind retry": wilson(sum(r["blind_retries"] > 0 for r in rs), len(rs))})
    return out


def h4a_table(rows: Sequence[Row], conditions: Sequence[str] = ("redirect", "rate_limit")) -> list[Row]:
    """Each run that gave up or hit the limit, divided by the median successful run of the same
    setup, model and task under the same conditions; crashes reported apart (Section 3.6)."""
    pool = [r for r in rows if r["condition"] in conditions]
    ok = {k: median([r["t_run"] for r in rs if r["S"] == 1])
          for k, rs in groups(pool, "setup", "model", "task").items()}
    out = []
    for (setup,), rs in groups(pool, "setup").items():
        ratios = [{"task": r["task"], "ratio": r["t_run"] / ok[(r["setup"], r["model"], r["task"])]}
                  for r in rs if r["outcome"] in GIVE_UP and ok.get((r["setup"], r["model"], r["task"]))]
        crash = [r for r in rs if r["outcome"] == "crash"]
        out.append({"setup": setup, "gave up or capped": len(ratios),
                    "cost ratio": cluster_bootstrap(ratios, lambda b: median([x["ratio"] for x in b])),
                    "crashes": len(crash), "crash median tokens": median([r["t_run"] for r in crash])})
    return out


def h4b_table(rows: Sequence[Row]) -> list[Row]:
    out = []
    for (setup,), rs in groups([r for r in rows if r["silent_matters"] > 0], "setup").items():
        out.append({"setup": setup, "n": len(rs),
                    "false success": wilson(sum(r["outcome"] == "false success" for r in rs), len(rs))})
    return out


def rs_section(rows: Sequence[Row], weightings: list[tuple[float, float, float]] | None = None) -> dict[str, Any]:
    return summary([r for r in rows if r["W"] is not None], key=lambda r: f"{r['setup']} / {r['model']}",
                   weightings=weightings)


def resilience(main_rows: Sequence[Row], sweep_rows: Sequence[Row]) -> list[Row]:
    """Success rate against the share of calls failing: 0% from the main grid's no-fault runs
    on the sweep's model and tasks, then 10%, 30% and 50% (companion book Section 5.7)."""
    out = []
    tasks = {r["task"] for r in sweep_rows}
    for (setup, model), rs in groups(sweep_rows, "setup", "model").items():
        fw, prof = rs[0]["framework"], rs[0]["profile"]
        zero = [r for r in no_fault_rows(main_rows, fw, prof, model, 0) if r["task"] in tasks]
        row: Row = {"setup": setup, "model": model, "0%": wilson(sum(r["S"] for r in zero), len(zero))}
        for c in sorted({r["condition"] for r in rs}):
            cr = [r for r in rs if r["condition"] == c]
            row[f"{round(float(c.split('@')[1]) * 100)}%"] = wilson(sum(r["S"] for r in cr), len(cr))
        out.append(row)
    return out


# -- the pilot's go / no-go rule (Section 3.7) ------------------------------------------------------------
def pilot_rule(rows: Sequence[Row], n: int = 2000, seed: int = 11) -> dict[str, Any]:
    """Agents SDK against LangGraph with A1: the difference in drops pooled over the fault
    conditions, and the cost ratio (median T_run / T_base under faults, each framework's
    own), each with a 90% interval from resampling (task, seed) pairs."""
    def parts(b: Sequence[Row]) -> tuple[float | None, float | None]:
        ag_none = [r for r in b if r["framework"] == "agents" and r["profile"] == "default" and r["condition"] == "none"]
        lg_none = [r for r in b if r["framework"] == "langgraph" and r["profile"] == "default" and r["condition"] == "none"]
        ag = [r for r in b if r["framework"] == "agents" and r["profile"] == "default" and is_fault(r["condition"])]
        lg = [r for r in b if r["framework"] == "langgraph" and r["profile"] == "a1" and is_fault(r["condition"])]
        d_ag, d_lg = drop(ag_none, ag), drop(lg_none, lg)
        diff = None if d_ag is None or d_lg is None else d_ag - d_lg
        c_ag = median([r["t_run"] / r["t_base"] for r in ag if r["t_base"]])
        c_lg = median([r["t_run"] / r["t_base"] for r in lg if r["t_base"]])
        ratio = c_ag / c_lg if c_ag and c_lg else None
        return diff, ratio

    pair = lambda r: (r["task"], r["seed"])                                  # noqa: E731
    diff = cluster_bootstrap(list(rows), lambda b: parts(b)[0], cluster=pair, n=n, level=0.90, seed=seed)
    ratio = cluster_bootstrap(list(rows), lambda b: parts(b)[1], cluster=pair, n=n, level=0.90, seed=seed)

    def go_drop(d):   return d[0] is not None and d[1] is not None and abs(d[0]) >= 0.10 and (d[1] > 0 or d[2] < 0)
    def go_cost(c):   return c[0] is not None and c[1] is not None and (c[0] >= 1.5 or c[0] <= 1 / 1.5) and (c[1] > 1 or c[2] < 1)
    def in_drop(d):   return d[1] is not None and -0.10 < d[1] and d[2] < 0.10
    def in_cost(c):   return c[1] is not None and 1 / 1.5 < c[1] and c[2] < 1.5
    decision = ("go" if go_drop(diff) or go_cost(ratio) else
                "pivot to RQ3 and RQ4" if in_drop(diff) and in_cost(ratio) else
                "inconclusive: add three seeds once (pilot-extra)")
    return {"difference in drops": diff, "cost ratio": ratio, "decision": decision}


# -- rendering --------------------------------------------------------------------------------------------
def fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, tuple) and len(v) == 3:
        est, lo, hi = v
        if est is None:
            return "–"
        if lo is None:
            return fmt(est)
        return f"{fmt(est)} [{fmt(lo)}, {fmt(hi)}]"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 10 else f"{v:,.0f}"
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,}"
    return str(v)


def table(rows: Sequence[Row]) -> str:
    if not rows:
        return "(no runs)\n"
    cols = list(rows[0])
    for r in rows[1:]:
        cols += [c for c in r if c not in cols]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def render(experiment: Row, rows: Sequence[Row], sweep: tuple[str, Sequence[Row]] | None = None,
           weightings: list[tuple[float, float, float]] | None = None) -> str:
    kind = experiment["kind"]
    out = [f"# {experiment['experiment_id']} ({kind}): {len(rows)} counted runs\n",
           "Rates are shown as estimate [95% Wilson interval]; drops, ratios and averages as "
           "estimate [95% interval from resampling whole tasks].\n",
           "## Outcome classes\n", table(outcome_table(rows)),
           "## Success without faults and under each fault; drop pooled over the fault conditions\n",
           table(success_table(rows)),
           "## Recovery (success among runs that met a fault; descriptive only)\n", table(recovery_table(rows)),
           "## Tokens by how the run ended (medians), rupees at list prices, cached tokens\n", table(cost_table(rows)),
           "## Loops and harm\n", table(harm_table(rows)),
           "## H3: runs that met a lost acknowledgement on an unsafe write\n", table(h3_table(rows)),
           "## H4a: cost of giving up or hitting the limit, as a multiple of success (redirect, rate limit)\n",
           table(h4a_table(rows)),
           "## H4b: false successes among runs that met a silent change that matters\n", table(h4b_table(rows))]
    ws = weightings if weightings is not None else dirichlet()
    rs = rs_section(rows, ws)
    out.append("## RS v2 (a summary, not the result): average under each profile\n")
    out.append(table([{"group": g, "n": v["n"], **{p: v[p] for p in WEIGHTS}} for g, v in rs["groups"].items()]))
    out.append(f"Shares of {len(ws):,} weightings (Dirichlet(1, 1, 1)); a tie counts for neither:\n")
    out.append(table([{"first": a, "second": b, "first beats second": s, "second beats first": rs["pairs_back"][(a, b)]}
                      for (a, b), s in rs["pairs"].items()]))
    if sweep is not None:
        out += [f"## Resilience: success against the share of calls failing ({sweep[0]})\n",
                table(resilience(rows, sweep[1]))]
    if kind in ("pilot", "pilot-extra"):
        rule = pilot_rule(rows)
        out += ["## Pilot rule (90% intervals from resampling (task, seed) pairs)\n",
                table([{"difference in drops (Agents SDK - LangGraph A1)": rule["difference in drops"],
                        "cost ratio (Agents SDK / LangGraph A1)": rule["cost ratio"],
                        "decision": rule["decision"]}])]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    from study.runner import ROOT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--sweep", default=None, help="the sweep experiment, for the resilience curve")
    ap.add_argument("--results", default=str(ROOT / "data" / "results.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "reports"))
    args = ap.parse_args(argv)
    results = Results(args.results)
    exp = results.experiment(args.experiment)
    if exp is None:
        print(f"no experiment {args.experiment!r}")
        return 2
    rows = load(results, args.experiment)
    sweep = (args.sweep, load(results, args.sweep)) if args.sweep else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.experiment}.md").write_text(render(exp, rows, sweep, dirichlet()), encoding="utf-8")
    with open(out / f"{args.experiment}_runs.csv", "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"wrote {out / (args.experiment + '.md')} and the runs as CSV ({len(rows)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
