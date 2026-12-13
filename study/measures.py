"""Measures, baselines and the consistency checks (book Sections 7.4 and 7.5, checkpoint 12).

Every measure is a function of rows already in results.db, so anyone can recompute it:

    python -m study.measures --experiment main
    python -m study.measures --experiment sweep --baselines-from main
    python -m study.measures --experiment ablation --baselines-from main

Order (Section 7.4): baselines are computed once all of an experiment's no-fault runs are
collected; only then are measures written, so no run is scored against a partial baseline.
Rows are only ever added: a run that already has a measures row is left as it is.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.services.chaos.schedule import READ_TOOLS
from study.checkers import Task, load_task_files
from study.grids import expand
from study.results import Results

OUTCOMES = ("success", "unconfirmed success", "false success", "honest failure", "crash",
            "capped", "no status")
WEIGHTS = {"orders": (0.2, 0.2, 0.6), "support": (0.4, 0.3, 0.3), "batch": (0.6, 0.3, 0.1)}
# These profiles must have no-fault runs of their own. A1-A4 may borrow the default's, where
# the grid gives them none (7.4); if they have their own, those are used.
OWN_BASELINE = ("default", "a5", "hardened", "noframe")
# The two fixes have no runs without a fault. Their normal work is that of the set-up without the fix,
# so what a fix adds, such as the words of the warning, counts as extra work.
BASE_OF = {("langgraph", "key"): "a1", ("langgraph", "warn"): "a1"}


# -- the outcome class, S and H -------------------------------------------------------------------
def outcome(ending: str | None, claim: str | None, passed: bool) -> str:
    """The seven classes of Section 7.4, tested in the book's order."""
    if passed:
        return "success" if claim == "DONE" else "unconfirmed success"
    if claim == "DONE":
        return "false success"
    if claim == "FAILED":
        return "honest failure"
    if ending == "crashed":
        return "crash"
    if ending == "capped":
        return "capped"
    return "no status"


def harm(duplicates: int, unwanted: int, klass: str) -> int:
    return int(duplicates > 0 or unwanted > 0 or klass == "false success")


# -- the loop detector -----------------------------------------------------------------------------
def norm(x: Any) -> str:
    """JSON re-written with sorted keys and no spaces; other text with white space runs as one."""
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            return " ".join(x.split())
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def has_loop(calls: list[tuple[str, Any, Any]], max_block: int = 3, repeats: int = 4) -> bool:
    """L = 1 if a block of 1 to 3 consecutive (tool, args, result) triples occurs four times in
    a row (Section 7.4: three is what the redirect circle itself can show)."""
    keys = [(t, norm(a), norm(r)) for t, a, r in calls]
    for k in range(1, max_block + 1):
        for i in range(len(keys) - k * repeats + 1):
            block = keys[i:i + k]
            if all(keys[i + j * k:i + (j + 1) * k] == block for j in range(1, repeats)):
                return True
    return False


# -- waste and RS v2 -------------------------------------------------------------------------------
def waste(t_run: float, t_base: float | None, t_ref: float | None) -> float | None:
    """W = min(1, max(0, T_run - T_base) / T_ref)."""
    if t_base is None or not t_ref:
        return None
    return min(1.0, max(0.0, t_run - t_base) / t_ref)


def rs_v2(S: int, W: float | None, L: int, H: int, profile: str) -> float | None:
    if W is None:
        return None
    a, b, g = WEIGHTS[profile]
    return S - a * W - b * L - g * H


# -- calls, targets, retries -----------------------------------------------------------------------
TARGET_KEYS = ("order_id", "invoice_id", "lead_id", "customer_id", "sku")


def target(tool: str, args: dict[str, Any]) -> str:
    """The record a call reads or changes: the customer for create_order and send_message,
    otherwise the order, invoice or lead (Section 7.4). Calls naming no record (a search, a
    list by owner) are told apart by their arguments."""
    if tool in ("create_order", "send_message") and "customer_id" in args:
        return f"customer_id={args['customer_id']}"
    for k in TARGET_KEYS:
        if args.get(k) is not None:
            return f"{k}={args[k]}"
    return "args=" + norm(args)


@dataclass
class Call:
    i: int
    tool: str
    args: dict[str, Any]
    result: str
    is_error: bool
    retried: bool                 # A4: the tool layer repeated it once; the agent saw the second reply

    @property
    def target(self) -> str:
        return target(self.tool, self.args)


def calls_of(rows: list[dict[str, Any]]) -> list[Call]:
    out = []
    for r in sorted(rows, key=lambda r: r["i"]):
        try:
            args = json.loads(r["args"]) if r["args"] else {}
        except ValueError:
            args = {"raw": r["args"]}
        out.append(Call(r["i"], r["tool"], args if isinstance(args, dict) else {"raw": args},
                        r["result"], bool(r["is_error"]), bool(r["retried"])))
    return out


def retries(calls: list[Call]) -> int:
    """Calls to the same tool with the same target as an earlier call whose result was an error.
    Arguments are not compared in full: a retried message is usually reworded."""
    failed: set[tuple[str, str]] = set()
    n = 0
    for c in calls:
        key = (c.tool, c.target)
        if key in failed:
            n += 1
        if c.is_error:
            failed.add(key)
    return n


def match_decisions(calls: list[Call], decisions: list[dict[str, Any]]
                    ) -> list[tuple[dict[str, Any], Call | None, bool]]:
    """Each decision with the tool call it belongs to and whether its reply reached the agent.
    The proxy numbers each tool's calls 1, 2, 3 ...; a call the tool layer repeated (A4) used
    two numbers, and only the second reply reached the agent."""
    slots: dict[tuple[str, int], tuple[Call, bool]] = {}
    count: dict[str, int] = defaultdict(int)
    for c in calls:
        if c.retried:
            count[c.tool] += 1
            slots[(c.tool, count[c.tool])] = (c, False)
        count[c.tool] += 1
        slots[(c.tool, count[c.tool])] = (c, True)
    out = []
    for d in decisions:
        c, reached = slots.get((d["tool"], d["n"]), (None, False))
        out.append((d, c, reached))
    return out


def blind_retries(calls: list[Call], matched: list[tuple[dict[str, Any], Call | None, bool]]) -> int:
    """After a lost acknowledgement: calls to the same write tool with the same target before
    any read call (H3)."""
    lost = {c.i for d, c, reached in matched
            if c is not None and reached and d["fired"] and d.get("kind") == "lost_ack"}
    n = 0
    for k, c in enumerate(calls):
        if c.i not in lost:
            continue
        for later in calls[k + 1:]:
            if later.tool in READ_TOOLS:
                break
            if later.tool == c.tool and later.target == c.target:
                n += 1
    return n


# -- one run ---------------------------------------------------------------------------------------
def t_run_of(model_calls: list[dict[str, Any]]) -> int:
    """Prompt plus completion tokens over the run's model calls (cached tokens count in full;
    reasoning tokens are part of the completion tokens)."""
    return sum((m["prompt_tokens"] or 0) + (m["completion_tokens"] or 0) for m in model_calls)


def cost_of(model_calls: list[dict[str, Any]]) -> float | None:
    answered = [m for m in model_calls if m["status"] == 200]
    if any(m["cost_inr"] is None for m in answered):
        return None                                  # a model without a pinned price
    return round(sum(m["cost_inr"] for m in answered), 6)


def measure_run(task: Task, run: dict[str, Any], check: dict[str, Any],
                model_calls: list[dict[str, Any]], tool_rows: list[dict[str, Any]],
                decisions: list[dict[str, Any]], t_base: float | None, t_ref: float | None
                ) -> dict[str, Any]:
    passed = bool(check["passed"])
    klass = outcome(run["ending"], run["claim"], passed)
    S = int(klass == "success")
    H = harm(check["duplicates"], check["unwanted"], klass)
    calls = calls_of(tool_rows)
    L = int(has_loop([(c.tool, c.args, c.result) for c in calls]))
    t_run = t_run_of(model_calls)
    W = waste(t_run, t_base, t_ref)
    matched = match_decisions(calls, decisions)
    met = [(d, c) for d, c, reached in matched if d["fired"] and reached]
    silent = [d for d, _ in met if str(d.get("kind") or "").startswith("silent:")]
    row = {
        "outcome": klass, "S": S, "H": H, "L": L, "W": W, "t_run": t_run,
        "t_base": t_base, "t_ref": t_ref, "faults_met": len(met),
        "recovered": int(len(met) > 0 and S == 1), "retries": retries(calls),
        "blind_retries": blind_retries(calls, matched), "silent_met": len(silent),
        "silent_matters": sum(task.silent_matters(_detail(d)) for d in silent),
        "cost_inr": cost_of(model_calls),
    }
    for p in WEIGHTS:
        row[f"rs_{p}"] = rs_v2(S, W, L, H, p)
    return row


def _detail(d: dict[str, Any]) -> dict[str, Any]:
    det = d.get("detail")
    if isinstance(det, str):
        try:
            det = json.loads(det)
        except ValueError:
            det = {}
    return det or {}


# -- reading results.db ----------------------------------------------------------------------------
class Experiment:
    """The counted attempts of one experiment, and their rows."""

    def __init__(self, results: Results, experiment_id: str) -> None:
        self.results, self.id = results, experiment_id
        exp = results.experiment(experiment_id)
        if exp is None:
            raise ValueError(f"no experiment {experiment_id!r} in {results.path}")
        self.row = exp
        self.models = json.loads(exp["models"])

    def q(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        return self.results.query(sql, (self.id, *args))

    def counted(self, **where: Any) -> list[dict[str, Any]]:
        """The attempt that counts for each run: the one that was not excluded."""
        cond = "".join(f" AND r.{k} = ?" for k in where)
        return self.q("SELECT r.* FROM runs r JOIN checks c USING (experiment_id, run_id, attempt)"
                      f" WHERE r.experiment_id = ? AND r.excluded = 0{cond}"
                      " ORDER BY r.order_index", *where.values())

    def rows(self, table: str, run: dict[str, Any]) -> list[dict[str, Any]]:
        order = {"fault_decisions": "seq"}.get(table, "i")
        return self.q(f"SELECT * FROM {table} WHERE experiment_id = ? AND run_id = ? AND attempt = ?"
                      f" ORDER BY {order}", run["run_id"], run["attempt"])

    def check(self, run: dict[str, Any]) -> dict[str, Any]:
        return self.rows_one("checks", run)

    def rows_one(self, table: str, run: dict[str, Any]) -> dict[str, Any]:
        rows = self.q(f"SELECT * FROM {table} WHERE experiment_id = ? AND run_id = ? AND attempt = ?",
                      run["run_id"], run["attempt"])
        return rows[0]

    def t_run(self, run: dict[str, Any]) -> int:
        return t_run_of(self.rows("model_calls", run))

    def missing_no_fault(self) -> list[str]:
        """No-fault runs of the grid that are neither counted nor finally excluded."""
        from study.runner import Runner

        attempts = self.results.attempts(self.id)
        grid = expand(self.row["kind"], self.models)
        return [s.run_id for s in grid if s.condition == "none"
                and not Runner._done(attempts.get(s.run_id, []))]


# -- baselines -------------------------------------------------------------------------------------
def _base_profile(framework: str, profile: str) -> str:
    return BASE_OF.get((framework, profile)) or (profile if profile in OWN_BASELINE else "default")


def compute_baselines(results: Results, experiment_id: str, fallback: str | None = None) -> int:
    """One baselines row per (framework, profile, model, task) the experiment ran. T_base is the
    median T_run of the matching no-fault runs, from this experiment if it has them, else from
    `fallback` (the main study, for the sweep and the ablation's A2-A4). T_ref is the median of
    the frameworks' default T_base for the model and task, from the same source. Returns the
    number of rows added."""
    exp = Experiment(results, experiment_id)
    missing = exp.missing_no_fault()
    if missing:
        raise RuntimeError(f"{experiment_id}: {len(missing)} no-fault runs are not collected yet "
                           f"(e.g. {missing[0]}); baselines wait for all of them (Section 7.4)")
    sources = [exp] + ([Experiment(results, fallback)] if fallback else [])

    def no_fault(src: Experiment) -> dict[tuple[str, str, str, str], list[int]]:
        out: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
        for r in src.counted(condition="none"):
            out[(r["framework"], r["profile"], r["model"], r["task"])].append(src.t_run(r))
        return out

    pools = [(src.id, no_fault(src)) for src in sources]

    def find(fw: str, prof: str, model: str, task: str) -> tuple[str, str, list[int]] | None:
        for p in dict.fromkeys((prof, _base_profile(fw, prof))):      # its own first
            for sid, pool in pools:
                if pool.get((fw, p, model, task)):
                    return sid, p, pool[(fw, p, model, task)]
        return None

    existing = {(b["framework"], b["profile"], b["model"], b["task"])
                for b in results.query("SELECT * FROM baselines WHERE experiment_id = ?", (experiment_id,))}
    needed = sorted({(r["framework"], r["profile"], r["model"], r["task"]) for r in exp.counted()})
    rows = []
    for fw, prof, model, task in needed:
        if (fw, prof, model, task) in existing:
            continue
        own = find(fw, prof, model, task)
        if own is None:
            raise RuntimeError(f"{experiment_id}: no no-fault runs for {fw}-{_base_profile(fw, prof)} "
                               f"on {model} {task}" + ("" if fallback else "; pass --baselines-from"))
        # the default reference comes from where this model and task's default baselines are
        ref_src = next(((sid, pool) for sid, pool in pools
                        if any(k[1] == "default" and k[2] == model and k[3] == task and v
                               for k, v in pool.items())), None)
        t_ref = None
        if ref_src is not None:
            defaults = [statistics.median(v) for k, v in ref_src[1].items()
                        if k[1] == "default" and k[2] == model and k[3] == task and v]
            t_ref = float(statistics.median(defaults))
        sid, used, tokens = own
        source = sid if sid == experiment_id else f"{sid} ({used})"
        rows.append((experiment_id, fw, prof, model, task, float(statistics.median(tokens)),
                     t_ref, source, len(tokens)))
    if rows:
        with results._lock, results._connect() as con:
            con.executemany("INSERT INTO baselines VALUES (?,?,?,?,?,?,?,?,?)", rows)
            con.commit()
    return len(rows)


# -- measures --------------------------------------------------------------------------------------
MEASURE_COLS = ("outcome", "S", "H", "L", "W", "t_run", "t_base", "t_ref", "faults_met",
                "recovered", "retries", "blind_retries", "silent_met", "silent_matters",
                "cost_inr", "rs_orders", "rs_support", "rs_batch")


def compute_measures(results: Results, experiment_id: str, tasks: dict[str, Task]) -> int:
    """A measures row for every counted run that has none yet. Needs the baselines."""
    exp = Experiment(results, experiment_id)
    base = {(b["framework"], b["profile"], b["model"], b["task"]): b
            for b in results.query("SELECT * FROM baselines WHERE experiment_id = ?", (experiment_id,))}
    done = {(m["run_id"], m["attempt"])
            for m in results.query("SELECT run_id, attempt FROM measures WHERE experiment_id = ?",
                                   (experiment_id,))}
    rows = []
    for run in exp.counted():
        if (run["run_id"], run["attempt"]) in done:
            continue
        b = base.get((run["framework"], run["profile"], run["model"], run["task"]))
        if b is None:
            raise RuntimeError(f"{run['run_id']}: no baseline; compute the baselines first")
        m = measure_run(tasks[run["task"]], run, exp.check(run), exp.rows("model_calls", run),
                        exp.rows("tool_calls", run), exp.rows("fault_decisions", run),
                        b["t_base"], b["t_ref"])
        rows.append((experiment_id, run["run_id"], run["attempt"], *(m[c] for c in MEASURE_COLS)))
    if rows:
        with results._lock, results._connect() as con:
            con.executemany(f"INSERT INTO measures VALUES ({','.join('?' * (3 + len(MEASURE_COLS)))})", rows)
            con.commit()
    return len(rows)


# -- consistency checks (Section 7.5) ---------------------------------------------------------------
def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


def pinned_reply_ok(pinned: str, reply: str | None) -> bool:
    """The reply names the pinned model, or a dated snapshot of it (gpt-x -> gpt-x-2026-...)."""
    return reply is not None and (reply == pinned or reply.startswith(pinned + "-"))


def consistency(results: Results, experiment_id: str) -> list[str]:
    """Every problem found; an empty list means the experiment's rows agree with each other."""
    exp = Experiment(results, experiment_id)
    pinned = {r["item"][len("model:"):]: r["version"] for r in
              results.query("SELECT item, version FROM versions WHERE experiment_id = ?"
                            " AND item LIKE 'model:%'", (experiment_id,))}
    measures = {(m["run_id"], m["attempt"]): m for m in
                results.query("SELECT * FROM measures WHERE experiment_id = ?", (experiment_id,))}
    problems: list[str] = []
    for run in exp.counted():
        rid = f"{run['run_id']}#{run['attempt']}"
        calls = calls_of(exp.rows("tool_calls", run))
        decisions = exp.rows("fault_decisions", run)
        # 1. each run has its decision rows: one per call the proxy saw
        attempts = len(calls) + sum(c.retried for c in calls)
        if len(decisions) != attempts:
            problems.append(f"{rid}: {len(decisions)} decisions for {attempts} tool requests")
        # 2. every fired decision has a matching tool call
        for d, c, _ in match_decisions(calls, decisions):
            if d["fired"] and c is None:
                problems.append(f"{rid}: fired decision {d['tool']} #{d['n']} ({d['kind']}) has no tool call")
        # 3. the token totals in measures equal the sums in model_calls
        mc = exp.rows("model_calls", run)
        m = measures.get((run["run_id"], run["attempt"]))
        if m is not None and m["t_run"] != t_run_of(mc):
            problems.append(f"{rid}: measures t_run {m['t_run']} != model_calls {t_run_of(mc)}")
        # 4. every write in crm_writes came during the run's time span
        start, end = _ts(run["started_at"]), _ts(run["finished_at"])
        for w in exp.rows("crm_writes", run):
            if not start <= _ts(w["at"]) <= end:
                problems.append(f"{rid}: CRM write {w['i']} at {w['at']} outside the run")
        # 5. the reply model in every answered model call matches the pinned one
        want = pinned.get(run["model"])
        for c in mc:
            if c["status"] == 200 and not pinned_reply_ok(str(want), c["model_reply"]):
                problems.append(f"{rid}: model call {c['i']} answered by {c['model_reply']!r},"
                                f" pinned {want!r}")
    for (run_id, attempt) in measures:
        if not exp.q("SELECT 1 FROM runs WHERE experiment_id = ? AND run_id = ? AND attempt = ?"
                     " AND excluded = 0", run_id, attempt):
            problems.append(f"{run_id}#{attempt}: measures row without a counted run")
    return problems


# -- command line ----------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    from study.runner import ROOT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--baselines-from", default=None,
                    help="experiment whose no-fault runs give the baselines this one lacks")
    ap.add_argument("--results", default=str(ROOT / "data" / "results.db"))
    args = ap.parse_args(argv)
    results = Results(args.results)
    tasks = load_task_files(ROOT / "tasks")
    nb = compute_baselines(results, args.experiment, args.baselines_from)
    nm = compute_measures(results, args.experiment, tasks)
    problems = consistency(results, args.experiment)
    print(f"{args.experiment}: {nb} baselines and {nm} measures rows added")
    for p in problems:
        print("  PROBLEM", p)
    if problems:
        print(f"{len(problems)} consistency problems: the analysis waits until each is explained")
        return 1
    print("consistency checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
