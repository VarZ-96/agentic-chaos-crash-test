"""The runner (book Sections 6.2, 7.2 and 7.5, checkpoint 11).

Expands an experiment's grid, shuffles it with the grid seed, and for each run: creates its CRM
database, registers it with the chaos proxy, runs the framework adapter (at most 600 seconds),
checks the result, and writes every record of the run into results.db in one transaction.

    python -m study.runner --experiment pilot --kind pilot --models oa-small --grid-seed 7 \\
        --budget-inr 500 [--workers 2] [--limit 20] [--dry-run]

Resumable: a run with a complete attempt in results.db is skipped. A run whose CRM database
exists without a row was in progress when the runner stopped; it is recorded as excluded
("runner stopped") and redone as its next attempt, which the services see as run_id~2.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from collections import Counter
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from study.adapters import (PROFILES, AgentRun, InfrastructureError, McpTools, ModelEndpoint,
                            crewai_wording, run_agent)
from study.answers import parse_answer, parse_claim
from study.checkers import check, load_task_files
from study.grids import KINDS, RUN_ID, RunSpec, check_ids, expand, shuffled
from study.results import Results, config_hash, now, versions

ROOT = Path(__file__).resolve().parent.parent
TIME_LIMIT_S = 600.0
MAX_ATTEMPTS = 3          # a provider error is repeated once; our own failures up to twice

log = logging.getLogger("study.runner")


def service_run_id(run_id: str, attempt: int) -> str:
    """What the services see: the run ID, with ~2, ~3 for later attempts (Section 7.2)."""
    return run_id if attempt == 1 else f"{run_id}~{attempt}"


def compact(args: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in (args or {}).items() if v is not None}, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)


def mcp_tool_calls(replies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An MCP run's tool_calls, from what the chaos proxy returned to the MCP client."""
    rows = []
    for i, r in enumerate(replies, 1):
        status, body = r["status"], r["body"]
        text, is_error = body, status >= 400
        if status < 400:
            try:
                res = (json.loads(body) or {}).get("result") or {}
                text = "".join(c.get("text", "") for c in res.get("content") or []
                               if c.get("type") == "text")
                is_error = bool(res.get("isError"))
            except (ValueError, AttributeError):
                pass
        rows.append({"i": i, "tool": r["tool"], "args": compact(r["args"]), "result": text,
                     "is_error": is_error, "http_status": status, "retried": False,
                     "source": "proxy"})
    return rows


@dataclass
class Services:
    """The study's services for one experiment, by URL (Stack starts them on free ports)."""

    crm_url: str
    proxy_url: str                  # .../v1
    model_proxy_url: str
    data_dir: Path
    models: dict[str, Any]
    http: httpx.Client = field(default_factory=lambda: httpx.Client(timeout=30))

    @classmethod
    def of(cls, stack: Any) -> Services:
        return cls(stack.crm.url, stack.proxy_url, stack.model_proxy.url, stack.data_dir,
                   stack.models)

    def __enter__(self) -> Services:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.http.close()

    def model_url(self, sid: str) -> str:
        return f"{self.model_proxy_url}/run/{sid}/v1"

    def _ok(self, r: httpx.Response) -> Any:
        if r.status_code >= 400:
            raise InfrastructureError(f"{r.request.method} {r.request.url} -> {r.status_code} {r.text[:200]}")
        return r.json()

    def create(self, sid: str, task: str, condition: str, seed: int) -> None:
        self._ok(self.http.post(self.crm_url + "/admin/runs", json={"run_id": sid}))
        self._ok(self.http.post(self.proxy_url + "/chaos/runs", json={
            "run_id": sid, "task": task, "condition": condition, "seed": seed}))

    def stop_model(self, sid: str) -> None:
        """No further model calls for this run (they get 400 "run closed by the runner")."""
        self.http.post(f"{self.model_proxy_url}/run/{sid}/close")

    def close(self, sid: str) -> None:
        """No further tool or model calls for this run: close it at the model-API proxy and
        forget it at the chaos proxy (its calls get 400 "unregistered run"). The proxy keeps
        replies in memory only, so collect them first."""
        self.stop_model(sid)
        self.http.delete(f"{self.proxy_url}/chaos/runs/{sid}")

    def replies(self, sid: str) -> list[dict[str, Any]]:
        return self._ok(self.http.get(f"{self.proxy_url}/chaos/runs/{sid}/replies"))

    def decisions(self, sid: str) -> list[dict[str, Any]]:
        return self._ok(self.http.get(f"{self.proxy_url}/chaos/runs/{sid}/decisions"))

    def crm_state(self, sid: str) -> dict[str, Any]:
        return self._ok(self.http.get(f"{self.crm_url}/admin/runs/{sid}/state"))

    def model_calls(self, sid: str) -> list[dict[str, Any]]:
        return self._ok(self.http.get(f"{self.model_proxy_url}/run/{sid}/calls"))

    def crm_has_run(self, sid: str) -> bool:
        return (self.data_dir / "crm_runs" / f"{sid}.db").exists()


@dataclass
class Outcome:
    order_index: int
    run_id: str
    attempt: int
    status: str               # done | excluded | skipped
    ending: str | None = None
    claim: str | None = None
    passed: bool | None = None
    wall_s: float | None = None
    note: str = ""


class Runner:
    def __init__(self, *, results: Results, services: Services, experiment_id: str, kind: str,
                 models: list[str], grid_seed: int, budget_inr: float | None = None,
                 workers: int = 1, time_limit_s: float = TIME_LIMIT_S, run_id_pattern=RUN_ID,
                 tasks_dir: Path | None = None) -> None:
        self.results, self.services = results, services
        self.experiment_id, self.kind, self.models = experiment_id, kind, list(models)
        self.grid_seed, self.budget_inr = grid_seed, budget_inr
        self.workers, self.time_limit_s = workers, time_limit_s
        self.tasks_dir = tasks_dir or ROOT / "tasks"
        self.tasks = load_task_files(self.tasks_dir)
        self.grid = shuffled(expand(kind, self.models), grid_seed)
        check_ids(self.grid, run_id_pattern)
        if crewai_wording() != "default" and any(PROFILES[s.profile].crew_wording for s in self.grid):
            raise RuntimeError("this grid sets CrewAI's wording itself: unset ACCT_CREWAI_WORDING")
        self._budget_hit = threading.Event()
        self._stop_at: float | None = None

    # -- planning --------------------------------------------------------------------------
    def start(self) -> None:
        if self.budget_inr is not None:
            from study.model_proxy import prices_inr

            unpriced = [m for m in self.models if prices_inr(self.services.models, m) is None]
            if unpriced:
                raise RuntimeError(f"no price for {unpriced}: set usd_inr and prices in "
                                   "models.yaml, or run without a budget")
        self.results.start_experiment(
            experiment_id=self.experiment_id, kind=self.kind, config_hash=config_hash(),
            grid_seed=self.grid_seed, budget_inr=self.budget_inr, models=self.models,
            n_runs=len(self.grid), versions=versions(self.services.models, self.models))

    def pending(self) -> list[tuple[int, RunSpec, int]]:
        """(order index, run, next attempt) for every run still to do, in the shuffled order.
        Half-runs left by a stopped runner are recorded as excluded first."""
        attempts = self.results.attempts(self.experiment_id)
        todo = []
        for idx, spec in enumerate(self.grid, 1):
            rows = attempts.get(spec.run_id, [])
            attempt = len(rows) + 1
            while self.services.crm_has_run(service_run_id(spec.run_id, attempt)):
                self._write_excluded(idx, spec, attempt, "runner stopped")
                rows.append({"excluded": 1, "ending": None, "attempt": attempt})
                attempt += 1
            if self._done(rows):
                continue
            todo.append((idx, spec, attempt))
        return todo

    @staticmethod
    def _done(rows: list[dict[str, Any]]) -> bool:
        if any(not r["excluded"] for r in rows):
            return True
        if rows and rows[-1].get("ending") == "provider_error" and rows[-1]["attempt"] >= 2:
            return True                                  # repeated once; failed again
        return len(rows) >= MAX_ATTEMPTS

    # -- running ---------------------------------------------------------------------------
    def run(self, limit: int | None = None, progress=print, only_model: str | None = None,
            stop_after_s: float | None = None, only_seeds: Collection[int] = ()) -> Counter:
        """Do the runs still to do: at most `limit` of them, or one part of the grid when it is
        shared between computers (scripts/merge_results.py joins the parts), or for
        `stop_after_s`: no run starts after that, for a machine that is only lent for hours.

        A part is a model, or a model and some of its seeds. Each of these holds every framework
        on every job and condition, so no comparison between frameworks mixes computers."""
        self._stop_at = None if stop_after_s is None else time.monotonic() + stop_after_s
        if only_model is not None and only_model not in self.models:
            raise ValueError(f"{only_model!r} is not one of the experiment's models {self.models}")
        self.start()
        seeds = {s.seed for s in self.grid}
        if not set(only_seeds) <= seeds:
            raise ValueError(f"seeds {sorted(only_seeds)}: the grid has {sorted(seeds)}")
        todo = [t for t in self.pending() if only_model in (None, t[1].model)
                and (not only_seeds or t[1].seed in only_seeds)]
        if limit is not None:
            todo = todo[:limit]
        tally: Counter = Counter()
        wording = crewai_wording()
        note = "" if wording == "default" else f" (CrewAI wording: {wording})"
        progress(f"{self.experiment_id}: {len(self.grid)} runs in the grid, {len(todo)} to do{note}")
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(self.run_one, idx, spec, attempt) for idx, spec, attempt in todo]
            for f in as_completed(futures):
                o = f.result()
                tally[o.status if o.status != "done" else o.ending] += 1
                if o.note == "time is up":
                    continue                             # hundreds may be left: the tally says how many
                progress(f"[{o.order_index:>4}] {o.run_id} #{o.attempt}: {o.status} {o.ending or ''} "
                         f"claim={o.claim} passed={o.passed} {o.wall_s or 0:.1f}s {o.note}".rstrip())
        if not self.pending():
            self.results.finish_experiment(self.experiment_id)
        return tally

    def run_one(self, idx: int, spec: RunSpec, attempt: int) -> Outcome:
        """One run, attempted until it is complete or out of attempts."""
        while True:
            if self._over_budget():
                return Outcome(idx, spec.run_id, attempt, "skipped", note="budget reached")
            if self._stop_at is not None and time.monotonic() >= self._stop_at:
                return Outcome(idx, spec.run_id, attempt, "skipped", note="time is up")
            o = self.execute(idx, spec, attempt)
            if o.status == "done" or attempt >= MAX_ATTEMPTS:
                return o
            if o.ending == "provider_error" and attempt >= 2:
                return o
            attempt += 1

    def _over_budget(self) -> bool:
        if self.budget_inr is None:
            return False
        if not self._budget_hit.is_set() and \
                self.results.spent_inr(self.experiment_id) >= self.budget_inr:
            self._budget_hit.set()
        return self._budget_hit.is_set()

    def execute(self, idx: int, spec: RunSpec, attempt: int) -> Outcome:
        """One attempt: Section 6.2, steps 1 to 16."""
        sid = service_run_id(spec.run_id, attempt)
        started_at, t0 = now(), time.perf_counter()
        svc, prof = self.services, PROFILES[spec.profile]
        try:
            svc.create(sid, spec.task, spec.condition, spec.seed)          # steps 1-2
        except (InfrastructureError, httpx.HTTPError) as exc:
            self._write_excluded(idx, spec, attempt, f"infrastructure: {exc}", started_at)
            return Outcome(idx, spec.run_id, attempt, "excluded", note=str(exc)[:120])

        if spec.mcp:
            tools: Any = McpTools(sid, svc.proxy_url + "/mcp")
        else:
            from study.tools import make_tools
            tools = make_tools(sid, proxy_url=svc.proxy_url, a4=prof.a4, a5=prof.a5, key=prof.key)
        endpoint = ModelEndpoint(spec.model, svc.model_url(sid),
                                 (svc.models.get(spec.model) or {}).get("context_window"))
        box: dict[str, Any] = {}

        def target() -> None:
            try:
                box["result"] = run_agent(spec.framework, prof, self.tasks[spec.task].request,
                                          tools, endpoint)
            except InfrastructureError as exc:
                box["infra"] = exc
            except BaseException as exc:                 # a bug in our code: report it
                box["bug"] = exc

        worker = threading.Thread(target=target, name=f"run {sid}", daemon=True)
        worker.start()
        # a slow model may have a longer limit of its own (models.yaml: time_limit_s)
        limit = float((svc.models.get(spec.model) or {}).get("time_limit_s") or self.time_limit_s)
        worker.join(limit)
        if worker.is_alive():                                              # the 600 s limit
            # Stop the model side only: the agent's next model call is refused, so it ends after
            # at most the one tool call in flight. The run is then collected as usual and closed
            # at the chaos proxy, which keeps its replies until then.
            svc.stop_model(sid)
            worker.join(30)
            info = {"still_running_after_close": True} if worker.is_alive() else {}
            result = AgentRun("capped", None, f"runner time limit of {limit:g} s",
                              info=info)
        elif "bug" in box:
            svc.close(sid)
            raise RuntimeError(f"{sid}: the runner or an adapter failed") from box["bug"]
        elif "infra" in box:
            svc.close(sid)
            self._write_excluded(idx, spec, attempt, f"infrastructure: {box['infra']}", started_at)
            return Outcome(idx, spec.run_id, attempt, "excluded", note=str(box["infra"])[:120])
        else:
            result = box["result"]
        wall = round(time.perf_counter() - t0, 3)

        try:                                                              # step 15: collect
            replies = svc.replies(sid) if spec.mcp else []
            decisions = svc.decisions(sid)
            svc.close(sid)
            state = svc.crm_state(sid)
            model_rows = svc.model_calls(sid)
        except (InfrastructureError, httpx.HTTPError) as exc:
            self._write_excluded(idx, spec, attempt, f"infrastructure: collect: {exc}", started_at)
            return Outcome(idx, spec.run_id, attempt, "excluded", note=str(exc)[:120])
        finally:
            if hasattr(tools, "close"):
                tools.close()

        if spec.mcp:
            tool_rows = mcp_tool_calls(replies)
        else:
            tool_rows = [{"i": c.i, "tool": c.tool, "args": c.args, "result": c.result,
                          "is_error": c.is_error, "http_status": c.http_status,
                          "retried": c.retried, "source": "tool_layer"} for c in tools.calls]
        verdict = check(self.tasks[spec.task], state, result.final_text)  # step 16
        excluded = result.ending == "provider_error"
        run_row = {
            "run_id": spec.run_id, "attempt": attempt, "framework": spec.framework,
            "profile": spec.profile, "mcp": int(spec.mcp), "model": spec.model,
            "task": spec.task, "condition": spec.condition, "seed": spec.seed,
            "order_index": idx, "service_run_id": sid, "started_at": started_at,
            "finished_at": now(), "wall_s": wall, "ending": result.ending,
            "error": result.error, "final_text": result.final_text,
            "claim": parse_claim(result.final_text), "answer": parse_answer(result.final_text),
            "steps": sum(1 for m in model_rows if m.get("error") not in ("cap", "closed")),
            "info": json.dumps(result.info, sort_keys=True) if result.info else None,
            "excluded": int(excluded),
            "reason": "provider error: repeated once as the next attempt" if excluded else None,
        }
        self.results.write_run(self.experiment_id, run_row, model_calls=model_rows,
                               tool_calls=tool_rows, decisions=decisions,
                               crm_writes=state["crm_writes"], check=verdict.row())
        return Outcome(idx, spec.run_id, attempt, "excluded" if excluded else "done",
                       result.ending, run_row["claim"], verdict.passed, wall)

    def _write_excluded(self, idx: int, spec: RunSpec, attempt: int, reason: str,
                        started_at: str | None = None) -> None:
        self.results.write_run(self.experiment_id, {
            "run_id": spec.run_id, "attempt": attempt, "framework": spec.framework,
            "profile": spec.profile, "mcp": int(spec.mcp), "model": spec.model, "task": spec.task,
            "condition": spec.condition, "seed": spec.seed, "order_index": idx,
            "service_run_id": service_run_id(spec.run_id, attempt),
            "started_at": started_at or now(), "excluded": 1, "reason": reason[:500]})


# -- command line ------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", required=True, help="experiment ID, also its data folder name")
    ap.add_argument("--kind", required=True, choices=list(KINDS))
    ap.add_argument("--models", required=True, help="comma-separated aliases from models.yaml")
    ap.add_argument("--grid-seed", type=int, required=True)
    ap.add_argument("--budget-inr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="run at most this many now")
    ap.add_argument("--only-model", default=None, help="do only this model's part of the grid here")
    ap.add_argument("--only-seeds", default="", help="do only these seeds' part, e.g. 1,2")
    ap.add_argument("--stop-after-min", type=float, default=None,
                    help="start no run after this many minutes; run the same command again to go on")
    ap.add_argument("--time-limit", type=float, default=TIME_LIMIT_S)
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--dry-run", action="store_true", help="check the grid and stop")
    args = ap.parse_args(argv)

    from study.services import Stack

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("crewai").setLevel(logging.ERROR)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    grid = shuffled(expand(args.kind, models), args.grid_seed)
    check_ids(grid)
    if args.dry_run:
        print(f"{args.kind} on {models}: {len(grid)} runs; config_hash {config_hash()[:12]}")
        for spec in grid[:5]:
            print("  ", spec.run_id)
        return 0
    data_dir = Path(args.data_root) / args.experiment
    results = Results(Path(args.data_root) / "results.db")
    with Stack(data_dir) as stack, Services.of(stack) as services:
        runner = Runner(results=results, services=services,
                        experiment_id=args.experiment, kind=args.kind, models=models,
                        grid_seed=args.grid_seed, budget_inr=args.budget_inr,
                        workers=args.workers, time_limit_s=args.time_limit)
        tally = runner.run(limit=args.limit, only_model=args.only_model,
                           only_seeds=[int(s) for s in args.only_seeds.split(",") if s.strip()],
                           stop_after_s=None if args.stop_after_min is None else 60 * args.stop_after_min)
    print(dict(tally))
    return 0


if __name__ == "__main__":
    sys.exit(main())
