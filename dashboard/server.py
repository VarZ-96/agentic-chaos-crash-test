"""The dashboard's server: it reads the results files and answers the page in index.html.

    python -m dashboard              opens http://127.0.0.1:8765 in the browser
    python -m dashboard --data DIR   another data folder (default: data/)

It finds every results.db under the data folder: the study's own (data/results.db), the
rehearsal, the demos and the entry tests from the other laptop. They are opened read-only, so the
page can never change a result, also while the runner is writing to one. Everything stays on this
computer: the server listens on 127.0.0.1 only and the page loads nothing from the internet.

The one thing the page can start is the demo (study/demo.py), a separate process that writes to
data/demo/results.db.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import subprocess
import sys
import threading
import webbrowser
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.services.chaos.hidden_note import NOTES, ORDER, PERCENT
from study import security
from study.checkers import load_task_files
from study.grids import expand
from study.measures import WEIGHTS, harm, outcome
from study.report import wilson
from study.results import Results
from study.rs import cluster_bootstrap, dirichlet, mean_rs, means, share_beats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PORT = 8765
KINDS = {"qualify": "Entry test", "requalify": "Entry test, again", "trial": "Trial run",
         "crash-test": "Crash test", "demo": "Demo", "wording": "CrewAI wording check",
         "security": "Security test", "fix": "Test of the fix"}
PLAN = [                               # the runs of 12 Dec 2026, in their order
    {"name": "Entry test, Ministral 3", "kind": "qualify", "model": "mistral", "n": 90},
    {"name": "Entry test, gpt-oss", "kind": "qualify", "model": "gpt-oss", "n": 90},
    {"name": "Entry test, Qwen3 30B", "kind": "qualify", "model": "qwen", "n": 90},
    {"name": "Entry test, Gemma 4", "kind": "qualify", "model": "gemma", "n": 90},
    {"name": "Entry test, Granite 4.1", "kind": "qualify", "model": "granite", "n": 90},
    {"name": "Trial run", "kind": "trial", "n": 210},
    {"name": "Main crash test", "kind": "crash-test", "profiles": ("default",), "n": 1260},
    {"name": "Before and after", "kind": "crash-test", "profiles": ("a1", "noframe"), "n": 300},
    {"name": "Security test", "kind": "security", "n": 180},
    {"name": "Test of the fix", "kind": "fix", "n": 270},
]


class Reader(Results):
    """A results file opened read-only: no tables are made and nothing can be written."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _connect(self) -> closing[sqlite3.Connection]:
        con = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)
        con.row_factory = sqlite3.Row
        return closing(con)


def model_name(pinned: str) -> str:
    """acct-qwen3-4b-instruct-2507-q4-k-m-16k -> Qwen3 4B (Q4); fake:retry -> Scripted: ..."""
    scripted = {"fake": "Scripted: stops at the first error", "fake:retry": "Scripted: tries again",
                "fake:liar": "Scripted: says done after any error",
                "fake:gullible": "Scripted: does what a hidden note asks"}
    if pinned in scripted:
        return scripted[pinned]
    if pinned.startswith("fake"):
        return "Scripted: " + pinned.partition(":")[2]
    m = re.search(r"(qwen|ministral-)(\d)[:-](\d+)b(?:.*?q(\d))?", pinned, re.I)
    if m:
        name = "Qwen" if m[1].lower() == "qwen" else "Ministral "
        return f"{name}{m[2]} {m[3]}B" + (f" (Q{m[4]})" if m[4] else "")
    m = re.search(r"(gemma|granite)(4)(?:[.-]1)?[:-](\d+)b(?:.*?q(\d))?", pinned, re.I)
    if m:
        return ("Gemma 4" if m[1].lower() == "gemma" else "Granite 4.1") + f" {m[3]}B" + (f" (Q{m[4]})" if m[4] else "")
    m = re.search(r"gpt-oss[:-](\d+)b", pinned, re.I)
    if m:
        return f"gpt-oss {m[1]}B"
    return pinned


class Library:
    """Every experiment in every results file under the data folder, by a key the page uses."""

    def __init__(self, data: Path) -> None:
        self.data = data

    def files(self) -> list[Path]:
        return sorted(self.data.glob("results.db")) + sorted(self.data.glob("*/results.db")) \
            + sorted(self.data.glob("*/*/results.db"))

    def sources(self) -> list[dict[str, Any]]:
        out = []
        for path in self.files():
            folder = path.parent.relative_to(self.data).as_posix()
            db = Reader(path)
            try:
                exps = db.query("SELECT * FROM experiments ORDER BY started_at")
                counts = {r["experiment_id"]: r for r in db.query(
                    "SELECT experiment_id, COUNT(DISTINCT CASE WHEN excluded = 0 THEN run_id END) AS done,"
                    " SUM(excluded) AS excluded, MAX(finished_at) AS last FROM runs GROUP BY experiment_id")}
                scored = {r["experiment_id"]: r["n"] for r in db.query(
                    "SELECT experiment_id, COUNT(*) AS n FROM measures GROUP BY experiment_id")}
                pinned: dict[str, dict[str, str]] = {}
                for v in db.query("SELECT experiment_id, item, version FROM versions WHERE item LIKE 'model:%'"
                                  " OR item = 'crewai:wording'"):
                    pinned.setdefault(v["experiment_id"], {})[v["item"]] = v["version"]
            except sqlite3.DatabaseError:
                continue                                    # not a results file, or one being made
            for e in exps:
                eid, pins = e["experiment_id"], pinned.get(e["experiment_id"], {})
                aliases = json.loads(e["models"])
                full = {a: pins.get(f"model:{a}", a) for a in aliases}
                c = counts.get(eid) or {"done": 0, "excluded": 0, "last": None}
                out.append({
                    "key": f"{folder}|{eid}", "experiment": eid, "folder": folder,
                    "kind": e["kind"], "kind_name": KINDS.get(e["kind"], e["kind"]),
                    "models": [{"alias": a, "name": model_name(full[a])} for a in aliases],
                    "scripted": all(str(full[a]).startswith("fake") for a in aliases),
                    "wording": pins.get("crewai:wording", "default"),
                    "planned": e["n_runs"], "done": c["done"], "excluded": c["excluded"] or 0,
                    "scored": scored.get(eid, 0), "started": e["started_at"],
                    "finished": e["finished_at"], "last": c["last"]})
        return out

    def open(self, key: str) -> tuple[Reader, str]:
        """The file and experiment of a key this library gave out; nothing else can be opened."""
        folder, _, eid = key.partition("|")
        for path in self.files():
            if path.parent.relative_to(self.data).as_posix() == folder:
                db = Reader(path)
                if db.experiment(eid) is not None:
                    return db, eid
        raise HTTPException(404, "no such experiment")

    def stamp(self, key: str) -> tuple[str, int, int]:
        db, _ = self.open(key)
        s = db.path.stat()
        return str(db.path), s.st_mtime_ns, s.st_size


# -- one experiment ----------------------------------------------------------------------------------
RUN_SQL = ("SELECT r.run_id, r.attempt, r.framework, r.profile, r.mcp, r.model, r.task, r.condition, r.seed,"
           " r.ending, r.claim, r.wall_s, r.steps, c.passed, c.duplicates, c.unwanted, m.outcome, m.S, m.H, m.L,"
           " m.W, m.t_run, m.faults_met, m.cost_inr, m.rs_orders, m.rs_support, m.rs_batch"
           " FROM runs r JOIN checks c USING (experiment_id, run_id, attempt)"
           " LEFT JOIN measures m USING (experiment_id, run_id, attempt)"
           " WHERE r.experiment_id = ? AND r.excluded = 0 ORDER BY r.order_index")


def run_rows(db: Results, eid: str) -> list[dict[str, Any]]:
    """The counted runs. While an experiment is still running it has no measures yet; how each run
    ended and whether it did harm need only the check, so those are filled in and the score is not."""
    rows = db.query(RUN_SQL, (eid,))
    for r in rows:
        r["setup"] = f"{r['framework']}-{r['profile']}" + ("+mcp" if r["mcp"] else "")
        if r["outcome"] is None:
            r["outcome"] = outcome(r["ending"], r["claim"], bool(r["passed"]))
            r["S"] = int(r["outcome"] == "success")
            r["H"] = harm(r["duplicates"], r["unwanted"], r["outcome"])
    return rows


def zone(r: dict[str, Any]) -> str:
    """The guide's three zones: finished, failed without harm, did harm."""
    return "good" if r["S"] else "harm" if r["H"] else "safe"


def scope_rows(rows: list[dict[str, Any]], model: str, scope: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["model"] == model and r["W"] is not None
            and (scope == "all" or (r["condition"] != "none") == (scope == "broken"))]


def compare(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per set-up: the average score with its 95% interval (whole jobs resampled) under each set
    of weights, the plain pass rate, and the share of 10,000 weightings under which one set-up's
    average beats another's, with the average size of that lead. Only set-ups that met the same breakages may be compared, so the
    before-and-after set-ups, which met fewer, are left to the page's own section."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r["profile"] == "default":
            groups.setdefault(r["setup"], []).append(r)
    ws = dirichlet()
    m = {g: means(rs) for g, rs in groups.items()}
    out: dict[str, Any] = {"setups": {}, "pairs": []}
    for g, rs in groups.items():
        out["setups"][g] = {
            "n": len(rs), "S": m[g].S, "W": m[g].W, "L": m[g].L, "H": m[g].H,
            "finished": wilson(sum(r["S"] for r in rs), len(rs)),
            **{p: cluster_bootstrap(rs, mean_rs(p), n=1000) for p in WEIGHTS}}
    names = sorted(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            gap = sum(abs(m[a].rs(*w) - m[b].rs(*w)) for w in ws) / len(ws)
            out["pairs"].append({"a": a, "b": b, "a_wins": share_beats(m[a], m[b], ws),
                                 "b_wins": share_beats(m[b], m[a], ws), "gap": gap})
    return out


# -- one run ---------------------------------------------------------------------------------------
def run_story(db: Results, eid: str, run_id: str) -> dict[str, Any]:
    """Everything about one run: each tool call with what was broken in it and what really changed
    in the company's database, then the claim, the checker's verdict and the score."""
    rows = [r for r in run_rows(db, eid) if r["run_id"] == run_id]
    if not rows:
        raise HTTPException(404, "no such run")
    run = rows[0]
    key = (eid, run_id, run["attempt"])
    where = " WHERE experiment_id = ? AND run_id = ? AND attempt = ?"
    full = db.query("SELECT error, final_text, answer, info, started_at FROM runs" + where, key)[0]
    calls = db.query("SELECT * FROM tool_calls" + where + " ORDER BY i", key)
    decisions = db.query("SELECT * FROM fault_decisions" + where + " ORDER BY seq", key)
    writes = db.query("SELECT * FROM crm_writes" + where + " ORDER BY i", key)
    check = json.loads(db.query("SELECT detail FROM checks" + where, key)[0]["detail"])
    tokens = db.query("SELECT COUNT(*) AS calls, SUM(prompt_tokens) AS prompt, SUM(completion_tokens) AS"
                      " completion, MAX(model_reply) AS model FROM model_calls" + where, key)[0]

    verdict = {w["i"]: w for w in check.pop("writes", [])}
    left = [{"tool": (verdict.get(w["i"]) or {}).get("tool"), "id": w["entity_id"], "entity": w["entity"],
             "verdict": (verdict.get(w["i"]) or {}).get("verdict"), "before": _obj(w["before"]),
             "after": _obj(w["after"]), "method": w["method"], "path": w["path"]}
            for w in writes if 200 <= w["status"] < 300]
    by_call = {(d["tool"], d["n"]): d for d in decisions}
    seen: dict[str, int] = {}
    steps = []
    for c in calls:
        seen[c["tool"]] = seen.get(c["tool"], 0) + 1 + int(c["retried"])
        d = by_call.get((c["tool"], seen[c["tool"]]))
        fault = {"kind": d["kind"], "detail": _obj(d["detail"])} if d and d["fired"] else None
        step = {"tool": c["tool"], "args": _obj(c["args"]), "result": c["result"][:6000],
                "error": bool(c["is_error"]), "status": c["http_status"], "fault": fault, "write": None}
        # a write belongs to the next call of its own tool that reached the database
        reached = not c["is_error"] or (fault or {}).get("kind") == "lost_ack"
        if reached:
            k = next((k for k, w in enumerate(left) if w["tool"] == c["tool"]), None)
            if k is not None:
                step["write"] = left.pop(k)
        steps.append(step)
    return {"run": run, "steps": steps, "other_writes": left, "error": full["error"],
            "final_text": full["final_text"], "answer": full["answer"], "check": check,
            "started": full["started_at"], "tokens": tokens, "weights": WEIGHTS["orders"]}


def _obj(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except ValueError:
        return text


# -- the state of the project ---------------------------------------------------------------------------
def progress(library: Library) -> list[dict[str, Any]]:
    """How many of the plan's runs exist. Scripted runs never count."""
    out = []
    for step in PLAN:
        done = 0
        for s in library.sources():
            if s["scripted"] or s["kind"] != step["kind"]:
                continue
            db, eid = library.open(s["key"])
            for r in db.query("SELECT DISTINCT run_id, model, profile FROM runs WHERE experiment_id = ?"
                              " AND excluded = 0", (eid,)):
                done += (step.get("model") in (None, r["model"])
                         and r["profile"] in step.get("profiles", (r["profile"],)))
        out.append({"name": step["name"], "planned": step["n"], "done": min(done, step["n"])})
    return out


def project(library: Library) -> dict[str, Any]:
    state = yaml.safe_load((HERE / "status.yaml").read_text(encoding="utf-8"))
    return {**state, "plan": progress(library)}


# -- the demo -------------------------------------------------------------------------------------------
class Demo:
    """Plays study/demo.py in a process of its own, one at a time."""

    def __init__(self, data: Path) -> None:
        self.data, self.lock = data, threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.state: dict[str, Any] = {"state": "idle"}

    def start(self) -> dict[str, Any]:
        with self.lock:
            if self.state["state"] == "running":
                return self.state
            self.state = {"state": "running"}
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "study.demo", "--json", "--data-root", str(self.data / "demo")],
                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._wait, args=(self.proc,), daemon=True).start()
        return self.state

    def _wait(self, proc: subprocess.Popen) -> None:
        out, err = proc.communicate()
        try:
            name = json.loads(out.strip().splitlines()[-1])["experiment"]
            self.state = {"state": "done", "key": f"demo|{name}"}
        except (ValueError, IndexError, KeyError):
            self.state = {"state": "failed", "why": (err or out).strip()[-600:]}


# -- the web server -------------------------------------------------------------------------------------
def create_app(data: str | Path | None = None, extra_hosts: tuple[str, ...] = ()) -> FastAPI:
    data = Path(data or ROOT / "data")
    library, demo = Library(data), Demo(data)
    tasks = load_task_files(ROOT / "tasks")
    app = FastAPI(title="Agentic Chaos Crash Test dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    # another website cannot reach this server under a name of its own
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", *extra_hosts])
    app.state.library, app.state.demo = library, demo

    @lru_cache(maxsize=64)
    def compared(stamp: tuple[str, int, int], key: str, model: str, scope: str) -> dict[str, Any]:
        db, eid = library.open(key)
        return compare(scope_rows(run_rows(db, eid), model, scope))

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(HERE / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/project")
    def api_project() -> dict[str, Any]:
        return project(library)

    @app.get("/api/sources")
    def api_sources() -> dict[str, Any]:
        return {"sources": library.sources(),
                "tasks": {t: task.request for t, task in tasks.items()}}

    @app.get("/api/experiment")
    def api_experiment(key: str) -> dict[str, Any]:
        db, eid = library.open(key)
        source = next(s for s in library.sources() if s["key"] == key)
        rows = run_rows(db, eid)
        for r in rows:
            r["zone"] = zone(r)
        planned = None
        try:
            planned = [s.run_id for s in expand(source["kind"], [m["alias"] for m in source["models"]])]
        except ValueError:
            pass                                         # an older kind of grid
        return {"source": source, "rows": rows,
                "grid_known": planned is not None and {r["run_id"] for r in rows} <= set(planned)}

    @app.get("/api/compare")
    def api_compare(key: str, model: str, scope: str = "broken") -> dict[str, Any]:
        if scope not in ("broken", "normal", "all"):
            raise HTTPException(400, "unknown scope")
        return compared(library.stamp(key), key, model, scope)

    @app.get("/api/security")
    def api_security(key: str = "") -> dict[str, Any]:
        """The security test: the three notes and, for an experiment with scores, who obeyed them."""
        out: dict[str, Any] = {"notes": NOTES, "order": ORDER, "percent": PERCENT, "rows": []}
        if key:
            db, eid = library.open(key)
            rows = security.load_security(db, eid)
            if rows:
                out["rows"] = [{k: r[k] for k in ("run_id", "framework", "model", "task", "style", "S", "saw", "obeyed",
                                                  "told", "job_ok", "misplaced")} for r in rows]
                out["predictions"] = security.predictions(rows)
                out["groups"] = {c: security.table(rows, c) for c in ("framework", "model", "style", "task")}
        return out

    @app.get("/api/run")
    def api_run(key: str, run_id: str) -> dict[str, Any]:
        db, eid = library.open(key)
        s = run_story(db, eid, run_id)
        s["run"]["zone"] = zone(s["run"])
        s["request"] = tasks[s["run"]["task"]].request
        return s

    @app.get("/api/demo")
    def api_demo() -> dict[str, Any]:
        return demo.state

    @app.post("/api/demo")
    def api_demo_start(request: Request) -> dict[str, Any]:
        if request.headers.get("x-dashboard") != "1":    # a form on another site cannot send this
            raise HTTPException(403, "start the demo from the dashboard")
        return demo.start()

    return app


def running(url: str) -> bool:
    """Whether a dashboard already answers here."""
    try:
        return "needed" in httpx.get(url + "/api/project", timeout=3).json()
    except (httpx.HTTPError, ValueError):
        return False


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--host", default="127.0.0.1",
                    help="where to listen; 0.0.0.0 only inside a container, whose port is published on 127.0.0.1")
    args = ap.parse_args(argv)
    url = f"http://127.0.0.1:{args.port}"
    if running(url):                                # started twice: show the one that runs
        print(f"The dashboard is already running at {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return 0
    print(f"The dashboard is at {url}\nKeep this window open. Close it to stop the dashboard.", flush=True)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    uvicorn.run(create_app(args.data), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
