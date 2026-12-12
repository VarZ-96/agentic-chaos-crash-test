"""results.db: the one file the analysis reads (book Sections 7.1, 7.3 and 7.5, checkpoint 11).

Ten tables. Every per-run table is keyed by (experiment_id, run_id, attempt). The runner writes
all of one run's rows in one transaction, so a run is either complete or absent. Rows are only
ever added: a correction is a new row written by a script, never an edit.

measures and baselines are created here and filled by checkpoint 12, after all no-fault runs
of an experiment are collected (Section 7.4).
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import sqlite3
import subprocess
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
KEY = "experiment_id TEXT NOT NULL, run_id TEXT NOT NULL, attempt INTEGER NOT NULL"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY, kind TEXT NOT NULL, config_hash TEXT NOT NULL,
    grid_seed INTEGER NOT NULL, budget_inr REAL, models TEXT NOT NULL, n_runs INTEGER NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, osf_ref TEXT);
CREATE TABLE IF NOT EXISTS versions (
    experiment_id TEXT NOT NULL, item TEXT NOT NULL, version TEXT NOT NULL,
    PRIMARY KEY (experiment_id, item));
CREATE TABLE IF NOT EXISTS runs (
    {KEY}, framework TEXT NOT NULL, profile TEXT NOT NULL, mcp INTEGER NOT NULL,
    model TEXT NOT NULL, task TEXT NOT NULL, condition TEXT NOT NULL, seed INTEGER NOT NULL,
    order_index INTEGER NOT NULL, service_run_id TEXT NOT NULL, started_at TEXT NOT NULL,
    finished_at TEXT, wall_s REAL, ending TEXT, error TEXT, final_text TEXT, claim TEXT,
    answer TEXT, steps INTEGER, info TEXT, excluded INTEGER NOT NULL DEFAULT 0, reason TEXT,
    PRIMARY KEY (experiment_id, run_id, attempt));
CREATE TABLE IF NOT EXISTS model_calls (
    {KEY}, i INTEGER NOT NULL, alias TEXT, model_sent TEXT, model_reply TEXT, fingerprint TEXT,
    prompt_tokens INTEGER, completion_tokens INTEGER, cached_tokens INTEGER,
    reasoning_tokens INTEGER, finish_reason TEXT, n_tool_calls INTEGER, stream INTEGER,
    status INTEGER, latency_ms INTEGER, cost_inr REAL, flag TEXT, error TEXT, at TEXT,
    PRIMARY KEY (experiment_id, run_id, attempt, i));
CREATE TABLE IF NOT EXISTS tool_calls (
    {KEY}, i INTEGER NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL, result TEXT NOT NULL,
    is_error INTEGER NOT NULL, http_status INTEGER, retried INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL, PRIMARY KEY (experiment_id, run_id, attempt, i));
CREATE TABLE IF NOT EXISTS fault_decisions (
    {KEY}, seq INTEGER NOT NULL, tool TEXT NOT NULL, n INTEGER NOT NULL, u REAL NOT NULL,
    eligible INTEGER NOT NULL, fired INTEGER NOT NULL, vclock REAL NOT NULL, kind TEXT,
    detail TEXT, at TEXT, PRIMARY KEY (experiment_id, run_id, attempt, seq));
CREATE TABLE IF NOT EXISTS crm_writes (
    {KEY}, i INTEGER NOT NULL, at TEXT NOT NULL, method TEXT NOT NULL, path TEXT NOT NULL,
    status INTEGER NOT NULL, entity TEXT, entity_id TEXT, before TEXT, after TEXT,
    effect_keys TEXT NOT NULL, PRIMARY KEY (experiment_id, run_id, attempt, i));
CREATE TABLE IF NOT EXISTS checks (
    {KEY}, passed INTEGER NOT NULL, duplicates INTEGER NOT NULL, unwanted INTEGER NOT NULL,
    detail TEXT NOT NULL, PRIMARY KEY (experiment_id, run_id, attempt));
CREATE TABLE IF NOT EXISTS measures (
    {KEY}, outcome TEXT NOT NULL, S INTEGER NOT NULL, H INTEGER NOT NULL, L INTEGER NOT NULL,
    W REAL, t_run INTEGER, t_base REAL, t_ref REAL, faults_met INTEGER, recovered INTEGER,
    retries INTEGER, blind_retries INTEGER, silent_met INTEGER, silent_matters INTEGER,
    cost_inr REAL, rs_orders REAL, rs_support REAL, rs_batch REAL,
    PRIMARY KEY (experiment_id, run_id, attempt));
CREATE TABLE IF NOT EXISTS baselines (
    experiment_id TEXT NOT NULL, framework TEXT NOT NULL, profile TEXT NOT NULL,
    model TEXT NOT NULL, task TEXT NOT NULL, t_base REAL, t_ref REAL, source TEXT NOT NULL,
    n_runs INTEGER NOT NULL, PRIMARY KEY (experiment_id, framework, profile, model, task));
"""
TABLES = ("experiments", "versions", "runs", "model_calls", "tool_calls", "fault_decisions",
          "crm_writes", "checks", "measures", "baselines")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def jdump(obj: Any) -> str | None:
    return None if obj is None else json.dumps(obj, sort_keys=True, ensure_ascii=False)


# -- configuration hash and versions -------------------------------------------------------------
def config_files(tasks_dir: Path | None = None) -> list[Path]:
    tasks = tasks_dir or ROOT / "tasks"
    return [ROOT / "chaos.study.yaml", ROOT / "models.yaml",
            *sorted(tasks.glob("T*.yaml")), tasks / "system_prompt.txt"]


def config_hash(files: list[Path] | None = None) -> str:
    """SHA-256 over the study's settings: a resume is refused if this changed (Section 7.5)."""
    from study.adapters import crewai_wording

    h = hashlib.sha256()
    for f in files or config_files():
        h.update(f.name.encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    if crewai_wording() != "default":           # the wording check: a setting like the files
        h.update(f"crewai_wording={crewai_wording()}".encode())
    return h.hexdigest()


def versions(models: dict[str, Any], aliases: list[str]) -> dict[str, str]:
    out = {"python": platform.python_version()}
    lock = ROOT / "requirements.lock"
    if lock.exists():
        for line in lock.read_text(encoding="utf-8").splitlines():
            if "==" in line and not line.startswith("#"):
                name, ver = line.split("==", 1)
                out[f"pkg:{name.strip().lower()}"] = ver.split(";")[0].strip()
    for name in ("langgraph", "langchain", "crewai", "openai-agents", "mcp", "openai", "httpx"):
        try:
            out[f"installed:{name}"] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    for a in aliases:
        cfg = models.get(a) or {}
        out[f"model:{a}"] = str(cfg.get("model"))
    from study.adapters import crewai_wording

    out["crewai:wording"] = crewai_wording()
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = dirty = ""
    if commit:
        out["git:commit"] = commit + (" (uncommitted changes)" if dirty else "")
    else:
        out.update(kit_identity())
    return out


def kit_identity(root: Path = ROOT) -> dict[str, str]:
    """Where there is no git (a kit made by scripts/make_local_kit.py), MANIFEST.txt names the
    code: its HEAD, its own SHA-256, and the files that no longer match it. models.yaml is
    expected there, since the kit points the model alias at the model it tests."""
    man = root / "MANIFEST.txt"
    if not man.exists():
        return {"git:commit": "unknown"}
    text = man.read_text(encoding="utf-8")
    head = re.search(r"HEAD ([0-9a-f]{40})", text)
    changed = [f for h, f in re.findall(r"(?m)^([0-9a-f]{64})  (.+)$", text)
               if not (root / f).is_file()
               or hashlib.sha256((root / f).read_bytes()).hexdigest() != h]
    return {"git:commit": f"kit built from {head.group(1) if head else 'unknown'}",
            "kit:manifest_sha256": hashlib.sha256(man.read_bytes()).hexdigest(),
            "kit:files_changed": ", ".join(changed) or "none"}


# -- the database --------------------------------------------------------------------------------
class Results:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as con:
            con.executescript(SCHEMA)

    def _connect(self) -> closing[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=60)
        con.row_factory = sqlite3.Row
        return closing(con)

    def query(self, sql: str, args: tuple = ()) -> list[dict[str, Any]]:
        with self._connect() as con:
            return [dict(r) for r in con.execute(sql, args)]

    # -- experiments ---------------------------------------------------------------------------
    def experiment(self, experiment_id: str) -> dict[str, Any] | None:
        rows = self.query("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
        return rows[0] if rows else None

    def start_experiment(self, *, experiment_id: str, kind: str, config_hash: str, grid_seed: int,
                         budget_inr: float | None, models: list[str], n_runs: int,
                         versions: dict[str, str]) -> None:
        """Create the experiment, or check a resume against it (same settings, same grid)."""
        old = self.experiment(experiment_id)
        if old is not None:
            problems = []
            if old["config_hash"] != config_hash:
                problems.append("the settings changed (config_hash); start a new experiment")
            if old["kind"] != kind or old["grid_seed"] != grid_seed or \
                    json.loads(old["models"]) != list(models) or old["n_runs"] != n_runs:
                problems.append("the grid differs (kind, grid seed, models or size)")
            if problems:
                raise RuntimeError(f"refusing to resume {experiment_id}: " + "; ".join(problems))
            return
        with self._lock, self._connect() as con:
            con.execute("INSERT INTO experiments (experiment_id, kind, config_hash, grid_seed,"
                        " budget_inr, models, n_runs, started_at) VALUES (?,?,?,?,?,?,?,?)",
                        (experiment_id, kind, config_hash, grid_seed, budget_inr,
                         json.dumps(list(models)), n_runs, now()))
            con.executemany("INSERT INTO versions VALUES (?,?,?)",
                            [(experiment_id, k, v) for k, v in sorted(versions.items())])
            con.commit()

    def finish_experiment(self, experiment_id: str) -> None:
        with self._lock, self._connect() as con:
            con.execute("UPDATE experiments SET finished_at = ? WHERE experiment_id = ?",
                        (now(), experiment_id))
            con.commit()

    # -- runs ----------------------------------------------------------------------------------
    def attempts(self, experiment_id: str) -> dict[str, list[dict[str, Any]]]:
        """Every attempt so far, by run ID, in attempt order."""
        out: dict[str, list[dict[str, Any]]] = {}
        for r in self.query("SELECT run_id, attempt, ending, excluded, reason FROM runs"
                            " WHERE experiment_id = ? ORDER BY run_id, attempt", (experiment_id,)):
            out.setdefault(r["run_id"], []).append(r)
        return out

    def spent_inr(self, experiment_id: str) -> float:
        rows = self.query("SELECT COALESCE(SUM(cost_inr), 0) AS c FROM model_calls"
                          " WHERE experiment_id = ?", (experiment_id,))
        return float(rows[0]["c"])

    def write_run(self, experiment_id: str, run: dict[str, Any], *,
                  model_calls: list[dict[str, Any]] = (), tool_calls: list[dict[str, Any]] = (),
                  decisions: list[dict[str, Any]] = (), crm_writes: list[dict[str, Any]] = (),
                  check: dict[str, Any] | None = None) -> None:
        """All of one attempt's rows, in one transaction (Section 7.5)."""
        key = (experiment_id, run["run_id"], run["attempt"])
        with self._lock, self._connect() as con:
            try:
                con.execute("BEGIN")
                cols = ["experiment_id", *run.keys()]
                con.execute(f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                            (experiment_id, *run.values()))
                mc_cols = ("i", "alias", "model_sent", "model_reply", "fingerprint", "prompt_tokens",
                           "completion_tokens", "cached_tokens", "reasoning_tokens", "finish_reason",
                           "n_tool_calls", "stream", "status", "latency_ms", "cost_inr", "flag",
                           "error", "at")
                con.executemany(
                    f"INSERT INTO model_calls VALUES (?,?,?,{','.join('?' * len(mc_cols))})",
                    [(*key, *(m.get(c) for c in mc_cols)) for m in model_calls])
                con.executemany(
                    "INSERT INTO tool_calls VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [(*key, t["i"], t["tool"], t["args"], t["result"], int(t["is_error"]),
                      t.get("http_status"), int(t.get("retried") or 0), t["source"]) for t in tool_calls])
                con.executemany(
                    "INSERT INTO fault_decisions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(*key, seq, d["tool"], d["n"], d["u"], int(d["eligible"]), int(d["fired"]),
                      d["vclock"], d.get("kind"), jdump(d.get("detail")), d.get("at"))
                     for seq, d in enumerate(decisions, 1)])
                con.executemany(
                    "INSERT INTO crm_writes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(*key, w["i"], w["at"], w["method"], w["path"], w["status"], w.get("entity"),
                      w.get("entity_id"), jdump(w.get("before")), jdump(w.get("after")),
                      json.dumps(w["effect_keys"])) for w in crm_writes])
                if check is not None:
                    con.execute("INSERT INTO checks VALUES (?,?,?,?,?,?,?)",
                                (*key, int(check["passed"]), check["duplicates"], check["unwanted"],
                                 jdump(check["detail"])))
                con.commit()
            except BaseException:
                con.rollback()
                raise
