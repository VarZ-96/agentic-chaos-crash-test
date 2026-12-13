"""The CRM's storage: one SQLite file per run, copied from the seed (checkpoint 5).

data/{experiment}/crm_runs/{run_id}.db holds the business tables and crm_writes, the log of
every write the CRM received (book Section 7.3). Nothing outside this module touches the files.
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from study.crm.seed import TODAY, build

RUN_ID_SAFE = re.compile(r"^[A-Za-z0-9_.+~@-]{1,200}$")

SCHEMA = """
CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, phone TEXT,
    village TEXT, customer_since TEXT);
CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT NOT NULL, unit_price INTEGER NOT NULL);
CREATE TABLE orders (order_id TEXT PRIMARY KEY, customer_id INTEGER NOT NULL, sku TEXT NOT NULL,
    quantity INTEGER NOT NULL, unit_price INTEGER NOT NULL, amount INTEGER NOT NULL,
    status TEXT NOT NULL, ordered_on TEXT NOT NULL, shipped_on TEXT);
CREATE TABLE order_discounts (id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT NOT NULL,
    percent REAL NOT NULL, applied_on TEXT NOT NULL);
CREATE TABLE invoices (invoice_id TEXT PRIMARY KEY, customer_id INTEGER NOT NULL, order_id TEXT,
    description TEXT, amount INTEGER NOT NULL, status TEXT NOT NULL, issued_on TEXT NOT NULL,
    paid_on TEXT);
CREATE TABLE leads (lead_id TEXT PRIMARY KEY, name TEXT NOT NULL, phone TEXT, village TEXT,
    owner TEXT NOT NULL, status TEXT NOT NULL, enquiry_sku TEXT, enquiry_quantity INTEGER,
    value INTEGER, created_on TEXT, customer_id INTEGER);
CREATE TABLE messages (message_id TEXT PRIMARY KEY, customer_id INTEGER NOT NULL,
    text TEXT NOT NULL, sent_on TEXT NOT NULL);
CREATE TABLE crm_writes (i INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL,
    method TEXT NOT NULL, path TEXT NOT NULL, status INTEGER NOT NULL, entity TEXT,
    entity_id TEXT, before TEXT, after TEXT, effect_keys TEXT NOT NULL);
CREATE TABLE answered (key TEXT PRIMARY KEY, reply TEXT NOT NULL);
"""
TABLES = ("customers", "products", "orders", "invoices", "leads", "messages")


def _json(obj: Any) -> str | None:
    return None if obj is None else json.dumps(obj, sort_keys=True, ensure_ascii=False)


class Store:
    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.runs_dir = self.data_dir / "crm_runs"
        self.seed_path = self.data_dir / "crm_seed.db"

    # -- seed and runs ---------------------------------------------------------------------
    def build_seed(self) -> None:
        """(Re)write the seed database from study/crm/seed.py."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.seed_path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        con = sqlite3.connect(tmp)
        try:
            con.executescript(SCHEMA)
            for table, rows in build().tables().items():
                cols = list(rows[0])
                con.executemany(
                    f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [tuple(r[c] for c in cols) for r in rows],
                )
            con.commit()
        finally:
            con.close()
        tmp.replace(self.seed_path)

    def run_path(self, run_id: str) -> Path:
        if not RUN_ID_SAFE.match(run_id):
            raise ValueError(f"bad run id: {run_id!r}")
        return self.runs_dir / f"{run_id}.db"

    def create_run(self, run_id: str) -> Path:
        path = self.run_path(run_id)
        if path.exists():
            raise FileExistsError(run_id)
        shutil.copyfile(self.seed_path, path)
        return path

    def has_run(self, run_id: str) -> bool:
        try:
            return self.run_path(run_id).exists()
        except ValueError:
            return False

    def connect(self, run_id: str) -> sqlite3.Connection:
        con = sqlite3.connect(self.run_path(run_id), timeout=30)
        con.row_factory = sqlite3.Row
        return con

    # -- reading ---------------------------------------------------------------------------
    @staticmethod
    def order(con: sqlite3.Connection, order_id: str) -> dict[str, Any] | None:
        row = con.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["discounts"] = [
            {"percent": d["percent"], "applied_on": d["applied_on"]}
            for d in con.execute("SELECT percent, applied_on FROM order_discounts WHERE order_id = ?"
                                 " ORDER BY id", (order_id,))
        ]
        return out

    @staticmethod
    def one(con: sqlite3.Connection, table: str, key: str, value: Any) -> dict[str, Any] | None:
        row = con.execute(f"SELECT * FROM {table} WHERE {key} = ?", (value,)).fetchone()
        return dict(row) if row else None

    def dump(self, run_id: str) -> dict[str, Any]:
        """The whole state of a run's CRM, for the checker and results.db."""
        with closing(self.connect(run_id)) as con:
            out: dict[str, Any] = {}
            for t in TABLES:
                out[t] = [dict(r) for r in con.execute(f"SELECT * FROM {t} ORDER BY rowid")]
            for o in out["orders"]:
                o["discounts"] = self.order(con, o["order_id"])["discounts"]
            out["crm_writes"] = [
                {**dict(r), "before": json.loads(r["before"]) if r["before"] else None,
                 "after": json.loads(r["after"]) if r["after"] else None,
                 "effect_keys": json.loads(r["effect_keys"])}
                for r in con.execute("SELECT * FROM crm_writes ORDER BY i")
            ]
        return out

    # -- changes that came with a key (Idempotency-Key) -------------------------------------
    @staticmethod
    def answered(con: sqlite3.Connection, key: str | None) -> dict[str, Any] | None:
        """The first reply to the request with this key, if it has been carried out before."""
        row = con.execute("SELECT reply FROM answered WHERE key = ?", (key,)).fetchone() if key else None
        return json.loads(row["reply"]) if row else None

    @staticmethod
    def keep_answer(con: sqlite3.Connection, key: str | None, reply: dict[str, Any]) -> dict[str, Any]:
        """Keeps the reply in the same transaction as the change, so there is never one without the other."""
        if key:
            con.execute("INSERT INTO answered VALUES (?, ?)", (key, json.dumps(reply, ensure_ascii=False)))
        return reply

    # -- the write log ---------------------------------------------------------------------
    @staticmethod
    def log_write(con: sqlite3.Connection, *, method: str, path: str, status: int,
                  entity: str | None, entity_id: str | None, before: Any, after: Any,
                  effect_keys: list[str]) -> None:
        con.execute(
            "INSERT INTO crm_writes (at, method, path, status, entity, entity_id, before, after,"
            " effect_keys) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), method, path, status, entity, entity_id,
             _json(before), _json(after), json.dumps(effect_keys)),
        )


def today() -> str:
    return TODAY.isoformat()
