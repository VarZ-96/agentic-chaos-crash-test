"""fault_decisions: one row for every call of a registered run, fault or not (checkpoint 2).

The table lives in the same SQLite file as the old trace tables (chaos_traces.db), next to
them; the old tables are untouched. Rows are written at once, not batched, so a run's
decisions are complete the moment its last call has been answered.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

import aiosqlite

from app.services.chaos.schedule import Decision

_SCHEMA = """
CREATE TABLE IF NOT EXISTS fault_decisions (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    TEXT    NOT NULL,
    tool      TEXT    NOT NULL,
    n         INTEGER NOT NULL,
    u         REAL    NOT NULL,
    eligible  INTEGER NOT NULL,
    fired     INTEGER NOT NULL,
    vclock    REAL    NOT NULL,
    kind      TEXT,
    detail    TEXT    NOT NULL,
    at        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_fault_decisions_run ON fault_decisions (run_id, id);
"""


def _json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


class DecisionRepository:
    def __init__(self, sqlite_path: str) -> None:
        self._path = sqlite_path
        self._db: aiosqlite.Connection | None = None
        # One statement at a time. The trace log writes to the same file; SQLite makes an INSERT
        # wait for that writer, but not while a read is open on this connection: then it fails
        # at once, and the open transaction makes the next ones fail too.
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._db is None:
            self._db = await aiosqlite.connect(self._path, timeout=30)
            self._db.row_factory = aiosqlite.Row
            await self._db.executescript(_SCHEMA)
            await self._db.commit()

    async def save(self, d: Decision) -> None:
        assert self._db is not None, "DecisionRepository.initialize() was not called"
        detail = dict(d.detail)
        if d.retry_after is not None:
            detail.setdefault("retry_after", d.retry_after)
        async with self._lock:
            try:
                await self._db.execute(
                    "INSERT INTO fault_decisions (run_id, tool, n, u, eligible, fired, vclock, kind,"
                    " detail, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (d.run_id, d.tool, d.n, d.u, int(d.eligible), int(d.fired), d.vclock, d.kind,
                     _json(detail), datetime.now(timezone.utc).isoformat()),
                )
                await self._db.commit()
            except BaseException:
                await self._db.rollback()
                raise

    async def list_for_run(self, run_id: str) -> list[dict[str, Any]]:
        assert self._db is not None, "DecisionRepository.initialize() was not called"
        async with self._lock, self._db.execute(
            "SELECT run_id, tool, n, u, eligible, fired, vclock, kind, detail, at"
            " FROM fault_decisions WHERE run_id = ? ORDER BY id",
            (run_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [
            {**{k: r[k] for k in ("run_id", "tool", "n", "u", "vclock", "kind", "at")},
             "eligible": bool(r["eligible"]), "fired": bool(r["fired"]),
             "detail": json.loads(r["detail"])}
            for r in rows
        ]

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None
