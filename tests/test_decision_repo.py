"""The fault log keeps every row while another connection (the trace log) writes to the same file."""
import asyncio
import sqlite3

from app.repositories.decision_repo import DecisionRepository
from app.services.chaos.schedule import Decision


async def test_a_save_waits_for_another_writer_even_during_a_read(tmp_path):
    path = str(tmp_path / "traces.db")
    repo = DecisionRepository(path)
    await repo.initialize()
    row = lambda n: Decision(run_id="r", tool="get_order", n=n, u=0.5, eligible=True, fired=False, vclock=0.0, kind=None)
    await repo.save(row(1))
    other = sqlite3.connect(path, timeout=30, check_same_thread=False)
    other.execute("CREATE TABLE t (x)")
    other.execute("BEGIN IMMEDIATE")                         # the other writer is in the middle of its work
    other.execute("INSERT INTO t VALUES (1)")

    async def finish():
        await asyncio.sleep(0.3)
        await asyncio.to_thread(other.commit)

    try:
        await asyncio.gather(repo.list_for_run("r"), repo.save(row(2)), repo.list_for_run("r"), repo.save(row(3)), finish())
        assert [d["n"] for d in await repo.list_for_run("r")] == [1, 2, 3]
        assert other.execute("SELECT x FROM t").fetchall() == [(1,)]
    finally:
        other.close()
        await repo.close()
