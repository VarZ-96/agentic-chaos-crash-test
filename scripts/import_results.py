"""Bring results from another computer into data/, where the dashboard finds them.

    python scripts/import_results.py "C:/Users/me/Downloads/ACCT-local-results-20261211-2110"

Each folder's results.db is COPIED to data/entry-tests/<date>/results.db; the original is not
touched. The answers of T09 are then marked again with today's checker, because it became
stricter on 12 December 2026 (a wrong total with the right one only in the working used to pass).
Every change is recorded in the copy's versions table under "rechecked".
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def recheck(path: Path) -> list[str]:
    """Mark T09 again in this file. Returns the runs whose verdict changed."""
    from study.answers import read_answer
    from study.checkers import STATE_CHECKS
    from study.results import Results

    results, changed = Results(path), []
    rows = results.query(
        "SELECT r.experiment_id, r.run_id, r.attempt, r.final_text, c.passed, c.duplicates, c.unwanted, c.detail"
        " FROM runs r JOIN checks c USING (experiment_id, run_id, attempt) WHERE r.task = 'T09'")
    with results._connect() as con:
        for r in rows:
            answer, source = read_answer(r["final_text"])
            ok, found = STATE_CHECKS["T09"]({}, answer, None)
            passed = int(ok and not r["duplicates"] and not r["unwanted"])
            if passed == r["passed"]:
                continue
            key = (r["experiment_id"], r["run_id"], r["attempt"])
            detail = {**json.loads(r["detail"]), **found, "answer_from": source, "state_ok": ok}
            con.execute("UPDATE checks SET passed = ?, detail = ? WHERE experiment_id = ? AND run_id = ?"
                        " AND attempt = ?", (passed, json.dumps(detail, sort_keys=True), *key))
            con.execute("DELETE FROM measures WHERE experiment_id = ? AND run_id = ? AND attempt = ?", key)
            changed.append(f"{r['experiment_id']}: {r['run_id']} {r['passed']} -> {passed}")
        for eid in {c.split(":")[0] for c in changed}:
            mine = [c.split(": ", 1)[1] for c in changed if c.startswith(eid + ":")]
            con.execute("INSERT OR REPLACE INTO versions VALUES (?, 'rechecked', ?)", (eid, "; ".join(mine)))
        con.commit()
    return changed


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="unpacked results folders, or results.db files")
    ap.add_argument("--into", default=str(ROOT / "data" / "entry-tests"))
    args = ap.parse_args(argv)
    for given in args.folders:
        src = Path(given)
        src = src / "results.db" if src.is_dir() else src
        if not src.is_file():
            print(f"no results.db in {given}")
            return 2
        stamp = re.search(r"\d{8}-\d{4}", str(src))
        dst = Path(args.into) / (stamp[0] if stamp else src.parent.name) / "results.db"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        changed = recheck(dst)
        print(f"{dst}: copied; {len(changed)} T09 verdicts changed")
        for c in changed:
            print("   ", c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
