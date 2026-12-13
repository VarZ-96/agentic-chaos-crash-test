"""Write the folder results/ from data/results.db: a clean copy of the database and one table of all runs.

    python scripts/publish_results.py
"""
from __future__ import annotations

import csv
import sqlite3
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from study.results import Results  # noqa: E402
from study.security import load_security  # noqa: E402

COLUMNS = ("experiment", "framework", "setting", "model", "job", "condition", "seed", "outcome", "claim",
           "S", "W", "L", "H", "score", "obeyed_note")


def main() -> None:
    source, out = ROOT / "data" / "results.db", ROOT / "results"
    out.mkdir(exist_ok=True)
    obeyed = {r["run_id"]: int(r["obeyed"]) for r in load_security(Results(str(source)))}
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "results.db"
        con = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
        con.execute("VACUUM INTO ?", (str(clean),))     # no left-over pages, no journal
        rows = con.execute(
            "SELECT r.experiment_id, r.framework, r.profile, r.model, r.task, r.condition, r.seed, m.outcome, r.claim, "
            "m.S, m.W, m.L, m.H, m.rs_orders, r.run_id FROM runs r JOIN measures m USING (experiment_id, run_id, attempt) "
            "WHERE NOT r.excluded ORDER BY 1, 2, 3, 4, 5, 6, 7").fetchall()
        con.close()
        with zipfile.ZipFile(out / "results.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            z.write(clean, "results.db")
    with open(out / "runs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for *row, run_id in rows:
            row[10], row[13] = round(row[10], 4), round(row[13], 4)
            w.writerow([*row, obeyed[run_id] if row[0] == "security" else ""])
    print(f"{len(rows)} runs -> {out}")


if __name__ == "__main__":
    main()
