"""Put the parts of one experiment, run on several computers, into one results file.

    python scripts/merge_results.py --experiment main --into data/results.db part1/results.db part2/results.db

Each computer runs the same experiment (same kind, models, grid seed) and does part of it, for
example one model's part (python -m study.runner ... --only-model mistral). This
script refuses to merge parts that were not made the same way: the settings (config hash), the
grid, the code and the versions of Python, the frameworks and the models must all agree. A run
that two parts both finished is taken from the part named first. A run that only failed for
outside reasons in one part gives way to its finished copy in another. The parts are only read.
Compute the measures after merging.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAME = ("kind", "config_hash", "grid_seed", "models", "n_runs")
RUN_TABLES = ("runs", "model_calls", "tool_calls", "fault_decisions", "crm_writes", "checks")


def same_version(k: str, x: str | None, y: str | None) -> bool:
    """Python 3.11.9 and 3.11.14 count as the same; everything else must be exactly equal."""
    if k == "python" and x and y:
        return x.split(".")[:2] == y.split(".")[:2]
    return x == y


def differences(a: dict, b: dict, va: dict[str, str], vb: dict[str, str], allow_code: bool) -> list[str]:
    out = [f"{k}: {a[k]!r} here, {b[k]!r} there" for k in SAME if a[k] != b[k]]
    keys = {k for k in set(va) | set(vb) if not k.startswith(("pkg:", "git:", "kit:"))}
    if not allow_code:
        keys |= {k for k in set(va) | set(vb) if k.startswith(("git:", "kit:"))}
    return out + [f"{k}: {va.get(k)!r} here, {vb.get(k)!r} there" for k in sorted(keys)
                  if not same_version(k, va.get(k), vb.get(k))]


def merge(into: Path, parts: list[Path], experiment: str, allow_code: bool = False) -> dict[str, int]:
    from study.results import Results

    target = Results(into)
    tally = {"added": 0, "already there": 0}
    for part in parts:
        with closing(sqlite3.connect(part.resolve().as_uri() + "?mode=ro", uri=True)) as src:
            src.row_factory = sqlite3.Row
            def q(sql: str, *a) -> list[dict]:
                return [dict(r) for r in src.execute(sql, a)]
            exp = q("SELECT * FROM experiments WHERE experiment_id = ?", experiment)
            if not exp:
                raise RuntimeError(f"{part}: no experiment {experiment!r}")
            vers = {v["item"]: v["version"] for v in q("SELECT * FROM versions WHERE experiment_id = ?", experiment)}
            have = target.experiment(experiment)
            with target._connect() as con:
                if have is None:
                    row = {**exp[0], "finished_at": None}
                    con.execute(f"INSERT INTO experiments ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                                tuple(row.values()))
                    con.executemany("INSERT INTO versions VALUES (?,?,?)",
                                    [(experiment, k, v) for k, v in vers.items()])
                else:
                    mine = {v["item"]: v["version"] for v in target.query(
                        "SELECT * FROM versions WHERE experiment_id = ?", (experiment,))}
                    bad = differences(have, exp[0], mine, vers, allow_code)
                    if bad:
                        raise RuntimeError(f"{part} was not made the same way:\n  " + "\n  ".join(bad))
                # all attempts of a run come from one part, so attempt numbers cannot clash
                there = {r[0] for r in con.execute("SELECT DISTINCT run_id FROM runs WHERE experiment_id = ?",
                                                   (experiment,))}
                for r in q("SELECT run_id, MIN(excluded) AS only_excluded FROM runs WHERE experiment_id = ?"
                           " GROUP BY run_id", experiment):
                    rid = r["run_id"]
                    if rid in there:
                        counted = con.execute("SELECT COUNT(*) FROM runs WHERE experiment_id = ? AND run_id = ?"
                                              " AND excluded = 0", (experiment, rid)).fetchone()[0]
                        if counted or r["only_excluded"]:
                            tally["already there"] += 1
                            continue
                        for t in RUN_TABLES:             # nothing there counted: the finished run replaces it
                            con.execute(f"DELETE FROM {t} WHERE experiment_id = ? AND run_id = ?", (experiment, rid))
                    for t in RUN_TABLES:
                        rows = q(f"SELECT * FROM {t} WHERE experiment_id = ? AND run_id = ?", experiment, rid)
                        if rows:
                            con.executemany(f"INSERT INTO {t} ({', '.join(rows[0])}) VALUES"
                                            f" ({', '.join('?' * len(rows[0]))})", [tuple(x.values()) for x in rows])
                    tally["added"] += 1
                done = con.execute("SELECT COUNT(DISTINCT run_id) FROM runs WHERE experiment_id = ? AND excluded = 0",
                                   (experiment,)).fetchone()[0]
                if done == exp[0]["n_runs"]:
                    con.execute("UPDATE experiments SET finished_at = (SELECT MAX(finished_at) FROM runs WHERE"
                                " experiment_id = ?) WHERE experiment_id = ?", (experiment, experiment))
                con.commit()                              # a part is merged as a whole or not at all
    return tally


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", type=Path)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--into", required=True, type=Path)
    ap.add_argument("--allow-code", action="store_true",
                    help="merge although the parts name different code (say why in the paper)")
    args = ap.parse_args(argv)
    try:
        tally = merge(args.into, args.parts, args.experiment, args.allow_code)
    except (RuntimeError, sqlite3.Error) as exc:
        print(f"not merged: {exc}")
        return 1
    print(f"{args.into}: {tally['added']} runs added, {tally['already there']} were already there")
    return 0


if __name__ == "__main__":
    sys.exit(main())
