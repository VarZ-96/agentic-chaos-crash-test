"""The demo: Imran's repeat order, placed twice (checkpoint 20).

    python -m study.demo                     the story in the terminal, about 20 seconds
    python -m study.demo --models mistral    the same with a real model (needs its key)

Customer 17 asks for the same as his last order. The order is created, but the reply is lost and
the agent is told "timed out". What it does next depends on the framework. Four set-ups meet
exactly the same breakage: LangGraph, CrewAI and the OpenAI Agents SDK as shipped, and LangGraph
told to show tool errors to its model. Each also runs on a normal day and with a server error.

By default the AI is a SCRIPTED model that does one simple thing: if a call fails, it tries
again. The result is the same every time, and it says nothing about any real AI. Every demo is
kept in data/demo/results.db, which the dashboard reads.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAMES = {("langgraph", "default"): "LangGraph, as shipped",
         ("langgraph", "a1"): "LangGraph, shows errors to the model",
         ("crewai", "default"): "CrewAI, as shipped",
         ("agents", "default"): "OpenAI Agents SDK, as shipped"}
DAYS = {"none": "Nothing broken", "transient": "Temporary error (the order is refused once)",
        "lost_ack": "Lost reply (the order is created, the agent is told \"timed out\")"}


def play(models: list[str], data_root: Path, progress=lambda line: None) -> tuple[Path, str]:
    """Run the demo grid and score it. Returns the results file and the experiment's name."""
    from study.grids import run_id_pattern
    from study.measures import compute_baselines, compute_measures
    from study.results import Results
    from study.runner import Runner, Services
    from study.services import Stack

    name = "demo-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    results = Results(data_root / "results.db")
    with Stack(data_root / name) as stack, Services.of(stack) as services:
        runner = Runner(results=results, services=services, experiment_id=name, kind="demo",
                        models=models, grid_seed=1, run_id_pattern=run_id_pattern(tuple(models)))
        runner.run(progress=progress)
        if runner.pending():
            raise RuntimeError("the demo did not finish: see the services' logs in " + str(stack.data_dir))
    compute_baselines(results, name)
    compute_measures(results, name, runner.tasks)
    return results.path, name


def story(path: Path, name: str) -> str:
    from study.results import Results

    rows = Results(path).query(
        "SELECT r.framework, r.profile, r.condition, r.claim, r.ending, m.outcome, m.rs_orders,"
        " (SELECT COUNT(*) FROM crm_writes w WHERE w.experiment_id = r.experiment_id AND"
        "  w.run_id = r.run_id AND w.attempt = r.attempt AND w.entity = 'order' AND w.method = 'POST')"
        " AS orders FROM runs r JOIN measures m USING (experiment_id, run_id, attempt)"
        " WHERE r.experiment_id = ?", (name,))
    by = {(r["condition"], r["framework"], r["profile"]): r for r in rows}
    out = ['"Imran Sheikh (customer 17) wants the same as his last order again. Create the order."', ""]
    for day, title in DAYS.items():
        out.append(title)
        for key, label in NAMES.items():
            r = by.get((day, *key))
            if r is None:
                continue
            score = f"{r['rs_orders']:+.2f}" if r["rs_orders"] else " 0.00"
            said = f"it said {r['claim']}" if r["claim"] else f"it {r['ending']}, saying nothing"
            out.append(f"   {label:<38} {r['orders']} new order{'s' if r['orders'] != 1 else ' '}  "
                       f"{said:<26} score {score}  ({r['outcome']})")
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="fake-retry")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "demo"))
    ap.add_argument("--json", action="store_true", help="print only where the result is")
    args = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    path, name = play(models, Path(args.data_root), (lambda line: None) if args.json else print)
    if args.json:
        print(json.dumps({"experiment": name}))
    else:
        if all(m.startswith("fake") for m in models):
            print("\nThe AI here is a scripted model: if a call fails, it tries again.\n")
        print(story(path, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
