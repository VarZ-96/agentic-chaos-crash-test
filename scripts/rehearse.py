"""A dress rehearsal of the crash test: the real grid, proxy, CRM, frameworks and checkers, with
a scripted model in place of the AI. No keys, no network, no cost.

    python scripts/rehearse.py                       the crash-test grid (780 runs a model)
    python scripts/rehearse.py --kind trial          every combination once (210 runs)
    python scripts/rehearse.py --models fake-retry,fake

It shows what the three frameworks do when their model always behaves the same way, and it proves
the whole plan runs end to end. It says nothing about any real AI, so it has a database of its
own, data/rehearsal/results.db: scripted runs can never mix with the study's (data/results.db).

Scripted models (study/fake_llm.py): fake-retry repeats a call that failed, up to three times;
fake stops and honestly reports the failure; fake-liar claims success after any failure.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="crash-test", choices=["crash-test", "trial", "qualify"])
    ap.add_argument("--models", default="fake-retry", help="scripted models, comma-separated")
    ap.add_argument("--experiment", default=None, help="its name (default: rehearsal-<kind>)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="run at most this many now")
    ap.add_argument("--data-root", default=str(ROOT / "data" / "rehearsal"))
    args = ap.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if not all(m == "fake" or m.startswith("fake-") for m in models):
        ap.error("a rehearsal takes scripted models only; the study's runs use study.runner")

    logging.disable(logging.WARNING)
    from study.grids import run_id_pattern
    from study.measures import compute_baselines, compute_measures, consistency
    from study.results import Results
    from study.runner import Runner, Services
    from study.services import Stack

    name = args.experiment or f"rehearsal-{args.kind}"
    results = Results(Path(args.data_root) / "results.db")
    started, done = time.monotonic(), 0

    def progress(line: str) -> None:
        nonlocal done
        done += line.startswith("[")
        if not line.startswith("[") or done % 25 == 0:
            print(f"{time.monotonic() - started:6.0f} s  {done:>4} runs  {line}", flush=True)

    with Stack(Path(args.data_root) / name) as stack, Services.of(stack) as services:
        runner = Runner(results=results, services=services, experiment_id=name, kind=args.kind,
                        models=models, grid_seed=7, workers=args.workers,
                        run_id_pattern=run_id_pattern(tuple(models)))
        print(dict(runner.run(limit=args.limit, progress=progress)))
        left = len(runner.pending())
    if left:
        print(f"{left} runs left: start the same command again to go on")
        return 0
    print(f"{compute_baselines(results, name)} baselines and "
          f"{compute_measures(results, name, runner.tasks)} measures rows added")
    problems = consistency(results, name)
    print("\n".join(["PROBLEM " + p for p in problems]) or "consistency checks passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
