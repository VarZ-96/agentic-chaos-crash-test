"""acct: one command for the Agentic Chaos Crash Test.

    acct proxy       the chaos proxy (main:app) on 127.0.0.1:8080
    acct crm         the mock CRM of Shreeji Agro (study.crm) on 127.0.0.1:9009
    acct dashboard   the dashboard (dashboard.server) on 127.0.0.1:8765
    acct demo        Imran's double order in the terminal (study.demo)
    acct rehearse    the crash test with a scripted model (scripts/rehearse.py)
    acct analysis    the hypothesis and security tables (study.hypotheses, study.security)
    acct test        the offline test suite (pytest)
    acct check       is this checkout ready: Python, packages, configs, tasks, results

Run it from the repository as "python -m acct <command>", or as "acct <command>" after
"pip install -e . --no-deps". "acct <command> --help" lists the options of a command.

Each command hands over to the module that does the work. Nothing here computes, scores or
changes a result; the one thing it writes is data/results.db, unpacked from the published
results/results.zip, and only where there is none yet.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))           # main.py and scripts/ are not packages

RESULTS_ZIP = ROOT / "results" / "results.zip"


# -- the published results ---------------------------------------------------------------------------
def unpack_results(zip_path: Path, data: Path) -> str:
    """Put results.db from the published zip into the data folder, unless one is there already."""
    target = data / "results.db"
    if target.exists():
        return f"Using {target}"
    if not zip_path.is_file():
        return f"No {zip_path}: starting with what is in {data}"
    part = target.with_name("results.db.part")
    try:
        data.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as z, z.open("results.db") as src, open(part, "wb") as dst:
            shutil.copyfileobj(src, dst)
        part.replace(target)
    except KeyError:
        return f"{zip_path} holds no results.db: starting with what is in {data}"
    except OSError as exc:                  # e.g. a data folder mounted read-only
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        return f"Could not unpack {zip_path} into {data} ({exc.strerror or exc}): starting with what is there"
    return f"Unpacked {zip_path} into {target}"


# -- the services ------------------------------------------------------------------------------------
def proxy(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="acct proxy", description="The chaos proxy (main:app), as start-proxy.bat starts it.")
    ap.add_argument("--config", default=os.environ.get("CHAOS_CONFIG_PATH", "chaos.yaml"),
                    help="chaos.yaml: random faults, the October demo; chaos.study.yaml: the study's seeded "
                         "schedule, runs must be registered (default: $CHAOS_CONFIG_PATH, else chaos.yaml)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--upstream", help="the service behind the proxy, e.g. http://127.0.0.1:9009 "
                                       "(default: $UPSTREAM_BASE_URL, else the config's upstream_base_url)")
    ap.add_argument("--reload", action="store_true", help="restart when the code changes")
    args = ap.parse_args(argv)
    config = Path(args.config) if Path(args.config).is_file() else ROOT / args.config
    if not config.is_file():
        ap.error(f"no config file {args.config}")
    os.environ["CHAOS_CONFIG_PATH"] = str(config.resolve())       # read when main.py is imported
    if args.upstream:
        os.environ["UPSTREAM_BASE_URL"] = args.upstream
    os.chdir(ROOT)                          # like start-proxy.bat: .env, tasks/ and chaos_traces.db are here
    import uvicorn

    print(f"The chaos proxy is at http://{args.host}:{args.port}/v1 ({config.name})", flush=True)
    uvicorn.run("main:app", host=args.host, port=args.port, reload=args.reload, app_dir=str(ROOT))
    return 0


def crm(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="acct crm", description="The mock CRM of Shreeji Agro: one SQLite file per run.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("CRM_PORT", "9009")))
    ap.add_argument("--data-dir", default=os.environ.get("CRM_DATA_DIR", str(ROOT / "data" / "dev")),
                    help="where the run databases go (default: $CRM_DATA_DIR, else data/dev)")
    args = ap.parse_args(argv)
    import uvicorn

    from study.crm.app import create_app

    app = create_app(args.data_dir)
    print(f"The mock CRM is at http://{args.host}:{args.port} (runs in {args.data_dir})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def dashboard(argv: Sequence[str]) -> int:
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--unpack", metavar="ZIP")
    pre.add_argument("--data", default=str(ROOT / "data"))
    known, rest = pre.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print("acct dashboard also takes --unpack ZIP: put results.db from ZIP (e.g. results/results.zip)\n"
              "into the data folder first, if it has none.\n")
    elif known.unpack:
        print(unpack_results(Path(known.unpack), Path(known.data)), flush=True)
    from dashboard.server import main as serve

    return serve(["--data", known.data, *rest])


# -- the study's own commands ------------------------------------------------------------------------
def demo(argv: Sequence[str]) -> int:
    from study.demo import main as run

    return run(list(argv))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"acct_script_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rehearse(argv: Sequence[str]) -> int:
    return _script("rehearse").main(list(argv))


def analysis(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="acct analysis",
                                 description="The tables of the hypotheses and of the security test, as start-analysis.bat makes them.")
    ap.add_argument("--results", default=str(ROOT / "data" / "results.db"),
                    help="the results file (default: data/results.db, unpacked from results/results.zip if missing)")
    args = ap.parse_args(argv)
    results = Path(args.results)
    if not results.exists() and results.name == "results.db":
        print(unpack_results(RESULTS_ZIP, results.parent), flush=True)
    if not results.exists():
        print(f"No results file at {results}", file=sys.stderr)
        return 1
    from study import hypotheses, security

    code = hypotheses.main(["--results", str(results)])
    if code:
        return code
    print()
    return security.main(["--results", str(results)])


def test(argv: Sequence[str]) -> int:
    return subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *argv], cwd=ROOT)


# -- check ---------------------------------------------------------------------------------------------
def lock_mismatches(lock: Path) -> list[str]:
    """Every package of the lock that is missing or has another version here."""
    from importlib.metadata import PackageNotFoundError, version

    from packaging.markers import Marker

    out = []
    for raw in lock.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        spec, _, marker = line.partition(";")
        if marker.strip() and not Marker(marker.strip()).evaluate():
            continue                                    # e.g. pywin32 on Linux
        name, _, want = spec.strip().partition("==")
        try:
            have = version(name)
        except PackageNotFoundError:
            out.append(f"{name} is missing (lock: {want})")
            continue
        if have != want:
            out.append(f"{name} {have} (lock: {want})")
    return out


def config_problem(path: Path) -> str | None:
    """None if the chaos config loads as the proxy loads it, else what is wrong."""
    import yaml

    from app.schemas.chaos_config import ChaosConfig

    try:
        ChaosConfig(**(yaml.safe_load(path.read_text(encoding="utf-8")) or {}))
    except Exception as exc:                            # the proxy refuses to start on any of these
        return f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
    return None


def check(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(prog="acct check", description="Is this checkout ready to run? Reads only; changes nothing.")
    ap.parse_args(argv)
    failed = 0

    def say(ok: bool | None, text: str) -> None:
        nonlocal failed
        failed += ok is False
        print({True: "ok    ", False: "FAIL  ", None: "note  "}[ok] + text)

    v = sys.version_info
    say(v[:2] == (3, 11), f"Python {v.major}.{v.minor}.{v.micro} (the lock was made on 3.11.9)")
    lock = ROOT / "requirements.lock"
    wrong = lock_mismatches(lock)
    say(not wrong, "every package of requirements.lock is installed in its version" if not wrong
        else f"{len(wrong)} packages differ from requirements.lock: " + "; ".join(wrong[:8])
        + (" ..." if len(wrong) > 8 else ""))
    for name in ("chaos.yaml", "chaos.study.yaml"):
        problem = config_problem(ROOT / name)
        say(problem is None, f"{name} loads" if problem is None else f"{name}: {problem}")
    from app.services.chaos.schedule import load_tasks

    try:
        tasks = load_tasks(ROOT / "tasks")
        say(len(tasks) == 10, f"{len(tasks)} task files in tasks/ ({', '.join(sorted(tasks))})")
    except Exception as exc:
        say(False, f"tasks/: {exc}")
    say((ROOT / "tasks" / "system_prompt.txt").is_file(), "tasks/system_prompt.txt")

    try:
        with zipfile.ZipFile(RESULTS_ZIP) as z:
            bad, names = z.testzip(), z.namelist()
        say(bad is None and "results.db" in names, f"results/results.zip holds {', '.join(names)}"
            + (f", damaged at {bad}" if bad else ""))
    except (OSError, zipfile.BadZipFile) as exc:
        say(False, f"results/results.zip: {exc}")
    csv = ROOT / "results" / "runs.csv"
    if csv.is_file():
        say(True, f"results/runs.csv has {sum(1 for _ in csv.open(encoding='utf-8')) - 1:,} runs")
    local = ROOT / "data" / "results.db"
    if local.is_file():
        try:
            with sqlite3.connect(local.resolve().as_uri() + "?mode=ro", uri=True) as con:
                rows = con.execute("SELECT experiment_id, COUNT(DISTINCT run_id) FROM runs WHERE excluded = 0"
                                   " GROUP BY experiment_id ORDER BY experiment_id").fetchall()
            say(None, "data/results.db: " + ", ".join(f"{e} {n:,}" for e, n in rows))
        except sqlite3.DatabaseError as exc:
            say(False, f"data/results.db: {exc}")
    else:
        say(None, "no data/results.db: acct dashboard --unpack results/results.zip, or acct analysis, puts it there")
    print("Ready." if not failed else f"{failed} check(s) failed.")
    return 1 if failed else 0


# -- the command ---------------------------------------------------------------------------------------
COMMANDS: dict[str, Callable[[Sequence[str]], int]] = {
    "proxy": proxy, "crm": crm, "dashboard": dashboard, "demo": demo, "rehearse": rehearse,
    "analysis": analysis, "test": test, "check": check,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__.strip())
        return 0 if args else 2
    command = COMMANDS.get(args[0])
    if command is None:
        print(f"acct: no command {args[0]!r}. Commands: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    return command(args[1:])
