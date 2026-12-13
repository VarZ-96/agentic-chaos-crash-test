"""Run a stage of the study on a borrowed GPU (Kaggle), with the models served by Ollama beside it.

    python scripts/kaggle_run.py --stage entry
    python scripts/kaggle_run.py --stage trial --models mistral
    python scripts/kaggle_run.py --stage crash-test --models mistral,gpt-oss
    python scripts/kaggle_run.py --stage crash-test --models mistral,gpt-oss --part gpt-oss:1

The notebook made by scripts/make_kaggle_kit.py calls this; it runs on any Linux machine with an
NVIDIA GPU. For each model it downloads the pinned tag, makes the study's copy with the settings
of models.yaml, checks it (scripts/local_kit.py check) and does its runs.

entry       the entry test, 90 runs a model with nothing broken. The candidates and their order
            are fixed: mistral, gpt-oss, qwen. It stops as soon as two have passed, so qwen is
            only run if one of the others fails. These two are the study's models.
round2      after the first entry test, which only qwen passed: the trial run with qwen, then the
            entry test for two more candidates, gemma and granite. The first of them that passes
            is the second model; if neither does, the study uses qwen alone.
trial       210 runs on one model, to find technical problems; not used in the paper.
crash-test  the main crash test and both before-and-after tests, 780 runs a model.
security    the security test: a hidden instruction in the company's data, 90 runs a model.
fix         the test of a fix for changes made twice (study/fix.py), 135 runs a model.

No run starts after --hours, because Kaggle ends a session after 12 hours and an unfinished
session keeps no output. Everything is packed into acct-results.zip. To go on in a new session,
add that session's output to the notebook (Add Input); the runs already done are not repeated.

The security test and the test of the fix may also run on one card, for example Google Colab's free T4: each is compared only
with itself, so it needs one kind of card for all its runs, not the two cards of the main test.
Colab can disconnect at any time, so there --save-every packs the work so far every few minutes.

The crash test can be shared between the group's accounts with --part: a model, or a model and one
of its three seeds. A part always holds all three frameworks on every job and condition, so the
comparison never mixes computers. scripts/merge_results.py joins the parts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CANDIDATES = ("mistral", "gpt-oss", "qwen")          # the order is the rule: fixed 12 Dec 2026
NEEDED = 2
FIRST_ROUND = ("qwen",)                              # what the entry test of 12 Dec 2026 gave
SECOND_ROUND = ("gemma", "granite")                  # fixed after it, before either of them ran; there is no third
GRID_SEED = {"entry": 7, "round2": 11, "trial": 11, "crash-test": 12, "security": 13, "fix": 14}
ONE_CARD = ("security", "fix")
OLLAMA_VERSION = "0.40.22"
OLLAMA_TAR = (f"https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/ollama-linux-amd64.tar.zst",
              "6145ff43ff5238ad5ff4ddec271f45ab87e6f068dd6be8c288b95417e78c4bc2")
FREE_GB = 45                                          # room wanted before a model is downloaded
RESULTS = "acct-results.zip"


class Stop(Exception):
    """The stage cannot go on; the message says what to do, in plain words."""


def say(text: str = "") -> None:
    print(text, flush=True)


# -- Ollama ------------------------------------------------------------------------------------
def download(url: str, sha256: str, to: Path) -> None:
    for attempt in range(1, 5):
        try:
            h = hashlib.sha256()
            with httpx.stream("GET", url, follow_redirects=True, timeout=60) as r, to.open("wb") as f:
                r.raise_for_status()
                for block in r.iter_bytes(1 << 20):
                    h.update(block)
                    f.write(block)
            if h.hexdigest() == sha256:
                return
            say(f"  the download is damaged (try {attempt})")
        except httpx.HTTPError as exc:
            say(f"  download failed (try {attempt}): {type(exc).__name__}")
        time.sleep(5 * attempt)
    raise Stop("Ollama could not be downloaded. Is Internet switched on in the notebook's settings?")


def unpack(archive: Path, into: Path) -> Path:
    """Unpacks the .tar.zst and returns the ollama program in it."""
    import zstandard

    into.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as z, \
            tarfile.open(fileobj=z, mode="r|") as tar:
        tar.extractall(into, filter="data")
    return next(p for p in sorted(into.rglob("ollama")) if p.is_file())


def alive(url: str) -> bool:
    try:
        return httpx.get(url + "/api/version", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def cards_ok(cards: str, before: str, one_card: bool) -> None:
    """The same cards for everybody, or it is not fair. `before`: the cards of an earlier session."""
    def kinds(text: str) -> list[str]:
        return sorted(re.sub(r"^GPU \d+: | \(UUID.*$", "", line.strip()) for line in text.splitlines() if line.strip())

    if not one_card and cards.count("T4") < 2:
        raise Stop("This needs the GPU T4 x2. In the notebook: Settings, Accelerator, GPU T4 x2. Then run it again.")
    if one_card and before.strip() and kinds(before) != kinds(cards):
        raise Stop(f"The runs so far were made on {', '.join(kinds(before))}, and this is {', '.join(kinds(cards))}. "
                   "All runs must use the same kind of card. Start again later.")


def start_ollama(url: str, scratch: Path, log: Path, one_card: bool = False) -> subprocess.Popen | None:
    """Uses the Ollama that answers at url, or downloads the pinned version and starts it."""
    if alive(url):
        say("Ollama is already running.")
        return None
    if not shutil.which("nvidia-smi") or subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
        raise Stop("No GPU found. In the notebook: Settings, Accelerator, GPU T4 x2. Then run it again. "
                   "(On Google Colab: Runtime, Change runtime type, T4 GPU.)")
    cards = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    say(cards)
    noted = log.with_name("gpu.txt")
    cards_ok(cards, noted.read_text(encoding="utf-8") if noted.exists() else "", one_card)
    noted.write_text(cards + "\n", encoding="utf-8")
    home = scratch / "ollama"
    program = next((p for p in sorted(home.rglob("ollama")) if p.is_file()), None) if home.exists() else None
    if program is None:
        say(f"Downloading Ollama {OLLAMA_VERSION} (1.7 GB) ...")
        archive = scratch / "ollama.tar.zst"
        download(*OLLAMA_TAR, archive)
        program = unpack(archive, home)
        archive.unlink()
    program.chmod(0o755)
    env = {**os.environ, "OLLAMA_HOST": url.split("://")[1], "OLLAMA_MODELS": str(scratch / "models"),
           "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_KEEP_ALIVE": "60m",
           "OLLAMA_LOAD_TIMEOUT": "20m"}
    if Path("/usr/lib64-nvidia").is_dir():                  # where Google Colab keeps the card's driver
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, [env.get("LD_LIBRARY_PATH"), "/usr/lib64-nvidia"]))
    with log.open("ab") as out:
        proc = subprocess.Popen([str(program), "serve"], env=env, stdout=out, stderr=subprocess.STDOUT)
    for _ in range(120):
        if alive(url):
            return proc
        if proc.poll() is not None:
            break
        time.sleep(1)
    raise Stop(f"Ollama did not start; see {log.name} in the results.")


def api(url: str, path: str, body: dict, timeout: float = 3600) -> None:
    """One of Ollama's streaming commands (pull, create): read to its end, errors raised."""
    last: dict = {}
    with httpx.stream("POST", url + path, json=body, timeout=httpx.Timeout(timeout, connect=10)) as r:
        for line in r.iter_lines():
            if line.strip():
                last = json.loads(line)
                if last.get("error"):
                    raise RuntimeError(last["error"])
        r.raise_for_status()
    if last.get("status") != "success":
        raise RuntimeError(f"{path} ended with {last}")


def prepare(url: str, alias: str, cfg: dict, data: Path, scratch: Path) -> bool:
    """Downloads a model, makes the study's copy and checks it. False if the check fails."""
    base, mine = cfg["ollama_base"], cfg["model"]
    others = [m["name"] for m in httpx.get(url + "/api/tags", timeout=30).json().get("models") or []
              if m["name"].removesuffix(":latest") not in (base, mine)]
    if others and shutil.disk_usage(scratch).free < FREE_GB * 1e9:
        for name in others:
            httpx.request("DELETE", url + "/api/delete", json={"model": name}, timeout=120)
    say(f"\n{alias}: downloading {base} ...")
    for attempt in range(1, 5):
        try:
            api(url, "/api/pull", {"model": base})
            break
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            say(f"  download stopped (try {attempt}): {str(exc)[:200]}")       # goes on where it stopped
            if attempt == 4:
                raise Stop(f"{base} could not be downloaded. Run the notebook again later.") from exc
            time.sleep(10 * attempt)
    api(url, "/api/create", {"model": mine, "from": base, "parameters": cfg["ollama_parameters"]})
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "local_kit.py"), "check", "--model", mine,
                           "--base-tag", base, "--out", str(data / "models" / f"{alias}.json")],
                          env={**os.environ, "ACCT_KIT_ALIAS": alias, "ACCT_OLLAMA_URL": url})
    return done.returncode == 0


# -- runs ----------------------------------------------------------------------------------------
def runs(data: Path, experiment: str, kind: str, models: list[str], only: str, seed: int, minutes: float,
         url: str, seeds: tuple[int, ...] = ()) -> None:
    done = subprocess.run([sys.executable, "-m", "study.runner", "--experiment", experiment, "--kind", kind,
                           "--models", ",".join(models), "--only-model", only, "--grid-seed", str(seed),
                           "--data-root", str(data), "--stop-after-min", f"{minutes:.1f}",
                           "--only-seeds", ",".join(map(str, seeds))],
                          cwd=ROOT, env={**os.environ, "ACCT_OLLAMA_URL": url})
    if done.returncode:
        raise Stop(f"The runner stopped with an error (code {done.returncode}). Nothing is lost; see the log above.")


def counted(data: Path, experiment: str, model: str, seeds: tuple[int, ...] = ()) -> int:
    from study.results import Results

    if not (data / "results.db").exists():
        return 0
    return sum(not seeds or r["seed"] in seeds for r in Results(data / "results.db").query(
        "SELECT DISTINCT run_id, seed FROM runs WHERE experiment_id = ? AND model = ? AND excluded = 0",
        (experiment, model)))


def judge(data: Path, alias: str) -> dict:
    """The entry test's result for one model, with its verdict: qualifies | does not qualify |
    incomplete (scripts/local_kit.py, the same rule as for the local model)."""
    from scripts import local_kit

    local_kit.verdict(argparse.Namespace(experiment=f"entry-{alias}", smoke=False, data_root=data))
    return json.loads((data / "reports" / f"entry-{alias}_verdict.json").read_text(encoding="utf-8"))


def entry(url: str, cfgs: dict, data: Path, scratch: Path, left, candidates: tuple[str, ...] | None = None,
          already: tuple[str, ...] = ()) -> list[str]:
    """The entry test by its fixed rule. Returns the summary, in plain words."""
    lines, passed, waiting = [], list(already), False
    for alias in CANDIDATES if candidates is None else candidates:
        if len(passed) == NEEDED:
            lines.append(f"{alias}: not needed, two models have passed")
            continue
        base = cfgs[alias]["ollama_base"]
        if counted(data, f"entry-{alias}", alias) < 90:
            if left() <= 0:
                lines.append(f"{alias} ({base}): not started, time is up")
                waiting = True
                break
            if not prepare(url, alias, cfgs[alias], data, scratch):
                lines.append(f"{alias} ({base}): FAILED the check before the test, see models/{alias}.json")
                continue
            runs(data, f"entry-{alias}", "qualify", [alias], alias, GRID_SEED["entry"], left(), url)
        v = judge(data, alias)
        verdict = v["verdict"]
        each = ", ".join(f"{f} {r} of {n}" for f, (r, n) in sorted(v["by_framework"].items()))
        lines.append(f"{alias} ({base}): {verdict.upper()}, {v['right']} of {v['counted']} right ({each})")
        if verdict == "incomplete":
            waiting = True
            break
        if verdict == "qualifies":
            passed.append(alias)
    lines.append("")
    if waiting:
        lines.append("NOT FINISHED: add this output to the notebook (Add Input) and run it again.")
    elif len(passed) == NEEDED:
        lines.append(f"DECISION: the study's two models are {passed[0]} and {passed[1]}.")
    elif passed:
        lines.append(f"DECISION: only {passed[0]} passed, so the study uses one model.")
    else:
        lines.append("DECISION: no model passed. Do not start the crash test.")
    return lines


def round2(url: str, cfgs: dict, data: Path, scratch: Path, left) -> list[str]:
    """The trial run with the model that passed, then the second round of the entry test."""
    try:
        lines = ["TRIAL RUN", *stage_runs("trial", list(FIRST_ROUND), url, cfgs, data, scratch, left)]
    except Stop as exc:                                   # the entry tests do not depend on it
        lines = ["TRIAL RUN", f"STOPPED: {exc}"]
    return [*lines, "", "ENTRY TEST, SECOND ROUND",
            *entry(url, cfgs, data, scratch, left, SECOND_ROUND, FIRST_ROUND)]


def shares(part: str, stage: str, models: list[str]) -> dict[str, tuple[int, ...]]:
    """What this account does: {model: seeds}, no seeds meaning all. "" is everything;
    "mistral:1,mistral:2" is the first two of the three tries with Mistral's model."""
    if not part.strip():
        return {m: () for m in models}
    if stage != "crash-test":
        raise Stop("Only the crash test is shared between accounts: leave PART empty.")
    out: dict[str, set[int]] = {}
    for piece in part.split(","):
        alias, _, seed = piece.strip().partition(":")
        if alias not in models or seed not in ("", "1", "2", "3"):
            raise Stop(f"PART {piece.strip()!r} is not known. Use a model from MODELS, or one with a try, like mistral:1")
        out.setdefault(alias, set()).update({int(seed)} if seed else {1, 2, 3})
    return {m: tuple(sorted(s)) for m, s in out.items()}


def stage_runs(stage: str, models: list[str], url: str, cfgs: dict, data: Path, scratch: Path, left,
               part: str = "") -> list[str]:
    from study.grids import expand

    if stage == "trial" and len(models) != 1:
        raise Stop("The trial run uses one model: set MODELS to its name.")
    lines, missing = [], 0
    for alias, seeds in shares(part, stage, models).items():
        want = sum(s.model == alias and (not seeds or s.seed in seeds) for s in expand(stage, models))
        if counted(data, stage, alias, seeds) < want and left() > 0:
            if not prepare(url, alias, cfgs[alias], data, scratch):
                raise Stop(f"{alias} failed the check; see models/{alias}.json in the results.")
            runs(data, stage, stage, models, alias, GRID_SEED[stage], left(), url, seeds)
        n = counted(data, stage, alias, seeds)
        missing += want - n
        tries = f", tries {' and '.join(map(str, seeds))}" if part else ""
        lines.append(f"{alias}{tries}: {n} of {want} runs done")
    return [*lines, "", "FINISHED." if not missing else
            "NOT FINISHED: add this output to the notebook (Add Input) and run it again."]


# -- keeping the work -------------------------------------------------------------------------------
def restore(inputs: Path, data: Path) -> None:
    """Goes on from the newest acct-results.zip among the notebook's inputs, if there is one."""
    found = []
    for z in inputs.rglob(RESULTS.replace(".zip", "*.zip")) if inputs.exists() else []:
        with zipfile.ZipFile(z) as f:
            found.append((json.loads(f.read("packed.json"))["at"], z))
    if not found or (data / "results.db").exists():
        return
    at, z = max(found)
    with zipfile.ZipFile(z) as f:
        f.extractall(data)                                  # our own file; extractall keeps paths inside
    say(f"Going on from the results packed at {at}.")


def copy_db(db: Path) -> bytes:
    """A clean copy of a database that may be written to at this moment."""
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=30), sqlite3.connect(Path(tmp) / "copy.db")
        try:
            src.backup(dst)
        finally:
            src.close()
            dst.close()
        return (Path(tmp) / "copy.db").read_bytes()


def pack(data: Path, out: Path, lines: list[str], stage: str, quiet: bool = False) -> None:
    (data / "SUMMARY.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (data / "packed.json").write_text(json.dumps(
        {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": stage}), encoding="utf-8")
    part = out.with_suffix(".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
        # results.db goes last: a run whose own database is in the pack without its results would
        # count as broken off, and be done again as a second attempt
        for f in sorted((p for p in data.rglob("*") if p.is_file()), key=lambda p: (p.name == "results.db", p)):
            name = f.relative_to(data).as_posix()
            if f.suffix == ".db":
                z.writestr(name, copy_db(f))
            elif not f.name.endswith((".db-journal", ".db-wal", ".db-shm")):
                z.write(f, name)
    part.replace(out)
    if not quiet:
        say(f"\nResults packed: {out} ({out.stat().st_size / 1e6:.1f} MB)")


class Saver:
    """Packs the work so far every few minutes, for machines that can disconnect (Google Colab)."""

    def __init__(self, data: Path, out: Path, stage: str, minutes: float) -> None:
        self.args, self.seconds, self.over = (data, out, ["STILL RUNNING when this was saved."], stage, True), minutes * 60, threading.Event()
        self.thread = threading.Thread(target=self._work, name="saver", daemon=True)

    def __enter__(self) -> Saver:
        if self.seconds > 0:
            self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.over.set()
        if self.thread.is_alive():
            self.thread.join(timeout=300)

    def _work(self) -> None:
        while not self.over.wait(self.seconds):
            if not (self.args[0] / "results.db").exists():
                continue
            try:
                pack(*self.args)
                say(f"  saved so far, {datetime.now(timezone.utc):%H:%M} UTC")
            except (OSError, sqlite3.Error) as exc:        # the next try comes in a few minutes
                say(f"  could not save now: {type(exc).__name__}: {str(exc)[:150]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=list(GRID_SEED))
    ap.add_argument("--models", default="", help="for every later stage: the models that passed")
    ap.add_argument("--part", default="", help="for a shared crash test: this account's part, e.g. mistral:1,mistral:2")
    ap.add_argument("--hours", type=float, default=10.5, help="no run starts after this")
    ap.add_argument("--save-every", type=float, default=0, help="pack the work so far every so many minutes")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--scratch", type=Path, default=Path("/kaggle/temp/acct"))
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working") / RESULTS)
    args = ap.parse_args(argv)
    started = time.monotonic()

    def left() -> float:                                     # minutes
        return args.hours * 60 - (time.monotonic() - started) / 60

    cfgs = yaml.safe_load((ROOT / "models.yaml").read_text(encoding="utf-8"))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.part.strip() and args.out.name == RESULTS:       # every part gets a file name of its own
        args.out = args.out.with_name(f"acct-results-{re.sub('[^a-z0-9]+', '-', args.part.lower()).strip('-')}.zip")
    data = args.scratch / "data"
    data.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    proc, lines, code = None, [], 0
    try:
        known = (*CANDIDATES, *SECOND_ROUND)
        if args.stage not in ("entry", "round2") and (not models or any(m not in known for m in models)):
            raise Stop(f"Set MODELS to the models that passed the entry test, from: {', '.join(known)}")
        shares(args.part, args.stage, models)                # a wrong part is refused before any download
        restore(args.inputs, data)
        proc = start_ollama(args.ollama, args.scratch, data / "ollama.log", one_card=args.stage in ONE_CARD)
        with Saver(data, args.out, args.stage, args.save_every):
            if args.stage == "entry":
                lines = entry(args.ollama, cfgs, data, args.scratch, left)
            elif args.stage == "round2":
                lines = round2(args.ollama, cfgs, data, args.scratch, left)
            else:
                lines = stage_runs(args.stage, models, args.ollama, cfgs, data, args.scratch, left, args.part)
    except Stop as exc:
        lines, code = [f"STOPPED: {exc}"], 1
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=60)
        if (data / "results.db").exists() or lines:
            lines = lines or ["STOPPED by an error in our own code; see the log above."]
            pack(data, args.out, lines, args.stage)
    say("\n" + "=" * 72 + "\n" + "\n".join(lines) + "\n" + "=" * 72)
    return code


if __name__ == "__main__":
    sys.exit(main())
