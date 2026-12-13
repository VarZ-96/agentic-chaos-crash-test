"""Build ACCT-kaggle.ipynb: one notebook that holds the whole project and runs a stage of the
study on Kaggle's free GPUs (scripts/kaggle_run.py). The user only imports it, switches the GPU
and Internet on, and presses Save Version.

    python scripts/make_kaggle_kit.py [--out ..\\ACCT-kaggle.ipynb]
    python scripts/make_kaggle_kit.py --stage crash-test --models mistral,gpt-oss --accounts 4

The second form shares the main crash test between the accounts of the group: one notebook for
each person, in a folder of its own. All of them hold the same copy of the code, because results
made with different copies are not joined.

    python scripts/make_kaggle_kit.py --stage security --models qwen,gemma --colab --out ..\\ACCT-security-colab.ipynb

The third form is for Google Colab, where the security test and the test of the fix can run on one free T4 card. It
keeps the results in a folder of the user's Google Drive, ACCT-security or ACCT-fix, and goes on from there.

The code goes in as a compressed copy of the files git knows, with MANIFEST.txt naming the commit
and a SHA-256 for every file, so every result can be tied to the exact code. It refuses to build
from changed files unless --allow-changes is given.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import textwrap
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAVE_OUT = ("tests/", "dashboard/", "docs/", "results/", "scripts/RUN_LOCAL", "scripts/run_local")

INTRO = """\
# Agentic Chaos Crash Test: runs on Kaggle

**Before you start** (panel on the right, or the *Settings* menu):
1. **Accelerator: GPU T4 x2**
2. **Internet: On**

Both need a Kaggle account with a verified phone number.

**Then:** *Save Version*, choose **Save & Run All (Commit)**, *Save*. You can close the browser.
When it has finished, open the saved version, go to *Output* and download **acct-results.zip**.

If the summary at the end says NOT FINISHED: press *Add Input*, pick this notebook's own output,
and save and run it again. It goes on where it stopped.
"""
COLAB_INTRO = """\
# Agentic Chaos Crash Test: {title} on Google Colab

1. Menu **Runtime**, **Change runtime type**: choose **T4 GPU**, press *Save*.
2. Menu **Runtime**, **Run all**.
3. Google asks whether this notebook may use your Google Drive: **allow it**. The results are saved there
   every five minutes, in the folder *ACCT-{stage}*.
4. Keep this tab open and the laptop awake and plugged in. Look at it now and then: if Colab asks
   whether you are still there, click it.

The end says **FINISHED**, and *acct-results.zip* is downloaded. If Colab disconnects before that, do steps
1 and 2 again: it goes on where it stopped.
"""
COLAB_START = '''\
# Google Colab: one T4 card, and the results in your Google Drive.
import os, shutil, subprocess
if not shutil.which("nvidia-smi") or subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode:
    raise SystemExit("No GPU yet. Menu Runtime, Change runtime type, T4 GPU, Save. Then Runtime, Run all.")
from google.colab import drive
drive.mount("/content/drive")
KEEP = "/content/drive/MyDrive/ACCT-{stage}"
os.makedirs(KEEP, exist_ok=True)
os.environ["ACCT_SCRATCH"] = "/content/acct"
os.environ["ACCT_ARGS"] = f"--scratch /content/acct --inputs {KEEP} --out {KEEP}/acct-results.zip --save-every 5"
'''
COLAB_TITLE = {"security": "the security test", "fix": "the test of the fix"}        # what one card may do
COLAB_END = '''\
from google.colab import files
files.download(KEEP + "/acct-results.zip")     # the same file is in your Google Drive, folder ACCT-{stage}
'''
SETTINGS = '''\
STAGE = "{stage}"      # entry, round2 (trial run and two more candidates), trial, crash-test, security or fix
MODELS = "{models}"          # only for the later stages: the models that passed, e.g. "mistral,gpt-oss"
PART = "{part}"            # only when several accounts share the crash test, e.g. "mistral:1"
'''
TRIES = (1, 2, 3)     # the crash test's seeds: the smallest parts are one model with one of them
RUN = '''\
import base64, io, os, pathlib, shutil, subprocess, sys, tarfile

SCRATCH = pathlib.Path(os.environ.get("ACCT_SCRATCH", "/kaggle/temp/acct"))   # not kept after the session
CODE = SCRATCH / "code"
shutil.rmtree(CODE, ignore_errors=True)
CODE.mkdir(parents=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(KIT)), mode="r:xz") as t:
    t.extractall(CODE)

def sh(*cmd, tries=1):
    for i in range(tries):
        if subprocess.run([str(c) for c in cmd]).returncode == 0:
            return
    raise SystemExit("This step failed: " + " ".join(map(str, cmd)) + "\\nIs Internet switched on in the settings?")

PY = SCRATCH / "venv" / "bin" / "python"
UV = [sys.executable, "-m", "uv"]
if subprocess.run([*UV, "--version"], capture_output=True).returncode:
    sh(sys.executable, "-m", "pip", "install", "-q", "uv", tries=3)
if not PY.exists():
    sh(*UV, "venv", "-q", "--python", "3.11", SCRATCH / "venv", tries=3)
sh(*UV, "pip", "install", "-q", "--python", PY, "-r", CODE / "requirements.lock", tries=5)

args = [PY, "-u", CODE / "scripts" / "kaggle_run.py", "--stage", STAGE, "--models", MODELS, "--part", PART,
        *os.environ.get("ACCT_ARGS", "").split()]
# Colab hands its own Python folders to every program; our copy of Python must use only its own.
ENV = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
with subprocess.Popen([str(a) for a in args], cwd=CODE, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                      text=True, encoding="utf-8", errors="replace", bufsize=1) as p:
    for line in p.stdout:
        print(line, end="", flush=True)
'''


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def kit() -> tuple[bytes, str, int]:
    """The compressed project, its commit and the number of files."""
    files = sorted(f for f in set(git("ls-files", "--cached", "--others", "--exclude-standard").splitlines())
                   if (ROOT / f).is_file() and not f.startswith(LEAVE_OUT))
    head, dirty = git("rev-parse", "HEAD").strip(), git("status", "--short").splitlines()
    lines = [f"ACCT Kaggle kit, built {datetime.now():%Y-%m-%d %H:%M}",
             f"branch {git('rev-parse', '--abbrev-ref', 'HEAD').strip()}, HEAD {head}",
             "uncommitted changes against HEAD (git status --short):", *("  " + s for s in dirty), "",
             "sha256  file"]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as t:
        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            t.addfile(info, io.BytesIO(data))
        for f in files:
            data = (ROOT / f).read_bytes().replace(b"\r\n", b"\n")       # the same bytes on every computer
            add(f, data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {f}")
        add("MANIFEST.txt", ("\n".join(lines) + "\n").encode("utf-8"))
    return buf.getvalue(), head + (" with changes" if dirty else ""), len(files)


def split(models: list[str], accounts: int) -> list[str]:
    """The crash test in parts of nearly the same size, one for each account."""
    units = [f"{m}:{t}" for m in models for t in TRIES]
    if not 1 <= accounts <= len(units):
        raise ValueError(f"the crash test on {len(models)} model(s) can be shared between 1 to {len(units)} accounts")
    cut = [k * len(units) // accounts for k in range(accounts + 1)]
    return [",".join(units[a:b]) for a, b in zip(cut, cut[1:])]


def notebook(code: bytes, stage: str = "entry", models: str = "", part: str = "", title: str = "",
             colab: bool = False) -> dict:
    def cell(kind: str, text: str) -> dict:
        extra = {} if kind == "markdown" else {"execution_count": None, "outputs": []}
        return {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **extra}

    packed = "\n".join(textwrap.wrap(base64.b64encode(code).decode("ascii"), 160))
    intro = INTRO.replace("runs on Kaggle", f"runs on Kaggle, {title}", 1) if title else INTRO
    if part:
        intro = intro.replace("**acct-results.zip**", "the **acct-results-...zip** file")
    if colab:
        def named(text: str) -> str:
            return text.replace("{stage}", stage).replace("{title}", COLAB_TITLE[stage])
        cells = [cell("markdown", named(COLAB_INTRO)), cell("code", named(COLAB_START))]
    else:
        cells = [cell("markdown", intro)]
    return {"cells": [*cells, cell("code", SETTINGS.format(stage=stage, models=models, part=part)),
                      cell("code", "# The project's code, compressed. Nothing to change here.\n"
                                   f'KIT = """\n{packed}\n"""\n'),
                      cell("code", RUN), *([cell("code", named(COLAB_END))] if colab else [])],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         **({"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}} if colab else {}),
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                                    "isInternetEnabled": True, "language": "python", "sourceType": "notebook",
                                    "dataSources": []}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "ACCT-kaggle.ipynb",
                    help="the notebook; with --accounts, the folder for the notebooks is made beside it")
    ap.add_argument("--stage", default="entry", choices=["entry", "round2", "trial", "crash-test", "security", "fix"])
    ap.add_argument("--models", default="", help="for every later stage: the models that passed")
    ap.add_argument("--accounts", type=int, default=1, help="share the crash test between so many accounts")
    ap.add_argument("--colab", action="store_true", help="for Google Colab: one card, results in Google Drive")
    ap.add_argument("--allow-changes", action="store_true", help="for tests: files not yet in git are used as they are")
    args = ap.parse_args(argv)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if (args.stage in ("entry", "round2")) == bool(models):
        ap.error("--models goes with every stage after the entry test, and they need it")
    if args.accounts > 1 and args.stage != "crash-test":
        ap.error("only the crash test is shared between accounts")
    if args.colab and args.stage not in COLAB_TITLE:
        ap.error("only the security test and the test of the fix may run on Colab's one card")
    code, commit, n = kit()
    if commit.endswith("changes") and not args.allow_changes:
        print("Not built: there are changes that are not in git. Commit them first, so that the "
              "results can be tied to a commit.")
        return 1
    if args.accounts == 1:
        todo = [(args.out, "", "")]
    else:
        folder = args.out.parent / "ACCT-main-test"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("ACCT-main-test-*.ipynb"):     # another split or other code: not to be mixed
            old.unlink()
        todo = [(folder / f"ACCT-main-test-{i}-of-{args.accounts}.ipynb", part, f"part {i} of {args.accounts}")
                for i, part in enumerate(split(models, args.accounts), 1)]
    for out, part, title in todo:                       # one copy of the code for all: see above
        text = json.dumps(notebook(code, args.stage, ",".join(models), part, title, args.colab), indent=1)
        out.write_bytes(text.encode("utf-8"))
        print(f"{out}: {part or args.stage}, {n} files from {commit[:12]}, {len(text) / 1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
