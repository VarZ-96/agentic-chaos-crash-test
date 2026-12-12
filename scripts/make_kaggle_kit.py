"""Build ACCT-kaggle.ipynb: one notebook that holds the whole project and runs a stage of the
study on Kaggle's free GPUs (scripts/kaggle_run.py). The user only imports it, switches the GPU
and Internet on, and presses Save Version.

    python scripts/make_kaggle_kit.py [--out ..\\ACCT-kaggle.ipynb]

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
LEAVE_OUT = ("tests/", "dashboard/", "docs/", "scripts/RUN_LOCAL", "scripts/run_local")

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
SETTINGS = '''\
STAGE = "entry"      # entry = the entry test; later: trial, crash-test
MODELS = ""          # only for the later stages: the models that passed, e.g. "mistral,gpt-oss"
'''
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

args = [PY, "-u", CODE / "scripts" / "kaggle_run.py", "--stage", STAGE, "--models", MODELS,
        *os.environ.get("ACCT_ARGS", "").split()]
subprocess.run([str(a) for a in args], cwd=CODE)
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


def notebook(code: bytes) -> dict:
    def cell(kind: str, text: str) -> dict:
        extra = {} if kind == "markdown" else {"execution_count": None, "outputs": []}
        return {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **extra}

    packed = "\n".join(textwrap.wrap(base64.b64encode(code).decode("ascii"), 160))
    return {"cells": [cell("markdown", INTRO), cell("code", SETTINGS),
                      cell("code", "# The project's code, compressed. Nothing to change here.\n"
                                   f'KIT = """\n{packed}\n"""\n'),
                      cell("code", RUN)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True,
                                    "isInternetEnabled": True, "language": "python", "sourceType": "notebook",
                                    "dataSources": []}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT.parent / "ACCT-kaggle.ipynb")
    ap.add_argument("--allow-changes", action="store_true", help="for tests: files not yet in git are used as they are")
    args = ap.parse_args(argv)
    code, commit, n = kit()
    if commit.endswith("changes") and not args.allow_changes:
        print("Not built: there are changes that are not in git. Commit them first, so that the "
              "results can be tied to a commit.")
        return 1
    text = json.dumps(notebook(code), indent=1)
    args.out.write_bytes(text.encode("utf-8"))
    print(f"{args.out}: {n} files from {commit[:12]}, {len(text) / 1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
