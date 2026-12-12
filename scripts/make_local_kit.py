"""Build ACCT-local-kit.zip: the project as git sees it (tracked and new files, nothing that
.gitignore leaves out: no venv, .venv, data or databases), RUN_LOCAL.cmd and RUN_LOCAL.txt at
the top, and MANIFEST.txt with the git state and a SHA-256 for every file, so the results can
be tied to the exact code that produced them.

    python scripts/make_local_kit.py [--out ..\\ACCT-local-kit.zip]
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP = "acct"                                   # the folder inside the zip


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT.parent / "ACCT-local-kit.zip"))
    out = Path(ap.parse_args().out)
    files = sorted({f for f in git("ls-files", "--cached", "--others", "--exclude-standard").splitlines()
                    if (ROOT / f).is_file()})
    extra = {"RUN_LOCAL.cmd": "scripts/RUN_LOCAL.cmd", "RUN_LOCAL.txt": "scripts/RUN_LOCAL.txt"}
    lines = [f"ACCT local kit, built {datetime.now():%Y-%m-%d %H:%M}",
             f"branch {git('rev-parse', '--abbrev-ref', 'HEAD').strip()}, "
             f"HEAD {git('rev-parse', 'HEAD').strip()}",
             "uncommitted changes against HEAD (git status --short):",
             *("  " + s for s in git("status", "--short").splitlines()), "", "sha256  file"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            data = (ROOT / f).read_bytes()
            z.writestr(f"{TOP}/{f}", data)
            lines.append(f"{hashlib.sha256(data).hexdigest()}  {f}")
        for name, src in extra.items():
            z.writestr(f"{TOP}/{name}", (ROOT / src).read_bytes())
        z.writestr(f"{TOP}/MANIFEST.txt", "\n".join(lines) + "\n")
    print(f"{out}: {len(files)} files + {len(extra)} launchers, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
