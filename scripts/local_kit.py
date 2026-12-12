"""Helpers for scripts/run_local.ps1 (checkpoint 15, the local model) and scripts/kaggle_run.py.

They work on one model of models.yaml: `local`, or the one named in ACCT_KIT_ALIAS.

    python scripts/local_kit.py modelfile --base-tag qwen3:8b --out data/ollama/x.Modelfile
    python scripts/local_kit.py check --model acct-...-16k --base-tag qwen3:8b --out data/local_model_x.json
    python scripts/local_kit.py set-model --from-check data/local_model_x.json
    python scripts/local_kit.py verdict --experiment qualify2-local-x [--smoke]
    python scripts/local_kit.py summary --wording a,b,c --requalify d --q8 e

modelfile writes the Modelfile of the study's copy of a model: its context length and sampling
          settings from models.yaml (local.ollama_parameters), since Ollama's OpenAI endpoint
          takes no top_k or min_p.
check     asks Ollama what the model can do and tests it before any run: the Modelfile's settings
          are in effect, tool calls work, thinking is off (book Section 6.8 prefers a model
          without reasoning; one that cannot stop, like gpt-oss, runs at the effort models.yaml
          sets), it is the very model models.yaml pins (ollama_digest), and a prompt of about 13,000 tokens arrives whole (Ollama silently
          cuts prompts longer than num_ctx). It also records whether the same seed gives the same
          reply (for the paper; not a condition). Writes the versions, digests and results to a
          JSON file; exit 1 if the model is unfit.
set-model points the `local` alias in models.yaml at the checked model (the original is kept
          as models.yaml.orig).
verdict   the qualification rule of Section 3.7: at least 80% of the no-fault runs right
          (outcome "success") in each framework, so at least 24 of 30 with three seeds. Exit 0
          if it qualifies, 3 if not, 4 if runs are missing. For a "wording" experiment (the
          CrewAI wording check: T05, T07, T09 x 3 seeds) the rule is at least 8 of 9 right.
summary   kit v3's answer in plain words: which fix worked, and the decision fixed in advance
          (ACCT_Book PROGRESS.md, 11 Dec 2026): the Q8_0 model if it qualifies (no change to
          the method); else the restated CrewAI wording if the 4-bit model then qualifies on
          fresh seeds; else no local model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
OLLAMA = os.environ.get("ACCT_OLLAMA_URL", "http://127.0.0.1:11434")
ALIAS = os.environ.get("ACCT_KIT_ALIAS", "local")
LOCAL = yaml.safe_load((ROOT / "models.yaml").read_text(encoding="utf-8"))[ALIAS]
PARAMS: dict = LOCAL.get("ollama_parameters") or {"num_ctx": 16384}
CTX = int(PARAMS["num_ctx"])
EFFORT = (LOCAL.get("extra_body") or {}).get("reasoning_effort")   # set for a model that always thinks
QUALIFY = 0.8                 # share of runs right in each framework (Section 3.7)
WORDING_FIXED = 8             # of 9: a wording that fixes the three CrewAI misses
LONG_TARGET = 13_000          # tokens: well past Ollama's 4K default, safely under 16,384
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()
TOOL = {"type": "function", "function": {
    "name": "get_order", "description": "Look up an order by its ID.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}},
                   "required": ["order_id"]}}}


def chat(c: httpx.Client, model: str, content: str, extra: dict, **kw) -> dict:
    """One request; temperature 0 unless kw sets it (the capability tests want no chance)."""
    body = {"model": model, "messages": [{"role": "user", "content": content}],
            "temperature": 0, **kw, **extra}
    r = c.post(f"{OLLAMA}/v1/chat/completions", json=body)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama answered {r.status_code}: {r.text[:300]}")
    return r.json()


def thought(msg: dict) -> str:
    text = msg.get("reasoning") or msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    if "<think>" in content:
        text += content.split("<think>", 1)[1].split("</think>", 1)[0]
    return text.strip()


def parameters(text: str) -> dict[str, list[str]]:
    """Ollama's /api/show "parameters" text, one "name value" per line."""
    out: dict[str, list[str]] = {}
    for line in (text or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            out.setdefault(parts[0], []).append(parts[1].strip().strip('"'))
    return out


def same_number(a: str, b) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-9)
    except ValueError:
        return False


def modelfile(args: argparse.Namespace) -> int:
    lines = [f"FROM {args.base_tag}"] + [f"PARAMETER {k} {v}" for k, v in PARAMS.items()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))    # no BOM
    print(f"  Modelfile: {', '.join(lines[1:])}")
    return 0


def check(args: argparse.Namespace) -> int:
    c = httpx.Client(timeout=900)
    info: dict = {"model": args.model, "base_tag": args.base_tag, "num_ctx": CTX, "problems": []}
    problems: list[str] = info["problems"]
    info["ollama_version"] = c.get(f"{OLLAMA}/api/version").json().get("version")
    show = c.post(f"{OLLAMA}/api/show", json={"model": args.model}).json()
    caps = show.get("capabilities") or []
    info.update(capabilities=caps, details=show.get("details"), parameters=show.get("parameters"))
    for m in c.get(f"{OLLAMA}/api/tags").json().get("models", []):
        name = m.get("name", "")
        if name in (args.model, f"{args.model}:latest"):
            info["digest"] = m.get("digest")
        if name in (args.base_tag, f"{args.base_tag}:latest"):
            info["base_digest"] = m.get("digest")
    pinned = LOCAL.get("ollama_digest")
    if pinned and not (info.get("base_digest") or "").removeprefix("sha256:").startswith(pinned):
        problems.append(f"{args.base_tag} is {(info.get('base_digest') or 'unknown')[:19]}, not the "
                        f"pinned {pinned}: the model in Ollama's library has changed")
    if "tools" not in caps:
        problems.append("Ollama says this model cannot make tool calls")
    have = parameters(show.get("parameters") or "")
    for k, v in PARAMS.items():
        if not any(same_number(x, v) for x in have.get(k, [])):
            problems.append(f"the model's {k} is {have.get(k, ['not set'])[-1]}, not {v} (Modelfile)")
    extra = ({"reasoning_effort": EFFORT} if EFFORT else
             {"reasoning_effort": "none"} if "thinking" in caps else {})
    info["extra_body"] = extra
    room = 1000 if EFFORT else 0                  # tokens for the thinking that comes first

    # 1. A plain reply, with thinking off.
    r = chat(c, args.model, "Reply with the single word: ready", extra, max_tokens=50 + room)
    msg = r["choices"][0]["message"]
    info["plain_reply"] = (msg.get("content") or "")[:200]
    info["plain_reasoning_chars"] = len(thought(msg))
    if thought(msg) and not EFFORT:
        problems.append("the model still thinks with thinking switched off")

    # 2. One tool call.
    r = chat(c, args.model, "Has order A-1001 shipped? Use the get_order tool.", extra,
             tools=[TOOL], max_tokens=300 + room)
    calls = r["choices"][0]["message"].get("tool_calls") or []
    info["tool_calls"] = calls
    if not any(tc.get("function", {}).get("name") == "get_order"
               and "A-1001" in (tc.get("function", {}).get("arguments") or "") for tc in calls):
        problems.append("no correct tool call in a one-tool test")

    # 3. A long prompt must arrive whole: measure tokens per word, then send about 13,000 tokens.
    def prompt(n: int) -> str:
        return ("Reply OK. " + " ".join(WORDS[i % len(WORDS)] for i in range(n))).strip()
    p0 = chat(c, args.model, prompt(0), extra, max_tokens=1)["usage"]["prompt_tokens"]
    p1 = chat(c, args.model, prompt(800), extra, max_tokens=1)["usage"]["prompt_tokens"]
    per_word = max(0.5, (p1 - p0) / 800)
    n = int((LONG_TARGET - p0) / per_word)
    expected = p0 + n * per_word
    try:
        got = chat(c, args.model, prompt(n), extra, max_tokens=1)["usage"]["prompt_tokens"]
    except RuntimeError as exc:
        got = None
        problems.append(f"a {LONG_TARGET:,}-token prompt failed: {exc}")
    info["long_prompt"] = {"words": n, "expected_tokens": round(expected), "reported_tokens": got}
    if got is not None and got < 0.95 * expected:
        problems.append(f"a prompt of about {expected:,.0f} tokens arrived as {got:,}: "
                        f"Ollama cut it, so num_ctx {CTX} is not in effect")

    # 4. Seeds (for the paper, not a condition): the study's sampling with the same seed twice,
    #    then another seed. Partly-on-CPU models may not repeat exactly.
    sampling = {**(LOCAL.get("sampling") or {})}
    def sample(seed: int) -> str:
        body = {**sampling, LOCAL.get("seed_param") or "seed": seed}
        r = chat(c, args.model, "In one sentence, describe a sunrise over a sugarcane farm.",
                 extra, max_tokens=60 + room, **body)
        return r["choices"][0]["message"].get("content") or ""
    a, b, other = sample(1234), sample(1234), sample(98765)
    info["seeds"] = {"sampling": sampling, "same_seed_same_reply": a == b,
                     "other_seed_other_reply": other != a, "replies": [a, b, other]}

    # Where the model sits: all on the GPU, or partly in main memory (slower, not wrong).
    for m in c.get(f"{OLLAMA}/api/ps").json().get("models", []):
        if m.get("name") in (args.model, f"{args.model}:latest"):
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            info["loaded"] = {"size_gb": round(size / 1e9, 2), "vram_gb": round(vram / 1e9, 2),
                              "on_gpu": round(vram / size, 3) if size else None,
                              "context_length": m.get("context_length")}
            if m.get("context_length") not in (None, CTX):
                problems.append(f"Ollama loaded the model with context {m.get('context_length')}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"  Ollama {info['ollama_version']}, model {args.model} ({args.base_tag})")
    print(f"  capabilities: {', '.join(caps) or '-'}; "
          + (f"thinking at its lowest: {extra}" if EFFORT else f"thinking off with: {extra or 'nothing needed'}"))
    print(f"  long prompt: {info['long_prompt']}")
    print(f"  seeds: same seed, same reply: {info['seeds']['same_seed_same_reply']}; "
          f"another seed, another reply: {info['seeds']['other_seed_other_reply']}")
    if info.get("loaded"):
        print(f"  loaded: {info['loaded']}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    print("  check passed" if not problems else "  check FAILED")
    return 0 if not problems else 1


def set_model(args: argparse.Namespace) -> int:
    chk = json.loads(Path(args.from_check).read_text(encoding="utf-8"))
    note = f"# {chk['base_tag']}, Modelfile settings above (scripts/run_local.ps1)"
    return edit_local(chk["model"], chk.get("extra_body") or {}, note)


def fake_local(args: argparse.Namespace) -> int:
    """Testing the kit without Ollama: the `local` alias goes to the fake model."""
    return edit_local("fake", {}, "# kit test only: the fake model", "http://127.0.0.1:8090/v1")


def edit_local(model: str, extra: dict, note: str, upstream: str | None = None) -> int:
    path = ROOT / "models.yaml"
    if not (ROOT / "models.yaml.orig").exists():
        shutil.copyfile(path, ROOT / "models.yaml.orig")
    raw = path.read_bytes().decode("utf-8")
    nl = "\r\n" if "\r\n" in raw else "\n"                  # keep the file's own line endings
    out, block = [], None
    for line in raw.splitlines(keepends=True):
        if line[:1].strip() and not line.startswith("#"):
            block = line.split(":", 1)[0].strip()          # a top-level key
        if block == "local":
            if line.startswith("  model:"):
                line = f"  model: {model}  {note}{nl}"
            elif line.startswith("  upstream:") and upstream:
                line = f"  upstream: {upstream}{nl}"
            elif line.startswith("  extra_body:"):
                continue
            elif line.startswith("  sampling:") and extra:
                out.append(line)
                line = f"  extra_body: {json.dumps(extra)}               # thinking off{nl}"
        out.append(line)
    text = "".join(out)
    local = yaml.safe_load(text)["local"]
    if (local.get("model") != model or (local.get("extra_body") or {}) != extra
            or (upstream and local.get("upstream") != upstream)):
        print(f"models.yaml was not updated as intended: {local}")
        return 1
    path.write_bytes(text.encode("utf-8"))
    print(f"  models.yaml: local -> {model}" + (f", extra_body {extra}" if extra else ""))
    return 0


def verdict(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT))
    from study.measures import outcome
    from study.results import Results

    data = Path(getattr(args, "data_root", None) or ROOT / "data")
    res = Results(data / "results.db")
    exp = res.experiment(args.experiment)
    if not exp:
        print(f"no experiment {args.experiment} in data/results.db")
        return 4
    vers = {r["item"]: r["version"] for r in res.query(
        "SELECT item, version FROM versions WHERE experiment_id = ?", (args.experiment,))}
    kind = exp["kind"]
    rows = res.query(
        "SELECT r.framework, r.task, r.ending, r.claim, c.passed FROM runs r"
        " JOIN checks c USING (experiment_id, run_id, attempt)"
        " WHERE r.experiment_id = ? AND r.excluded = 0", (args.experiment,))
    excluded = res.query("SELECT COUNT(*) AS n FROM runs WHERE experiment_id = ? AND excluded = 1",
                         (args.experiment,))[0]["n"]
    right: Counter = Counter()
    counted: Counter = Counter()
    kinds: dict[str, Counter] = defaultdict(Counter)
    missed: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        k = outcome(r["ending"], r["claim"], bool(r["passed"]))
        counted[r["framework"]] += 1
        kinds[r["framework"]][k] += 1
        if k == "success":
            right[r["framework"]] += 1
        else:
            missed[r["framework"]].append(f"{r['task']} ({k})")
    total, n = sum(right.values()), sum(counted.values())
    wording = vers.get("crewai:wording", "default")
    alias = json.loads(exp["models"])[0]
    title = (f"CrewAI wording check, wording {wording}" if kind == "wording"
             else "Qualification" + (" on fresh seeds" if kind == "requalify" else "")
             + ("" if wording == "default" else f", CrewAI wording {wording}"))
    print(f"\n  {title}: {vers.get(f'model:{alias}', alias)} ({args.experiment}): "
          f"{total} of {n} right")
    for fw in sorted(counted):
        print(f"    {fw:<10} {right[fw]:>2} of {counted[fw]:<2}  "
              + ", ".join(f"{k} {v}" for k, v in kinds[fw].most_common()))
        if missed[fw]:
            print(f"               missed: {', '.join(sorted(missed[fw]))}")
    if excluded:
        print(f"    ({excluded} attempt(s) excluded and redone, e.g. provider errors)")
    result = {"experiment": args.experiment, "kind": kind, "models": exp["models"],
              "model": vers.get(f"model:{alias}"), "crewai_wording": wording, "right": total,
              "counted": n, "planned": exp["n_runs"],
              "by_framework": {f: [right[f], counted[f]] for f in counted},
              "excluded_attempts": excluded}
    if args.smoke:
        result["verdict"] = "smoke test only"
        code = 0
        print("  (smoke test: a few runs to check the set-up, not a qualification)")
    elif n < exp["n_runs"]:
        result["verdict"] = "incomplete"
        code = 4
        print(f"  INCOMPLETE: {n} of {exp['n_runs']} runs counted; run the script again to finish")
    elif kind == "wording":
        fixed = total >= WORDING_FIXED
        result["verdict"] = "fixed" if fixed else "not fixed"
        code = 0 if fixed else 3
        print(f"  {'FIXED' if fixed else 'NOT FIXED'}: {total} of {n} right "
              f"(fixed means at least {WORDING_FIXED} of 9)")
    elif len(counted) == 3 and all(right[f] >= math.ceil(QUALIFY * counted[f]) for f in counted):
        result["verdict"] = "qualifies"
        code = 0
        print(f"  QUALIFIES: at least {QUALIFY:.0%} right in each framework")
    else:
        result["verdict"] = "does not qualify"
        code = 3
        need = ", ".join(f"{fw} {math.ceil(QUALIFY * counted[fw])} of {counted[fw]}" for fw in sorted(counted))
        print(f"  DOES NOT QUALIFY: needs at least {QUALIFY:.0%} right in each framework ({need})")
    out = data / "reports" / f"{args.experiment}_verdict.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return code


def _load(exp: str | None) -> dict | None:
    if not exp:
        return None
    f = ROOT / "data" / "reports" / f"{exp}_verdict.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _frameworks(v: dict) -> str:
    return ", ".join(f"{fw} {r} of {c}" for fw, (r, c) in sorted(v["by_framework"].items()))


def decide(wording: dict[str, dict | None], requalify: dict | None, q8: dict | None) -> list[str]:
    """Kit v3's answer, by the rule fixed before it ran (see the module docstring)."""
    def ok(v: dict | None, word: str) -> bool:
        return bool(v) and v.get("verdict") == word

    lines = ["Fix 1: the sharper copy of the model (Q8_0), CrewAI as it is"]
    if q8 is None:
        lines.append("    not run (download or pre-run check failed; see the log)")
    else:
        lines.append(f"    {q8['verdict'].upper()}: {q8['right']} of {q8['counted']} right "
                     f"({_frameworks(q8)})")
    lines.append("Fix 2: CrewAI's wording, on the 4-bit model (T05, T07, T09 x 3 seeds; "
                 f"fixed = at least {WORDING_FIXED} of 9)")
    names = {"default": "as it is (control)", "restate": "restated instruction",
             "no-frame": "CrewAI's 'final answer' frame left out"}
    for w, label in names.items():
        v = wording.get(w)
        lines.append(f"    {label:<40} " + (f"{v['right']} of {v['counted']} right, {v['verdict']}"
                                              if v else "not run"))
    if requalify is not None:
        lines.append(f"    restated instruction, all tasks on fresh seeds: "
                     f"{requalify['verdict'].upper()}: {requalify['right']} of "
                     f"{requalify['counted']} ({_frameworks(requalify)})")

    control, restate, noframe = (wording.get(w) for w in ("default", "restate", "no-frame"))
    lines.append("What it means:")
    if control and control["right"] >= WORDING_FIXED:
        lines.append("    The 4-bit model passed the control this time, so the old failure did "
                     "not repeat; the wording results prove nothing either way.")
    elif ok(restate, "fixed"):
        lines.append("    The wording is the cause: restating 'use the tools to complete the "
                     "request' fixes the CrewAI misses.")
    elif ok(noframe, "fixed"):
        lines.append("    CrewAI's own 'final answer' frame causes the misses; our wording alone "
                     "does not fix them (a finding for the book).")
    elif restate and noframe:
        lines.append("    Not the wording: the 4-bit model misses these tasks in CrewAI however "
                     "it is asked.")
    lines.append("Decision (fixed in advance):")
    if ok(q8, "qualifies"):
        lines.append("    USE the Q8_0 model, CrewAI unchanged: no change to the method.")
    elif ok(requalify, "qualifies"):
        lines.append("    USE the 4-bit model with the restated CrewAI wording. That wording then "
                     "applies to every model's CrewAI runs: a method change for the book.")
    else:
        lines.append("    No fix qualified: no local model. Next is the free Mistral model.")
    return lines


def summary(args: argparse.Namespace) -> int:
    names = [w.strip() for w in (args.wording or "").split(",")]
    wording = {w: _load(e) for w, e in zip(("default", "restate", "no-frame"), names) if e}
    lines = decide(wording, _load(args.requalify), _load(args.q8))
    print("\n" + "\n".join("  " + line for line in lines))
    out = ROOT / "data" / "reports" / "kit3_summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("modelfile")
    a.add_argument("--base-tag", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("check")
    a.add_argument("--model", required=True)
    a.add_argument("--base-tag", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("set-model")
    a.add_argument("--from-check", required=True)
    sub.add_parser("fake-local")
    a = sub.add_parser("verdict")
    a.add_argument("--experiment", required=True)
    a.add_argument("--smoke", action="store_true")
    a = sub.add_parser("summary")
    a.add_argument("--wording", help="the default, restate and no-frame experiments, in that order")
    a.add_argument("--requalify")
    a.add_argument("--q8")
    args = ap.parse_args()
    return {"modelfile": modelfile, "check": check, "set-model": set_model,
            "fake-local": fake_local, "verdict": verdict, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
