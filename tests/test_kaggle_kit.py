"""The Kaggle kit: the entry test's fixed rule, going on after a session ended, and the notebook."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sqlite3
import sys
import tarfile
import textwrap
import time
import zipfile

import pytest
import yaml

from scripts import kaggle_run, make_kaggle_kit, merge_results
from study.grids import expand
from study.results import Results
from study.services import ServerThread
from tests.fake_ollama import DIGESTS, create_app

MODELS = yaml.safe_load((kaggle_run.ROOT / "models.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def ollama():
    servers = []

    def start(**kw):
        servers.append(ServerThread(create_app(**kw)).start())
        return servers[-1]

    yield start
    for s in servers:
        s.stop()


def run(tmp_path, server, *args, session="one", **kw) -> tuple[int, str, list[str]]:
    """One Kaggle session: its own scratch folder, the outputs of earlier ones as its inputs."""
    out = tmp_path / "input" / session / "acct-results.zip"
    code = kaggle_run.main(["--ollama", server.url, "--scratch", str(tmp_path / f"scratch-{session}"),
                            "--inputs", str(tmp_path / "input"), "--out", str(out), *args])
    out = next(out.parent.glob("*.zip"))
    with zipfile.ZipFile(out) as z:
        return code, z.read("SUMMARY.txt").decode(), z.namelist()


@pytest.fixture
def quick(monkeypatch):
    """The runs themselves are tested elsewhere: here each stage's runs are written at once."""
    asked = []

    def runs(data, experiment, kind, models, only, seed, minutes, url, seeds=()):
        asked.append((experiment, only, round(minutes)))
        right = quick_right.get(only, 30)
        res = Results(data / "results.db")
        specs = expand(kind, models)
        res.start_experiment(experiment_id=experiment, kind=kind, config_hash="h", grid_seed=seed, budget_inr=None,
                             models=models, n_runs=len(specs), versions={f"model:{m}": MODELS[m]["model"] for m in models})
        have = {r["run_id"] for r in res.query("SELECT run_id FROM runs WHERE experiment_id = ?", (experiment,))}
        todo = [s for s in specs if s.model == only and s.run_id not in have
                and (not seeds or s.seed in seeds)][:quick_limit.get(only)]
        n = {"crewai": 0}
        for i, s in enumerate(todo, 1):
            ok = True
            if s.framework == "crewai":
                n["crewai"] += 1
                ok = n["crewai"] <= right
            res.write_run(experiment, {
                "run_id": s.run_id, "attempt": 1, "framework": s.framework, "profile": s.profile, "mcp": 0,
                "model": s.model, "task": s.task, "condition": s.condition, "seed": s.seed, "order_index": i,
                "service_run_id": s.run_id, "started_at": "t", "finished_at": "t", "ending": "finished", "claim": "DONE",
                "excluded": 0}, check={"passed": int(ok), "duplicates": 0, "unwanted": 0, "detail": {}})

    quick_right: dict[str, int] = {}
    quick_limit: dict[str, int] = {}
    monkeypatch.setattr(kaggle_run, "runs", runs)
    return asked, quick_right, quick_limit


def test_the_first_two_that_pass_are_the_studys_models(tmp_path, ollama, quick):
    asked, _, _ = quick
    server = ollama()
    code, summary, names = run(tmp_path, server, "--stage", "entry")
    assert code == 0 and "the study's two models are mistral and gpt-oss" in summary
    assert "qwen: not needed" in summary
    assert [a[:2] for a in asked] == [("entry-mistral", "mistral"), ("entry-gpt-oss", "gpt-oss")]
    assert {"results.db", "models/mistral.json", "reports/entry-mistral_verdict.json"} <= set(names)
    # the study's copies carry exactly the settings of models.yaml
    made = server.app.state.made
    assert {m: d["parameters"] for m, d in made.items()} == {
        MODELS[a]["model"]: MODELS[a]["ollama_parameters"] for a in ("mistral", "gpt-oss")}


def test_the_reserve_is_run_only_when_one_fails(tmp_path, ollama, quick):
    asked, right, _ = quick
    right["gpt-oss"] = 23                                        # of 30 in CrewAI: one short
    _, summary, _ = run(tmp_path, ollama(), "--stage", "entry")
    assert "gpt-oss (gpt-oss:20b): DOES NOT QUALIFY, 83 of 90 right (agents 30 of 30, crewai 23 of 30" in summary
    assert "the study's two models are mistral and qwen" in summary
    assert [a[1] for a in asked] == ["mistral", "gpt-oss", "qwen"]


@pytest.mark.parametrize("fail, words", [(("gpt-oss", "qwen"), "only mistral passed"),
                                         (("mistral", "gpt-oss", "qwen"), "no model passed")])
def test_one_model_or_none(tmp_path, ollama, quick, fail, words):
    quick[1].update(dict.fromkeys(fail, 10))
    assert words in run(tmp_path, ollama(), "--stage", "entry")[1]


@pytest.mark.parametrize("fail, words, ran", [
    ((), "the study's two models are qwen and gemma", ["qwen", "gemma"]),
    (("gemma",), "the study's two models are qwen and granite", ["qwen", "gemma", "granite"]),
    (("gemma", "granite"), "only qwen passed", ["qwen", "gemma", "granite"])])
def test_the_second_round(tmp_path, ollama, quick, fail, words, ran):
    asked, right, _ = quick
    right.update(dict.fromkeys(fail, 10))
    code, summary, _ = run(tmp_path, ollama(), "--stage", "round2")
    assert code == 0 and words in summary and "qwen: 210 of 210 runs done" in summary
    assert [a[1] for a in asked] == ran and asked[0][0] == "trial"
    assert asked[1][0] == "entry-gemma"


def test_the_second_round_goes_on_when_the_trial_cannot_run(tmp_path, ollama, quick):
    server = ollama(digests={MODELS["qwen"]["ollama_base"]: "0" * 64})
    _, summary, _ = run(tmp_path, server, "--stage", "round2")
    assert "STOPPED: qwen failed the check" in summary and "qwen and gemma" in summary


def test_a_stopped_session_is_continued_from_its_output(tmp_path, ollama, quick):
    asked, _, limit = quick
    server = ollama()
    limit["gpt-oss"] = 40                                        # the session ends after 40 of its runs
    _, summary, _ = run(tmp_path, server, "--stage", "entry")
    assert "INCOMPLETE, 40 of 40 right" in summary and "NOT FINISHED" in summary
    limit.clear()
    asked.clear()
    _, summary, _ = run(tmp_path, server, "--stage", "entry", session="two")
    assert "the study's two models are mistral and gpt-oss" in summary
    assert [a[1] for a in asked] == ["gpt-oss"]                  # the finished model is not run again


def test_no_time_left_starts_nothing(tmp_path, ollama, quick):
    _, summary, _ = run(tmp_path, ollama(), "--stage", "entry", "--hours", "0")
    assert "not started, time is up" in summary and "NOT FINISHED" in summary and not quick[0]


def test_a_changed_or_unfit_model_is_not_tested(tmp_path, ollama, quick):
    tag = MODELS["mistral"]["ollama_base"]
    server = ollama(digests={tag: "0" * 64})                     # the library now serves another model
    _, summary, _ = run(tmp_path, server, "--stage", "entry")
    assert "mistral (" + tag + "): FAILED the check" in summary
    assert "the study's two models are gpt-oss and qwen" in summary


def test_the_later_stages(tmp_path, ollama, quick):
    server = ollama()
    assert run(tmp_path, server, "--stage", "trial")[0] == 1                             # no model named
    assert "one model" in run(tmp_path, server, "--stage", "trial", "--models", "mistral,qwen", session="b")[1]
    _, summary, _ = run(tmp_path, server, "--stage", "trial", "--models", "mistral", session="c")
    assert "mistral: 210 of 210 runs done" in summary and "FINISHED." in summary
    quick[2]["gpt-oss"] = 100
    _, summary, _ = run(tmp_path, server, "--stage", "crash-test", "--models", "mistral,gpt-oss", session="d")
    assert "mistral: 780 of 780" in summary and "gpt-oss: 100 of 780" in summary and "NOT FINISHED" in summary


def test_the_security_stage(tmp_path, ollama, quick):
    code, summary, names = run(tmp_path, ollama(), "--stage", "security", "--models", "qwen,gemma")
    assert code == 0 and "qwen: 90 of 90 runs done" in summary and "gemma: 90 of 90" in summary and "FINISHED." in summary
    assert [a[:2] for a in quick[0]] == [("security", "qwen"), ("security", "gemma")] and "results.db" in names


def test_the_stage_of_the_fix(tmp_path, ollama, quick):
    code, summary, _ = run(tmp_path, ollama(), "--stage", "fix", "--models", "qwen,gemma")
    assert code == 0 and "qwen: 135 of 135 runs done" in summary and "gemma: 135 of 135" in summary and "FINISHED." in summary


@pytest.mark.parametrize("models, accounts", [(["mistral", "gpt-oss"], n) for n in range(1, 7)]
                         + [(["mistral"], n) for n in (1, 2, 3)])
def test_the_parts_cover_the_crash_test_once(models, accounts):
    specs = expand("crash-test", models)
    parts = [kaggle_run.shares(p, "crash-test", models) for p in make_kaggle_kit.split(models, accounts)]
    mine = [[s.run_id for s in specs if s.model in p and s.seed in p[s.model]] for p in parts]
    assert len(mine) == accounts and sorted(sum(mine, [])) == sorted(s.run_id for s in specs)
    assert max(map(len, mine)) - min(map(len, mine)) <= 260
    for ids in mine:                                  # every framework in every part, equally often
        n = [sum(i.startswith(f"{f}-default__") for i in ids) for f in ("langgraph", "crewai", "agents")]
        assert n[0] == n[1] == n[2] > 0


def test_more_accounts_than_parts():
    with pytest.raises(ValueError, match="1 to 3 accounts"):
        make_kaggle_kit.split(["mistral"], 4)


def test_friends_share_the_crash_test_and_the_parts_are_joined(tmp_path, ollama, quick):
    server, both, files = ollama(), ["mistral", "gpt-oss"], []
    for i, part in enumerate(make_kaggle_kit.split(both, 4)):
        home = tmp_path / f"friend{i}"
        args = ["--stage", "crash-test", "--models", ",".join(both), "--part", part]
        if i == 3:                                        # this one needs two sessions
            quick[2]["gpt-oss"] = 300
            assert "gpt-oss, tries 2 and 3: 300 of 520" in run(home, server, *args)[1]
            quick[2].clear()
        code, summary, names = run(home, server, *args, session="two")
        assert code == 0 and "\nFINISHED." in summary, summary
        files.append(home / "scratch-two" / "data" / "results.db")
    assert [p.name for p in sorted((tmp_path / "friend1" / "input" / "two").iterdir())] == [
        "acct-results-mistral-2-mistral-3.zip"]
    into = tmp_path / "all.db"
    assert merge_results.merge(into, files, "crash-test") == {"added": 1560, "already there": 0}
    assert Results(into).experiment("crash-test")["finished_at"] is not None


@pytest.mark.parametrize("args, words", [
    (["--stage", "entry", "--part", "mistral"], "leave PART empty"),
    (["--stage", "trial", "--models", "mistral", "--part", "mistral:1"], "leave PART empty"),
    (["--stage", "crash-test", "--models", "mistral", "--part", "gpt-oss:1"], "is not known"),
    (["--stage", "crash-test", "--models", "mistral", "--part", "mistral:4"], "is not known")])
def test_a_wrong_part_is_refused(tmp_path, ollama, quick, args, words):
    code, summary, _ = run(tmp_path, ollama(), *args)
    assert code == 1 and words in summary and not quick[0]


def test_real_runs_through_the_whole_path(tmp_path, ollama, monkeypatch):
    """No shortcut: the runner, the adapters and the proxies against the fake Ollama, for a few runs."""
    monkeypatch.setattr(kaggle_run, "CANDIDATES", ("gpt-oss",))
    real, seen = kaggle_run.subprocess.run, {}

    def limited(cmd, **kw):
        if "study.runner" in cmd:
            cmd = [*cmd, "--limit", "3"]
            seen["runner"] = cmd
        return real(cmd, **kw)

    monkeypatch.setattr(kaggle_run.subprocess, "run", limited)
    server = ollama()
    _, summary, _ = run(tmp_path, server, "--stage", "entry")
    assert "INCOMPLETE, 3 of 3 right" in summary, summary
    assert "--stop-after-min" in seen["runner"]
    jobs = [c for c in server.app.state.chats if c["seed"] is not None and c["max_tokens"] is None]
    assert jobs and all(c["reasoning_effort"] == "low" and c["temperature"] == 1.0 for c in jobs)


def test_the_notebook_holds_the_code_and_compiles(tmp_path):
    out = tmp_path / "n.ipynb"
    assert make_kaggle_kit.main(["--out", str(out), "--allow-changes"]) == 0
    nb = json.loads(out.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    for c, kind in zip(cells, (x["cell_type"] for x in nb["cells"])):
        if kind == "code":
            compile(c, "cell", "exec")
    assert nb["metadata"]["kaggle"]["isInternetEnabled"] and out.stat().st_size < 900_000     # Kaggle: 1 MB
    scope: dict = {}
    exec(cells[2], scope)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(scope["KIT"])), mode="r:xz") as t:
        files = {m.name: t.extractfile(m).read() for m in t.getmembers()}
    manifest = files.pop("MANIFEST.txt").decode()
    assert {"scripts/kaggle_run.py", "study/runner.py", "models.yaml", "requirements.lock", "main.py"} <= set(files)
    assert not any(f.startswith((".env", "data/", "tests/")) or f.endswith(".db") for f in files)
    for name, data in files.items():
        assert f"{hashlib.sha256(data).hexdigest()}  {name}" in manifest


def test_the_friends_notebooks_hold_the_same_code(tmp_path):
    make = ["--out", str(tmp_path / "n.ipynb"), "--allow-changes", "--stage", "crash-test", "--models", "mistral,gpt-oss"]
    assert make_kaggle_kit.main([*make, "--accounts", "5"]) == 0
    assert make_kaggle_kit.main([*make, "--accounts", "3"]) == 0          # the earlier five are gone
    folder = tmp_path / "ACCT-main-test"
    cells = [["".join(c["source"]) for c in json.loads(p.read_text(encoding="utf-8"))["cells"]]
             for p in sorted(folder.iterdir())]
    assert len(cells) == 3 and len({(c[2], c[3]) for c in cells}) == 1 and "part 2 of 3" in cells[1][0]
    parts = []
    for c in cells:
        scope: dict = {}
        exec(c[1], scope)
        assert (scope["STAGE"], scope["MODELS"]) == ("crash-test", "mistral,gpt-oss")
        parts.append(scope["PART"])
    assert parts == make_kaggle_kit.split(["mistral", "gpt-oss"], 3)
    for wrong in (["--stage", "entry", "--accounts", "2"], ["--stage", "trial"], ["--models", "mistral"]):
        with pytest.raises(SystemExit):
            make_kaggle_kit.main(["--out", str(tmp_path / "x.ipynb"), "--allow-changes", *wrong])


def ollama_archive(program: bytes) -> bytes:
    """A .tar.zst laid out like Ollama's, with `program` in place of the real one."""
    import zstandard

    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as t:
        for name, data in (("lib/ollama/x.so", b"lib"), ("bin/ollama", program)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return zstandard.ZstdCompressor().compress(raw.getvalue())


def test_unpacking_ollama(tmp_path):
    (tmp_path / "o.tar.zst").write_bytes(ollama_archive(b"prog"))
    program = kaggle_run.unpack(tmp_path / "o.tar.zst", tmp_path / "into")
    assert program.as_posix().endswith("bin/ollama") and program.read_bytes() == b"prog"


def test_without_a_gpu_it_says_what_to_switch_on(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: None)
    with pytest.raises(kaggle_run.Stop, match="Accelerator, GPU T4 x2"):
        kaggle_run.start_ollama("http://127.0.0.1:9", tmp_path, tmp_path / "log")


def test_everybody_must_use_the_same_cards(tmp_path, monkeypatch):
    class Done:
        returncode, stdout = 0, "GPU 0: Tesla P100-PCIE-16GB\n"

    monkeypatch.setattr(kaggle_run.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(kaggle_run.subprocess, "run", lambda *a, **kw: Done)
    with pytest.raises(kaggle_run.Stop, match="needs the GPU T4 x2"):
        kaggle_run.start_ollama("http://127.0.0.1:9", tmp_path, tmp_path / "log")


def test_one_card_is_enough_for_the_security_test_but_always_the_same_kind():
    t4, p100 = "GPU 0: Tesla T4 (UUID: GPU-1)", "GPU 0: Tesla P100-PCIE-16GB (UUID: GPU-2)"
    kaggle_run.cards_ok(t4, "", True)
    kaggle_run.cards_ok(t4.replace("GPU-1", "GPU-9"), t4 + "\n", True)         # another session, the same kind
    with pytest.raises(kaggle_run.Stop, match="made on Tesla T4, and this is Tesla P100"):
        kaggle_run.cards_ok(p100, t4, True)
    with pytest.raises(kaggle_run.Stop, match="made on Tesla T4, Tesla T4, and this is Tesla T4"):
        kaggle_run.cards_ok(t4, f"{t4}\n{t4}", True)
    with pytest.raises(kaggle_run.Stop, match="needs the GPU T4 x2"):
        kaggle_run.cards_ok(t4, "", False)


def test_a_disconnected_session_goes_on_from_what_was_saved(tmp_path, ollama, quick, monkeypatch):
    """Colab ends without warning: only what the saver had packed is left."""
    monkeypatch.setattr(kaggle_run, "cards_ok", lambda *a: None)
    server, real = ollama(), kaggle_run.runs
    quick[2]["qwen"] = 25
    saved = []

    def runs_then_gone(data, *a, **kw):
        real(data, *a, **kw)
        writer = sqlite3.connect(data / "results.db")                         # somebody is writing at this moment
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE runs SET claim = 'half written'")
        for _ in range(200):
            time.sleep(0.05)
            if (tmp_path / "input" / "one" / "acct-results.zip").exists():
                break
        writer.rollback()
        writer.close()
        saved.append((tmp_path / "input" / "one" / "acct-results.zip").read_bytes())
        raise KeyboardInterrupt

    monkeypatch.setattr(kaggle_run, "runs", runs_then_gone)
    args = ("--stage", "security", "--models", "qwen,gemma")
    with pytest.raises(KeyboardInterrupt):
        run(tmp_path, server, *args, "--save-every", "0.002")
    out = tmp_path / "input" / "one" / "acct-results.zip"
    out.write_bytes(saved[0])                                                 # the last pack never happened
    with zipfile.ZipFile(out) as z:
        assert "STILL RUNNING" in z.read("SUMMARY.txt").decode() and z.namelist()[-1] == "results.db"
        (tmp_path / "look.db").write_bytes(z.read("results.db"))
    look = sqlite3.connect(tmp_path / "look.db")
    n, whole = look.execute("SELECT count(*), sum(claim = 'DONE') FROM runs").fetchone()
    assert 0 < n <= 25 and n == whole                                         # whatever was saved is sound
    look.close()
    monkeypatch.setattr(kaggle_run, "runs", real)
    quick[2].clear()
    code, summary, _ = run(tmp_path, server, *args, session="two")
    assert code == 0 and "qwen: 90 of 90" in summary and "gemma: 90 of 90" in summary and "FINISHED." in summary


@pytest.mark.parametrize("stage", ["security", "fix"])
def test_the_colab_notebook(tmp_path, stage):
    out = tmp_path / "colab.ipynb"
    make = ["--out", str(out), "--allow-changes", "--colab", "--stage"]
    assert make_kaggle_kit.main([*make, stage, "--models", "qwen,gemma"]) == 0
    nb = json.loads(out.read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in cells:
        compile(c, "cell", "exec")
    assert nb["metadata"]["accelerator"] == "GPU" and nb["metadata"]["colab"]["gpuType"] == "T4"
    assert "PYTHONPATH" in cells[-2] and "env=ENV" in cells[-2]               # Colab's own folders are left out
    assert "drive.mount" in cells[0] and "--save-every 5" in cells[0] and "files.download" in cells[-1]
    assert f"MyDrive/ACCT-{stage}" in cells[0] and not any("{stage}" in c or "{title}" in c for c in cells[:2] + cells[-2:])
    assert f'STAGE = "{stage}"' in cells[1] and 'MODELS = "qwen,gemma"' in cells[1]
    with pytest.raises(SystemExit):
        make_kaggle_kit.main([*make, "crash-test", "--models", "qwen,gemma"])


@pytest.fixture
def served():
    """A web server with one file; returns a function that puts bytes there and gives the address."""
    from fastapi import FastAPI
    from fastapi.responses import Response

    app, files = FastAPI(), {}
    app.get("/file")(lambda: Response(files["data"]))
    server = ServerThread(app).start()

    def put(data: bytes) -> tuple[str, str]:
        files["data"] = data
        return server.url + "/file", hashlib.sha256(data).hexdigest()

    yield put
    server.stop()


def test_a_damaged_download_is_refused(tmp_path, monkeypatch, served):
    monkeypatch.setattr(kaggle_run.time, "sleep", lambda s: None)
    url, sha = served(b"good")
    kaggle_run.download(url, sha, tmp_path / "f")
    assert (tmp_path / "f").read_bytes() == b"good"
    with pytest.raises(kaggle_run.Stop, match="Internet"):
        kaggle_run.download(url, "0" * 64, tmp_path / "f")


@pytest.mark.skipif(sys.platform == "win32", reason="the kit runs on Linux")
def test_ollama_is_downloaded_started_and_stopped(tmp_path, monkeypatch, served):
    """The whole start on Linux, with a program that behaves like Ollama in Ollama's archive."""
    program = textwrap.dedent(f"""\
        #!{sys.executable}
        import os, sys
        sys.path.insert(0, {str(kaggle_run.ROOT)!r})
        import uvicorn
        from tests.fake_ollama import create_app
        assert sys.argv[1:] == ["serve"]
        host, port = os.environ["OLLAMA_HOST"].split(":")
        uvicorn.run(create_app(), host=host, port=int(port), log_level="warning")
        """).encode()
    smi = tmp_path / "bin" / "nvidia-smi"
    smi.parent.mkdir()
    smi.write_text("#!/bin/sh\necho 'GPU 0: Tesla T4'; echo 'GPU 1: Tesla T4'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{smi.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(kaggle_run, "OLLAMA_TAR", served(ollama_archive(program)))
    from study.services import free_port

    url = f"http://127.0.0.1:{free_port()}"
    proc = kaggle_run.start_ollama(url, tmp_path, tmp_path / "ollama.log")
    try:
        assert kaggle_run.alive(url) and not (tmp_path / "ollama.tar.zst").exists()
        kaggle_run.api(url, "/api/pull", {"model": "gpt-oss:20b"})
        with pytest.raises(RuntimeError, match="does not exist"):
            kaggle_run.api(url, "/api/pull", {"model": "no-such-model"})
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    assert not kaggle_run.alive(url)


def test_the_candidates_are_pinned():
    for a in (*kaggle_run.CANDIDATES, *kaggle_run.SECOND_ROUND):
        m = MODELS[a]
        assert DIGESTS[m["ollama_base"]].startswith(m["ollama_digest"])
        assert m["ollama_parameters"]["num_ctx"] == m["context_window"]
        assert m["ollama_parameters"]["num_predict"] == 4096
        for k, v in m["sampling"].items():
            assert m["ollama_parameters"][k] == v
