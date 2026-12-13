"""The command line (acct/cli.py), the Docker files and the CI workflow.

The commands are tried with the server or module they hand over to replaced, so nothing listens
on a port here; the real services are started in CI (docker job) and by hand.
"""
from __future__ import annotations

import importlib
import os
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
import yaml

from acct import cli

ROOT = Path(__file__).resolve().parent.parent


# -- the command ------------------------------------------------------------------------------------
def test_help_lists_every_command(capsys):
    assert cli.main(["--help"]) == 0
    text = capsys.readouterr().out
    assert all(f"acct {name}" in text for name in cli.COMMANDS)
    assert cli.main([]) == 2                                      # no command: help, and an error code


def test_an_unknown_command_is_refused(capsys):
    assert cli.main(["deploy"]) == 2
    assert "no command 'deploy'" in capsys.readouterr().err


def test_the_console_script_points_at_main():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"] == {"acct": "acct.cli:main"}
    assert project["project"]["dependencies"] == []               # the lock stays the one list of packages
    assert {"acct*", "app*", "study*", "dashboard*"} <= set(project["tool"]["setuptools"]["packages"]["find"]["include"])


@pytest.mark.parametrize("command, module, args", [
    ("demo", "study.demo", ["--json"]),
    ("dashboard", "dashboard.server", ["--no-browser"]),
])
def test_commands_hand_over_to_the_modules(monkeypatch, command, module, args):
    seen = []
    monkeypatch.setattr(importlib.import_module(module), "main", lambda argv: seen.append(argv) or 0)
    assert cli.main([command, *args]) == 0
    assert seen and seen[0][-len(args):] == args


def test_rehearse_runs_the_script(monkeypatch):
    seen = []

    class Script:
        @staticmethod
        def main(argv):
            seen.append(argv)
            return 0

    monkeypatch.setattr(cli, "_script", lambda name: Script if name == "rehearse" else None)
    assert cli.main(["rehearse", "--kind", "trial", "--limit", "3"]) == 0
    assert seen == [["--kind", "trial", "--limit", "3"]]


def test_the_rehearsal_script_can_be_loaded():
    assert callable(cli._script("rehearse").main)


def test_test_runs_pytest_offline_from_the_checkout(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd, cwd: calls.append((cmd, cwd)) or 0)
    assert cli.main(["test", "-k", "cli"]) == 0
    assert calls == [([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", "cli"], cli.ROOT)]


def test_analysis_runs_both_tables_on_one_file(monkeypatch, tmp_path):
    from study import hypotheses, security

    db = tmp_path / "results.db"
    db.write_bytes(b"")
    seen = []
    monkeypatch.setattr(hypotheses, "main", lambda argv: seen.append(("h", argv)) or 0)
    monkeypatch.setattr(security, "main", lambda argv: seen.append(("s", argv)) or 0)
    assert cli.main(["analysis", "--results", str(db)]) == 0
    assert seen == [("h", ["--results", str(db)]), ("s", ["--results", str(db)])]


def test_analysis_without_a_results_file(capsys, tmp_path):
    assert cli.main(["analysis", "--results", str(tmp_path / "other.db")]) == 1
    assert "No results file" in capsys.readouterr().err


# -- the services ------------------------------------------------------------------------------------
@pytest.fixture()
def clean_env(monkeypatch, tmp_path):
    """The proxy command sets two variables and moves to the checkout; all three are undone after."""
    for name in ("CHAOS_CONFIG_PATH", "UPSTREAM_BASE_URL"):
        monkeypatch.setenv(name, "-")                              # remembers the value from before
        monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


@pytest.fixture()
def no_server(monkeypatch):
    import uvicorn

    started = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append((app, kw)))
    return started


def test_proxy_takes_the_study_config(clean_env, no_server):
    assert cli.main(["proxy", "--config", "chaos.study.yaml", "--upstream", "http://crm:9009", "--port", "18080"]) == 0
    assert os.environ["CHAOS_CONFIG_PATH"] == str((ROOT / "chaos.study.yaml").resolve())
    assert os.environ["UPSTREAM_BASE_URL"] == "http://crm:9009"
    assert Path.cwd() == ROOT
    app, kw = no_server[0]
    assert app == "main:app" and kw["host"] == "127.0.0.1" and kw["port"] == 18080
    assert kw["app_dir"] == str(ROOT) and kw["reload"] is False


def test_proxy_defaults_to_the_demo_config(clean_env, no_server):
    assert cli.main(["proxy"]) == 0
    assert os.environ["CHAOS_CONFIG_PATH"] == str((ROOT / "chaos.yaml").resolve())
    assert no_server[0][1]["port"] == 8080


def test_proxy_refuses_a_missing_config(clean_env, no_server, capsys):
    with pytest.raises(SystemExit):
        cli.main(["proxy", "--config", "nowhere.yaml"])
    assert "no config file" in capsys.readouterr().err and not no_server


def test_crm_serves_the_study_crm(no_server, tmp_path):
    assert cli.main(["crm", "--host", "0.0.0.0", "--port", "19009", "--data-dir", str(tmp_path / "crm")]) == 0
    app, kw = no_server[0]
    assert app.title.startswith("Shreeji Agro CRM") and kw["host"] == "0.0.0.0" and kw["port"] == 19009
    assert (tmp_path / "crm").is_dir()                            # the seed was built there


def test_the_dashboard_listens_where_it_is_told(monkeypatch, tmp_path, no_server):
    from dashboard import server

    monkeypatch.setattr(server, "running", lambda url: False)
    assert server.main(["--data", str(tmp_path), "--no-browser", "--host", "0.0.0.0", "--port", "18765"]) == 0
    assert no_server[0][1]["host"] == "0.0.0.0" and no_server[0][1]["port"] == 18765
    no_server.clear()
    assert server.main(["--data", str(tmp_path), "--no-browser"]) == 0
    assert no_server[0][1]["host"] == "127.0.0.1"                 # unchanged without --host


# -- the published results ---------------------------------------------------------------------------
def make_zip(path: Path, content: bytes = b"db") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("results.db", content)
    return path


def test_unpack_puts_results_db_in_place_once(tmp_path):
    data = tmp_path / "data"
    first = make_zip(tmp_path / "a.zip", b"first")
    assert "Unpacked" in cli.unpack_results(first, data)
    assert (data / "results.db").read_bytes() == b"first"
    second = make_zip(tmp_path / "b.zip", b"second")
    assert "Using" in cli.unpack_results(second, data)
    assert (data / "results.db").read_bytes() == b"first"         # never overwritten
    assert not (data / "results.db.part").exists()


def test_unpack_without_a_zip_or_a_db_in_it(tmp_path):
    assert "No " in cli.unpack_results(tmp_path / "missing.zip", tmp_path / "data")
    with zipfile.ZipFile(tmp_path / "other.zip", "w") as z:
        z.writestr("runs.csv", "a,b")
    assert "holds no results.db" in cli.unpack_results(tmp_path / "other.zip", tmp_path / "data")
    assert not (tmp_path / "data" / "results.db").exists()


def test_dashboard_unpacks_before_it_starts(monkeypatch, tmp_path):
    from dashboard import server

    seen = []
    monkeypatch.setattr(server, "main", lambda argv: seen.append(argv) or 0)
    zipped = make_zip(tmp_path / "r.zip")
    data = tmp_path / "data"
    assert cli.main(["dashboard", "--unpack", str(zipped), "--data", str(data), "--host", "0.0.0.0"]) == 0
    assert (data / "results.db").exists()
    assert seen == [["--data", str(data), "--host", "0.0.0.0"]]


def test_the_published_zip_holds_the_results():
    with zipfile.ZipFile(cli.RESULTS_ZIP) as z:
        assert "results.db" in z.namelist()


# -- check -------------------------------------------------------------------------------------------
def test_lock_mismatches_reads_versions_and_markers(tmp_path):
    from importlib.metadata import version

    lock = tmp_path / "requirements.lock"
    lock.write_text("# a comment\n"
                    f"PyYAML=={version('PyYAML')}\n"
                    "pytest==0.0.1\n"
                    "surely-not-installed-acct==1.0\n"
                    'never-here==1.0 ; sys_platform == "no-such-platform"\n', encoding="utf-8")
    assert cli.lock_mismatches(lock) == [f"pytest {version('pytest')} (lock: 0.0.1)",
                                         "surely-not-installed-acct is missing (lock: 1.0)"]


def test_both_configs_load_and_a_broken_one_is_named(tmp_path):
    assert cli.config_problem(ROOT / "chaos.yaml") is None
    assert cli.config_problem(ROOT / "chaos.study.yaml") is None
    broken = tmp_path / "chaos.yaml"
    broken.write_text("version: 1\ntarget_agent: 7\n", encoding="utf-8")
    assert cli.config_problem(broken)


def test_check_reports_and_fails_on_a_problem(monkeypatch, capsys):
    monkeypatch.setattr(cli, "lock_mismatches", lambda lock: [])
    assert cli.main(["check"]) == 0
    out = capsys.readouterr().out
    assert "chaos.study.yaml loads" in out and "10 task files" in out and out.rstrip().endswith("Ready.")
    monkeypatch.setattr(cli, "lock_mismatches", lambda lock: ["pytest 1 (lock: 2)"])
    assert cli.main(["check"]) == 1
    assert "FAIL  1 packages differ" in capsys.readouterr().out


# -- Docker and CI -----------------------------------------------------------------------------------
def test_the_default_image_is_still_the_proxy():
    stages = [line.split()[-1] for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
              if line.startswith("FROM ")]
    assert stages[-1] == "runtime" and "study" in stages          # docker build . gives the proxy
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert 'CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]' in text
    assert "COPY --chown=appuser:appuser tasks/ ./tasks/" in text   # the study's schedule needs them
    assert "requirements.lock" in text


def test_dockerignore_keeps_private_and_local_files_out():
    rules = {line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()}
    assert {".git", ".venv", "venv", "data", "**/*.db", ".env"} <= rules
    assert not any(rule.startswith("results") for rule in rules)  # the published results go in


def compose(*names: str) -> dict:
    merged: dict = {}
    for name in names:
        doc = yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))
        for svc, spec in doc.get("services", {}).items():
            base = merged.setdefault("services", {}).setdefault(svc, {})
            for key, value in spec.items():
                if key == "volumes" and key in base:                # compose merges mounts by target
                    targets = {v.split(":")[1]: v for v in base[key]}
                    targets.update({v.split(":")[1]: v for v in value})
                    base[key] = list(targets.values())
                else:
                    base[key] = value
    return merged


def test_compose_runs_the_proxy_the_dashboard_and_the_crm():
    services = compose("docker-compose.yml")["services"]
    assert services["proxy"]["build"]["target"] == "runtime"
    assert services["proxy"]["environment"]["CHAOS_CONFIG_PATH"] == "${CHAOS_CONFIG:-chaos.yaml}"
    assert {"./chaos.yaml:/app/chaos.yaml:ro", "./chaos.study.yaml:/app/chaos.study.yaml:ro"} <= set(services["proxy"]["volumes"])
    assert services["dashboard"]["build"]["target"] == "study"
    assert "./results:/app/results:ro" in services["dashboard"]["volumes"]
    assert services["dashboard"]["command"][-2:] == ["--unpack", "/app/results/results.zip"]
    assert services["crm"]["profiles"] == ["crm"] and services["crm"]["command"][0] == "crm"
    ports = [p for s in services.values() for p in s["ports"]]
    assert ports == ["127.0.0.1:8080:8080", "127.0.0.1:8765:8765", "127.0.0.1:9009:9009"]
    for name, spec in services.items():                            # every command exists
        assert spec.get("command", ["dashboard"])[0] in cli.COMMANDS or name == "proxy"


def test_the_data_override_mounts_data_read_only():
    volumes = compose("docker-compose.yml", "docker-compose.data.yml")["services"]["dashboard"]["volumes"]
    assert "./data:/app/data:ro" in volumes and "dashboard-data:/app/data" not in volumes
    assert "./results:/app/results:ro" in volumes


def test_ci_runs_the_suite_and_builds_the_images():
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True))                    # YAML 1.1 reads "on" as true
    assert set(on) == {"push", "pull_request"}
    steps = {job: workflow["jobs"][job]["steps"] for job in ("tests", "docker")}
    python = next(s for s in steps["tests"] if s.get("uses", "").startswith("actions/setup-python"))
    assert python["with"]["python-version"] == "3.11.9"
    runs = [s.get("run", "") for s in steps["tests"]]
    assert "python -m pip install -r requirements.lock" in runs
    assert "python -m pytest -q -p no:cacheprovider" in runs
    docker = "\n".join(s.get("run", "") for s in steps["docker"])
    assert "docker build -t acct-proxy ." in docker and "docker build --target study" in docker
    assert "docker compose config --quiet" in docker
