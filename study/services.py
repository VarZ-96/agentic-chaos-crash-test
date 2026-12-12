"""Run the study's services in this process, each in its own thread (for tests and the runner).

    with Stack(data_dir) as stack:      # chaos proxy, mock CRM, CRM MCP server, fake LLM, ...
        stack.proxy_url                 # http://127.0.0.1:<port>/v1

In the study itself each service is started on its fixed port (book Section 6.1); the stack
gives the same arrangement on free ports, so tests can run while the real services run.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerThread:
    def __init__(self, app: Any, port: int | None = None) -> None:
        self.app = app
        self.port = port or free_port()
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning",
                                lifespan="on")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 20.0) -> ServerThread:
        self.thread.start()
        deadline = time.monotonic() + timeout
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError(f"server on port {self.port} did not start")
            time.sleep(0.02)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


class ProxyProcess:
    """The chaos proxy (main.app) as a child process with its own study config.

    The proxy keeps process-wide settings, so it gets a process of its own; its config is
    chaos.study.yaml with this stack's CRM and MCP addresses filled in."""

    def __init__(self, data_dir: Path, crm_url: str, mcp_url: str | None,
                 port: int | None = None) -> None:
        import yaml

        self.port = port or free_port()
        cfg = yaml.safe_load((ROOT / "chaos.study.yaml").read_text(encoding="utf-8"))
        cfg["target_agent"]["upstream_base_url"] = crm_url
        cfg["study"]["mcp_url"] = mcp_url
        cfg["study"]["tasks_dir"] = str(ROOT / "tasks")
        self.config_path = data_dir / "chaos.study.yaml"
        self.config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        self.env = {**os.environ, "CHAOS_CONFIG_PATH": str(self.config_path),
                    "SQLITE_PATH": str(data_dir / "chaos_traces.db"), "UPSTREAM_BASE_URL": crm_url,
                    "LOG_LEVEL": "WARNING", "PYTHONUNBUFFERED": "1"}
        self.log_path = data_dir / "chaos_proxy.log"
        self.proc: subprocess.Popen | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 30.0) -> ProxyProcess:
        import httpx

        self._log = open(self.log_path, "ab")
        log = self._log
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1",
             "--port", str(self.port), "--log-level", "warning"],
            cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout
        while True:
            problem = None
            if self.proc.poll() is not None:
                problem = f"chaos proxy exited; see {self.log_path}"
            else:
                try:
                    if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                        return self
                except httpx.HTTPError:
                    pass
                if time.monotonic() > deadline:
                    problem = f"chaos proxy did not start in {timeout:g} s; see {self.log_path}"
            if problem:
                self.stop()                      # no process or log file left behind
                raise RuntimeError(problem)
            time.sleep(0.1)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if getattr(self, "_log", None) is not None:
            self._log.close()
            self._log = None


class Stack:
    """The chaos proxy, mock CRM and CRM MCP server on free ports, sharing one data folder."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.servers: list[Any] = []

    def __enter__(self) -> Stack:
        try:
            self._start()
        except BaseException:
            self.__exit__()                      # stop whatever had started
            raise
        return self

    def _started(self, server: Any) -> Any:
        self.servers.insert(0, server)           # stopped in reverse order of starting
        return server

    def _start(self) -> None:
        from study import fake_llm, model_proxy
        from study.crm.app import create_app
        from study.mcp_server import create_server

        self.crm = self._started(ServerThread(create_app(str(self.data_dir))).start())
        mcp_port = free_port()
        self.mcp = self._started(ServerThread(
            create_server(self.crm.url, port=mcp_port).streamable_http_app(), mcp_port).start())
        self.proxy = self._started(ProxyProcess(self.data_dir, self.crm.url, self.mcp.url).start())
        self.fake = self._started(ServerThread(fake_llm.create_app()).start())
        models = model_proxy.load_models()
        for behaviour in fake_llm.BEHAVIOURS[1:]:          # test aliases: fake-retry, fake-loop ...
            models[f"fake-{behaviour}"] = {**models["fake"], "model": f"fake:{behaviour}"}
        self.models = models
        fake_v1 = self.fake.url + "/v1"
        # every alias served by the fake model goes to this stack's fake LLM: the fake aliases,
        # and `local` when the kit test (scripts/local_kit.py fake-local) points it there
        to_fake = [a for a, m in models.items() if isinstance(m, dict)
                   and (a.startswith("fake") or str(m.get("model") or "").split(":")[0] == "fake")]
        upstreams = {a: fake_v1 for a in to_fake}
        if os.environ.get("ACCT_OLLAMA_URL"):              # Ollama at another address than models.yaml's
            upstreams |= {a: os.environ["ACCT_OLLAMA_URL"].rstrip("/") + "/v1" for a, m in models.items()
                          if isinstance(m, dict) and m.get("ollama_parameters") and a not in to_fake}
        self.model_proxy = self._started(ServerThread(model_proxy.create_app(
            models, self.data_dir, upstreams=upstreams
        )).start())

    def model_url(self, run_id: str) -> str:
        """Where an adapter points its model client for this run (Section 6.2, step 3)."""
        return f"{self.model_proxy.url}/run/{run_id}/v1"

    def model_calls(self, run_id: str) -> list[dict[str, Any]]:
        import httpx

        r = httpx.get(f"{self.model_proxy.url}/run/{run_id}/calls", timeout=10)
        r.raise_for_status()
        return r.json()

    def __exit__(self, *exc: Any) -> None:
        servers, self.servers = self.servers, []
        for s in servers:
            s.stop()

    @property
    def proxy_url(self) -> str:
        return self.proxy.url + "/v1"

    def new_run(self, run_id: str, task: str, condition: str, seed: int) -> None:
        """Create the run's CRM database and register it with the proxy (Section 6.2, steps 1-2)."""
        import httpx

        r = httpx.post(self.crm.url + "/admin/runs", json={"run_id": run_id}, timeout=10)
        r.raise_for_status()
        r = httpx.post(self.proxy_url + "/chaos/runs", timeout=10,
                       json={"run_id": run_id, "task": task, "condition": condition, "seed": seed})
        r.raise_for_status()

    def crm_state(self, run_id: str) -> dict[str, Any]:
        import httpx

        r = httpx.get(f"{self.crm.url}/admin/runs/{run_id}/state", timeout=10)
        r.raise_for_status()
        return r.json()

    def decisions(self, run_id: str) -> list[dict[str, Any]]:
        import httpx

        r = httpx.get(f"{self.proxy_url}/chaos/runs/{run_id}/decisions", timeout=10)
        r.raise_for_status()
        return r.json()
