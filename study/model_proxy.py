"""The model-API proxy (book Section 6.8, checkpoint 8).

Sits between every framework and the model provider. The adapters point their model client at

    http://127.0.0.1:8081/run/{run_id}/v1

and send a short alias as the model name (models.yaml). For each chat-completions request the
proxy maps the alias to the real model, applies that model's fixed sampling settings (and
removes any an adapter added), adds a seed fixed by the run and the call number (so sampled
runs can be repeated), forwards the request, and records one row in model_calls.db:
tokens, cached and reasoning tokens, rupees, time, status, the model the reply names and its
system fingerprint. The 41st model call of a run is refused with 400, so a run caught in a loop
stops and its cost is bounded.

A model on a rate-limited account can be given a slower pace and quiet retries in models.yaml:
min_interval_s spaces out all runs' calls to it, and retry repeats a call the provider refused
(429, 5xx, no connection) after the wait the provider names, or 2, 4, 8 ... seconds. The agent
only ever sees the answer, so the provider's limits are not mistaken for an injected fault; the
row's flag keeps the number of retries ("provider_retries=2").

    MODEL_PROXY_DATA_DIR=data/pilot python -m study.model_proxy
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
CAP = 40
SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty",
                   "seed", "random_seed")


def call_seed(run_id: str, i: int) -> int:
    """The seed of a run's i-th model call: the first 31 bits of SHA-256("run_id:i").

    Each run and call gets its own seed, so runs that differ only in their seed (s1 to s5) are
    separate draws, and the same run gives the same draws when it is repeated."""
    return int.from_bytes(hashlib.sha256(f"{run_id}:{i}".encode()).digest()[:4], "big") & 0x7FFFFFFF

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, i INTEGER NOT NULL,
    alias TEXT, model_sent TEXT, model_reply TEXT, fingerprint TEXT,
    prompt_tokens INTEGER, completion_tokens INTEGER, cached_tokens INTEGER,
    reasoning_tokens INTEGER, finish_reason TEXT, n_tool_calls INTEGER, stream INTEGER,
    status INTEGER NOT NULL, latency_ms INTEGER, cost_inr REAL, flag TEXT, error TEXT,
    at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS ix_model_calls_run ON model_calls (run_id, i);
"""


def load_models(path: str | Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or ROOT / "models.yaml").read_text(encoding="utf-8"))


def prices_inr(models: dict[str, Any], alias: str) -> tuple[float, float] | None:
    """Rupees per million input and output tokens, or None if not yet pinned."""
    m = models[alias]
    if "price_inr_per_million" in m:
        p = m["price_inr_per_million"]
        return float(p["input"]), float(p["output"])
    p, rate = m.get("price_usd_per_million") or {}, models.get("usd_inr")
    if rate is None or p.get("input") is None or p.get("output") is None:
        return None
    return float(p["input"]) * rate, float(p["output"]) * rate


class Pace:
    """Spaces out the calls to one model, over all runs: each caller takes the next free slot."""

    def __init__(self) -> None:
        self._next = 0.0

    async def wait(self, interval: float) -> None:
        now_ = time.monotonic()
        at = max(now_, self._next)
        self._next = at + interval
        if at > now_:
            await asyncio.sleep(at - now_)

    def hold(self, seconds: float) -> None:
        """No call starts before this many seconds from now: the provider asked for a pause."""
        self._next = max(self._next, time.monotonic() + seconds)


def retry_wait(attempt: int, rule: dict[str, Any], headers: httpx.Headers | None = None) -> float:
    """Seconds to wait after the attempt-th refusal: the provider's Retry-After if it gives one
    in seconds, else base_s doubled each time; never more than max_s."""
    wait = float(rule.get("base_s", 2)) * 2 ** (attempt - 1)
    try:
        wait = max(wait, float((headers or {}).get("retry-after") or 0))
    except ValueError:
        pass                                     # an HTTP date: our own wait will do
    return min(wait, float(rule.get("max_s", 60)))


class CallStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._con.row_factory = sqlite3.Row
        self._con.executescript(SCHEMA)
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    def next_i(self, run_id: str) -> int:
        with self._lock:
            if run_id not in self._counts:
                row = self._con.execute("SELECT max(i) FROM model_calls WHERE run_id = ?",
                                        (run_id,)).fetchone()
                self._counts[run_id] = row[0] or 0
            self._counts[run_id] += 1
            return self._counts[run_id]

    def save(self, row: dict[str, Any]) -> None:
        row = {**row, "at": datetime.now(timezone.utc).isoformat()}
        cols = list(row)
        with self._lock:
            self._con.execute(f"INSERT INTO model_calls ({', '.join(cols)}) VALUES "
                              f"({', '.join('?' * len(cols))})", [row[c] for c in cols])
            self._con.commit()

    def rows(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._con.execute(
                "SELECT * FROM model_calls WHERE run_id = ? ORDER BY i", (run_id,))]

    def close(self) -> None:
        self._con.close()


def _usage_fields(usage: dict[str, Any] | None) -> dict[str, Any]:
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or {}
    cdetails = usage.get("completion_tokens_details") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": details.get("cached_tokens"),
            "reasoning_tokens": cdetails.get("reasoning_tokens")}


def create_app(models: dict[str, Any] | None = None, data_dir: str | Path | None = None,
               upstreams: dict[str, str] | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    models = models or load_models()
    data = Path(data_dir or os.environ.get("MODEL_PROXY_DATA_DIR", "data/dev"))
    store = CallStore(data / "model_calls.db")
    upstreams = upstreams or {}
    client = httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(600.0, connect=10.0))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client.aclose()
            store.close()

    app = FastAPI(title="Model-API proxy", lifespan=lifespan)
    app.state.store = store
    app.state.cap = CAP            # the study's safety cap; tests may lower it
    app.state.closed = set()       # runs the runner has closed (time limit, or collected)
    paces: dict[str, Pace] = {}

    def aliases() -> list[str]:
        return [k for k, v in models.items() if isinstance(v, dict)]

    def refuse(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message}, status_code=status)

    @app.post("/run/{run_id}/v1/chat/completions")
    async def chat(run_id: str, request: Request) -> Response:
        body = await request.json()
        alias = body.get("model")
        if alias not in aliases():
            return refuse(400, f"unknown model alias {alias!r}; known: {', '.join(aliases())}")
        cfg = models[alias]
        if not cfg.get("model"):
            return refuse(400, f"model alias {alias} has no model pinned yet (models.yaml)")
        i = store.next_i(run_id)
        row: dict[str, Any] = {"run_id": run_id, "i": i, "alias": alias, "model_sent": cfg["model"],
                               "stream": int(bool(body.get("stream")))}
        if run_id in app.state.closed:
            store.save({**row, "status": 400, "error": "closed"})
            return refuse(400, "run closed by the runner")
        if i > app.state.cap:
            store.save({**row, "status": 400, "error": "cap"})
            return refuse(400, "model-call cap reached for this run")

        # Fixed sampling per model: drop whatever the adapter set, then apply models.yaml, and
        # the call's seed under the provider's name for it (seed_param: seed, or random_seed).
        for f in SAMPLING_FIELDS:
            body.pop(f, None)
        body.update(cfg.get("sampling") or {})
        if cfg.get("seed_param"):
            body[cfg["seed_param"]] = call_seed(run_id, i)
        body.update(cfg.get("extra_body") or {})
        body["model"] = cfg["model"]
        if body.get("stream"):
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}

        headers = {"content-type": "application/json"}
        if cfg.get("api_key_env"):
            key = os.environ.get(cfg["api_key_env"])
            if not key:
                store.save({**row, "status": 401, "error": f"{cfg['api_key_env']} is not set"})
                return refuse(401, f"{cfg['api_key_env']} is not set on the model-API proxy")
            headers["authorization"] = f"Bearer {key}"
        url = (upstreams.get(alias) or cfg["upstream"]).rstrip("/") + "/chat/completions"
        expected = len(json.dumps(body.get("messages", []), ensure_ascii=False)) // 4
        started = time.perf_counter()
        refusals = 0                             # times the provider refused before it answered

        async def send(stream: bool) -> httpx.Response:
            """The provider's answer, at the model's pace and after its quiet retries."""
            nonlocal started, refusals
            pace, rule = paces.setdefault(alias, Pace()), cfg.get("retry") or {}
            interval, tries = float(cfg.get("min_interval_s") or 0), int(rule.get("tries") or 1)
            for attempt in range(1, tries + 1):
                await pace.wait(interval)
                last = attempt == tries or run_id in app.state.closed
                started = time.perf_counter()
                try:
                    r = await client.send(client.build_request("POST", url, json=body, headers=headers),
                                          stream=stream)
                except httpx.HTTPError:
                    if last:
                        raise
                    wait = retry_wait(attempt, rule)
                else:
                    if last or r.status_code not in (rule.get("statuses") or ()):
                        return r
                    wait = retry_wait(attempt, rule, r.headers)
                    if stream:
                        await r.aclose()
                refusals += 1
                pace.hold(wait)
            raise AssertionError("unreachable")

        def finish(status: int, reply: dict[str, Any], error: str | None = None) -> None:
            choice = (reply.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            fields = _usage_fields(reply.get("usage"))
            cost = None
            price = prices_inr(models, alias)
            if price and fields["prompt_tokens"] is not None:
                cost = (fields["prompt_tokens"] * price[0]
                        + (fields["completion_tokens"] or 0) * price[1]) / 1e6
            flag = None
            pt, window = fields["prompt_tokens"], cfg.get("context_window")
            if pt is not None and window and pt >= 0.98 * window:
                flag = "context_full"               # Ollama silently cuts longer prompts
            elif pt is not None and cfg.get("ollama_parameters") and pt < 0.5 * expected:
                flag = "prompt_shorter_than_expected"
            if refusals:
                flag = "; ".join(filter(None, (flag, f"provider_retries={refusals}")))
            store.save({**row, **fields, "model_reply": reply.get("model"),
                        "fingerprint": reply.get("system_fingerprint"),
                        "finish_reason": choice.get("finish_reason"),
                        "n_tool_calls": len(msg.get("tool_calls") or []), "status": status,
                        "latency_ms": int((time.perf_counter() - started) * 1000),
                        "cost_inr": cost, "flag": flag, "error": error})

        if not body.get("stream"):
            try:
                r = await send(stream=False)
            except httpx.HTTPError as exc:
                finish(599, {}, f"{type(exc).__name__}: {exc}")
                return refuse(502, f"model provider unreachable: {type(exc).__name__}")
            try:
                reply = r.json()
            except ValueError:
                reply = {}
            finish(r.status_code, reply if isinstance(reply, dict) else {},
                   None if r.status_code < 400 else r.text[:500])
            return Response(r.content, status_code=r.status_code,
                            media_type=r.headers.get("content-type", "application/json"))

        # Streaming: pass the chunks on as they come, and assemble the reply for the record.
        try:
            upstream = await send(stream=True)
        except httpx.HTTPError as exc:
            finish(599, {}, f"{type(exc).__name__}: {exc}")
            return refuse(502, f"model provider unreachable: {type(exc).__name__}")

        async def relay() -> AsyncIterator[bytes]:
            acc: dict[str, Any] = {"choices": [{"message": {"tool_calls": []}}]}
            calls: set[int] = set()
            try:
                async for line in upstream.aiter_lines():
                    yield (line + "\n").encode("utf-8")
                    if not line.startswith("data:") or line.strip() == "data: [DONE]":
                        continue
                    try:
                        chunk = json.loads(line[5:])
                    except ValueError:
                        continue
                    for k in ("model", "system_fingerprint", "usage"):
                        if chunk.get(k):
                            acc[k] = chunk[k]
                    for ch in chunk.get("choices") or []:
                        for tc in (ch.get("delta") or {}).get("tool_calls") or []:
                            calls.add(tc.get("index", 0))
                        if ch.get("finish_reason"):
                            acc["choices"][0]["finish_reason"] = ch["finish_reason"]
            finally:
                await upstream.aclose()
                acc["choices"][0]["message"]["tool_calls"] = sorted(calls)
                finish(upstream.status_code, acc)

        return StreamingResponse(relay(), status_code=upstream.status_code,
                                 media_type=upstream.headers.get("content-type", "text/event-stream"))

    @app.get("/run/{run_id}/calls")
    async def calls(run_id: str) -> list[dict[str, Any]]:
        return store.rows(run_id)

    @app.post("/run/{run_id}/close")
    async def close(run_id: str) -> dict[str, Any]:
        """Refuse the run's later model calls: the runner's 600-second limit (Section 7.4)."""
        app.state.closed.add(run_id)
        return {"run_id": run_id, "closed": True}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "aliases": aliases()}

    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("MODEL_PROXY_PORT", "8081")),
                log_level="warning")
