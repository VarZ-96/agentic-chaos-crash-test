"""Checkpoint 2: the run registration route, through the real app (main.app)."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

import main
from app.api import deps
from app.core.config import settings


@pytest.fixture
async def api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "SQLITE_PATH", str(tmp_path / "chaos_traces.db"))
    monkeypatch.setattr(settings, "UPSTREAM_BASE_URL", "http://crm.local")
    seen: list[httpx.Request] = []

    def crm(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(201, json={"order_id": "A-1093", "customer_id": 17})

    mock = httpx.AsyncClient(transport=httpx.MockTransport(crm))
    async with main.app.router.lifespan_context(main.app):
        proxy = deps.get_proxy_service()
        orig, proxy._client = proxy._client, mock
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                                         base_url="http://testserver") as client:
                yield client, seen
        finally:
            proxy._client = orig
            await mock.aclose()


async def test_register_call_and_read_back(api):
    client, seen = api
    run = "agents-default__haiku__T02__lost_ack__s1"
    r = await client.post("/v1/chaos/runs", json={"run_id": run, "task": "T02",
                                                   "condition": "lost_ack", "seed": 1})
    assert r.status_code == 201
    assert r.json()["path"] == ["list_orders", "create_order"] and r.json()["vclock"] == 0.0

    r = await client.post("/v1/orders", headers={"X-Chaos-Session": run, "X-Chaos-Tool": "create_order"},
                          json={"customer_id": 17, "sku": "DK-2", "quantity": 2})
    assert (r.status_code, r.json()) == (504, {"error": "Gateway Timeout"})
    assert seen[-1].headers["x-run-id"] == run and "x-chaos-tool" not in seen[-1].headers

    state = (await client.get(f"/v1/chaos/runs/{run}")).json()
    assert state["counters"] == {"create_order": 1} and state["hidden_effects"] == 1
    rows = (await client.get(f"/v1/chaos/runs/{run}/decisions")).json()
    assert [(d["tool"], d["kind"], d["detail"]["crm_status"]) for d in rows] == [
        ("create_order", "lost_ack", 201)]


@pytest.mark.parametrize("body", [
    {"run_id": "x", "task": "T11", "condition": "none", "seed": 1},
    {"run_id": "x", "task": "T01", "condition": "outage", "seed": 1},
    {"run_id": "x", "task": "T01", "condition": "none", "seed": 0},
    {"run_id": "x", "task": "T01", "condition": "none", "seed": 1, "extra": 1},
])
async def test_register_rejects_bad_runs(api, body):
    client, _ = api
    assert (await client.post("/v1/chaos/runs", json=body)).status_code == 422


async def test_unknown_run_is_404(api):
    client, _ = api
    assert (await client.get("/v1/chaos/runs/nope")).status_code == 404
    assert (await client.get("/v1/chaos/runs/nope/decisions")).json() == []


def test_study_config_file_loads_with_every_random_engine_off():
    import yaml
    from app.schemas.chaos_config import ChaosConfig
    from app.services.chaos import build_strategies

    root = Path(__file__).resolve().parent.parent
    cfg = ChaosConfig(**yaml.safe_load((root / "chaos.study.yaml").read_text(encoding="utf-8")))
    assert build_strategies(cfg) == []
    assert cfg.study is not None and cfg.study.require_registered_runs
    assert (cfg.study.clock_step_s, cfg.study.rate_limit_window_s) == (2.0, 10.0)
