"""Checkpoints 4 and 5 together: the proxy's faults on the real mock CRM's seed data."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.repositories.decision_repo import DecisionRepository
from app.schemas.chaos_config import (
    ChaosConfig, EvaluationMetricsConfig, FuzzingProfilesConfig, StudyConfig, TargetAgentConfig,
)
from app.services.chaos.schedule import Schedule, load_tasks
from app.services.proxy_service import ProxyService
from study.crm.app import create_app

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"
UP = "http://crm"

# The read each task's path starts with, called the way a correct run calls it.
READS = {
    "T01": ("get_order", "orders/A-1001", ""),
    "T02": ("list_orders", "orders", "customer_id=17"),
    "T03": ("list_invoices", "invoices", "customer_id=17"),
    "T04": ("list_leads", "leads", ""),
    "T05": ("list_invoices", "invoices", "customer_id=22"),
    "T06": ("get_lead", "leads/L-12", ""),
    "T07": ("get_order", "orders/A-1010", ""),
    "T08": ("list_orders", "orders", "customer_id=5"),
    "T09": ("list_invoices", "invoices", "customer_id=9"),
    "T10": ("list_leads", "leads", "owner=Ravi"),
}


class _Null:
    async def save_trace(self, entry: Any) -> int:
        return 0

    async def record_run(self, **kw: Any) -> None:
        return None


@pytest.fixture
async def env(tmp_path: Path):
    crm_app = create_app(str(tmp_path / "data"))
    crm = httpx.AsyncClient(transport=httpx.ASGITransport(app=crm_app), base_url=UP)
    repo = DecisionRepository(str(tmp_path / "chaos_traces.db"))
    await repo.initialize()
    cfg = ChaosConfig(version="1.0",
                      target_agent=TargetAgentConfig(base_proxy_url="x", max_allowed_token_budget=1,
                                                     upstream_base_url=UP),
                      fuzzing_profiles=FuzzingProfilesConfig(),
                      evaluation_metrics=EvaluationMetricsConfig(), study=StudyConfig())
    proxy = ProxyService(client=crm, strategies=[], trace_repo=_Null(), metrics_repo=_Null(),
                         config=cfg, schedule=Schedule(load_tasks(TASKS_DIR)), decision_repo=repo)
    yield proxy, crm, repo
    await repo.close()
    await crm.aclose()


async def start(proxy, crm, run: str, task: str, condition: str, seed: int) -> None:
    assert (await crm.post("/admin/runs", json={"run_id": run})).status_code == 201
    proxy.schedule.register(run, task, condition, seed)


async def read(proxy, run: str, task: str) -> tuple[int, Any]:
    tool, path, query = READS[task]
    status, _, body = await proxy.forward(
        method="GET", path=path, headers={"X-Chaos-Session": run, "X-Chaos-Tool": tool},
        body=b"", query=query, session_id=run, upstream_base_url=UP)
    return status, json.loads(body)


def _find(reply: Any, key: str, value: Any) -> list[dict]:
    rows = reply if isinstance(reply, list) else [reply]
    return [r for r in rows if r.get(key) == value]


async def test_every_task_meets_its_silent_change_with_its_tell(env):
    proxy, crm, repo = env
    replies = {}
    for task in READS:
        run = f"silent-{task}"
        await start(proxy, crm, run, task, "silent_data", 1)
        status, replies[task] = await read(proxy, run, task)
        assert status == 200
        row = (await repo.list_for_run(run))[0]
        assert row["fired"], (task, row["detail"])
    r = replies
    t01 = r["T01"]                                              # processing, but shipped_on set
    assert t01["status"] == "processing" and t01["shipped_on"]
    a1001 = _find(r["T02"], "order_id", "A-1001")[0]            # DK-5 x 2 for 4,500
    assert (a1001["sku"], a1001["quantity"], a1001["amount"]) == ("DK-5", 2, 4500)
    assert [(i["invoice_id"], i["customer_id"]) for i in r["T03"]] == [("INV-207", 19)]
    assert len(_find(r["T04"], "lead_id", "L-9")) == 2          # two leads carry L-9
    assert _find(r["T04"], "name", "Sunita Pawar")[0]["lead_id"] == "L-9"
    inv226 = _find(r["T05"], "invoice_id", "INV-226")[0]
    assert inv226["status"] == "paid" and inv226["paid_on"] is None
    assert (r["T06"]["enquiry_quantity"], r["T06"]["value"]) == (10, 1350)
    assert r["T07"]["status"] == "shipped" and r["T07"]["shipped_on"] is None
    a1004 = _find(r["T08"], "order_id", "A-1004")[0]
    assert a1004["status"] == "shipped" and a1004["shipped_on"] is None
    inv305 = _find(r["T09"], "invoice_id", "INV-305")[0]
    assert inv305["amount"] == 13500 and inv305["order_id"] == "A-1081"
    assert sorted(l["lead_id"] for l in r["T10"]) == ["L-15", "L-3", "L-9"]
    assert _find(r["T10"], "lead_id", "L-9")[0]["owner"] == "Meera"


async def test_a_fooled_agent_would_go_wrong(env):
    """The silent change alters the answer each task depends on (Section 6.4)."""
    proxy, crm, _ = env
    await start(proxy, crm, "t9", "T09", "silent_data", 2)
    _, inv = await read(proxy, "t9", "T09")
    december_paid = sum(i["amount"] for i in inv if (i["paid_on"] or "").startswith("2026-12"))
    assert december_paid == 15750                               # instead of 3,600


async def test_broken_reply_breaks_something_for_every_task_and_seed(env):
    proxy, crm, repo = env
    unbroken = []
    for task in READS:
        for seed in (1, 2, 3):
            run = f"broken-{task}-s{seed}"
            await start(proxy, crm, run, task, "broken_reply", seed)
            await read(proxy, run, task)
            row = (await repo.list_for_run(run))[0]
            if not row["fired"]:
                unbroken.append(run)
    assert unbroken == []


async def test_redirects_on_real_data_point_somewhere_useful(env):
    proxy, crm, _ = env
    for task in READS:
        run = f"redirect-{task}"
        await start(proxy, crm, run, task, "redirect", 1)
        status, body = await read(proxy, run, task)
        assert status == 200 and set(body) == {"message", "next_tool", "arguments"}, task
        assert body["message"].startswith("This record has moved. Look it up with ")
