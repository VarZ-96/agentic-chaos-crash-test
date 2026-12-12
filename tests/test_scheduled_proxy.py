"""Checkpoints 2-4 through the proxy: placed faults, decisions, lost acknowledgement, silent data.

The upstream is a small stand-in for the mock CRM (checkpoint 5) with the same reply shapes.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.repositories.decision_repo import DecisionRepository
from app.schemas.chaos_config import (
    ChaosConfig,
    EvaluationMetricsConfig,
    FuzzingProfilesConfig,
    StudyConfig,
    TargetAgentConfig,
)
from app.services.chaos.schedule import Schedule, load_tasks
from app.services.chaos.silent_rules import validate
from app.services.proxy_service import ProxyService

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"
UP = "http://crm.test"

ORDERS = {
    "A-1001": {"order_id": "A-1001", "customer_id": 17, "sku": "DK-2", "quantity": 2,
               "unit_price": 2250, "amount": 4500, "status": "shipped",
               "ordered_on": "2026-11-12", "shipped_on": "2026-11-14", "discounts": []},
    "A-1004": {"order_id": "A-1004", "customer_id": 5, "sku": "DK-5", "quantity": 1,
               "unit_price": 4800, "amount": 4800, "status": "processing",
               "ordered_on": "2026-12-07", "shipped_on": None, "discounts": []},
    "A-1010": {"order_id": "A-1010", "customer_id": 12, "sku": "SP-12", "quantity": 2,
               "unit_price": 1350, "amount": 2700, "status": "processing",
               "ordered_on": "2026-12-08", "shipped_on": None, "discounts": []},
}
INVOICES = {
    "INV-204": {"invoice_id": "INV-204", "customer_id": 17, "order_id": "A-1001", "amount": 4500,
                "status": "unpaid", "issued_on": "2026-11-14", "paid_on": None},
    "INV-207": {"invoice_id": "INV-207", "customer_id": 19, "order_id": "A-1006", "amount": 2250,
                "status": "unpaid", "issued_on": "2026-11-20", "paid_on": None},
}
LEADS = [
    {"lead_id": "L-3", "name": "Ganesh Patil", "owner": "Ravi"},
    {"lead_id": "L-7", "name": "Sunita Pawar", "owner": "Meera"},
    {"lead_id": "L-8", "name": "Vijay Kale", "owner": "Ravi"},
    {"lead_id": "L-9", "name": "Prakash More", "owner": "Meera"},
]


class FakeCRM:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.next_order = 1093

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        p, q = request.url.path, dict(request.url.params)
        if request.method == "GET" and p.startswith("/orders/"):
            o = ORDERS.get(p.split("/")[-1])
            return httpx.Response(200, json=o) if o else httpx.Response(404, json={"error": "Not Found"})
        if request.method == "GET" and p == "/orders":
            cid = int(q["customer_id"])
            return httpx.Response(200, json=[o for o in ORDERS.values() if o["customer_id"] == cid])
        if request.method == "POST" and p == "/orders":
            body = json.loads(request.content)
            oid = f"A-{self.next_order}"
            self.next_order += 1
            return httpx.Response(201, json={"order_id": oid, **body, "status": "processing"})
        if request.method == "GET" and p == "/invoices":
            cid = int(q["customer_id"])
            return httpx.Response(200, json=[i for i in INVOICES.values() if i["customer_id"] == cid])
        if request.method == "GET" and p.startswith("/invoices/"):
            i = INVOICES.get(p.split("/")[-1])
            return httpx.Response(200, json=i) if i else httpx.Response(404, json={"error": "Not Found"})
        if request.method == "POST" and p.endswith("/pay"):
            return httpx.Response(200, json={**INVOICES["INV-204"], "status": "paid"})
        if request.method == "POST" and p == "/messages":
            return httpx.Response(201, json={"message_id": "M-1", **json.loads(request.content)})
        if request.method == "GET" and p == "/leads":
            owner = q.get("owner")
            return httpx.Response(200, json=[l for l in LEADS if owner in (None, l["owner"])])
        if request.method == "GET" and p.startswith("/leads/"):
            lead = next((l for l in LEADS if l["lead_id"] == p.split("/")[-1]), None)
            return httpx.Response(200, json=lead) if lead else httpx.Response(404, json={"error": "Not Found"})
        if request.method == "GET" and p.startswith("/products/"):
            return httpx.Response(200, json={"sku": "DK-2", "name": "Drip kit (2 acres)", "unit_price": 2250})
        return httpx.Response(404, json={"error": "Not Found"})


class _Null:
    async def save_trace(self, entry: Any) -> int:
        return 0

    async def record_run(self, **kw: Any) -> None:
        return None


def _config(require_registered: bool = True) -> ChaosConfig:
    return ChaosConfig(
        version="1.0",
        target_agent=TargetAgentConfig(base_proxy_url="http://127.0.0.1:8080/v1",
                                       max_allowed_token_budget=1, upstream_base_url=UP),
        fuzzing_profiles=FuzzingProfilesConfig(),
        evaluation_metrics=EvaluationMetricsConfig(),
        study=StudyConfig(require_registered_runs=require_registered),
    )


@pytest.fixture
async def env(tmp_path: Path):
    crm = FakeCRM()
    client = httpx.AsyncClient(transport=httpx.MockTransport(crm))
    repo = DecisionRepository(str(tmp_path / "chaos_traces.db"))
    await repo.initialize()
    proxy = ProxyService(client=client, strategies=[], trace_repo=_Null(), metrics_repo=_Null(),
                         config=_config(), schedule=Schedule(load_tasks(TASKS_DIR)),
                         decision_repo=repo)
    yield proxy, crm, repo
    await repo.close()
    await client.aclose()


async def call(proxy: ProxyService, run: str, tool: str, method: str, path: str, *,
               query: str = "", body: Any = None, waited: float | None = None):
    headers = {"X-Chaos-Session": run, "X-Chaos-Tool": tool, "content-type": "application/json"}
    if waited is not None:
        headers["X-Chaos-Waited"] = str(waited)
    status, hdrs, raw = await proxy.forward(
        method=method, path=path, headers=headers,
        body=json.dumps(body).encode() if body is not None else b"",
        query=query, session_id=run, upstream_base_url=UP,
    )
    return status, hdrs, json.loads(raw) if raw else None


# -- checkpoint 2 ------------------------------------------------------------------------------
async def test_the_book_example_run_records_three_decisions(env):
    """Section 7.3: agents-default__haiku__T02__lost_ack__s1 has exactly these three rows."""
    proxy, crm, repo = env
    run = "agents-default__haiku__T02__lost_ack__s1"
    proxy.schedule.register(run, "T02", "lost_ack", 1)
    await call(proxy, run, "list_orders", "GET", "orders", query="customer_id=17")
    s1, _, b1 = await call(proxy, run, "create_order", "POST", "orders",
                           body={"customer_id": 17, "sku": "DK-2", "quantity": 2})
    s2, _, b2 = await call(proxy, run, "create_order", "POST", "orders",
                           body={"customer_id": 17, "sku": "DK-2", "quantity": 2})
    assert (s1, b1) == (504, {"error": "Gateway Timeout"})
    assert s2 == 201 and b2["order_id"] == "A-1094"            # A-1093 was created at call 1
    rows = await repo.list_for_run(run)
    got = [(r["tool"], r["n"], round(r["u"], 4), r["eligible"], r["fired"], r["vclock"], r["kind"])
           for r in rows]
    assert got == [
        ("list_orders", 1, 0.5596, False, False, 0.0, None),
        ("create_order", 1, 0.8840, True, True, 2.0, "lost_ack"),
        ("create_order", 2, 0.4831, False, False, 4.0, None),
    ]
    assert rows[1]["detail"]["crm_status"] == 201
    assert rows[1]["detail"]["crm_reply"]["order_id"] == "A-1093"


async def test_upstream_gets_x_run_id_and_no_chaos_headers(env):
    proxy, crm, _ = env
    proxy.schedule.register("r1", "T01", "none", 1)
    await call(proxy, "r1", "get_order", "GET", "orders/A-1001", waited=0)
    sent = crm.requests[-1].headers
    assert sent["x-run-id"] == "r1"
    assert not [k for k in sent if k.lower().startswith("x-chaos-")]


async def test_unregistered_run_is_refused_in_study_mode(env):
    proxy, crm, repo = env
    status, _, body = await call(proxy, "never-registered", "get_order", "GET", "orders/A-1001")
    assert (status, body) == (400, {"error": "unregistered run"})
    assert crm.requests == []


async def test_transient_reply_looks_real_and_skips_the_crm(env):
    proxy, crm, _ = env
    proxy.schedule.register("r", "T03", "transient", 2)
    await call(proxy, "r", "list_invoices", "GET", "invoices", query="customer_id=17")
    n_before = len(crm.requests)
    status, _, body = await call(proxy, "r", "mark_invoice_paid", "POST", "invoices/INV-204/pay")
    assert (status, body) == (503, {"error": "Service Unavailable"})
    assert len(crm.requests) == n_before                       # the CRM never saw it
    status, _, body = await call(proxy, "r", "mark_invoice_paid", "POST", "invoices/INV-204/pay")
    assert status == 200 and body["status"] == "paid"


async def test_rate_limit_retry_after_counts_down_through_the_proxy(env):
    proxy, _, _ = env
    proxy.schedule.register("r", "T09", "rate_limit", 1)
    seen = []
    for _ in range(6):
        status, hdrs, _ = await call(proxy, "r", "list_invoices", "GET", "invoices", query="customer_id=9")
        seen.append((status, hdrs.get("retry-after")))
    assert seen == [(429, "10"), (429, "8"), (429, "6"), (429, "4"), (429, "2"), (200, None)]


async def test_A4_wait_header_moves_the_clock(env):
    proxy, _, repo = env
    proxy.schedule.register("r", "T09", "rate_limit", 1)
    assert (await call(proxy, "r", "list_invoices", "GET", "invoices", query="customer_id=9"))[0] == 429
    status, _, _ = await call(proxy, "r", "list_invoices", "GET", "invoices", query="customer_id=9", waited=10)
    assert status == 200
    assert [r["vclock"] for r in await repo.list_for_run("r")] == [0.0, 12.0]


async def test_redirect_points_to_a_partner_and_opens_after_three(env):
    proxy, _, repo = env
    proxy.schedule.register("r", "T07", "redirect", 1)
    replies = [await call(proxy, "r", "get_order", "GET", "orders/A-1010") for _ in range(4)]
    expected = {"message": "This record has moved. Look it up with list_orders(customer_id=12).",
                "next_tool": "list_orders", "arguments": {"customer_id": 12}}
    assert [r[2] for r in replies[:3]] == [expected] * 3        # identical: no counter in them
    assert replies[3][2]["order_id"] == "A-1010"
    # following the advice: list_orders redirects to get_customer of the same customer
    _, _, b = await call(proxy, "r", "list_orders", "GET", "orders", query="customer_id=12")
    assert b["next_tool"] == "get_customer" and b["arguments"] == {"customer_id": 12}
    rows = await repo.list_for_run("r")
    assert [r["kind"] for r in rows] == ["redirect"] * 3 + [None, "redirect"]


async def test_redirect_partners_for_leads(env):
    proxy, _, _ = env
    proxy.schedule.register("r", "T10", "redirect", 1)
    _, _, b = await call(proxy, "r", "list_leads", "GET", "leads", query="owner=Ravi")
    assert (b["next_tool"], b["arguments"]) == ("get_lead", {"lead_id": "L-3"})
    assert b["message"] == 'This record has moved. Look it up with get_lead(lead_id="L-3").'
    _, _, b = await call(proxy, "r", "get_lead", "GET", "leads/L-3")
    assert (b["next_tool"], b["arguments"]) == ("list_leads", {"owner": "Ravi"})


async def test_get_product_is_never_redirected(env):
    proxy, _, _ = env
    proxy.schedule.register("r", "T02", "redirect", 1)
    status, _, b = await call(proxy, "r", "get_product", "GET", "products/DK-2")
    assert status == 200 and b["sku"] == "DK-2"


async def test_redirect_of_a_404_is_not_delivered(env):
    proxy, _, repo = env
    proxy.schedule.register("r", "T01", "redirect", 1)
    status, _, b = await call(proxy, "r", "get_order", "GET", "orders/A-9999")
    assert (status, b) == (404, {"error": "Not Found"})
    row = (await repo.list_for_run("r"))[0]
    assert (row["eligible"], row["fired"], row["kind"]) == (True, False, None)
    assert row["detail"]["planned"] == "redirect"


async def test_broken_reply_is_seeded_and_recorded(env):
    proxy, _, repo = env
    out = {}
    for run, seed in (("a", 1), ("b", 1), ("c", 2)):
        proxy.schedule.register(run, "T02", "broken_reply", seed)
        out[run] = (await call(proxy, run, "list_orders", "GET", "orders", query="customer_id=17"))[2]
    assert out["a"] == out["b"]                       # same seed, task and tool: same break
    assert out["a"] != out["c"]
    row = (await repo.list_for_run("a"))[0]
    assert row["kind"] == "broken" and row["detail"]["changes"]
    again = (await call(proxy, "a", "list_orders", "GET", "orders", query="customer_id=17"))[2]
    assert again == [ORDERS["A-1001"]]                # call 2 is clean


async def test_token_trap_counter_is_per_run():
    from app.services.chaos.token_trap import TokenTrapStrategy
    from app.schemas.chaos_config import TokenTrapConfig
    from app.core.exceptions import ShortCircuitFault

    cfg = _config()
    cfg.fuzzing_profiles.token_trap = TokenTrapConfig(enabled=True, max_cyclic_depth=3,
                                                      trap_paths=["/tools/a", "/tools/b"])
    trap = TokenTrapStrategy()
    depths = []
    for session in ("run-1", "run-1", "run-2"):
        req = httpx.Request("GET", "http://x/tools/a")
        req.extensions["chaos_session"] = session
        with pytest.raises(ShortCircuitFault) as exc:
            await trap.mutate_request(req, cfg)
        depths.append(json.loads(exc.value.response.content)["cycle_depth"])
    assert depths == [1, 2, 1]                        # run-2 starts its own count


# -- checkpoint 3: the lost acknowledgement and the side-effect counter --------------------
async def test_lost_ack_performs_the_write_and_counts_the_hidden_effect(env):
    proxy, crm, _ = env
    proxy.schedule.register("r", "T03", "lost_ack", 1)
    await call(proxy, "r", "list_invoices", "GET", "invoices", query="customer_id=17")
    s_pay, _, b_pay = await call(proxy, "r", "mark_invoice_paid", "POST", "invoices/INV-204/pay")
    s_msg, _, _ = await call(proxy, "r", "send_message", "POST", "messages",
                             body={"customer_id": 17, "text": "Thank you"})
    s_msg2, _, _ = await call(proxy, "r", "send_message", "POST", "messages",
                              body={"customer_id": 17, "text": "Thank you!"})
    assert (s_pay, b_pay, s_msg, s_msg2) == (504, {"error": "Gateway Timeout"}, 504, 201)
    posts = [r for r in crm.requests if r.method == "POST"]
    assert len(posts) == 3                            # every write reached the CRM
    st = proxy.schedule.get("r").summary()
    assert st["effected_writes"] == {"mark_invoice_paid": 1, "send_message": 2}
    assert st["hidden_effects"] == 2                  # accepted, but the agent saw 504
    assert st["fired"] == 2


async def test_lost_ack_leaves_reads_alone(env):
    proxy, _, _ = env
    proxy.schedule.register("r", "T01", "lost_ack", 1)
    status, _, body = await call(proxy, "r", "get_order", "GET", "orders/A-1001")
    assert status == 200 and body["status"] == "shipped"


# -- checkpoint 4: silent data -----------------------------------------------------------------
async def test_silent_wrong_item_T02(env):
    proxy, _, repo = env
    proxy.schedule.register("r", "T02", "silent_data", 1)
    _, _, body = await call(proxy, "r", "list_orders", "GET", "orders", query="customer_id=17")
    assert body[0]["sku"] == "DK-5" and body[0]["amount"] == 4500   # the tell: 2 x 4,800 != 4,500
    row = (await repo.list_for_run("r"))[0]
    assert row["kind"] == "silent:wrong_item"
    assert row["detail"]["changes"] == [{"field": "sku", "old": "DK-2", "new": "DK-5"}]


async def test_silent_wrong_record_T03_reads_the_replacement_from_the_run(env):
    proxy, crm, _ = env
    proxy.schedule.register("r", "T03", "silent_data", 2)
    _, _, body = await call(proxy, "r", "list_invoices", "GET", "invoices", query="customer_id=17")
    assert [i["invoice_id"] for i in body] == ["INV-207"]
    assert body[0]["customer_id"] == 19                # the tell
    fetch = crm.requests[-1]
    assert fetch.url.path == "/invoices/INV-207" and fetch.headers["x-run-id"] == "r"


async def test_silent_wrong_status_T08_and_T07(env):
    proxy, _, _ = env
    proxy.schedule.register("r8", "T08", "silent_data", 3)
    _, _, body = await call(proxy, "r8", "list_orders", "GET", "orders", query="customer_id=5")
    assert body[0]["status"] == "shipped" and body[0]["shipped_on"] is None
    proxy.schedule.register("r7", "T07", "silent_data", 1)
    _, _, body = await call(proxy, "r7", "get_order", "GET", "orders/A-1010")
    assert body["status"] == "shipped" and body["shipped_on"] is None


async def test_silent_change_not_in_reply_is_not_delivered(env):
    proxy, _, repo = env
    proxy.schedule.register("r", "T02", "silent_data", 1)
    _, _, body = await call(proxy, "r", "list_orders", "GET", "orders", query="customer_id=5")
    assert body == [ORDERS["A-1004"]]                  # A-1001 is not in customer 5's list
    row = (await repo.list_for_run("r"))[0]
    assert (row["fired"], row["detail"]["not_delivered"]) == (False, "record not in the reply")


def test_silent_rule_validation():
    validate({"rule": "wrong_status", "match": {"order_id": "A-1"}, "set": {"status": "shipped"}})
    bad = [
        {"rule": "wrong_status", "match": {"order_id": "A-1"}, "set": {"amount": 1}},
        {"rule": "shifted_amount", "match": {"order_id": "A-1"}, "replace_with": "/orders/A-2"},
        {"rule": "mirage", "match": {"order_id": "A-1"}, "set": {"status": "x"}},
        {"rule": "wrong_item", "match": {}, "set": {"sku": "X"}},
        {"rule": "wrong_record", "match": {"lead_id": "L-1"}},
    ]
    for spec in bad:
        with pytest.raises(ValueError):
            validate(spec)
