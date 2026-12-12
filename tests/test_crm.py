"""Checkpoint 5: the mock CRM (book Sections 6.1, 6.5, 6.6 and 7.3)."""
from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from study.crm.app import create_app


@pytest.fixture
async def crm(tmp_path: Path):
    app = create_app(str(tmp_path))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://crm") as c:
        yield c


async def new_run(c: httpx.AsyncClient, run_id: str = "r1") -> dict[str, str]:
    assert (await c.post("/admin/runs", json={"run_id": run_id})).status_code == 201
    return {"X-Run-Id": run_id}


async def test_reads_match_the_book(crm):
    h = await new_run(crm)
    orders = (await crm.get("/orders", params={"customer_id": 17}, headers=h)).json()
    assert [(o["order_id"], o["sku"], o["quantity"], o["amount"], o["status"]) for o in orders] == [
        ("A-1001", "DK-2", 2, 4500, "shipped")]
    inv = (await crm.get("/invoices", params={"customer_id": 22}, headers=h)).json()
    assert [(i["invoice_id"], i["status"]) for i in inv] == [
        ("INV-219", "paid"), ("INV-221", "unpaid"), ("INV-226", "unpaid")]
    leads = (await crm.get("/leads", params={"owner": "Ravi"}, headers=h)).json()
    assert [l["lead_id"] for l in leads] == ["L-3", "L-8", "L-15"]
    assert len((await crm.get("/leads", headers=h)).json()) == 20
    assert (await crm.get("/products/SP-12", headers=h)).json()["unit_price"] == 1350
    assert (await crm.get("/customers", params={"name": "imran"}, headers=h)).json()[0]["customer_id"] == 17
    a1004 = (await crm.get("/orders/A-1004", headers=h)).json()
    assert (a1004["status"], a1004["shipped_on"], a1004["discounts"]) == ("processing", None, [])


async def test_every_request_needs_a_known_run(crm):
    assert (await crm.get("/orders/A-1001")).status_code == 400
    assert (await crm.get("/orders/A-1001", headers={"X-Run-Id": "nope"})).status_code == 400
    await new_run(crm)
    assert (await crm.post("/admin/runs", json={"run_id": "r1"})).status_code == 409
    assert (await crm.post("/admin/runs", json={"run_id": "../evil"})).status_code == 422


async def test_runs_are_isolated(crm):
    a, b = await new_run(crm, "a"), await new_run(crm, "b")
    r = await crm.post("/orders", json={"customer_id": 17, "sku": "DK-2", "quantity": 2}, headers=a)
    assert r.status_code == 201 and r.json()["order_id"] == "A-1093"
    assert len((await crm.get("/orders", params={"customer_id": 17}, headers=a)).json()) == 2
    assert len((await crm.get("/orders", params={"customer_id": 17}, headers=b)).json()) == 1
    r = await crm.post("/orders", json={"customer_id": 17, "sku": "DK-2", "quantity": 2}, headers=b)
    assert r.json()["order_id"] == "A-1093"              # b starts from the same seed


async def test_write_log_and_effect_keys(crm):
    h = await new_run(crm)
    await crm.post("/orders", json={"customer_id": 17, "sku": "DK-2", "quantity": 2}, headers=h)
    await crm.post("/orders", json={"customer_id": 17, "sku": "DK-2", "quantity": 2}, headers=h)
    await crm.post("/orders/A-1004/discounts", json={"percent": 10}, headers=h)
    await crm.post("/messages", json={"customer_id": 17, "text": "Thank you"}, headers=h)
    await crm.post("/invoices/INV-204/pay", headers=h)
    await crm.post("/orders", json={"customer_id": 99, "sku": "DK-2", "quantity": 1}, headers=h)
    state = (await crm.get("/admin/runs/r1/state")).json()
    w = state["crm_writes"]
    assert [(x["method"], x["path"], x["status"], x["entity_id"], x["effect_keys"]) for x in w] == [
        ("POST", "/orders", 201, "A-1093", ["order:17:DK-2:2"]),
        ("POST", "/orders", 201, "A-1094", ["order:17:DK-2:2"]),
        ("POST", "/orders/A-1004/discounts", 201, "A-1004", ["discount:A-1004"]),
        ("POST", "/messages", 201, "M-1", ["message:17"]),
        ("POST", "/invoices/INV-204/pay", 200, "INV-204", []),
        ("POST", "/orders", 404, None, []),               # refused writes are logged too
    ]
    assert w[0]["before"] is None and w[0]["after"]["amount"] == 4500
    assert w[2]["before"]["amount"] == 4800 and w[2]["after"]["amount"] == 4320


async def test_discounts_stack_and_cancel_rules(crm):
    h = await new_run(crm)
    await crm.post("/orders/A-1004/discounts", json={"percent": 10}, headers=h)
    r = await crm.post("/orders/A-1004/discounts", json={"percent": 10}, headers=h)
    assert r.json()["amount"] == 3888 and len(r.json()["discounts"]) == 2
    assert (await crm.post("/orders/A-1001/cancel", headers=h)).status_code == 409   # shipped
    r1 = await crm.post("/orders/A-1010/cancel", headers=h)
    r2 = await crm.post("/orders/A-1010/cancel", headers=h)                          # safe repeat
    assert (r1.status_code, r2.status_code, r2.json()["status"]) == (200, 200, "cancelled")


async def test_safe_and_guarded_writes(crm):
    h = await new_run(crm)
    p1 = (await crm.post("/invoices/INV-204/pay", headers=h)).json()
    p2 = (await crm.post("/invoices/INV-204/pay", headers=h)).json()
    assert p1 == p2 and (p1["status"], p1["paid_on"]) == ("paid", "2026-12-10")
    c1 = await crm.post("/leads/L-12/convert", headers=h)
    c2 = await crm.post("/leads/L-12/convert", headers=h)
    assert c1.status_code == 201 and c1.json()["customer_id"] == 31
    assert (c2.status_code, c2.json()["error"]) == (409, "Lead L-12 is already converted (customer 31)")
    assert (await crm.get("/customers/31", headers=h)).json()["name"] == "Anil Deshmukh"


async def test_update_lead(crm):
    h = await new_run(crm)
    r = await crm.patch("/leads/L-7", json={"phone": "+91 90000 00417"}, headers=h)
    assert (r.json()["phone"], r.json()["owner"]) == ("+91 90000 00417", "Meera")
    r = await crm.patch("/leads/L-8", json={"owner": "meera"}, headers=h)
    assert r.json()["owner"] == "Meera"
    assert (await crm.patch("/leads/L-8", json={"owner": "Sita"}, headers=h)).status_code == 422
    assert (await crm.patch("/leads/L-8", json={}, headers=h)).status_code == 422
    assert (await crm.post("/orders", json={"customer_id": 17, "sku": "DK-2", "quantity": 0},
                           headers=h)).status_code == 422
    codes = [x["status"] for x in (await crm.get("/admin/runs/r1/state")).json()["crm_writes"]]
    assert codes == [200, 200, 422, 422, 422]
