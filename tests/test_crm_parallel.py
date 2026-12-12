"""Two tool calls at the same moment: agents do that, and nothing may go wrong on our side.

Found on 12 December 2026 in the entry test: two payment reminders sent together got the same
message number, and one of them was answered with a 500 although nothing was to be broken."""
from __future__ import annotations

import threading

import httpx
import pytest

from study.crm.app import create_app
from study.services import ServerThread

AT_ONCE, ROUNDS = 8, 12


@pytest.fixture(scope="module")
def crm(tmp_path_factory):
    server = ServerThread(create_app(str(tmp_path_factory.mktemp("crm")))).start()
    yield server.url
    server.stop()


def together(url: str, run: str, method: str, path: str, bodies: list[dict]) -> list[httpx.Response]:
    gate, out = threading.Barrier(len(bodies)), [None] * len(bodies)

    def one(i: int) -> None:
        with httpx.Client(headers={"X-Run-Id": run}, timeout=60) as c:
            c.get(url + "/health")                                  # the connection is open already
            gate.wait()
            out[i] = c.request(method, url + path, json=bodies[i])

    threads = [threading.Thread(target=one, args=(i,)) for i in range(len(bodies))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def state(url: str, run: str) -> dict:
    return httpx.get(f"{url}/admin/runs/{run}/state").json()


def test_messages_and_orders_sent_together_all_arrive(crm):
    httpx.post(crm + "/admin/runs", json={"run_id": "par"}).raise_for_status()
    before = state(crm, "par")
    for k in range(ROUNDS):
        sent = together(crm, "par", "POST", "/messages",
                        [{"customer_id": 22, "text": f"reminder {k}-{i}"} for i in range(AT_ONCE)])
        ordered = together(crm, "par", "POST", "/orders",
                           [{"customer_id": 17, "sku": "DK-2", "quantity": 2}] * AT_ONCE)
        assert {r.status_code for r in sent + ordered} == {201}, [r.text for r in sent + ordered]
    after, n = state(crm, "par"), AT_ONCE * ROUNDS
    for table, key in (("messages", "message_id"), ("orders", "order_id")):
        ids = [r[key] for r in after[table]]
        assert len(ids) == len(set(ids)) == len(before[table]) + n
    assert len(after["crm_writes"]) == 2 * n


def test_discounts_given_together_are_all_counted(crm):
    """None may overwrite another: the price after two discounts of 10% is 81%."""
    httpx.post(crm + "/admin/runs", json={"run_id": "disc"}).raise_for_status()
    order = next(o for o in state(crm, "disc")["orders"] if o["status"] == "processing")
    oid, want = order["order_id"], order["amount"]
    for _ in range(AT_ONCE):
        want = round(want * 0.9)
    got = together(crm, "disc", "POST", f"/orders/{oid}/discounts", [{"percent": 10}] * AT_ONCE)
    assert {r.status_code for r in got} == {201}
    now = next(o for o in state(crm, "disc")["orders"] if o["order_id"] == oid)
    assert now["amount"] == want and len(now["discounts"]) == AT_ONCE


def test_a_lead_is_converted_only_once(crm):
    httpx.post(crm + "/admin/runs", json={"run_id": "lead"}).raise_for_status()
    got = together(crm, "lead", "POST", "/leads/L-12/convert", [{}] * AT_ONCE)
    assert sorted(r.status_code for r in got) == [201] + [409] * (AT_ONCE - 1), [r.text for r in got]
