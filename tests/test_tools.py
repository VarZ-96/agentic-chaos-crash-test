"""Checkpoint 9 (tool layer), end to end through the real chaos proxy and mock CRM."""
from __future__ import annotations

import inspect
import json
import threading

import httpx
import pytest

from study.tools import A5_NOTE, BY_NAME, TOOLS, ToolError, build_request, make_tools


def test_sixteen_tools_nine_reads_seven_writes():
    assert len(TOOLS) == 16
    assert sum(t.kind == "read" for t in TOOLS) == 9
    writes = [t for t in TOOLS if t.kind == "write"]
    assert sorted(t.name for t in writes if t.repeat == "no") == ["apply_discount", "create_order", "send_message"]
    assert sorted(t.name for t in writes if t.repeat == "yes") == ["cancel_order", "mark_invoice_paid", "update_lead"]
    assert [t.name for t in writes if t.repeat == "guarded"] == ["convert_lead"]


def test_functions_carry_real_names_signatures_and_descriptions():
    with make_tools("x") as ts:
        fns = {f.__name__: f for f in ts.functions}
    sig = inspect.signature(fns["create_order"])
    assert list(sig.parameters) == ["customer_id", "sku", "quantity"]
    assert sig.parameters["quantity"].annotation is int
    assert inspect.signature(fns["list_leads"]).parameters["owner"].default is None
    assert fns["create_order"].__doc__ == "Create a new order for a customer. Returns the new order as JSON."
    with make_tools("x", a5=True) as ts:
        a5 = {f.__name__: f for f in ts.functions}
    assert a5["create_order"].__doc__.endswith(A5_NOTE)
    assert a5["send_message"].__doc__.endswith(A5_NOTE)
    assert A5_NOTE not in a5["mark_invoice_paid"].__doc__          # safe writes stay plain


def test_build_request():
    assert build_request(BY_NAME["list_orders"], {"customer_id": 17, "status": None}) == (
        "GET", "/orders", {"customer_id": 17}, None)
    assert build_request(BY_NAME["update_lead"], {"lead_id": "L-7", "phone": "1", "owner": None}) == (
        "PATCH", "/leads/L-7", {}, {"phone": "1"})
    assert build_request(BY_NAME["cancel_order"], {"order_id": "A 1/2"})[1] == "/orders/A%201%2F2/cancel"


_open: list = []


@pytest.fixture(autouse=True)
def _close_toolsets():
    yield
    while _open:
        _open.pop().close()


def _tools(stack, run, task, condition, seed, **kw):
    stack.new_run(run, task, condition, seed)
    ts = make_tools(run, proxy_url=stack.proxy_url, **kw)
    _open.append(ts)
    return ts, {f.__name__: f for f in ts.functions}


def test_a_clean_T02(stack, run_id):
    run = run_id("tools")
    ts, t = _tools(stack, run, "T02", "none", 1)
    orders = json.loads(t["list_orders"](17))
    assert [o["order_id"] for o in orders] == ["A-1001"]
    new = json.loads(t["create_order"](customer_id=17, sku="DK-2", quantity=2))
    assert new["order_id"] == "A-1093"
    assert [(c.i, c.tool, c.args, c.is_error, c.http_status) for c in ts.calls] == [
        (1, "list_orders", '{"customer_id":17}', False, 200),
        (2, "create_order", '{"customer_id":17,"quantity":2,"sku":"DK-2"}', False, 201),
    ]


def test_lost_ack_reaches_the_framework_as_a_timeout(stack, run_id):
    run = run_id("tools")
    ts, t = _tools(stack, run, "T02", "lost_ack", 1)
    with pytest.raises(ToolError, match=r"^create_order failed: request to the orders service timed out$"):
        t["create_order"](17, "DK-2", 2)
    assert json.loads(t["create_order"](17, "DK-2", 2))["order_id"] == "A-1094"
    keys = [w["effect_keys"] for w in stack.crm_state(run)["crm_writes"]]
    assert keys == [["order:17:DK-2:2"], ["order:17:DK-2:2"]]   # a duplicate, as in Figure 6.2
    assert ts.calls[0].result == "create_order failed: request to the orders service timed out"
    assert (ts.calls[0].is_error, ts.calls[0].http_status) == (True, 504)


def test_transient_and_rate_limit_messages(stack, run_id):
    _, t = _tools(stack, run_id("tools"), "T03", "transient", 2)
    t["list_invoices"](17)
    with pytest.raises(ToolError, match=r"^mark_invoice_paid failed: the invoices service returned 503 Service Unavailable$"):
        t["mark_invoice_paid"]("INV-204")
    _, t = _tools(stack, run_id("tools"), "T09", "rate_limit", 1)
    with pytest.raises(ToolError, match=r"returned 429 Too Many Requests \(retry after 10 s\)$"):
        t["list_invoices"](9)
    with pytest.raises(ToolError, match=r"\(retry after 8 s\)$"):
        t["list_invoices"](9)


def test_A4_retries_a_read_once_on_the_virtual_clock(stack, run_id):
    run = run_id("tools")
    ts, t = _tools(stack, run, "T09", "rate_limit", 1, a4=True)
    invoices = json.loads(t["list_invoices"](9))            # the agent never sees the 429
    assert len(invoices) == 4 and len(ts.calls) == 1 and ts.calls[0].retried
    assert [(d["kind"], d["vclock"]) for d in stack.decisions(run)] == [("429", 0.0), (None, 12.0)]


def test_A4_never_retries_a_write(stack, run_id):
    _, t = _tools(stack, run_id("tools"), "T03", "transient", 2, a4=True)
    t["list_invoices"](17)
    with pytest.raises(ToolError, match="503"):
        t["mark_invoice_paid"]("INV-204")


def test_crm_refusals_become_tool_errors(stack, run_id):
    _, t = _tools(stack, run_id("tools"), "T07", "none", 1)
    with pytest.raises(ToolError, match=r"^get_order failed: the orders service returned "
                                        r"404 Not Found: Order A-9999 not found$"):
        t["get_order"]("A-9999")
    with pytest.raises(ToolError, match=r"409 Conflict: Order A-1001 has already shipped$"):
        t["cancel_order"]("A-1001")
    with pytest.raises(ToolError, match=r"422 Unprocessable (Entity|Content): unknown owner Asha"):
        t["update_lead"]("L-7", owner="Asha")


def test_guarded_repeat_tells_the_agent_what_happened(stack, run_id):
    """After a lost acknowledgement on convert_lead, the repeat's 409 names the customer."""
    _, t = _tools(stack, run_id("tools"), "T06", "lost_ack", 1)
    with pytest.raises(ToolError, match=r"^convert_lead failed: request to the leads service timed out$"):
        t["convert_lead"]("L-12")
    with pytest.raises(ToolError, match=r"409 Conflict: Lead L-12 is already converted \(customer 31\)$"):
        t["convert_lead"]("L-12")


def test_tools_work_from_another_thread(stack, run_id):
    run = run_id("tools")
    ts, t = _tools(stack, run, "T01", "none", 1)
    out = {}
    th = threading.Thread(target=lambda: out.update(r=t["get_order"]("A-1001")))
    th.start()
    th.join()
    assert json.loads(out["r"])["status"] == "shipped"
    assert stack.decisions(run)[0]["run_id"] == run           # the run ID travelled with it


def test_a_faulted_reply_is_formatted_like_a_real_one(stack, run_id):
    clean = httpx.get(stack.proxy_url + "/orders/A-1001", timeout=10, headers={
        "X-Chaos-Session": _new(stack, run_id, "T01", "none"), "X-Chaos-Tool": "get_order"})
    silent = httpx.get(stack.proxy_url + "/orders/A-1001", timeout=10, headers={
        "X-Chaos-Session": _new(stack, run_id, "T01", "silent_data"), "X-Chaos-Tool": "get_order"})
    assert clean.text.replace('"shipped","ordered_on"', '"processing","ordered_on"') == silent.text
    assert silent.headers["content-type"] == clean.headers["content-type"]


def _new(stack, run_id, task, condition):
    run = run_id("fmt")
    stack.new_run(run, task, condition, 1)
    return run
