"""Checkpoint 6: the same tools over MCP, through the chaos proxy (book Section 6.9)."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from study.tools import TOOLS


async def _session_calls(stack, run, calls):
    out = []
    async with httpx.AsyncClient(headers={"X-Chaos-Session": run}, timeout=10) as http:
        async with streamable_http_client(stack.proxy_url + "/mcp", http_client=http) as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                out.append(await s.list_tools())
                for name, args in calls:
                    out.append(await asyncio.wait_for(s.call_tool(name, args), timeout=10))
    return out


async def test_same_sixteen_tools_and_plumbing_has_no_decisions(stack, run_id):
    run = run_id("mcp")
    stack.new_run(run, "T02", "none", 1)
    listed, result = await _session_calls(stack, run, [("list_orders", {"customer_id": 17})])
    assert {t.name: t.description for t in listed.tools} == {t.name: t.description for t in TOOLS}
    assert json.loads(result.content[0].text)[0]["order_id"] == "A-1001"
    assert [(d["tool"], d["n"]) for d in stack.decisions(run)] == [("list_orders", 1)]


async def test_content_faults_change_the_text_inside_the_result(stack, run_id):
    run = run_id("mcp")
    stack.new_run(run, "T02", "silent_data", 1)
    _, result = await _session_calls(stack, run, [("list_orders", {"customer_id": 17})])
    assert not result.isError
    assert json.loads(result.content[0].text)[0]["sku"] == "DK-5"


async def test_crm_errors_are_tool_results_with_isError(stack, run_id):
    run = run_id("mcp")
    stack.new_run(run, "T01", "none", 1)
    _, result = await _session_calls(stack, run, [("get_order", {"order_id": "A-9999"})])
    assert result.isError
    # FastMCP adds its own prefix; over MCP this is the text the agent's framework receives
    assert result.content[0].text == ("Error executing tool get_order: get_order failed: the "
                                      "orders service returned 404 Not Found: Order A-9999 not found")


async def test_finding_a_loud_fault_breaks_the_official_clients_whole_connection(stack, run_id):
    """The risk named in Section 6.9, confirmed with mcp 1.30.0: an HTTP error status on one
    tools/call is raised inside the client's task group, which ends the whole connection, so
    every later call of the run fails too. Reported as a finding about MCP clients."""
    run = run_id("mcp")
    stack.new_run(run, "T02", "lost_ack", 1)
    with pytest.raises(BaseExceptionGroup) as exc:
        await _session_calls(stack, run, [("create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 2}),
                                          ("list_orders", {"customer_id": 17})])
    assert "504 Gateway Timeout" in repr(exc.value)
    orders = [o["order_id"] for o in stack.crm_state(run)["orders"] if o["customer_id"] == 17]
    assert orders == ["A-1001", "A-1093"]                     # the write happened all the same
    d = stack.decisions(run)
    assert [(x["tool"], x["kind"]) for x in d] == [("create_order", "lost_ack")]
    assert d[0]["detail"]["crm_reply"]["order_id"] == "A-1093"
