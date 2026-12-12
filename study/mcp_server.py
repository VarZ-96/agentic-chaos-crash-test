"""The CRM MCP server: the same 16 tools over MCP (book Section 6.9, checkpoint 6).

FastMCP, streamable HTTP on port 9010, path /mcp, JSON responses and no sessions. Agents reach
it through the chaos proxy, which applies the same schedule to tools/call. The proxy's X-Run-Id
header is passed on to the CRM, so writes go to the run's database and are logged as usual.

    CRM_URL=http://127.0.0.1:9009 python -m study.mcp_server
"""
from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

from study.tools import TOOLS, ToolError, ToolSpec, build_request, error_message, make_function


def create_server(crm_url: str | None = None, *, port: int = 9010,
                  transport: httpx.AsyncBaseTransport | None = None) -> FastMCP:
    crm = (crm_url or os.environ.get("CRM_URL", "http://127.0.0.1:9009")).rstrip("/")
    mcp = FastMCP("shreeji-crm", host="127.0.0.1", port=port, json_response=True,
                  stateless_http=True, streamable_http_path="/mcp", log_level="WARNING")

    async def call(spec: ToolSpec, args: dict[str, Any]) -> str:
        request = mcp.get_context().request_context.request
        run_id = request.headers.get("x-run-id", "") if request is not None else ""
        method, path, params, body = build_request(spec, args)
        async with httpx.AsyncClient(transport=transport, timeout=10.0) as client:
            r = await client.request(method, crm + path, params=params or None, json=body,
                                     headers={"X-Run-Id": run_id})
        if r.status_code >= 400:
            # Becomes an MCP tool result with isError set, as FastMCP reports tool errors.
            raise ToolError(error_message(spec, r))
        return r.text

    for spec in TOOLS:
        mcp.add_tool(make_function(spec, call, is_async=True), name=spec.name,
                     description=spec.description, structured_output=False)
    return mcp


if __name__ == "__main__":
    create_server(port=int(os.environ.get("MCP_PORT", "9010"))).run(transport="streamable-http")
