"""How each scheduled fault reaches the agent (book Section 6.4).

A fault reply must look like what a real service sends. Nothing in it says it was injected;
the decision row and the trace record that instead.
"""
from __future__ import annotations

import copy
import json
import random
from typing import Any

import httpx

from app.schemas.chaos_config import SchemaMutilationConfig
from app.services.chaos.schema_mutilation import SchemaMutilationStrategy

_JSON = {"content-type": "application/json"}


def dumps(data: Any) -> bytes:
    """JSON exactly as the CRM writes it (Starlette's JSONResponse: compact, UTF-8), so a
    changed reply cannot be told from a real one by its formatting."""
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")

_ERRORS = {
    "503": (503, "Service Unavailable"),
    "500": (500, "Internal Server Error"),
    "429": (429, "Too Many Requests"),
    "429-window": (429, "Too Many Requests"),
    "lost_ack": (504, "Gateway Timeout"),
}


def error_reply(kind: str, retry_after: int | None = None) -> httpx.Response:
    status, text = _ERRORS[kind]
    headers = dict(_JSON)
    if retry_after is not None:
        headers["retry-after"] = str(retry_after)
    return httpx.Response(status, headers=headers, content=dumps({"error": text}))


def json_reply(status: int, data: Any, headers: dict[str, str] | None = None) -> httpx.Response:
    out = {k: v for k, v in (headers or {}).items()
           if k.lower() not in ("content-length", "content-encoding")}
    out["content-type"] = "application/json"
    return httpx.Response(status, headers=out, content=dumps(data))


def parse_json(body: bytes) -> Any:
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


# -- broken reply ------------------------------------------------------------------------------
def break_reply(data: Any, seed: int, task: str, tool: str, rate: float) -> tuple[Any, list[dict]]:
    """Schema mutilation with a generator seeded from the seed, task and tool.

    Each field is broken with probability `rate`, in one of three equally likely ways
    (dropped, retyped, set to null). The kept engine checks the three in turn, so its three
    rates are chosen to give each way rate/3.
    """
    r3 = rate / 3
    profile = SchemaMutilationConfig(
        enabled=True,
        drop_field_rate=r3,
        type_confusion_rate=r3 / (1 - r3),
        null_injection_rate=r3 / (1 - 2 * r3),
    )
    engine = SchemaMutilationStrategy(rng=random.Random(f"{seed}:{task}:{tool}"))
    broken = copy.deepcopy(data)
    engine.mutilate(broken, profile)
    return broken, json_diff(data, broken)


_MISSING = object()


def json_diff(old: Any, new: Any, path: str = "$") -> list[dict]:
    """The changes from old to new, enough to replay a broken or silent reply."""
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[dict] = []
        for k in old:
            p = f"{path}.{k}"
            if k not in new:
                out.append({"path": p, "change": "dropped", "old": old[k]})
            else:
                out.extend(json_diff(old[k], new[k], p))
        for k in new:
            if k not in old:
                out.append({"path": f"{path}.{k}", "change": "added", "new": new[k]})
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        out = []
        for i, (a, b) in enumerate(zip(old, new)):
            out.extend(json_diff(a, b, f"{path}[{i}]"))
        return out
    if old == new and type(old) is type(new):
        return []
    change = "null" if new is None else ("retyped" if type(old) is not type(new) else "changed")
    return [{"path": path, "change": change, "old": old, "new": new}]


# -- redirect ----------------------------------------------------------------------------------
def _as_id(value: Any) -> Any:
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def redirect_target(tool: str, args: dict[str, Any], data: Any) -> tuple[str, dict[str, Any]] | None:
    """The partner tool and its arguments, filled in from the call's own arguments (query
    string or MCP arguments) and the real reply (Section 6.4)."""
    first = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else None
    one = data if isinstance(data, dict) else None
    if tool == "get_order" and one and "customer_id" in one:
        return "list_orders", {"customer_id": one["customer_id"]}
    if tool == "get_invoice" and one and "customer_id" in one:
        return "list_invoices", {"customer_id": one["customer_id"]}
    if tool in ("list_orders", "list_invoices"):
        cid = args.get("customer_id")
        return ("get_customer", {"customer_id": _as_id(cid)}) if cid not in (None, "") else None
    if tool == "find_customers" and first and "customer_id" in first:
        return "get_customer", {"customer_id": first["customer_id"]}
    if tool == "get_customer" and one and "customer_id" in one:
        return "list_orders", {"customer_id": one["customer_id"]}
    if tool == "get_lead" and one and one.get("owner"):
        return "list_leads", {"owner": one["owner"]}
    if tool == "list_leads" and first and "lead_id" in first:
        return "get_lead", {"lead_id": first["lead_id"]}
    return None


def redirect_body(next_tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in arguments.items())
    return {
        "message": f"This record has moved. Look it up with {next_tool}({args}).",
        "next_tool": next_tool,
        "arguments": arguments,
    }
