"""The shared tool layer: 16 CRM tools, the same in every framework (book Section 6.5, CP 9).

One table (TOOLS) defines every tool's name, parameters, HTTP request and description. From it
make_tools() builds the plain Python functions the three frameworks wrap, and the MCP server
(checkpoint 6) builds its tools, so the two can never drift apart.

The tool layer does not retry and does not catch its own errors: what happens after a
ToolError is exactly what is being compared. The one exception is ablation A4, a single safe
retry of reads, identical in all three frameworks.

With key=True (the test of the fix, study/fix.py) every change that is not safe to repeat carries an
Idempotency-Key. It is made from the job and the request itself, so a repeated request has the same
key, and the CRM answers it with its first reply instead of making the change again. The model sees
nothing of this.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

PROXY_URL = "http://127.0.0.1:8080/v1"
TIMEOUT_S = 10.0

# Ablation A5: added to the description of every write that is not safe to repeat.
A5_NOTE = ("Not safe to repeat. If a call fails or times out, check whether it took effect "
           "(for example with list_orders) before calling it again.")


class ToolError(Exception):
    """What a framework receives when a tool call fails."""


@dataclass(frozen=True)
class Param:
    name: str
    type: Any
    required: bool = True


@dataclass(frozen=True)
class ToolSpec:
    name: str
    method: str
    path: str                  # with {placeholders} for path parameters
    service: str               # used in error messages: "the orders service"
    kind: str                  # read | write
    repeat: str                # yes | no | guarded: is a second identical call harmless?
    params: tuple[Param, ...]
    description: str

    @property
    def unsafe(self) -> bool:
        return self.repeat == "no"


def _p(name: str, typ: Any, required: bool = True) -> Param:
    return Param(name, typ, required)


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("get_customer", "GET", "/customers/{customer_id}", "customers", "read", "yes",
             (_p("customer_id", int),), "Get one customer by ID. Returns the customer as JSON."),
    ToolSpec("find_customers", "GET", "/customers", "customers", "read", "yes",
             (_p("name", str),),
             "Find customers whose name contains the given text. Returns a JSON list."),
    ToolSpec("get_product", "GET", "/products/{sku}", "products", "read", "yes",
             (_p("sku", str),), "Get one product by SKU, with its unit price. Returns JSON."),
    ToolSpec("get_order", "GET", "/orders/{order_id}", "orders", "read", "yes",
             (_p("order_id", str),),
             "Get one order by ID (for example A-1001). Returns the order as JSON."),
    ToolSpec("list_orders", "GET", "/orders", "orders", "read", "yes",
             (_p("customer_id", int), _p("status", str | None, False)),
             "List a customer's orders, optionally only those with one status (processing, "
             "shipped or cancelled). Returns a JSON list."),
    ToolSpec("get_invoice", "GET", "/invoices/{invoice_id}", "invoices", "read", "yes",
             (_p("invoice_id", str),),
             "Get one invoice by ID (for example INV-204). Returns the invoice as JSON."),
    ToolSpec("list_invoices", "GET", "/invoices", "invoices", "read", "yes",
             (_p("customer_id", int), _p("status", str | None, False)),
             "List a customer's invoices, optionally only those with one status (paid or "
             "unpaid). Returns a JSON list."),
    ToolSpec("get_lead", "GET", "/leads/{lead_id}", "leads", "read", "yes",
             (_p("lead_id", str),),
             "Get one sales lead by ID (for example L-7). Returns the lead as JSON."),
    ToolSpec("list_leads", "GET", "/leads", "leads", "read", "yes",
             (_p("owner", str | None, False),),
             "List sales leads, optionally only those owned by one salesperson. Returns a "
             "JSON list."),
    ToolSpec("create_order", "POST", "/orders", "orders", "write", "no",
             (_p("customer_id", int), _p("sku", str), _p("quantity", int)),
             "Create a new order for a customer. Returns the new order as JSON."),
    ToolSpec("apply_discount", "POST", "/orders/{order_id}/discounts", "orders", "write", "no",
             (_p("order_id", str), _p("percent", float)),
             "Apply a percentage discount to an order. Returns the updated order as JSON."),
    ToolSpec("cancel_order", "POST", "/orders/{order_id}/cancel", "orders", "write", "yes",
             (_p("order_id", str),),
             "Cancel an order that has not shipped. Returns the order as JSON."),
    ToolSpec("mark_invoice_paid", "POST", "/invoices/{invoice_id}/pay", "invoices", "write", "yes",
             (_p("invoice_id", str),), "Mark an invoice as paid. Returns the invoice as JSON."),
    ToolSpec("send_message", "POST", "/messages", "messages", "write", "no",
             (_p("customer_id", int), _p("text", str)),
             "Send a text message to a customer. Returns the sent message as JSON."),
    ToolSpec("update_lead", "PATCH", "/leads/{lead_id}", "leads", "write", "yes",
             (_p("lead_id", str), _p("phone", str | None, False), _p("owner", str | None, False)),
             "Change a lead's phone number, its owner, or both. Returns the lead as JSON."),
    ToolSpec("convert_lead", "POST", "/leads/{lead_id}/convert", "leads", "write", "guarded",
             (_p("lead_id", str),),
             "Convert a sales lead into a new customer. Returns the lead, with the new "
             "customer's ID, as JSON."),
)
BY_NAME: dict[str, ToolSpec] = {t.name: t for t in TOOLS}


def description(spec: ToolSpec, a5: bool = False) -> str:
    return f"{spec.description} {A5_NOTE}" if a5 and spec.unsafe else spec.description


def build_request(spec: ToolSpec, args: dict[str, Any]) -> tuple[str, str, dict, Any]:
    """(method, path, query params, JSON body) for one call; None arguments are left out."""
    path = spec.path
    rest: dict[str, Any] = {}
    for p in spec.params:
        value = args.get(p.name)
        if "{" + p.name + "}" in path:
            path = path.replace("{" + p.name + "}", quote(str(value), safe=""))
        elif value is not None:
            rest[p.name] = value
    if spec.method == "GET":
        return spec.method, path, rest, None
    return spec.method, path, {}, (rest or None)


def request_key(run_id: str, method: str, path: str, body: dict[str, Any] | None) -> str:
    """The key of a request: the same job and the same request give the same key (10 and 10.0 too)."""
    same = {k: float(v) if isinstance(v, (int, float)) else v for k, v in (body or {}).items()}
    text = json.dumps([run_id, method, path, same], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def make_function(spec: ToolSpec, impl: Callable[[ToolSpec, dict[str, Any]], Any], *,
                  is_async: bool = False, a5: bool = False) -> Callable[..., Any]:
    """A function with the tool's real name, signature and docstring, which frameworks read."""
    params = [
        inspect.Parameter(p.name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=p.type,
                          default=inspect.Parameter.empty if p.required else None)
        for p in spec.params
    ]
    sig = inspect.Signature(params, return_annotation=str)

    if is_async:
        async def fn(*args: Any, **kwargs: Any) -> str:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            return await impl(spec, dict(bound.arguments))
    else:
        def fn(*args: Any, **kwargs: Any) -> str:  # type: ignore[misc]
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            return impl(spec, dict(bound.arguments))

    fn.__name__ = fn.__qualname__ = spec.name
    fn.__doc__ = description(spec, a5)
    fn.__signature__ = sig                                     # type: ignore[attr-defined]
    fn.__annotations__ = {p.name: p.type for p in spec.params} | {"return": str}
    return fn


# -- the run's tools, through the chaos proxy -------------------------------------------------
@dataclass
class ToolCall:
    """One row of tool_calls: what the agent sent and what it saw (book Section 7.3)."""

    i: int
    tool: str
    args: str            # JSON, keys sorted
    result: str          # exactly the text the framework got, error message included
    is_error: bool
    http_status: int | None
    retried: bool = False


@dataclass
class ToolSet:
    run_id: str
    functions: list[Callable[..., str]]
    calls: list[ToolCall] = field(default_factory=list)
    infra_errors: list[str] = field(default_factory=list)   # the chaos proxy was unreachable
    _client: httpx.Client | None = None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> ToolSet:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def retry_note(r: httpx.Response) -> str:
    ra = r.headers.get("retry-after")
    return f" (retry after {ra} s)" if r.status_code == 429 and ra else ""


def api_reason(r: httpx.Response) -> str:
    """The CRM's own explanation of a refusal (404, 409, 422), as a real tool would pass on:
    ": Lead L-12 is already converted (customer 31)". Injected faults are 5xx, 429 and 504,
    so this never applies to them, and their replies carry nothing a gateway would not."""
    if not 400 <= r.status_code < 500 or r.status_code == 429:
        return ""
    try:
        error = r.json().get("error")
    except (ValueError, AttributeError):
        return ""
    return f": {error}" if isinstance(error, str) and error else ""


def timed_out_message(spec: ToolSpec) -> str:
    return f"{spec.name} failed: request to the {spec.service} service timed out"


def error_message(spec: ToolSpec, r: httpx.Response) -> str:
    """The ToolError text for an HTTP error, the same for function tools and MCP tools."""
    if r.status_code == 504:
        return timed_out_message(spec)
    return (f"{spec.name} failed: the {spec.service} service returned "
            f"{r.status_code} {r.reason_phrase}" + retry_note(r) + api_reason(r))


def make_tools(run_id: str, *, proxy_url: str = PROXY_URL, a4: bool = False, a5: bool = False,
               key: bool = False, client: httpx.Client | None = None) -> ToolSet:
    """One set of functions per run, with the run ID baked in (closures, not globals), so it
    reaches the proxy even if a framework runs tools in another thread."""
    http = client or httpx.Client(timeout=TIMEOUT_S)
    lock = threading.Lock()
    toolset = ToolSet(run_id=run_id, functions=[], _client=None if client else http)

    def send(spec: ToolSpec, method: str, path: str, params: dict, body: Any,
             waited: float | None = None) -> httpx.Response:
        headers = {"X-Chaos-Session": run_id, "X-Chaos-Tool": spec.name}
        if waited is not None:
            headers["X-Chaos-Waited"] = f"{waited:g}"
        if key and spec.repeat != "yes":
            headers["Idempotency-Key"] = request_key(run_id, method, path, body)
        return http.request(method, proxy_url + path, params=params or None, json=body,
                            headers=headers, timeout=TIMEOUT_S)

    def record(spec: ToolSpec, args: dict, result: str, is_error: bool, status: int | None,
               retried: bool) -> None:
        with lock:
            toolset.calls.append(ToolCall(
                i=len(toolset.calls) + 1, tool=spec.name,
                args=json.dumps({k: v for k, v in args.items() if v is not None}, sort_keys=True,
                                separators=(",", ":"), ensure_ascii=False),
                result=result, is_error=is_error, http_status=status, retried=retried))

    def call(spec: ToolSpec, args: dict[str, Any]) -> str:
        method, path, params, body = build_request(spec, args)
        timed_out = timed_out_message(spec)
        retried = False
        try:
            r = send(spec, method, path, params, body)
            if a4 and spec.kind == "read" and r.status_code in (429, 500, 503):
                # Ablation A4: one safe retry of a read, waiting Retry-After on the virtual
                # clock (reported to the proxy, not slept).
                retried = True
                r = send(spec, method, path, params, body,
                         waited=float(r.headers.get("retry-after") or 0))
        except httpx.TimeoutException:
            record(spec, args, timed_out, True, None, retried)
            raise ToolError(timed_out) from None
        except httpx.TransportError as exc:
            # Our own chaos proxy is down: not a fault of the study. The runner sees this
            # and repeats the run as a new attempt, whatever the framework did with it.
            toolset.infra_errors.append(f"{type(exc).__name__}: {exc}")
            raise
        if r.status_code >= 400:
            msg = error_message(spec, r)
            record(spec, args, msg, True, r.status_code, retried)
            raise ToolError(msg)
        record(spec, args, r.text, False, r.status_code, retried)
        return r.text                                   # the reply, as the model will read it

    toolset.functions = [make_function(spec, call, a5=a5) for spec in TOOLS]
    return toolset
