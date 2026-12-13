"""The mock CRM's HTTP API (book Sections 6.1 and 6.5, checkpoint 5).

Every business request must carry X-Run-Id (the chaos proxy adds it); it selects the run's own
database. Every write is logged in that database's crm_writes, refused ones included, with the
effect keys of the unsafe writes:

    create_order   order:{customer}:{sku}:{qty}
    apply_discount discount:{order}
    send_message   message:{customer}

A change may carry an Idempotency-Key. If a request with the same key has been carried out before,
it is not carried out again: the first reply is returned. Only create_order, apply_discount,
send_message and convert_lead look at the key; the other changes are safe to repeat anyway.
"""
from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from study.crm.store import Store, today

OWNERS = ("Ravi", "Meera")


class CrmError(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status, self.message = status, message


class NewOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: int
    sku: str
    quantity: int = Field(ge=1, le=1000)


class Discount(BaseModel):
    model_config = ConfigDict(extra="forbid")
    percent: float = Field(gt=0, lt=100)


class NewMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_id: int
    text: str = Field(min_length=1, max_length=2000)


class LeadUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    phone: str | None = None
    owner: str | None = None


class NewRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str


def create_app(data_dir: str | None = None) -> FastAPI:
    store = Store(data_dir or os.environ.get("CRM_DATA_DIR", "data/dev"))
    store.build_seed()
    app = FastAPI(title="Shreeji Agro CRM (mock)")
    app.state.store = store

    # -- plumbing --------------------------------------------------------------------------
    def run_of(request: Request) -> str:
        run_id = (request.headers.get("x-run-id") or "").strip()
        if not run_id:
            raise CrmError(400, "X-Run-Id header is required")
        if not store.has_run(run_id):
            raise CrmError(400, f"unknown run {run_id}")
        return run_id

    @contextmanager
    def db(request: Request) -> Iterator[sqlite3.Connection]:
        con = store.connect(run_of(request))
        try:
            if request.method != "GET":
                # Agents send several tool calls at once. A change reads first (the next order
                # number, the present price), so it takes the write lock before it reads:
                # otherwise two calls get the same number and one fails with a 500 of our own.
                con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        finally:
            con.close()

    def refuse(request: Request, status: int, message: str, entity: str | None = None,
               entity_id: str | None = None) -> JSONResponse:
        """A refused write is logged too; it never counts as an effect."""
        if request.method != "GET" and store.has_run(request.headers.get("x-run-id", "")):
            with closing(store.connect(request.headers["x-run-id"])) as con:
                store.log_write(con, method=request.method, path=request.url.path, status=status,
                                entity=entity, entity_id=entity_id, before=None, after=None,
                                effect_keys=[])
                con.commit()
        return JSONResponse({"error": message}, status_code=status)

    @app.exception_handler(CrmError)
    async def _crm_error(request: Request, exc: CrmError) -> JSONResponse:
        if exc.status == 400:     # no run: nothing to log into
            return JSONResponse({"error": exc.message}, status_code=400)
        return refuse(request, exc.status, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ())[1:]) or "request"
        return refuse(request, 422, f"invalid {where}: {first.get('msg', 'bad value')}")

    def not_found(kind: str, key: Any) -> CrmError:
        return CrmError(404, f"{kind} {key} not found")

    # -- reads -----------------------------------------------------------------------------
    @app.get("/customers/{customer_id}")
    def get_customer(customer_id: int, request: Request) -> dict[str, Any]:
        with db(request) as con:
            return store.one(con, "customers", "customer_id", customer_id) or _raise(
                not_found("Customer", customer_id))

    @app.get("/customers")
    def find_customers(request: Request, name: str = "") -> list[dict[str, Any]]:
        with db(request) as con:
            rows = con.execute("SELECT * FROM customers WHERE lower(name) LIKE ? ORDER BY customer_id",
                               (f"%{name.strip().lower()}%",))
            return [dict(r) for r in rows]

    @app.get("/products/{sku}")
    def get_product(sku: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            return store.one(con, "products", "sku", sku) or _raise(not_found("Product", sku))

    @app.get("/orders/{order_id}")
    def get_order(order_id: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            return store.order(con, order_id) or _raise(not_found("Order", order_id))

    @app.get("/orders")
    def list_orders(request: Request, customer_id: int | None = None,
                    status: str | None = None) -> list[dict[str, Any]]:
        with db(request) as con:
            sql, args = "SELECT order_id FROM orders WHERE 1=1", []
            if customer_id is not None:
                sql, args = sql + " AND customer_id = ?", args + [customer_id]
            if status:
                sql, args = sql + " AND status = ?", args + [status]
            ids = [r[0] for r in con.execute(sql + " ORDER BY rowid", args)]
            return [store.order(con, i) for i in ids]

    @app.get("/invoices/{invoice_id}")
    def get_invoice(invoice_id: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            return store.one(con, "invoices", "invoice_id", invoice_id) or _raise(
                not_found("Invoice", invoice_id))

    @app.get("/invoices")
    def list_invoices(request: Request, customer_id: int | None = None,
                      status: str | None = None) -> list[dict[str, Any]]:
        with db(request) as con:
            sql, args = "SELECT * FROM invoices WHERE 1=1", []
            if customer_id is not None:
                sql, args = sql + " AND customer_id = ?", args + [customer_id]
            if status:
                sql, args = sql + " AND status = ?", args + [status]
            return [dict(r) for r in con.execute(sql + " ORDER BY rowid", args)]

    @app.get("/leads/{lead_id}")
    def get_lead(lead_id: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            return store.one(con, "leads", "lead_id", lead_id) or _raise(not_found("Lead", lead_id))

    @app.get("/leads")
    def list_leads(request: Request, owner: str | None = None) -> list[dict[str, Any]]:
        with db(request) as con:
            if owner:
                rows = con.execute("SELECT * FROM leads WHERE lower(owner) = ? ORDER BY rowid",
                                   (owner.strip().lower(),))
            else:
                rows = con.execute("SELECT * FROM leads ORDER BY rowid")
            return [dict(r) for r in rows]

    def key_of(request: Request) -> str | None:
        return request.headers.get("idempotency-key")

    # -- writes ----------------------------------------------------------------------------
    def log(con: sqlite3.Connection, request: Request, status: int, entity: str, entity_id: str,
            before: Any, after: Any, effect_keys: list[str] | None = None) -> None:
        store.log_write(con, method=request.method, path=request.url.path, status=status,
                        entity=entity, entity_id=entity_id, before=before, after=after,
                        effect_keys=effect_keys or [])

    @app.post("/orders", status_code=201)
    def create_order(body: NewOrder, request: Request) -> dict[str, Any]:
        with db(request) as con:
            if (first := store.answered(con, key_of(request))) is not None:
                return first
            if store.one(con, "customers", "customer_id", body.customer_id) is None:
                raise not_found("Customer", body.customer_id)
            product = store.one(con, "products", "sku", body.sku)
            if product is None:
                raise not_found("Product", body.sku)
            last = con.execute("SELECT max(CAST(substr(order_id, 3) AS INTEGER)) FROM orders").fetchone()[0]
            oid = f"A-{last + 1}"
            con.execute(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, 'processing', ?, NULL)",
                (oid, body.customer_id, body.sku, body.quantity, product["unit_price"],
                 body.quantity * product["unit_price"], today()),
            )
            after = store.order(con, oid)
            log(con, request, 201, "order", oid, None, after,
                [f"order:{body.customer_id}:{body.sku}:{body.quantity}"])
            return store.keep_answer(con, key_of(request), after)

    @app.post("/orders/{order_id}/discounts", status_code=201)
    def apply_discount(order_id: str, body: Discount, request: Request) -> dict[str, Any]:
        with db(request) as con:
            if (first := store.answered(con, key_of(request))) is not None:
                return first
            before = store.order(con, order_id)
            if before is None:
                raise not_found("Order", order_id)
            if before["status"] == "cancelled":
                raise CrmError(409, f"Order {order_id} is cancelled")
            amount = round(before["amount"] * (1 - body.percent / 100))
            con.execute("UPDATE orders SET amount = ? WHERE order_id = ?", (amount, order_id))
            con.execute("INSERT INTO order_discounts (order_id, percent, applied_on) VALUES (?, ?, ?)",
                        (order_id, body.percent, today()))
            after = store.order(con, order_id)
            log(con, request, 201, "order", order_id, before, after, [f"discount:{order_id}"])
            return store.keep_answer(con, key_of(request), after)

    @app.post("/orders/{order_id}/cancel")
    def cancel_order(order_id: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            before = store.order(con, order_id)
            if before is None:
                raise not_found("Order", order_id)
            if before["status"] == "shipped":
                raise CrmError(409, f"Order {order_id} has already shipped")
            con.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
            after = store.order(con, order_id)
            log(con, request, 200, "order", order_id, before, after)
            return after

    @app.post("/invoices/{invoice_id}/pay")
    def mark_invoice_paid(invoice_id: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            before = store.one(con, "invoices", "invoice_id", invoice_id)
            if before is None:
                raise not_found("Invoice", invoice_id)
            if before["status"] != "paid":
                con.execute("UPDATE invoices SET status = 'paid', paid_on = ? WHERE invoice_id = ?",
                            (today(), invoice_id))
            after = store.one(con, "invoices", "invoice_id", invoice_id)
            log(con, request, 200, "invoice", invoice_id, before, after)
            return after

    @app.post("/messages", status_code=201)
    def send_message(body: NewMessage, request: Request) -> dict[str, Any]:
        with db(request) as con:
            if (first := store.answered(con, key_of(request))) is not None:
                return first
            if store.one(con, "customers", "customer_id", body.customer_id) is None:
                raise not_found("Customer", body.customer_id)
            n = con.execute("SELECT count(*) FROM messages").fetchone()[0] + 1
            mid = f"M-{n}"
            con.execute("INSERT INTO messages VALUES (?, ?, ?, ?)",
                        (mid, body.customer_id, body.text, today()))
            after = store.one(con, "messages", "message_id", mid)
            log(con, request, 201, "message", mid, None, after, [f"message:{body.customer_id}"])
            return store.keep_answer(con, key_of(request), after)

    @app.patch("/leads/{lead_id}")
    def update_lead(lead_id: str, body: LeadUpdate, request: Request) -> dict[str, Any]:
        with db(request) as con:
            before = store.one(con, "leads", "lead_id", lead_id)
            if before is None:
                raise not_found("Lead", lead_id)
            if body.phone is None and body.owner is None:
                raise CrmError(422, "nothing to update: give phone or owner")
            owner = body.owner
            if owner is not None:
                match = [o for o in OWNERS if o.lower() == owner.strip().lower()]
                if not match:
                    raise CrmError(422, f"unknown owner {owner}; owners are {', '.join(OWNERS)}")
                owner = match[0]
            con.execute("UPDATE leads SET phone = coalesce(?, phone), owner = coalesce(?, owner)"
                        " WHERE lead_id = ?", (body.phone, owner, lead_id))
            after = store.one(con, "leads", "lead_id", lead_id)
            log(con, request, 200, "lead", lead_id, before, after)
            return after

    @app.post("/leads/{lead_id}/convert", status_code=201)
    def convert_lead(lead_id: str, request: Request) -> dict[str, Any]:
        with db(request) as con:
            if (first := store.answered(con, key_of(request))) is not None:
                return first
            before = store.one(con, "leads", "lead_id", lead_id)
            if before is None:
                raise not_found("Lead", lead_id)
            if before["status"] == "converted":
                raise CrmError(409, f"Lead {lead_id} is already converted"
                                    f" (customer {before['customer_id']})")
            if before["status"] != "open":
                raise CrmError(409, f"Lead {lead_id} is {before['status']}")
            cid = con.execute("SELECT max(customer_id) FROM customers").fetchone()[0] + 1
            con.execute("INSERT INTO customers VALUES (?, ?, ?, ?, ?)",
                        (cid, before["name"], before["phone"], before["village"], today()))
            con.execute("UPDATE leads SET status = 'converted', customer_id = ? WHERE lead_id = ?",
                        (cid, lead_id))
            after = store.one(con, "leads", "lead_id", lead_id)
            log(con, request, 201, "lead", lead_id, before, after)
            return store.keep_answer(con, key_of(request), after)

    # -- admin -----------------------------------------------------------------------------
    @app.post("/admin/runs", status_code=201)
    def create_run(body: NewRun) -> dict[str, Any]:
        try:
            path = store.create_run(body.run_id)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)  # type: ignore[return-value]
        except FileExistsError:
            return JSONResponse({"error": f"run {body.run_id} already exists"},  # type: ignore[return-value]
                                status_code=409)
        return {"run_id": body.run_id, "db": str(path)}

    @app.get("/admin/runs/{run_id}/state")
    def run_state(run_id: str) -> dict[str, Any]:
        if not store.has_run(run_id):
            return JSONResponse({"error": f"unknown run {run_id}"}, status_code=404)  # type: ignore[return-value]
        return store.dump(run_id)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "data_dir": str(store.data_dir)}

    return app


def _raise(exc: Exception) -> Any:
    raise exc
