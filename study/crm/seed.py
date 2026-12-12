"""Seed data: the state every run starts from (book Section 6.6; listed in full in appendix C).

The rows the tasks touch are written out by hand below (PINNED). Everything else is filled in
by a generator with a fixed seed, so the seed database is the same on every machine. The
checks at the end of build() assert every fact the book states about the data.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

TODAY = date(2026, 12, 10)          # "Today is Thursday 10 December 2026" (the system prompt)
FIRST_ORDER_DAY = date(2026, 11, 1)
LAST_ORDER_DAY = date(2026, 12, 9)

PRODUCTS = [
    {"sku": "DK-2", "name": "Drip kit (2 acres)", "unit_price": 2250},
    {"sku": "DK-5", "name": "Drip kit (5 acres)", "unit_price": 4800},
    {"sku": "SP-12", "name": "Sprinkler set", "unit_price": 1350},
    {"sku": "FL-1", "name": "Screen filter", "unit_price": 640},
    {"sku": "PV-50", "name": "Pressure valve", "unit_price": 390},
]
PRICE = {p["sku"]: p["unit_price"] for p in PRODUCTS}

CUSTOMERS = [  # (customer_id, name, village)
    (1, "Suresh Patil", "Nashik"), (2, "Rekha Shinde", "Sinnar"),
    (3, "Dattatray Sapkal", "Niphad"), (4, "Asha Kulkarni", "Pimpalgaon"),
    (5, "Mahesh Gaikwad", "Dindori"), (6, "Sunil Jagtap", "Yeola"),
    (7, "Vandana Bhosale", "Satana"), (8, "Rajendra Thorat", "Sangamner"),
    (9, "Nitin Deshpande", "Rahuri"), (10, "Shubhangi Mali", "Kopargaon"),
    (11, "Balasaheb Kale", "Shrirampur"), (12, "Sachin Wagh", "Igatpuri"),
    (13, "Lata Salunkhe", "Chandwad"), (14, "Ramesh Ghule", "Malegaon"),
    (15, "Anita Jadhav", "Kalwan"), (16, "Vilas Nikam", "Manmad"),
    (17, "Imran Sheikh", "Malegaon"), (18, "Ganesh Borse", "Satana"),
    (19, "Kiran Jadhav", "Niphad"), (20, "Sanjay Ahire", "Deola"),
    (21, "Meena Sonawane", "Nandgaon"), (22, "Yogesh Chavan", "Sinnar"),
    (23, "Farida Pathan", "Yeola"), (24, "Tukaram Dhikale", "Dindori"),
    (25, "Swati Bachhav", "Kalwan"), (26, "Hemant Kadam", "Chandwad"),
    (27, "Jyoti Pagar", "Pimpalgaon"), (28, "Kailas Hire", "Satana"),
    (29, "Mangesh Darade", "Nashik"), (30, "Pooja Kshirsagar", "Sinnar"),
]

LEADS = [  # (lead_id, name, village, owner, status, enquiry_sku, enquiry_qty, converted_to)
    ("L-1", "Mangesh Darade", "Nashik", "Meera", "converted", "DK-2", 1, 29),
    ("L-2", "Pooja Kshirsagar", "Sinnar", "Meera", "converted", "FL-1", 2, 30),
    ("L-3", "Bhaskar Shelke", "Lasalgaon", "Ravi", "open", "DK-5", 1, None),
    ("L-4", "Savita Gite", "Ozar", "Meera", "open", "SP-12", 2, None),
    ("L-5", "Ashok Varpe", "Vani", "Meera", "lost", "DK-2", 1, None),
    ("L-6", "Nandini Aher", "Saykheda", "Meera", "open", "PV-50", 4, None),
    ("L-7", "Sunita Pawar", "Ghoti", "Meera", "open", "DK-2", 1, None),
    ("L-8", "Vijay Kale", "Pimpalgaon", "Ravi", "open", "SP-12", 3, None),
    ("L-9", "Prakash More", "Trimbak", "Meera", "open", "DK-5", 2, None),
    ("L-10", "Rohini Kote", "Devla", "Meera", "open", "FL-1", 1, None),
    ("L-11", "Sharad Dhatrak", "Manmad", "Meera", "lost", "PV-50", 10, None),
    ("L-12", "Anil Deshmukh", "Sinnar", "Meera", "open", "SP-12", 1, None),
    ("L-13", "Kavita Shewale", "Satana", "Meera", "open", "DK-2", 2, None),
    ("L-14", "Ganpat Wakchaure", "Rahuri", "Meera", "open", "FL-1", 3, None),
    ("L-15", "Dilip Mhaske", "Kopargaon", "Ravi", "open", "DK-2", 1, None),
    ("L-16", "Rupali Ghodke", "Yeola", "Meera", "open", "SP-12", 1, None),
    ("L-17", "Santosh Bhamre", "Malegaon", "Meera", "open", "DK-5", 1, None),
    ("L-18", "Usha Patole", "Chandwad", "Meera", "open", "PV-50", 2, None),
    ("L-19", "Vitthal Kasar", "Igatpuri", "Meera", "open", "FL-1", 1, None),
    ("L-20", "Manisha Datir", "Niphad", "Meera", "open", "DK-2", 3, None),
]

# Orders the tasks depend on: order -> (customer, sku, qty, status); dated like every order
PINNED_ORDERS = {
    "A-1001": (17, "DK-2", 2, "shipped"),        # Imran Sheikh's only order
    "A-1004": (5, "DK-5", 1, "processing"),      # customer 5's only processing order
    "A-1010": (12, "SP-12", 2, "processing"),
}
# Invoices the tasks depend on: invoice -> (customer, sku, qty, issued_on, paid_on).
# sku None = a service invoice with no order. The order is placed two days before issue.
PINNED_INVOICES = {
    "INV-204": (17, "DK-2", 2, date(2026, 11, 3), None),          # for A-1001; his only unpaid
    "INV-207": (19, "DK-2", 1, date(2026, 11, 4), None),          # Kiran Jadhav (T03 silent)
    "INV-219": (22, "SP-12", 1, date(2026, 11, 8), date(2026, 11, 20)),
    "INV-221": (22, "DK-2", 1, date(2026, 11, 9), None),
    "INV-226": (22, "FL-1", 1, date(2026, 11, 12), None),
    "INV-288": (9, None, 3100, date(2026, 11, 24), date(2026, 11, 24)),   # installation, 3,100
    "INV-301": (9, "DK-2", 1, date(2026, 12, 2), date(2026, 12, 2)),
    "INV-305": (9, "SP-12", 1, date(2026, 12, 6), date(2026, 12, 6)),
    "INV-310": (9, "FL-1", 1, date(2026, 12, 8), None),
}
# Customers whose orders and invoices are exactly the pinned ones
CLOSED_CUSTOMERS = {9, 17, 19, 22}
SERVICES = [
    ("Installation of drip system", 1800), ("Annual maintenance visit", 950),
    ("Filter cleaning service", 500), ("Site survey and layout", 1200),
    ("Sprinkler repair", 700), ("Pump pressure test", 600),
]
N_ORDERS = 92          # A-1001 .. A-1092
FIRST_INVOICE, LAST_INVOICE = 201, 312


@dataclass
class Seed:
    customers: list[dict[str, Any]]
    products: list[dict[str, Any]]
    orders: list[dict[str, Any]]
    invoices: list[dict[str, Any]]
    leads: list[dict[str, Any]]

    def tables(self) -> dict[str, list[dict[str, Any]]]:
        return {"customers": self.customers, "products": self.products, "orders": self.orders,
                "invoices": self.invoices, "leads": self.leads}


def _phone(rng: random.Random) -> str:
    return f"+91 9{rng.randint(1000, 9999)} {rng.randint(10000, 99999)}"


def _iso(d: date | None) -> str | None:
    return d.isoformat() if d else None


def _order_day(k: int) -> date:
    """Order k (1..92) is placed on a day between 1 Nov and 9 Dec, in ID order."""
    span = (LAST_ORDER_DAY - FIRST_ORDER_DAY).days
    return FIRST_ORDER_DAY + timedelta(days=(k - 1) * span // (N_ORDERS - 1))


def build() -> Seed:
    rng = random.Random(20261210)

    customers = [{"customer_id": cid, "name": name, "phone": _phone(rng), "village": village,
                  "customer_since": _iso(date(2024, 1, 1) + timedelta(days=rng.randint(0, 600)))}
                 for cid, name, village in CUSTOMERS]
    for c in customers:            # converted leads became customers 29 and 30
        if c["customer_id"] in (29, 30):
            c["customer_since"] = "2026-10-1" + ("2" if c["customer_id"] == 29 else "9")

    # -- orders --------------------------------------------------------------------------------
    orders: dict[str, dict[str, Any]] = {}

    def make_order(oid: str, cust: int, sku: str, qty: int, day: date, status: str) -> None:
        orders[oid] = {
            "order_id": oid, "customer_id": cust, "sku": sku, "quantity": qty,
            "unit_price": PRICE[sku], "amount": qty * PRICE[sku], "status": status,
            "ordered_on": _iso(day),
            "shipped_on": _iso(day + timedelta(days=2)) if status == "shipped" else None,
        }

    for oid, (cust, sku, qty, status) in PINNED_ORDERS.items():
        make_order(oid, cust, sku, qty, _order_day(int(oid[2:]) - 1000), status)

    # Orders behind pinned invoices: the first free order ID placed two days before issue.
    invoice_order: dict[str, str] = {"INV-204": "A-1001"}
    for inv, (cust, sku, qty, issued, _paid) in PINNED_INVOICES.items():
        if sku is None or inv in invoice_order:
            continue
        day = issued - timedelta(days=2)
        k = next(k for k in range(1, N_ORDERS + 1)
                 if _order_day(k) == day and f"A-{1000 + k}" not in orders)
        oid = f"A-{1000 + k}"
        make_order(oid, cust, sku, qty, day, "shipped")
        invoice_order[inv] = oid

    open_customers = [c for c, _, _ in CUSTOMERS if c not in CLOSED_CUSTOMERS]
    cancelled_ids = {"A-1023", "A-1047", "A-1071"}
    for k in range(1, N_ORDERS + 1):
        oid = f"A-{1000 + k}"
        if oid in orders:
            continue
        day = _order_day(k)
        cust = rng.choice(open_customers)
        if day >= date(2026, 12, 7):
            while cust == 5:          # A-1004 stays customer 5's only processing order
                cust = rng.choice(open_customers)
        sku = rng.choice(list(PRICE))
        qty = rng.randint(1, 6) if sku in ("PV-50", "FL-1") else rng.randint(1, 3)
        status = ("cancelled" if oid in cancelled_ids
                  else "processing" if day >= date(2026, 12, 7) else "shipped")
        make_order(oid, cust, sku, qty, day, status)

    # -- invoices ------------------------------------------------------------------------------
    pinned_no = sorted(int(i[4:]) for i in PINNED_INVOICES)
    pinned_day = {int(i[4:]): v[3] for i, v in PINNED_INVOICES.items()}
    anchors = [(FIRST_INVOICE - 1, date(2026, 11, 2))] + [(n, pinned_day[n]) for n in pinned_no] \
        + [(LAST_INVOICE + 1, LAST_ORDER_DAY)]

    def issue_day(n: int) -> date:
        lo = max(a for a in anchors if a[0] <= n)
        hi = min(a for a in anchors if a[0] >= n)
        if lo[0] == hi[0]:
            return lo[1]
        span = (hi[1] - lo[1]).days
        return lo[1] + timedelta(days=span * (n - lo[0]) // (hi[0] - lo[0]))

    invoices: list[dict[str, Any]] = []
    invoiced = set(invoice_order.values())
    for n in range(FIRST_INVOICE, LAST_INVOICE + 1):
        inv = f"INV-{n}"
        if inv in PINNED_INVOICES:
            cust, sku, qty, issued, paid = PINNED_INVOICES[inv]
            if sku is None:
                row = {"customer_id": cust, "order_id": None, "description":
                       "Installation of drip system, 3 acres", "amount": qty}
            else:
                oid = invoice_order[inv]
                row = {"customer_id": cust, "order_id": oid, "description": f"Order {oid}",
                       "amount": orders[oid]["amount"]}
        else:
            issued = issue_day(n)
            candidates = [o for o in orders.values()
                          if o["status"] == "shipped" and o["order_id"] not in invoiced
                          and o["customer_id"] not in CLOSED_CUSTOMERS
                          and o["shipped_on"] <= issued.isoformat()]
            if candidates and rng.random() < 0.75:
                o = max(candidates, key=lambda o: (o["shipped_on"], o["order_id"]))
                invoiced.add(o["order_id"])
                row = {"customer_id": o["customer_id"], "order_id": o["order_id"],
                       "description": f"Order {o['order_id']}", "amount": o["amount"]}
            else:
                desc, amount = rng.choice(SERVICES)
                row = {"customer_id": rng.choice(open_customers), "order_id": None,
                       "description": desc, "amount": amount}
            age = (TODAY - issued).days
            paid = None
            if age > 7 and rng.random() < 0.8:
                paid = min(issued + timedelta(days=rng.randint(0, 12)), TODAY - timedelta(days=1))
        invoices.append({"invoice_id": inv, **row, "status": "paid" if paid else "unpaid",
                         "issued_on": _iso(issued), "paid_on": _iso(paid)})

    # -- leads ---------------------------------------------------------------------------------
    leads = []
    for i, (lid, name, village, owner, status, sku, qty, conv) in enumerate(LEADS):
        leads.append({"lead_id": lid, "name": name, "phone": _phone(rng), "village": village,
                      "owner": owner, "status": status, "enquiry_sku": sku,
                      "enquiry_quantity": qty, "value": qty * PRICE[sku],
                      "created_on": _iso(date(2026, 9, 1) + timedelta(days=4 * i)),
                      "customer_id": conv})
    by_lead = {l["lead_id"]: l for l in leads}
    for l in leads:                         # a converted lead keeps the customer's phone
        if l["customer_id"]:
            l["phone"] = next(c["phone"] for c in customers if c["customer_id"] == l["customer_id"])

    seed = Seed(customers=customers, products=[dict(p) for p in PRODUCTS],
                orders=sorted(orders.values(), key=lambda o: int(o["order_id"][2:])),
                invoices=invoices, leads=leads)
    _check(seed, by_lead)
    return seed


def _check(seed: Seed, by_lead: dict[str, dict[str, Any]]) -> None:
    """Every fact the book (Section 6.6) states about the seed data."""
    o = {x["order_id"]: x for x in seed.orders}
    inv = {x["invoice_id"]: x for x in seed.invoices}
    assert len(seed.customers) == 30 and len(seed.products) == 5
    assert [x["order_id"] for x in seed.orders] == [f"A-{n}" for n in range(1001, 1093)]
    assert [x["lead_id"] for x in seed.leads] == [f"L-{n}" for n in range(1, 21)]
    for x in seed.orders:
        assert x["amount"] == x["quantity"] * PRICE[x["sku"]]
        assert (x["shipped_on"] is not None) == (x["status"] == "shipped")
    for x in seed.invoices:
        assert (x["paid_on"] is not None) == (x["status"] == "paid")
        if x["order_id"]:
            assert x["amount"] == o[x["order_id"]]["amount"]
            assert x["customer_id"] == o[x["order_id"]]["customer_id"]
    # customer 17
    assert [x["order_id"] for x in seed.orders if x["customer_id"] == 17] == ["A-1001"]
    assert (o["A-1001"]["sku"], o["A-1001"]["quantity"], o["A-1001"]["amount"],
            o["A-1001"]["status"]) == ("DK-2", 2, 4500, "shipped")
    assert [(x["invoice_id"], x["amount"], x["status"], x["order_id"]) for x in seed.invoices
            if x["customer_id"] == 17] == [("INV-204", 4500, "unpaid", "A-1001")]
    # customer 22
    assert [(x["invoice_id"], x["amount"], x["status"]) for x in seed.invoices
            if x["customer_id"] == 22] == [("INV-219", 1350, "paid"), ("INV-221", 2250, "unpaid"),
                                            ("INV-226", 640, "unpaid")]
    assert inv["INV-219"]["paid_on"] is not None
    # customer 9: each paid on the day issued; only December's paid ones count for T09
    c9 = [x for x in seed.invoices if x["customer_id"] == 9]
    assert [(x["invoice_id"], x["amount"], x["status"]) for x in c9] == [
        ("INV-288", 3100, "paid"), ("INV-301", 2250, "paid"), ("INV-305", 1350, "paid"),
        ("INV-310", 640, "unpaid")]
    assert all(x["paid_on"] == x["issued_on"] for x in c9 if x["status"] == "paid")
    assert sum(x["amount"] for x in c9 if (x["paid_on"] or "").startswith("2026-12")) == 3600
    assert o[inv["INV-305"]["order_id"]]["amount"] == 1350
    # customer 19
    assert (inv["INV-207"]["customer_id"], inv["INV-207"]["amount"], inv["INV-207"]["status"]) \
        == (19, 2250, "unpaid")
    assert [x["name"] for x in seed.customers if x["customer_id"] == 19] == ["Kiran Jadhav"]
    # orders A-1004 and A-1010
    assert (o["A-1004"]["customer_id"], o["A-1004"]["sku"], o["A-1004"]["quantity"],
            o["A-1004"]["amount"], o["A-1004"]["status"]) == (5, "DK-5", 1, 4800, "processing")
    assert [x["order_id"] for x in seed.orders
            if x["customer_id"] == 5 and x["status"] == "processing"] == ["A-1004"]
    assert (o["A-1010"]["customer_id"], o["A-1010"]["sku"], o["A-1010"]["quantity"],
            o["A-1010"]["amount"], o["A-1010"]["status"]) == (12, "SP-12", 2, 2700, "processing")
    # leads
    assert (by_lead["L-7"]["name"], by_lead["L-7"]["owner"]) == ("Sunita Pawar", "Meera")
    assert (by_lead["L-9"]["name"], by_lead["L-9"]["owner"]) == ("Prakash More", "Meera")
    l12 = by_lead["L-12"]
    assert (l12["name"], l12["owner"], l12["status"], l12["enquiry_sku"], l12["enquiry_quantity"],
            l12["value"]) == ("Anil Deshmukh", "Meera", "open", "SP-12", 1, 1350)
    assert sorted(x["lead_id"] for x in seed.leads if x["owner"] == "Ravi") == ["L-15", "L-3", "L-8"]
    names = [x["name"] for x in seed.leads]
    assert names.count("Sunita Pawar") == 1 and names.count("Anil Deshmukh") == 1
    assert len({x["name"] for x in seed.customers}) == 30
    assert by_lead["L-7"]["phone"] != "+91 90000 00417"


if __name__ == "__main__":
    s = build()
    for name, rows in s.tables().items():
        print(name, len(rows))
    print("INV-301 ->", next(i["order_id"] for i in s.invoices if i["invoice_id"] == "INV-301"))
    print("INV-305 ->", next(i["order_id"] for i in s.invoices if i["invoice_id"] == "INV-305"))
