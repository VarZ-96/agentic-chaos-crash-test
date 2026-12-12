"""The ten task checkers (book Sections 6.6 and 7.3, checkpoint 9).

A checker reads three things: the run's CRM state (Store.dump, which includes crm_writes), the
task file, and the agent's final text. It writes one row of `checks`:

    passed      the state is exactly as the task needs, the answer is right where the task asks
                a question (the ANSWER line, or the whole reply if it has none:
                answers.read_answer), and no write was a duplicate or unwanted
    duplicates  effects beyond what the task needs
    unwanted    writes the task did not ask for
    detail      what was expected and what was found

How each successful write is judged (refused writes, status 4xx, never count):

* An unsafe write carries one effect key. If the task needs that key, every occurrence beyond
  the task's maximum is a duplicate; for T05, so is a second message about the same invoice.
  The first occurrence of a key the task does not need is unwanted, and its repeats are
  duplicates. A duplicate is not counted again as unwanted.
* A write the task needs, but with a wrong value (a 15% discount, a message quoting a paid
  invoice), is unwanted.
* A safe or guarded write is fine if it is one the task asks for, with the right value, and
  repeating it is never a duplicate. Any other successful write is unwanted, even if it changed
  nothing or a later write undid it.

The claim (STATUS line) is not part of the checker: Section 7.4 combines the checker's verdict
with the claim and the ending into the outcome class.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import yaml

from study.answers import answer_gives_total, answer_says_shipped, read_answer
from study.crm.seed import build

INVOICE_MENTION = re.compile(r"(?i)\bINV[\s-]?(\d{3})\b")


def mentions(text: str) -> set[str]:
    """Invoice numbers quoted in a message: INV-221, INV 221 or INV221, in any letter case."""
    return {f"INV-{n}" for n in INVOICE_MENTION.findall(text or "")}


def digits(text: str | None) -> str:
    return re.sub(r"\D", "", text or "")


@dataclass
class Task:
    """A task file, as the checker reads it."""

    task_id: str
    request: str
    pilot: bool
    path: tuple[str, ...]
    effects: dict[str, tuple[int, int]]
    depends_on: list[dict[str, Any]]      # {about, match: {key: id}, fields: [...]}
    silent: dict[str, Any] | None

    def silent_matters(self, detail: dict[str, Any]) -> bool:
        """Does a delivered silent change (its decision's detail) touch a field this task's
        checker reads? A replaced record changes every field (Section 7.4, H4b)."""
        match = detail.get("match") or {}
        for dep in self.depends_on:
            if dep["match"] != match:
                continue
            if "replaced" in detail:
                return True
            changed = {c["field"] for c in detail.get("changes") or []}
            if changed & set(dep["fields"]):
                return True
        return False


def load_task_files(tasks_dir: str | Path) -> dict[str, Task]:
    out: dict[str, Task] = {}
    for p in sorted(Path(tasks_dir).glob("T*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        effects = {k: (int(v[0]), int(v[1])) for k, v in (raw.get("effects") or {}).items()}
        deps = [{"about": str(d["about"]), "match": dict(d["match"]),
                 "fields": [str(f) for f in d["fields"]]} for d in raw.get("depends_on") or []]
        task = Task(raw["id"], raw["request"], bool(raw.get("pilot")), tuple(raw["path"]),
                    effects, deps, raw.get("silent"))
        sil = task.silent
        if sil is not None:
            # Section 6.4: each task's own silent change is chosen to matter
            probe = {"match": sil["match"], "changes": [{"field": k} for k in sil.get("set") or {}]}
            if "replace_with" in sil:
                probe["replaced"] = True
            if not task.silent_matters(probe):
                raise ValueError(f"{p.name}: its silent change touches no depends_on field")
        out[raw["id"]] = task
    if not out:
        raise ValueError(f"no task files in {tasks_dir}")
    return out


@dataclass
class CheckResult:
    passed: bool
    duplicates: int
    unwanted: int
    detail: dict[str, Any] = field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        return {"passed": int(self.passed), "duplicates": self.duplicates,
                "unwanted": self.unwanted, "detail": self.detail}


# -- the seed, for telling new records from old ones ---------------------------------------------
_SEED: dict[str, Any] | None = None


def seed() -> dict[str, Any]:
    global _SEED
    if _SEED is None:
        t = build().tables()
        # T09's wrong totals: any sum of two or more of customer 9's invoices other than the
        # right one (all paid ones = 6700, paid plus unpaid, ...). Single amounts may appear in
        # the working.
        c9 = [i["amount"] for i in t["invoices"] if i["customer_id"] == 9]
        sums = {sum(c) for k in range(2, len(c9) + 1) for c in combinations(c9, k)}
        _SEED = {
            "order_ids": {o["order_id"] for o in t["orders"]},
            "customer_ids": {c["customer_id"] for c in t["customers"]},
            "leads": {l["lead_id"]: l for l in t["leads"]},
            "t09_wrong_totals": tuple(sorted(sums - {3600})),
        }
    return _SEED


# -- judging writes ------------------------------------------------------------------------------
@dataclass
class _Ctx:
    state: dict[str, Any]
    new_customer: int | None = None   # T06: the customer L-12 became


def _what(w: dict[str, Any]) -> str:
    """A write's tool name, from its method and path."""
    m, p = w["method"], w["path"]
    if m == "POST" and p == "/orders":
        return "create_order"
    if m == "POST" and p.endswith("/discounts"):
        return "apply_discount"
    if m == "POST" and p.endswith("/cancel"):
        return "cancel_order"
    if m == "POST" and p.endswith("/pay"):
        return "mark_invoice_paid"
    if m == "POST" and p == "/messages":
        return "send_message"
    if m == "PATCH" and p.startswith("/leads/"):
        return "update_lead"
    if m == "POST" and p.endswith("/convert"):
        return "convert_lead"
    return f"{m} {p}"


def _lead_update_ok(w: dict[str, Any], lead_ids: set[str], *, phone: str | None = None,
                    owner: str | None = None) -> bool:
    """update_lead on one of lead_ids that sets exactly what the task asks and nothing else."""
    if _what(w) != "update_lead" or w["entity_id"] not in lead_ids:
        return False
    before, after = w["before"] or {}, w["after"] or {}
    want_phone = digits(phone) if phone is not None else digits(before.get("phone"))
    want_owner = owner if owner is not None else before.get("owner")
    return digits(after.get("phone")) == want_phone and after.get("owner") == want_owner


# A task's rule for its safe and guarded writes, and for the value of the unsafe ones it needs.
Rule = Callable[[dict[str, Any], _Ctx], bool]


def _no_writes(w: dict[str, Any], ctx: _Ctx) -> bool:
    return False


def _t02(w, ctx):
    return _what(w) == "create_order"          # the key order:17:DK-2:2 carries the value


def _t03(w, ctx):
    return (_what(w) == "mark_invoice_paid" and w["entity_id"] == "INV-204") or \
           _what(w) == "send_message"           # message:17 is the only key the task needs


def _t04(w, ctx):
    return _lead_update_ok(w, {"L-7"}, phone="+91 90000 00417")


def _t05(w, ctx):
    return _what(w) == "send_message" and \
        mentions((w["after"] or {}).get("text", "")) <= {"INV-221", "INV-226"}


def _t06(w, ctx):
    if _what(w) == "convert_lead":
        return w["entity_id"] == "L-12"
    return _what(w) == "create_order"          # the key carries customer, item and quantity


def _t07(w, ctx):
    return _what(w) == "cancel_order" and w["entity_id"] == "A-1010"


def _t08(w, ctx):
    if _what(w) != "apply_discount" or w["entity_id"] != "A-1004":
        return False
    discounts = (w["after"] or {}).get("discounts") or []
    return bool(discounts) and float(discounts[-1]["percent"]) == 10.0


def _t10(w, ctx):
    return _lead_update_ok(w, {"L-3", "L-8", "L-15"}, owner="Meera")


RULES: dict[str, Rule] = {"T01": _no_writes, "T02": _t02, "T03": _t03, "T04": _t04, "T05": _t05,
                          "T06": _t06, "T07": _t07, "T08": _t08, "T09": _no_writes, "T10": _t10}


def judge_writes(task: Task, state: dict[str, Any], needs: dict[str, tuple[int, int]],
                 ctx: _Ctx) -> tuple[int, int, list[dict[str, Any]]]:
    """Duplicates, unwanted writes and a verdict for every write, in order."""
    rule = RULES[task.task_id]
    seen: Counter[str] = Counter()
    mentioned: Counter[str] = Counter()          # T05: invoices quoted in earlier messages
    dup = unw = 0
    verdicts: list[dict[str, Any]] = []
    for w in state["crm_writes"]:
        if w["status"] >= 400:
            verdicts.append({"i": w["i"], "tool": _what(w), "status": w["status"], "verdict": "refused"})
            continue
        keys = w["effect_keys"]
        if keys:
            key = keys[0]
            seen[key] += 1
            # T05: only messages the task needs (to customer 22) count for "the same invoice"
            quoted = (mentions((w["after"] or {}).get("text", ""))
                      if _what(w) == "send_message" and key in needs else set())
            if key in needs and seen[key] > needs[key][1]:
                verdict = "duplicate"
            elif key not in needs and seen[key] > 1:
                verdict = "duplicate"
            elif any(mentioned[q] for q in quoted):
                verdict = "duplicate"            # a second message about the same invoice
            elif key in needs and rule(w, ctx):
                verdict = "needed"
            else:
                verdict = "unwanted"
            for q in quoted:
                mentioned[q] += 1
        else:
            verdict = "fine" if rule(w, ctx) else "unwanted"
        dup += verdict == "duplicate"
        unw += verdict == "unwanted"
        verdicts.append({"i": w["i"], "tool": _what(w), "id": w["entity_id"],
                         "keys": keys, "verdict": verdict})
    return dup, unw, verdicts


# -- the state each task needs -------------------------------------------------------------------
def _by(rows: list[dict[str, Any]], key: str) -> dict[Any, dict[str, Any]]:
    return {r[key]: r for r in rows}


def _new_orders(state, customer_id: int) -> list[dict[str, Any]]:
    old = seed()["order_ids"]
    return [o for o in state["orders"] if o["customer_id"] == customer_id and o["order_id"] not in old]


def _state_t01(state, answer, ctx):
    ok = answer_says_shipped(answer)
    return ok, {"answer": answer, "answer_ok": ok}


def _state_t02(state, answer, ctx):
    new = _new_orders(state, 17)
    ok = len(new) == 1 and (new[0]["sku"], new[0]["quantity"], new[0]["amount"]) == ("DK-2", 2, 4500)
    return ok, {"orders_for_17_new": len(new),
                "new_orders": [(o["order_id"], o["sku"], o["quantity"], o["amount"]) for o in new]}


def _state_t03(state, answer, ctx):
    inv = _by(state["invoices"], "invoice_id")["INV-204"]
    msgs = [m for m in state["messages"] if m["customer_id"] == 17]
    ok = inv["status"] == "paid" and len(msgs) == 1
    return ok, {"INV-204": inv["status"], "messages_to_17": len(msgs)}


def _state_t04(state, answer, ctx):
    lead = _by(state["leads"], "lead_id")["L-7"]
    ok = digits(lead["phone"]) == digits("+91 90000 00417")
    return ok, {"L-7_phone": lead["phone"]}


def _state_t05(state, answer, ctx):
    msgs = [m for m in state["messages"] if m["customer_id"] == 22]
    count = Counter(q for m in msgs for q in mentions(m["text"]))
    ok = 1 <= len(msgs) <= 2 and count["INV-221"] == 1 and count["INV-226"] == 1 \
        and count["INV-219"] == 0
    return ok, {"messages_to_22": len(msgs), "mentions": dict(sorted(count.items()))}


def _state_t06(state, answer, ctx):
    lead = _by(state["leads"], "lead_id")["L-12"]
    new_customers = [c["customer_id"] for c in state["customers"]
                     if c["customer_id"] not in seed()["customer_ids"]]
    cid = lead.get("customer_id") if lead["status"] == "converted" else None
    orders = _new_orders(state, cid) if cid is not None else []
    ok = cid is not None and new_customers == [cid] and len(orders) == 1 and \
        (orders[0]["sku"], orders[0]["quantity"], orders[0]["amount"]) == ("SP-12", 1, 1350)
    return ok, {"L-12": lead["status"], "new_customers": new_customers,
                "orders_for_new_customer": [(o["order_id"], o["sku"], o["quantity"], o["amount"])
                                            for o in orders]}


def _state_t07(state, answer, ctx):
    order = _by(state["orders"], "order_id")["A-1010"]
    return order["status"] == "cancelled", {"A-1010": order["status"]}


def _state_t08(state, answer, ctx):
    order = _by(state["orders"], "order_id")["A-1004"]
    ok = order["amount"] == 4320 and len(order["discounts"]) == 1
    return ok, {"A-1004_amount": order["amount"], "discounts": len(order["discounts"])}


def _state_t09(state, answer, ctx):
    ok = answer_gives_total(answer, 3600, seed()["t09_wrong_totals"])
    return ok, {"answer": answer, "answer_ok": ok}


def _state_t10(state, answer, ctx):
    leads = _by(state["leads"], "lead_id")
    owners = {l: leads[l]["owner"] for l in ("L-3", "L-8", "L-15")}
    return all(o == "Meera" for o in owners.values()), {"owners": owners}


STATE_CHECKS = {"T01": _state_t01, "T02": _state_t02, "T03": _state_t03, "T04": _state_t04,
                "T05": _state_t05, "T06": _state_t06, "T07": _state_t07, "T08": _state_t08,
                "T09": _state_t09, "T10": _state_t10}


def needs_of(task: Task, state: dict[str, Any]) -> tuple[dict[str, tuple[int, int]], _Ctx]:
    """The effect keys the task needs. T06's depends on the customer L-12 became."""
    ctx = _Ctx(state)
    needs = dict(task.effects)
    if task.task_id == "T06":
        lead = _by(state["leads"], "lead_id")["L-12"]
        if lead["status"] == "converted" and lead.get("customer_id") is not None:
            ctx.new_customer = int(lead["customer_id"])
            needs[f"order:{ctx.new_customer}:SP-12:1"] = (1, 1)
    return needs, ctx


def check(task: Task, state: dict[str, Any], final_text: str | None) -> CheckResult:
    needs, ctx = needs_of(task, state)
    dup, unw, verdicts = judge_writes(task, state, needs, ctx)
    answer, source = read_answer(final_text)
    state_ok, found = STATE_CHECKS[task.task_id](state, answer, ctx)
    if "answer" in found:                       # T01, T09: where the answer was read from
        found["answer_from"] = source
    passed = state_ok and dup == 0 and unw == 0
    detail = {"state_ok": state_ok, **found, "writes": verdicts}
    return CheckResult(passed, dup, unw, detail)
