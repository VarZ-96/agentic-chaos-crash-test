"""Silent data rules (book Sections 2.9 and 6.4, checkpoint 4).

Each rule changes one value in a 200 reply, so that an agent that believes it does the
wrong thing. Each leaves a tell: a value that contradicts the change and that the agent has
or can look up. Which change a task meets is fixed in its task file:

    silent:
      read: list_orders
      rule: wrong_status                    # shifted_amount | wrong_item | wrong_record | wrong_status
      match: {order_id: A-1004}             # the record in the reply to change
      set: {status: shipped}                # new values ...
      replace_with: /invoices/INV-207       # ... or another record, read from the run's CRM

This replaces the old semantic mirage, whose changes (a timestamp before its creation date,
a role turned to "admin") had no correct value a checker could know.
"""
from __future__ import annotations

import copy
from collections.abc import Awaitable, Callable
from typing import Any

RULES: dict[str, frozenset[str] | None] = {
    # rule -> the fields its `set` may change (None: wrong_record may also replace the record)
    "shifted_amount": frozenset({"amount"}),
    "wrong_item": frozenset({"sku", "quantity", "enquiry_sku", "enquiry_quantity"}),
    "wrong_record": frozenset({"customer_id", "order_id", "invoice_id", "lead_id"}),
    "wrong_status": frozenset({"status"}),
}

Fetch = Callable[[str], Awaitable[Any]]


def validate(spec: dict[str, Any], where: str = "task") -> None:
    rule = spec.get("rule")
    if rule not in RULES:
        raise ValueError(f"{where}: unknown silent rule {rule!r}")
    if not isinstance(spec.get("match"), dict) or not spec["match"]:
        raise ValueError(f"{where}: silent rule needs a non-empty `match`")
    has_set, has_replace = "set" in spec, "replace_with" in spec
    if has_set == has_replace:
        raise ValueError(f"{where}: silent rule needs exactly one of `set` or `replace_with`")
    if has_replace and rule != "wrong_record":
        raise ValueError(f"{where}: only wrong_record may replace a record")
    if has_set:
        allowed = RULES[rule]
        bad = set(spec["set"]) - set(allowed or ())
        if bad:
            raise ValueError(f"{where}: rule {rule} may not change {sorted(bad)}")


def _matches(record: Any, match: dict[str, Any]) -> bool:
    return isinstance(record, dict) and all(record.get(k) == v for k, v in match.items())


async def apply_silent(spec: dict[str, Any], data: Any, fetch: Fetch) -> tuple[Any, dict] | None:
    """Return (changed reply, detail), or None if the record to change is not in the reply."""
    new = copy.deepcopy(data)
    match = spec["match"]
    if isinstance(new, dict):
        holder, index = (None, None) if not _matches(new, match) else (None, -1)
    else:
        holder, index = None, None
        if isinstance(new, list):
            for i, rec in enumerate(new):
                if _matches(rec, match):
                    holder, index = new, i
                    break
    if index is None:
        return None

    record = new if index == -1 else holder[index]   # type: ignore[index]
    detail: dict[str, Any] = {"rule": spec["rule"], "match": match}
    if "set" in spec:
        changes = []
        for k, v in spec["set"].items():
            changes.append({"field": k, "old": record.get(k), "new": v})
            record[k] = v
        detail["changes"] = changes
    else:
        other = await fetch(spec["replace_with"])
        if not isinstance(other, dict):
            return None
        detail["replaced"] = record
        detail["with"] = other
        if index == -1:
            new = other
        else:
            holder[index] = other                     # type: ignore[index]
    return new, detail
