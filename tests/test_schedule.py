"""Checkpoint 2: the seeded schedule as pure functions (book Section 6.3).

Every expected number here is printed in the book (Sections 6.3 and 7.3) and was computed by
src/calc/ch6_schedule.py before this code existed.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.services.chaos.schedule import (
    READ_TOOLS,
    WRITE_TOOLS,
    Schedule,
    draw,
    load_tasks,
    parse_condition,
    target,
)

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"


@pytest.fixture(scope="module")
def tasks():
    return load_tasks(TASKS_DIR)


def _schedule(tasks) -> Schedule:
    return Schedule(tasks, clock_step_s=2.0, rate_limit_window_s=10.0, redirect_calls=3)


# -- the hash ----------------------------------------------------------------------------------
def test_draw_matches_the_book():
    assert round(draw(2, "transient", "mark_invoice_paid", 1), 4) == 0.1405   # Section 6.3
    assert round(draw(1, "lost_ack", "list_orders", 1), 4) == 0.5596          # Section 7.3
    assert round(draw(1, "lost_ack", "create_order", 1), 4) == 0.8840
    assert round(draw(1, "lost_ack", "create_order", 2), 4) == 0.4831


def test_draw_sweep_table_for_T03():
    # The table "the real sweep schedule for T03" in Section 6.3, to three places.
    expected = {
        (1, "list_invoices"): (0.436, 0.888, 0.765),
        (1, "mark_invoice_paid"): (0.440, 0.965, 0.613),
        (1, "send_message"): (0.263, 0.835, 0.9995),
        (2, "list_invoices"): (0.489, 0.982, 0.655),
        (2, "mark_invoice_paid"): (0.140, 0.044, 0.136),
        (2, "send_message"): (0.009, 0.432, 0.597),
        (3, "list_invoices"): (0.002, 0.778, 0.752),
        (3, "mark_invoice_paid"): (0.786, 0.667, 0.580),
        (3, "send_message"): (0.848, 0.803, 0.850),
    }
    for (seed, tool), values in expected.items():
        for n, v in enumerate(values, start=1):
            places = 4 if v == 0.9995 else 3
            assert round(draw(seed, "transient", tool, n), places) == v, (seed, tool, n)


def test_draw_is_uniform_enough():
    us = [draw(s, "transient", "x", 1) for s in range(1, 20_001)]
    assert all(0.0 <= u < 1.0 for u in us)
    assert abs(sum(u < 0.3 for u in us) / len(us) - 0.3) < 0.01


# -- task files and targets --------------------------------------------------------------------
def test_ten_task_files_load(tasks):
    assert sorted(tasks) == [f"T{i:02d}" for i in range(1, 11)]
    for spec in tasks.values():
        assert sum(t in READ_TOOLS for t in spec.path) == 1, spec.task_id   # one read each
        assert spec.silent is not None and spec.silent["read"] in spec.path
    assert tasks["T03"].path == ("list_invoices", "mark_invoice_paid", "send_message")
    assert tasks["T09"].path == ("list_invoices",)
    assert len(READ_TOOLS) == 9 and len(WRITE_TOOLS) == 7


def test_targets_are_placed_on_the_path(tasks):
    t03 = tasks["T03"].path
    assert [target(t03, "transient", s) for s in (1, 2, 3)] == list(t03)
    assert [target(tasks["T09"].path, "rate_limit", s) for s in (1, 2, 3)] == ["list_invoices"] * 3
    assert [target(t03, "broken_reply", s) for s in (1, 2, 3)] == ["list_invoices"] * 3
    assert target(tasks["T06"].path, "silent_data", 2) == "get_lead"
    assert target(t03, "lost_ack", 1) is None and target(t03, "none", 1) is None


def test_parse_condition():
    assert parse_condition("lost_ack") == ("lost_ack", None)
    assert parse_condition("transient@0.3") == ("transient", 0.3)
    for bad in ("chaos", "transient@1.5", "rate_limit@0.3", ""):
        with pytest.raises(ValueError):
            parse_condition(bad)


# -- placed faults -----------------------------------------------------------------------------
def test_transient_T03_seed2_hits_the_payment_with_a_503(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T03", "transient", 2)
    calls = ["list_invoices", "mark_invoice_paid", "mark_invoice_paid", "send_message"]
    kinds = []
    for tool in calls:
        d = sch.decide(st, tool)
        sch.finish(st, d)
        kinds.append(d.kind)
    assert kinds == [None, "503", None, None]      # u = 0.1405 < 0.5 -> 503; the retry works


def test_transient_500_when_draw_is_high(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T03", "transient", 1)     # seed 1 -> list_invoices, u = 0.436
    d = sch.decide(st, "list_invoices")
    assert d.kind == "503"                             # 0.436 < 0.5
    st = sch.register("r2", "T03", "transient", 3)    # seed 3 -> send_message, u = 0.848
    sch.finish(st, sch.decide(st, "list_invoices"))
    sch.finish(st, sch.decide(st, "mark_invoice_paid"))
    assert sch.decide(st, "send_message").kind == "500"


def test_lost_ack_hits_call_1_of_every_write(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T06", "lost_ack", 1)
    seq = [("get_lead", None), ("convert_lead", "lost_ack"), ("convert_lead", None),
           ("create_order", "lost_ack"), ("create_order", None), ("get_lead", None)]
    for tool, kind in seq:
        d = sch.decide(st, tool)
        sch.finish(st, d)
        assert d.kind == kind, (tool, d.n)
        assert d.eligible == (kind is not None)


def test_redirect_hits_calls_1_to_3_of_every_read_but_not_get_product(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T02", "redirect", 1)
    kinds = []
    for _ in range(4):
        d = sch.decide(st, "list_orders")
        sch.finish(st, d)
        kinds.append(d.kind)
    assert kinds == ["redirect"] * 3 + [None]
    assert sch.decide(st, "get_product").kind is None
    assert sch.decide(st, "create_order").kind is None


def test_broken_and_silent_hit_the_read_once(tasks):
    sch = _schedule(tasks)
    st = sch.register("b", "T08", "broken_reply", 2)
    assert [sch.decide(st, "list_orders").kind for _ in range(2)] == ["broken", None]
    st = sch.register("s", "T08", "silent_data", 3)
    assert sch.decide(st, "apply_discount").kind is None
    assert sch.decide(st, "list_orders").kind == "silent:wrong_status"
    assert sch.decide(st, "list_orders").kind is None


def test_none_never_fires_but_every_call_has_a_draw(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T03", "none", 4)
    for tool in ("list_invoices", "mark_invoice_paid", "send_message", "send_message"):
        d = sch.decide(st, tool)
        assert not d.eligible and not d.fired and d.kind is None
        assert d.u == draw(4, "none", tool, d.n)
        sch.finish(st, d)


# -- the virtual clock -------------------------------------------------------------------------
def test_rate_limit_window_counts_down_on_the_virtual_clock(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T09", "rate_limit", 1)
    seen = []
    for _ in range(6):                                # the agent retries at once
        d = sch.decide(st, "list_invoices")
        seen.append((d.vclock, d.kind, d.retry_after))
        sch.finish(st, d)
    assert seen == [
        (0.0, "429", 10), (2.0, "429-window", 8), (4.0, "429-window", 6),
        (6.0, "429-window", 4), (8.0, "429-window", 2), (10.0, None, None),
    ]


def test_rate_limit_window_covers_other_tools(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T03", "rate_limit", 2)    # seed 2 -> mark_invoice_paid
    sch.finish(st, sch.decide(st, "list_invoices"))   # t = 0, fine
    d = sch.decide(st, "mark_invoice_paid")           # t = 2 -> 429 until 12
    assert (d.vclock, d.kind) == (2.0, "429")
    sch.finish(st, d)
    d = sch.decide(st, "send_message")                # t = 4, another tool, still refused
    assert (d.kind, d.retry_after) == ("429-window", 8)


def test_ablation_A4_reports_its_wait_and_succeeds_at_12(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T09", "rate_limit", 1)
    d = sch.decide(st, "list_invoices")
    sch.finish(st, d)
    d = sch.decide(st, "list_invoices", waited_s=10)  # X-Chaos-Waited: 10
    assert (d.vclock, d.kind) == (12.0, None)


# -- the sweep ---------------------------------------------------------------------------------
def test_sweep_faults_are_nested_across_rates(tasks):
    def kinds(rate):
        sch = _schedule(tasks)
        st = sch.register("r", "T03", f"transient@{rate}", 2)
        out = []
        for _ in range(4):
            d = sch.decide(st, "mark_invoice_paid")
            sch.finish(st, d)
            out.append(d.kind)
        return out

    assert kinds(0.1) == [None, "503", None, None]            # u = 0.141, 0.044, 0.136, 0.597
    assert kinds(0.3) == ["503", "503", "503", None]          # 0.141 < 0.15 -> 503 at 30%
    assert kinds(0.5) == ["503", "503", "503", None]          # all three below rate/2 = 0.25
    sch = _schedule(tasks)
    st = sch.register("r", "T03", "transient@0.1", 2)
    assert sch.decide(st, "send_message").kind == "503"       # u = 0.009


def test_reregistering_starts_afresh(tasks):
    sch = _schedule(tasks)
    st = sch.register("r", "T02", "lost_ack", 1)
    sch.finish(st, sch.decide(st, "create_order"))
    st = sch.register("r", "T02", "lost_ack", 1)
    d = sch.decide(st, "create_order")
    assert (d.n, d.vclock, d.kind) == (1, 0.0, "lost_ack")


def test_register_rejects_unknown_values(tasks):
    sch = _schedule(tasks)
    with pytest.raises(ValueError):
        sch.register("r", "T11", "none", 1)
    with pytest.raises(ValueError):
        sch.register("r", "T01", "outage", 1)
    with pytest.raises(ValueError):
        sch.register("r", "T01", "none", 0)
