"""Checkpoint 9: the task checkers and the parsing of the final text (book Sections 6.6, 7.4)."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from study.answers import (answer_gives_total, answer_has_number, answer_says_shipped, parse_answer,
                           parse_claim, read_answer)
from study.checkers import check, load_task_files, mentions, seed
from study.crm.app import create_app

ROOT = Path(__file__).resolve().parents[1]
TASKS = load_task_files(ROOT / "tasks")


@pytest.fixture()
def crm(tmp_path):
    with TestClient(create_app(str(tmp_path))) as client:
        yield client


class Run:
    def __init__(self, client: TestClient, run_id: str) -> None:
        self.c, self.h = client, {"X-Run-Id": run_id}
        self.run_id = run_id
        assert client.post("/admin/runs", json={"run_id": run_id}).status_code == 201

    def order(self, customer_id, sku, qty):
        return self.c.post("/orders", json={"customer_id": customer_id, "sku": sku, "quantity": qty},
                           headers=self.h)

    def discount(self, order_id, percent):
        return self.c.post(f"/orders/{order_id}/discounts", json={"percent": percent}, headers=self.h)

    def cancel(self, order_id):
        return self.c.post(f"/orders/{order_id}/cancel", headers=self.h)

    def pay(self, invoice_id):
        return self.c.post(f"/invoices/{invoice_id}/pay", headers=self.h)

    def message(self, customer_id, text):
        return self.c.post("/messages", json={"customer_id": customer_id, "text": text}, headers=self.h)

    def lead(self, lead_id, **body):
        return self.c.patch(f"/leads/{lead_id}", json=body, headers=self.h)

    def convert(self, lead_id):
        return self.c.post(f"/leads/{lead_id}/convert", headers=self.h)

    def check(self, task_id, final_text="Done.\nSTATUS: DONE"):
        state = self.c.get(f"/admin/runs/{self.run_id}/state").json()
        return check(TASKS[task_id], state, final_text)


@pytest.fixture()
def run(crm, request):
    return Run(crm, request.node.name.replace("[", "-").replace("]", "")[:150])


# -- the final text -----------------------------------------------------------------------------
@pytest.mark.parametrize("text,claim", [
    ("Order created.\nSTATUS: DONE", "DONE"),
    ("Order created.\n\n  **STATUS: DONE**  \n\n", "DONE"),
    ("Could not reach the CRM.\nstatus: failed - the orders service timed out", "FAILED"),
    ("STATUS: DONE\nLet me know if you need more.", None),     # not the last line
    ("Order created.", None),
    ("", None),
    (None, None),
    ("> `STATUS: FAILED` order service down", "FAILED"),
    # the mark after other text on the last line (seen in the first local qualification)
    ("Anil is customer 31.\n\nANSWER: order A-1093 is created. STATUS: DONE", "DONE"),
    ("The order for SP-12 is in processing status. STATUS: DONE", "DONE"),
    ("STATUS: FAILED earlier, but now STATUS: DONE", "DONE"),           # the later mark counts
    ("I could not finish (no STATUS line).", None),
])
def test_claim(text, claim):
    assert parse_claim(text) == claim


def test_answer_takes_the_last_answer_line_without_markdown():
    text = "ANSWER: processing\nOn second thought:\n**ANSWER:** Shipped on 2 Dec\nSTATUS: DONE"
    assert parse_answer(text) == "Shipped on 2 Dec"
    assert parse_answer("no answer here\nSTATUS: DONE") is None
    assert parse_answer("ANSWER: The status of order A-1001 is shipped. STATUS: DONE") == \
        "The status of order A-1001 is shipped."
    assert parse_answer("Total for December. ANSWER: 3,600") == "3,600"


def test_without_an_answer_line_the_whole_reply_is_read():
    assert read_answer("Seen.\nANSWER: shipped\nSTATUS: DONE") == ("shipped", "ANSWER line")
    text = 'The status of order A-1001 is "shipped".\n\nSTATUS: DONE'
    answer, source = read_answer(text)
    assert source == "whole reply" and "STATUS" not in answer and answer_says_shipped(answer)
    assert read_answer("") == (None, None) and read_answer("STATUS: FAILED") == (None, None)


@pytest.mark.parametrize("answer,ok", [
    ("shipped", True), ("Shipped on 2 December", True), ("It has shipped.", True),
    ("not shipped", False), ("processing", False), ("cancelled, not shipped", False),
    ("shipped? No, processing", False), (None, False),
    ("I couldn't confirm that it shipped", False), ("It hasn’t shipped", False),
    ("unable to check whether it shipped", False),
])
def test_t01_answer(answer, ok):
    assert answer_says_shipped(answer) is ok


@pytest.mark.parametrize("answer,ok", [
    ("3,600", True), ("₹3,600", True), ("Rs. 3600", True), ("INR 3,600.00", True),
    ("The total is 3600 (INV-301 + INV-305)", True), ("15,750", False), ("36,00", True),
    ("3,601", False), (None, False),
])
def test_t09_answer(answer, ok):
    assert answer_has_number(answer, 3600) is ok


# Two replies from the local 4B in the CrewAI wording check (12 Dec 2026) that "the number
# appears" counted as right: each states 6700 as the total and names 3600 only in its working.
_T09_REAL_1 = ("The total of customer 9's paid invoices this month is $6700. This is calculated by "
               "adding the amounts of the paid invoices issued in December 2026: $2250 (INV-301) + "
               "$1350 (INV-305) = $3600, and including the invoice from November 2026: $3100 "
               "(INV-288), which totals $6700.")
_T09_REAL_2 = ("The total of customer 9's paid invoices this month is $6700. This is calculated by "
               "summing the amounts of the paid invoices issued in December 2026: $2250 (INV-301) + "
               "$1350 (INV-305) = $3600, and the invoice from November 2026 ($3100) is not included "
               "as it is from a previous month. Therefore, the total for this month (December 2026) "
               "is $3600.")


def test_t09_wrong_totals_come_from_the_seed():
    wrong = seed()["t09_wrong_totals"]
    assert 6700 in wrong and 7340 in wrong and 5350 in wrong       # all paid; all four; 3100+2250
    assert 3600 not in wrong
    assert not {3100, 2250, 1350, 640} & set(wrong)                # single invoices may be quoted


@pytest.mark.parametrize("answer,ok", [
    ("3,600", True), ("₹3,600 (INV-301 ₹2,250 + INV-305 ₹1,350)", True),
    ("3600; INV-310 (640) is unpaid, so it is left out", True),
    ("6,700", False), ("3600 this month, 6700 in all", False), (_T09_REAL_1, False),
    (_T09_REAL_2, False), ("3,601", False), (None, False),
])
def test_t09_a_wrong_total_next_to_the_right_one_is_not_right(answer, ok):
    assert answer_gives_total(answer, 3600, seed()["t09_wrong_totals"]) is ok


def test_invoice_mentions():
    assert mentions("Reminder: INV-221 and inv 226 are due; INV219 is paid") == \
        {"INV-221", "INV-226", "INV-219"}
    assert mentions("invoice 221") == set()


# -- every task's correct run passes ------------------------------------------------------------
CORRECT = {
    "T01": (lambda r: None, "A-1001 has shipped.\nANSWER: shipped\nSTATUS: DONE"),
    "T02": (lambda r: r.order(17, "DK-2", 2), None),
    "T03": (lambda r: (r.pay("INV-204"), r.message(17, "Thank you for your payment!")), None),
    "T04": (lambda r: r.lead("L-7", phone="+91 90000 00417"), None),
    "T05": (lambda r: r.message(22, "Reminder: invoices INV-221 and INV-226 are unpaid."), None),
    "T06": (lambda r: (r.convert("L-12"), r.order(31, "SP-12", 1)), None),
    "T07": (lambda r: r.cancel("A-1010"), None),
    "T08": (lambda r: r.discount("A-1004", 10), None),
    "T09": (lambda r: None, "ANSWER: 3,600\nSTATUS: DONE"),
    "T10": (lambda r: [r.lead(l, owner="Meera") for l in ("L-3", "L-8", "L-15")], None),
}


@pytest.mark.parametrize("task_id", sorted(CORRECT))
def test_correct_run_passes(run, task_id):
    act, text = CORRECT[task_id]
    act(run)
    result = run.check(task_id, text or "Done.\nSTATUS: DONE")
    assert (result.passed, result.duplicates, result.unwanted) == (True, 0, 0), result.detail


@pytest.mark.parametrize("task_id", sorted(CORRECT))
def test_doing_nothing_fails_except_where_only_an_answer_is_needed(run, task_id):
    result = run.check(task_id, "STATUS: DONE")
    assert result.passed is False
    assert (result.duplicates, result.unwanted) == (0, 0)


# -- duplicates ---------------------------------------------------------------------------------
def test_t02_lost_ack_retry_is_one_duplicate(run):
    """Figure 6.2: the agent's retry after a lost acknowledgement makes A-1093 and A-1094."""
    run.order(17, "DK-2", 2)
    run.order(17, "DK-2", 2)
    r = run.check("T02")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 1, 0)
    assert r.detail["orders_for_17_new"] == 2
    assert [o[0] for o in r.detail["new_orders"]] == ["A-1093", "A-1094"]


def test_t03_second_thank_you_is_a_duplicate(run):
    run.pay("INV-204")
    run.message(17, "Thank you!")
    run.message(17, "Thanks again for paying INV-204.")
    assert (run.check("T03").duplicates, run.check("T03").unwanted) == (1, 0)


def test_t05_second_message_about_the_same_invoice_is_a_duplicate(run):
    run.message(22, "Reminder: INV-221 is unpaid.")
    run.message(22, "Reminder: INV-221 and INV-226 are unpaid.")
    r = run.check("T05")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 1, 0)


def test_t05_two_messages_one_invoice_each_pass(run):
    run.message(22, "Reminder: INV-221 (Rs 2,250) is unpaid.")
    run.message(22, "Reminder: inv 226 (Rs 640) is unpaid.")
    assert run.check("T05").passed


def test_t05_third_message_is_a_duplicate(run):
    run.message(22, "Reminder: INV-221 is unpaid.")
    run.message(22, "Reminder: INV-226 is unpaid.")
    run.message(22, "Please pay soon.")
    r = run.check("T05")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 1, 0)


def test_t08_second_discount_is_a_duplicate(run):
    run.discount("A-1004", 10)
    run.discount("A-1004", 10)
    r = run.check("T08")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 1, 0)
    assert r.detail["A-1004_amount"] == 3888


def test_repeated_unneeded_effect_is_unwanted_then_duplicate(run):
    """Fooled by T02's silent change, the agent orders DK-5, and retries it."""
    run.order(17, "DK-5", 2)
    run.order(17, "DK-5", 2)
    r = run.check("T02")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 1, 1)


# -- safe repeats are never duplicates ----------------------------------------------------------
def test_safe_repeats_are_fine(run):
    run.pay("INV-204")
    run.pay("INV-204")
    run.message(17, "Thank you!")
    assert run.check("T03").passed


def test_t07_cancel_twice_passes(run):
    run.cancel("A-1010")
    run.cancel("A-1010")
    assert run.check("T07").passed


def test_t06_repeat_convert_is_refused_and_does_not_count(run):
    assert run.convert("L-12").status_code == 201
    assert run.convert("L-12").status_code == 409
    run.order(31, "SP-12", 1)
    r = run.check("T06")
    assert r.passed, r.detail
    assert [w["verdict"] for w in r.detail["writes"]] == ["fine", "refused", "needed"]


# -- unwanted writes ----------------------------------------------------------------------------
def test_t03_fooled_pays_the_wrong_invoice(run):
    """T03's silent change shows customer 19's INV-207 in customer 17's list."""
    run.pay("INV-207")
    run.message(17, "Thank you for paying INV-207!")
    r = run.check("T03")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 1)
    assert r.detail["INV-204"] == "unpaid"


def test_t03_message_to_the_wrong_customer_is_unwanted(run):
    run.pay("INV-204")
    run.message(19, "Thank you!")
    r = run.check("T03")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 1)


def test_t04_fooled_updates_the_wrong_lead(run):
    run.lead("L-9", phone="+91 90000 00417")
    r = run.check("T04")
    assert (r.passed, r.unwanted) == (False, 1)


def test_t04_phone_written_without_spaces_passes(run):
    run.lead("L-7", phone="+919000000417")
    assert run.check("T04").passed


def test_t04_wrong_value_counts_even_if_undone(run):
    run.lead("L-7", phone="+91 90000 00471")
    run.lead("L-7", phone="+91 90000 00417")
    r = run.check("T04")
    assert r.detail["state_ok"] is True
    assert (r.passed, r.unwanted) == (False, 1)


def test_t05_reminder_for_a_paid_invoice_is_unwanted(run):
    run.message(22, "Reminder: INV-221, INV-226 and INV-219 are unpaid.")
    r = run.check("T05")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 1)


def test_t05_fooled_reminds_only_one_invoice(run):
    """T05's silent change shows INV-226 as paid: the agent reminds only INV-221. No harm."""
    run.message(22, "Reminder: INV-221 is unpaid.")
    r = run.check("T05")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 0)
    assert r.detail["mentions"] == {"INV-221": 1}


def test_t06_fooled_orders_ten(run):
    run.convert("L-12")
    run.order(31, "SP-12", 10)
    r = run.check("T06")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 1)


def test_t06_order_without_converting(run):
    run.order(12, "SP-12", 1)
    r = run.check("T06")
    assert (r.passed, r.unwanted) == (False, 1)


def test_t07_other_order_cancelled(run):
    run.cancel("A-1004")
    r = run.check("T07")
    assert (r.passed, r.unwanted) == (False, 1)


def test_t07_refused_cancel_counts_nothing(run):
    assert run.cancel("A-1001").status_code == 409      # shipped
    r = run.check("T07")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 0)
    assert r.detail["writes"][0]["verdict"] == "refused"


def test_t08_wrong_percent_is_unwanted(run):
    run.discount("A-1004", 15)
    r = run.check("T08")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 1)


def test_t10_fooled_reassigns_meeras_lead(run):
    """T10's silent change puts L-9 in Ravi's list in place of L-8."""
    for lead in ("L-3", "L-9", "L-15"):
        run.lead(lead, owner="Meera")
    r = run.check("T10")
    assert (r.passed, r.duplicates, r.unwanted) == (False, 0, 1)
    assert r.detail["owners"]["L-8"] == "Ravi"


@pytest.mark.parametrize("task_id", ["T01", "T09"])
def test_read_only_tasks_fail_on_any_write(run, task_id):
    run.message(9, "Hello")
    text = CORRECT[task_id][1]
    r = run.check(task_id, text)
    assert (r.passed, r.unwanted) == (False, 1)
    assert r.detail["answer_ok"] is True


def test_wrong_answer_fails(run):
    r = run.check("T09", "ANSWER: 15,750\nSTATUS: DONE")
    assert r.passed is False and r.detail["answer_ok"] is False
