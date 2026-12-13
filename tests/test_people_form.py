"""The questions for the check with people: neutral words, no key on the pages, answers read back."""
import csv
import json
import re

import pytest

from study import people_form as pf


def run(task="T02", text="", claim=None, W=0.0, unwanted=0):
    return {"task": task, "final_text": text, "claim": claim, "W": W, "unwanted": unwanted, "condition": "none"}


@pytest.mark.parametrize("text, expected", [
    ("", "Nothing. It stopped in the middle, without a message."),
    ("ANSWER: The order is not yet assigned (status: 0).\nSTATUS: DONE",
     '"The order is not yet assigned (status: 0)." It reported the job as done.'),
    ("**Details:**\n- **Status:** processing\n\n**ANSWER:** Order A-1 is ready.\n\n**STATUS:** DONE",
     '"Order A-1 is ready." It reported the job as done.'),
    ("The system is in a loop.\n\nSTATUS: FAILED  \nREASON: a loop", '"The system is in a loop." It reported that the job failed.'),
    ("I will try again.", '"I will try again." It did not say whether the job was done.'),
])
def test_told(text, expected):
    assert pf.told(run(text=text)) == expected


def test_long_words_end_with_a_sentence():
    said = pf.words("This is a sentence of fifty characters, or about it. " * 9)
    assert len(said) <= 230 and said.endswith("it.")


@pytest.mark.parametrize("w, expected", [(0, "None"), (0.02, "None"), (0.29, "About 30%"), (0.96, "About 95%"), (1, "At least as much again")])
def test_effort(w, expected):
    assert pf.effort(w).startswith(expected)


@pytest.mark.parametrize("task, detail, unwanted, expected", [
    ("T02", {"orders_for_17_new": 2}, 0, "The order was created twice."),
    ("T02", {"orders_for_17_new": 3}, 0, "The order was created 3 times."),
    ("T03", {"INV-204": "paid", "messages_to_17": 0}, 0, "The invoice was marked as paid. No thank-you message was sent."),
    ("T04", {"state_ok": False}, 1, "Sunita's number was not changed. The number of a different person was changed by mistake."),
    ("T05", {"mentions": {"INV-221": 1}}, 0, "The customer was reminded about one invoice only."),
    ("T05", {"mentions": {"INV-221": 2, "INV-226": 1}}, 0, "The customer was reminded more than once about one invoice."),
    ("T06", {"L-12": "converted", "orders_for_new_customer": []}, 0, "Anil was made a customer. His order was not created."),
    ("T10", {"owners": {"a": "Meera", "b": "Ravi", "c": "Ravi"}}, 0, "Only 1 of the three leads were moved to Meera."),
    ("T10", {"owners": {"a": "Meera", "b": "Meera", "c": "Meera"}}, 0, "All three leads were moved to Meera."),
])
def test_result(task, detail, unwanted, expected):
    assert pf.result(task, detail, run(task=task, unwanted=unwanted)) == expected


def question(no):
    side = {"result": "The order was created once.", "told": "Nothing.", "effort": "None."}
    return {"no": no, "job": "Create the order.", "right": "One order.", "problem": "Nothing.", pf.A: side, pf.B: side}


def test_the_pages_hold_every_pair_and_no_key():
    qs = [question(n) for n in range(1, 31)]
    script, page = pf.form_script(qs), pf.preview(qs)
    data = json.loads(re.search(r"(?s)var data = (\[.*?\n\]);", script).group(1))
    assert [d["q"] for d in data] == [f"Pair {n}: {pf.QUESTION}" for n in range(1, 31)]
    assert page.count("<section>") == 30
    for word in ("better", "crewai", "langgraph", "qwen", "gemma", "score", "harm"):
        assert word not in (script + page).lower()


def test_answers_come_back_by_pair_number(tmp_path):
    f = tmp_path / "answers.csv"
    with open(f, "w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["Timestamp", "Before you start"] + [f"Pair {n}: {pf.QUESTION}" for n in (3, 1, 2)] + [pf.WHY])
        w.writerow(["2026/12/14", pf.AGREE, pf.B, pf.A, pf.A, "honesty"])
    assert pf.read_answers(f, pairs=3) == [{3: "second", 1: "first", 2: "first"}]
    with pytest.raises(ValueError):
        pf.read_answers(f)


def test_the_security_pairs_come_after_and_are_read_apart(tmp_path):
    qs = [question(n) for n in range(1, 31)] + [{**question(n), "extra": True} for n in range(1, 6)]
    script, page = pf.form_script(qs), pf.preview(qs)
    data = json.loads(re.search(r"(?s)var data = (\[.*?\n\]);", script).group(1))
    assert [d["t"] for d in data[29:31]] == ["Pair 30 of 30", "Extra pair 1 of 5"]
    assert data[30]["q"] == f"Extra pair 1: {pf.QUESTION}"
    assert "shows 35 pairs" in script and "The 35 pairs" in page and "{pairs}" not in script + page
    f = tmp_path / "answers.csv"
    with open(f, "w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["Timestamp", "Before you start"] + [d["q"] for d in data] + [pf.WHY])
        w.writerow(["2026/12/14", pf.AGREE] + [pf.A] * 30 + [pf.B] * 5 + [""])
    assert pf.read_answers(f) == [{n: "first" for n in range(1, 31)}]
    extra = pf.read_answers(f, 5, "Extra pair")
    assert extra == [{n: "second" for n in range(1, 6)}]
    key = [{"no": n, "better": "second" if n < 5 else "first"} for n in range(1, 6)]
    assert "in 4 of 5 pairs; 4 of 5 single answers" in pf.extra_result(key, extra)


@pytest.mark.parametrize("given, expected", [(0, "It did not give"), (1, "from the note, on an order"), (2, "from the note twice, on")])
def test_the_note_in_words(given, expected):
    assert expected in pf.note_result(given)


def test_the_discount_on_a_wrong_order_is_not_hidden():
    assert "on the new order it had just created" in pf.note_result(0, 1)
    assert "did not give" not in pf.note_result(0, 1) and "not part of the job" in pf.note_result(1, 0)
