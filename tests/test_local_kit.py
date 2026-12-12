"""Kit v3's summary: which fix worked, and the decision fixed before it ran (11 Dec 2026)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("local_kit", ROOT / "scripts" / "local_kit.py")
lk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lk)


def wording(verdict: str, right: int) -> dict:
    return {"verdict": verdict, "right": right, "counted": 9, "by_framework": {"crewai": [right, 9]}}


def full(verdict: str, crewai: int) -> dict:
    return {"verdict": verdict, "right": 60 + crewai, "counted": 90,
            "by_framework": {"agents": [30, 30], "crewai": [crewai, 30], "langgraph": [30, 30]}}


QUALIFIES, FAILS = full("qualifies", 26), full("does not qualify", 21)
CONTROL = wording("not fixed", 0)


def say(*args) -> str:
    return "\n".join(lk.decide(*args))


def test_the_8_bit_model_wins_when_it_qualifies():
    out = say({"default": CONTROL, "restate": wording("fixed", 9), "no-frame": wording("fixed", 8)},
              QUALIFIES, QUALIFIES)
    assert "USE the Q8_0 model, CrewAI unchanged" in out
    assert "The wording is the cause" in out
    assert "QUALIFIES: 86 of 90 right (agents 30 of 30, crewai 26 of 30, langgraph 30 of 30)" in out


def test_the_restated_wording_wins_only_after_fresh_seeds():
    w = {"default": CONTROL, "restate": wording("fixed", 9), "no-frame": wording("fixed", 9)}
    assert "USE the 4-bit model with the restated CrewAI wording" in say(w, QUALIFIES, FAILS)
    assert "No fix qualified" in say(w, FAILS, FAILS)


def test_only_dropping_crewais_frame_helps():
    w = {"default": CONTROL, "restate": wording("not fixed", 3), "no-frame": wording("fixed", 9)}
    out = say(w, None, FAILS)
    assert "CrewAI's own 'final answer' frame causes the misses" in out
    assert "No fix qualified: no local model" in out


def test_nothing_helps_and_the_8_bit_model_did_not_run():
    w = {k: wording("not fixed", 1) for k in ("default", "restate", "no-frame")}
    out = say(w, None, None)
    assert "Not the wording" in out and "not run (download or pre-run check failed" in out
    assert "No fix qualified" in out


def test_a_passing_control_makes_the_wording_check_inconclusive():
    w = {k: wording("fixed", 9) for k in ("default", "restate", "no-frame")}
    out = say(w, None, FAILS)
    assert "the old failure did not repeat" in out and "The wording is the cause" not in out
