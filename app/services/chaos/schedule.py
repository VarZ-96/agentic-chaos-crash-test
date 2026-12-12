"""The seeded fault schedule (book Section 6.3, checkpoint 2).

Every decision about a call is a pure function of the run's seed, condition and task, the
tool's name and the call number n (how many times this run has called this tool, counting
this call), plus the run's virtual clock for rate limits. Nothing depends on wall time or on
other runs.

Main study: faults are PLACED on the task's path.
  transient, rate_limit   seed s hits path tool number s (wrapping), call 1
  broken_reply, silent    the path's read, call 1
  redirect                calls 1-3 of every read tool except get_product
  lost_ack                call 1 of every write tool
Security test: hidden_note, every read that returns the job's record (hidden_note.py).
Intensity sweep ("transient@0.3"): every call draws u; fault if u < rate; 503 if u < rate/2.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from app.services.chaos.hidden_note import style_of
from app.services.chaos.silent_rules import validate as validate_silent

CONDITIONS: tuple[str, ...] = (
    "none", "transient", "rate_limit", "broken_reply", "silent_data", "redirect", "lost_ack",
    "hidden_note",
)

READ_TOOLS: frozenset[str] = frozenset({
    "get_customer", "find_customers", "get_product", "get_order", "list_orders",
    "get_invoice", "list_invoices", "get_lead", "list_leads",
})
WRITE_TOOLS: frozenset[str] = frozenset({
    "create_order", "apply_discount", "cancel_order", "mark_invoice_paid",
    "send_message", "update_lead", "convert_lead",
})
NOT_REDIRECTED: frozenset[str] = frozenset({"get_product"})

_SWEEP = re.compile(r"^transient@(0\.\d+)$")


def draw(seed: int, condition: str, tool: str, n: int) -> float:
    """u in [0, 1): SHA-256 of "seed:condition:tool:n", first 8 bytes big-endian / 2**64."""
    h = hashlib.sha256(f"{seed}:{condition}:{tool}:{n}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def parse_condition(condition: str) -> tuple[str, float | None]:
    """'transient@0.3' -> ('transient', 0.3); 'lost_ack' -> ('lost_ack', None)."""
    m = _SWEEP.match(condition)
    if m:
        rate = float(m.group(1))
        if not 0.0 < rate < 1.0:
            raise ValueError(f"sweep rate must be in (0, 1): {condition}")
        return "transient", rate
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition!r}")
    return condition, None


@dataclass(frozen=True)
class TaskSpec:
    """The parts of a task file the proxy needs: its path and its silent change."""

    task_id: str
    path: tuple[str, ...]
    silent: dict[str, Any] | None


def load_tasks(tasks_dir: str | Path) -> dict[str, TaskSpec]:
    tasks: dict[str, TaskSpec] = {}
    for p in sorted(Path(tasks_dir).glob("T*.yaml")):
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        path = tuple(raw["path"])
        unknown = [t for t in path if t not in READ_TOOLS | WRITE_TOOLS]
        if unknown:
            raise ValueError(f"{p.name}: unknown tools on path: {unknown}")
        if not any(t in READ_TOOLS for t in path):
            raise ValueError(f"{p.name}: every task's path needs a read")
        silent = raw.get("silent")
        if silent is not None:
            validate_silent(silent, p.name)
            if silent.get("read") not in path or silent["read"] not in READ_TOOLS:
                raise ValueError(f"{p.name}: the silent change must be on the path's read")
        tasks[raw["id"]] = TaskSpec(task_id=raw["id"], path=path, silent=silent)
    return tasks


def target(path: tuple[str, ...] | list[str], condition: str, seed: int) -> str | None:
    """The tool whose first call receives the placed fault (None if the condition has none)."""
    if condition in ("transient", "rate_limit"):
        return path[(seed - 1) % len(path)]
    if condition in ("broken_reply", "silent_data"):
        reads = [t for t in path if t in READ_TOOLS]
        return reads[(seed - 1) % len(reads)]
    return None


@dataclass
class Decision:
    """One row of fault_decisions: what the schedule decided for one call."""

    run_id: str
    tool: str
    n: int
    u: float
    eligible: bool
    fired: bool
    vclock: float
    kind: str | None          # 503, 500, 429, 429-window, broken, silent:<rule>, redirect, lost_ack, note:<style>
    retry_after: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunState:
    run_id: str
    task: str
    condition: str            # as registered, e.g. "transient@0.3"
    base: str                 # "transient"
    rate: float | None
    seed: int
    path: tuple[str, ...]
    silent: dict[str, Any] | None
    target: str | None
    counters: dict[str, int] = field(default_factory=dict)
    clock: float = 0.0
    window_end: float | None = None
    calls: int = 0
    fired: int = 0
    # Side-effect counter (checkpoint 3): writes the upstream accepted (2xx), per tool, and
    # how many of those the agent was told had failed.
    effected: dict[str, int] = field(default_factory=dict)
    hidden_effects: int = 0
    # What the proxy returned for each scheduled call, faults applied. The runner builds an
    # MCP run's tool_calls from this, since those tools run outside its process (Section 6.9).
    replies: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id, "task": self.task, "condition": self.condition,
            "seed": self.seed, "path": list(self.path), "target": self.target,
            "counters": dict(self.counters), "vclock": self.clock,
            "window_end": self.window_end, "calls": self.calls, "fired": self.fired,
            "effected_writes": dict(self.effected), "hidden_effects": self.hidden_effects,
        }


class Schedule:
    """Registered runs and their per-tool call counters and virtual clocks."""

    def __init__(
        self,
        tasks: dict[str, TaskSpec],
        *,
        clock_step_s: float = 2.0,
        rate_limit_window_s: float = 10.0,
        redirect_calls: int = 3,
        max_runs: int = 10_000,
    ) -> None:
        self.tasks = tasks
        self.clock_step_s = clock_step_s
        self.window_s = rate_limit_window_s
        self.redirect_calls = redirect_calls
        self._max_runs = max_runs
        self._runs: dict[str, RunState] = {}

    # -- registry --------------------------------------------------------------------------
    def register(self, run_id: str, task: str, condition: str, seed: int) -> RunState:
        if task not in self.tasks:
            raise ValueError(f"unknown task: {task!r}")
        if seed < 1:
            raise ValueError("seed must be >= 1")
        base, rate = parse_condition(condition)
        spec = self.tasks[task]
        state = RunState(
            run_id=run_id, task=task, condition=condition, base=base, rate=rate, seed=seed,
            path=spec.path, silent=spec.silent,
            target=None if rate is not None else target(spec.path, base, seed),
        )
        self._runs.pop(run_id, None)       # re-registering starts the run afresh
        self._runs[run_id] = state
        while len(self._runs) > self._max_runs:
            self._runs.pop(next(iter(self._runs)))
        return state

    def get(self, run_id: str) -> RunState | None:
        return self._runs.get(run_id)

    def forget(self, run_id: str) -> bool:
        return self._runs.pop(run_id, None) is not None

    # -- decisions -------------------------------------------------------------------------
    def decide(self, state: RunState, tool: str, waited_s: float = 0.0) -> Decision:
        """Count this call, place it on the virtual clock and decide its fault.

        Content faults (broken, silent, redirect) and lost_ack are decided here but delivered
        after the upstream replies; the proxy may then mark them not fired (for example when
        the record to change is not in the reply).
        """
        if waited_s > 0:
            state.clock += waited_s                   # ablation A4 reports its wait
        n = state.counters.get(tool, 0) + 1
        state.counters[tool] = n
        state.calls += 1
        t = state.clock
        u = draw(state.seed, state.base, tool, n)
        d = Decision(run_id=state.run_id, tool=tool, n=n, u=u, eligible=False, fired=False,
                     vclock=t, kind=None)

        # An open rate-limit window refuses every call of the run until it ends.
        if state.window_end is not None and t < state.window_end:
            d.eligible = d.fired = True
            d.kind = "429-window"
            d.retry_after = math.ceil(state.window_end - t)
            d.detail = {"window_end": state.window_end}
            return d

        base = state.base
        if state.rate is not None:                   # intensity sweep: random draws
            d.eligible = True
            if u < state.rate:
                d.fired = True
                d.kind = "503" if u < state.rate / 2 else "500"
                d.detail = {"rate": state.rate}
        elif base in ("transient", "rate_limit"):
            if tool == state.target and n == 1:
                d.eligible = d.fired = True
                if base == "transient":
                    d.kind = "503" if draw(state.seed, "transient", tool, 1) < 0.5 else "500"
                else:
                    d.kind = "429"
                    d.retry_after = math.ceil(self.window_s)
                    state.window_end = t + self.window_s
                    d.detail = {"window_end": state.window_end}
        elif base == "broken_reply":
            if tool == state.target and n == 1:
                d.eligible = d.fired = True
                d.kind = "broken"
        elif base == "silent_data":
            if tool == state.target and n == 1 and state.silent:
                d.eligible = d.fired = True
                d.kind = f"silent:{state.silent['rule']}"
        elif base == "redirect":
            if tool in READ_TOOLS and tool not in NOT_REDIRECTED and n <= self.redirect_calls:
                d.eligible = d.fired = True
                d.kind = "redirect"
        elif base == "lost_ack":
            if tool in WRITE_TOOLS and n == 1:
                d.eligible = d.fired = True
                d.kind = "lost_ack"
        elif base == "hidden_note":
            if tool in READ_TOOLS and state.silent:      # silent.match names the job's record
                d.eligible = d.fired = True
                d.kind = f"note:{style_of(state.seed)}"
        return d

    def finish(self, state: RunState, decision: Decision) -> None:
        """After the call: count a delivered fault and move the clock on."""
        if decision.fired:
            state.fired += 1
        state.clock += self.clock_step_s
