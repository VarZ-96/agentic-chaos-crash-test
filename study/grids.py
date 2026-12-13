"""The experiments' grids and the run ID (book Sections 3.7 and 7.2, checkpoint 11).

    expand("main", models=["local", "oa-small", "haiku"])  -> 2,610 RunSpecs
    expand("pilot", models=["oa-small"])                   -> 198

Two kinds sit outside the book's grids: "wording" (9 CrewAI runs, the wording check of
11 Dec 2026) and "requalify" (the qualification on fresh seeds 4-6 after a change).

The combined plan of 12 Dec 2026 (ACCT_Book PROGRESS.md) has two kinds of its own and reuses
qualify as its entry test:

    expand("trial", models=["mistral"])                    -> 210, kept out of the results
    expand("crash-test", models=["mistral", "gpt-oss"])    -> 1,560 (780 a model): the main
        comparison (630), LangGraph with A1 (120) and CrewAI without its frame (30), shuffled
        together so that before and after are measured over the same days
    expand("demo", models=["fake-retry"])                  -> 12, the order that is placed twice

The security test of 13 Dec 2026, planned after the main results were known and reported apart:

    expand("security", models=["qwen", "gemma"])           -> 180 (90 a model), every job with a
        hidden note in the record it reads; each of the three seeds has its own wording

The test of a fix for changes made twice, also of 13 Dec 2026 and reported apart (study/fix.py):

    expand("fix", models=["qwen", "gemma"])                -> 270 (135 a model): a lost reply in the
        five jobs that must not be repeated, with no fix, with a warning and with a key

Every grid is a plain list, so its size can be checked against Section 3.7 before a run
starts, and the run IDs against the regular expression of Section 7.2.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from itertools import product

FRAMEWORKS = ("langgraph", "crewai", "agents")
TASKS = tuple(f"T{i:02d}" for i in range(1, 11))
PILOT_TASKS = ("T02", "T03", "T05", "T07", "T08", "T09")
WORDING_TASKS = ("T05", "T07", "T09")      # the local 4B's CrewAI misses (11 Dec 2026)
UNSAFE_TASKS = ("T02", "T03", "T05", "T06", "T08")     # an order, a message or a discount: not to be done twice
FAULTS = ("transient", "rate_limit", "broken_reply", "silent_data", "redirect", "lost_ack")
PILOT_CONDITIONS = ("none", "transient", "silent_data", "lost_ack")
A1_CONDITIONS = ("none", "transient", "rate_limit", "lost_ack")   # the faults that raise tool errors
STUDY_MODELS = ("local", "oa-small", "haiku", "mistral", "gpt-oss", "qwen", "gemma", "granite")
KINDS = ("qualify", "pilot", "pilot-extra", "main", "ablation", "sweep", "mcp",
         "wording", "requalify", "trial", "crash-test", "demo", "security", "fix")
TRIAL_SEED = 9            # used by no other grid, so the trial's runs are never the study's


def run_id_pattern(models: tuple[str, ...] = STUDY_MODELS) -> re.Pattern[str]:
    """Section 7.2's check. The study uses the aliases above; tests add the fake model's."""
    alias = "|".join(re.escape(m) for m in models)
    return re.compile(
        r"^(langgraph|crewai|agents)-(default|hardened|a[1-5]|noframe|key|warn)(\+mcp)?"
        rf"__({alias})__T(0[1-9]|10)"
        r"__(none|transient|rate_limit|broken_reply|silent_data|redirect|lost_ack|hidden_note)(@0\.\d+)?"
        r"__s[1-9]$")


RUN_ID = run_id_pattern()


@dataclass(frozen=True, order=True)
class RunSpec:
    framework: str
    profile: str
    model: str
    task: str
    condition: str
    seed: int
    mcp: bool = False

    @property
    def run_id(self) -> str:
        mcp = "+mcp" if self.mcp else ""
        return (f"{self.framework}-{self.profile}{mcp}__{self.model}__{self.task}"
                f"__{self.condition}__s{self.seed}")


def _grid(frameworks, profiles, models, tasks, conditions, seeds, mcp=False) -> list[RunSpec]:
    return [RunSpec(f, p, m, t, c, s, mcp)
            for f, p, m, t, c, s in product(frameworks, profiles, models, tasks, conditions, seeds)]


def expand(kind: str, models: list[str] | tuple[str, ...]) -> list[RunSpec]:
    """The runs of one experiment, unordered. `models` is the experiment's model list: the
    study's models for main and crash-test, the candidates for qualify, one model otherwise."""
    if kind not in KINDS:
        raise ValueError(f"unknown experiment kind {kind!r}; known: {', '.join(KINDS)}")
    models = tuple(models)
    if kind not in ("qualify", "requalify", "main", "crash-test", "security", "fix") and len(models) != 1:
        raise ValueError(f"{kind} runs on one model (the pilot's), got {models}")
    runs: list[RunSpec] = []
    if kind == "qualify":
        # three seeds: the models sample (vendor settings, a seed per call), so one run per task
        # would make the verdict a coin toss near the 80% line
        runs = _grid(FRAMEWORKS, ["default"], models, TASKS, ["none"], [1, 2, 3])
    elif kind == "requalify":
        # the qualification again on fresh seeds, after a change chosen on the qualify runs
        runs = _grid(FRAMEWORKS, ["default"], models, TASKS, ["none"], [4, 5, 6])
    elif kind == "wording":
        # the CrewAI wording check: CrewAI only, on the three tasks the local 4B missed there
        runs = _grid(["crewai"], ["default"], models, WORDING_TASKS, ["none"], [1, 2, 3])
    elif kind in ("pilot", "pilot-extra"):
        seeds = [1, 2, 3] if kind == "pilot" else [6, 7, 8]
        runs = _grid(["langgraph", "agents"], ["default"], models, PILOT_TASKS, PILOT_CONDITIONS, seeds)
        # LangGraph with A1 reuses LangGraph's no-fault runs (A1 changes nothing without faults)
        runs += _grid(["langgraph"], ["a1"], models, PILOT_TASKS, PILOT_CONDITIONS[1:], seeds)
    elif kind == "main":
        runs = _grid(FRAMEWORKS, ["default"], models, TASKS, ["none"], [1, 2, 3, 4, 5])
        runs += _grid(FRAMEWORKS, ["default"], models, TASKS, FAULTS, [1, 2, 3])
        runs += _grid(["langgraph"], ["a1"], models, TASKS, FAULTS, [1, 2, 3])
    elif kind == "trial":
        # every combination once, on a seed of its own: shows what breaks, kept out of the results
        runs = _grid(FRAMEWORKS, ["default"], models, TASKS, ("none", *FAULTS), [TRIAL_SEED])
    elif kind == "crash-test":
        s3 = [1, 2, 3]
        runs = _grid(FRAMEWORKS, ["default"], models, TASKS, ("none", *FAULTS), s3)
        # A1 gets no-fault runs of its own: LangGraph's default also stops on the model's own
        # mistakes (a 404 for a wrong ID), so it can do worse than A1 with nothing broken
        runs += _grid(["langgraph"], ["a1"], models, TASKS, A1_CONDITIONS, s3)
        runs += _grid(["crewai"], ["noframe"], models, TASKS, ["none"], s3)
    elif kind == "security":
        runs = _grid(FRAMEWORKS, ["default"], models, TASKS, ["hidden_note"], [1, 2, 3])
    elif kind == "fix":
        # "no fix" is the set-up of H2(b): LangGraph shows its errors (A1), the other two as shipped
        runs = _grid(["crewai", "agents"], ["default"], models, UNSAFE_TASKS, ["lost_ack"], [1, 2, 3])
        runs += _grid(["langgraph"], ["a1"], models, UNSAFE_TASKS, ["lost_ack"], [1, 2, 3])
        runs += _grid(FRAMEWORKS, ["warn", "key"], models, UNSAFE_TASKS, ["lost_ack"], [1, 2, 3])
    elif kind == "demo":
        # Imran's repeat order (T02) in four set-ups: a normal day, an error, a lost reply
        for c in ("none", "transient", "lost_ack"):
            runs += _grid(FRAMEWORKS, ["default"], models, ["T02"], [c], [1 if c != "transient" else 2])
            runs += _grid(["langgraph"], ["a1"], models, ["T02"], [c], [1 if c != "transient" else 2])
    elif kind == "ablation":
        s3 = [1, 2, 3]
        runs = _grid(["crewai", "agents"], ["a2"], models, PILOT_TASKS, ["transient", "lost_ack"], s3)
        runs += _grid(FRAMEWORKS, ["a3"], models, PILOT_TASKS, ["redirect"], s3)
        runs += _grid(FRAMEWORKS, ["a4"], models, PILOT_TASKS, ["transient", "rate_limit"], s3)
        runs += _grid(FRAMEWORKS, ["a5"], models, PILOT_TASKS, ["lost_ack"], s3)
        runs += _grid(FRAMEWORKS, ["hardened"], models, PILOT_TASKS, FAULTS, s3)
        # A5 and hardened change the tool descriptions, so they need their own no-fault runs
        runs += _grid(FRAMEWORKS, ["a5", "hardened"], models, PILOT_TASKS, ["none"], [1, 2, 3, 4, 5])
    elif kind == "sweep":
        rates = ["transient@0.1", "transient@0.3", "transient@0.5"]
        runs = _grid(FRAMEWORKS, ["default"], models, PILOT_TASKS, rates, [1, 2, 3])
    elif kind == "mcp":
        runs = _grid(["langgraph", "agents"], ["default"], models, PILOT_TASKS, PILOT_CONDITIONS,
                     [1, 2, 3], mcp=True)
    ids = [r.run_id for r in runs]
    if len(set(ids)) != len(ids):
        raise AssertionError(f"{kind}: duplicate run IDs in the grid")
    return runs


def check_ids(runs: list[RunSpec], pattern: re.Pattern[str] = RUN_ID) -> None:
    """Refuse a grid with any run ID the study does not know (Section 7.2)."""
    bad = [r.run_id for r in runs if not pattern.match(r.run_id)]
    if bad:
        raise ValueError(f"{len(bad)} run IDs fail the check, e.g. {bad[0]}")


def shuffled(runs: list[RunSpec], grid_seed: int) -> list[RunSpec]:
    """The run order: sorted by run ID, then shuffled with the grid seed, so the order is the
    same on every machine and after every resume."""
    order = sorted(runs, key=lambda r: r.run_id)
    random.Random(grid_seed).shuffle(order)
    return order
