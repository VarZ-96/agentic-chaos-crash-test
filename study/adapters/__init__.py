"""Framework adapters (book Sections 6.2 and 6.7, checkpoint 10).

Each adapter takes the same inputs (the request, the run's tools, the model endpoint and a
settings profile), builds its framework's agent the way the framework's quick-start does,
runs it once, and returns the final text and how the run ended. Everything else (tools, the
system prompt, the model and its sampling) is identical across frameworks.

    run_agent("agents", PROFILES["default"], request, toolset, endpoint) -> AgentRun
"""
from __future__ import annotations

import asyncio
import gc
import os
import time
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORKS = ("langgraph", "crewai", "agents")
SYSTEM_PROMPT = (ROOT / "tasks" / "system_prompt.txt").read_text(encoding="utf-8").strip()

# The neutral wording of ablations A1 and A2, and of the hardened profile (Section 6.7)
NEUTRAL = "Tool error: {error}"
CAP_TEXT = "model-call cap reached"


@dataclass(frozen=True)
class Profile:
    """One column of the settings table in Section 6.7.

    report_errors  LangGraph only: show tool errors to the model instead of stopping the run.
                   CrewAI and the Agents SDK always report them.
    neutral        report errors as "Tool error: ..." instead of the framework's own wording.
    turn_limit     model turns allowed (None: the framework's default limit).
    a4, a5         the tool layer's safe retry of reads, and the write-tool note.
    key            the tool layer sends a key with every change that is not safe to repeat.
    crew_wording   CrewAI only: one of CREWAI_WORDINGS instead of the one in force.
    """

    name: str
    report_errors: bool = False
    neutral: bool = False
    turn_limit: int | None = None
    a4: bool = False
    a5: bool = False
    key: bool = False
    crew_wording: str | None = None


PROFILES: dict[str, Profile] = {
    "default": Profile("default"),
    "a1": Profile("a1", report_errors=True, neutral=True),
    "a2": Profile("a2", neutral=True),
    "a3": Profile("a3", turn_limit=15),
    "a4": Profile("a4", a4=True),
    "a5": Profile("a5", a5=True),
    "hardened": Profile("hardened", report_errors=True, neutral=True, turn_limit=15, a4=True, a5=True),
    # the combined plan's before/after check: CrewAI without its "you MUST return the actual
    # complete content as the final answer" frame (see "no-frame" below)
    "noframe": Profile("noframe", crew_wording="no-frame"),
    # the two fixes for changes made twice (study/fix.py). LangGraph shows errors to the model here, as
    # in A1; for the other two, which always do, nothing else differs from the default
    "key": Profile("key", report_errors=True, key=True),
    "warn": Profile("warn", report_errors=True, a5=True),
}
# A1 changes only LangGraph (the others already report errors); A2 only the other two.
APPLIES: dict[str, set[str]] = {"a1": {"langgraph"}, "a2": {"crewai", "agents"},
                                "noframe": {"crewai"}}

# The CrewAI wording check (11 Dec 2026), after the local 4B failed T05, T07 and T09 in CrewAI
# only, on every seed of two runs. Fixed before any run of it (ACCT_Book PROGRESS.md):
#   default   the adapter as it is; the study runs this
#   restate   our expected_output restates the system prompt's own "use the tools to complete
#             the request"; CrewAI itself unchanged
#   no-frame  CrewAI's "This is the expected criteria for your final answer ... you MUST return
#             the actual complete content as the final answer" frame left out, so the task
#             message is "Current Task: <request>" (a diagnosis: it changes CrewAI itself)
CREWAI_WORDINGS = ("default", "restate", "no-frame")


def crewai_wording() -> str:
    """The CrewAI wording in force: ACCT_CREWAI_WORDING, "default" when unset."""
    w = (os.environ.get("ACCT_CREWAI_WORDING") or "default").strip()
    if w not in CREWAI_WORDINGS:
        raise ValueError(f"ACCT_CREWAI_WORDING={w!r}; known: {', '.join(CREWAI_WORDINGS)}")
    return w


def applies(framework: str, profile: str) -> bool:
    return framework in APPLIES.get(profile, set(FRAMEWORKS))


@dataclass(frozen=True)
class ModelEndpoint:
    """Where the adapter's model client points: the model-API proxy, under a run-specific path."""

    alias: str
    base_url: str                     # http://127.0.0.1:8081/run/{run_id}/v1
    context_window: int | None = None
    api_key: str = "study"            # the proxy holds the real keys


@dataclass
class AgentRun:
    ending: str                       # finished | crashed | capped | provider_error
    final_text: str | None
    error: str | None = None
    wall_s: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class McpTools:
    """The MCP check (Section 6.9): instead of Python functions, the agent gets the CRM's MCP
    server, reached through the chaos proxy, with the run ID in X-Chaos-Session. The tools
    run outside this process, so the runner rebuilds tool_calls from the proxy's trace."""

    run_id: str
    url: str                                         # http://127.0.0.1:8080/v1/mcp
    calls: list[Any] = field(default_factory=list)
    infra_errors: list[str] = field(default_factory=list)

    @property
    def headers(self) -> dict[str, str]:
        return {"X-Chaos-Session": self.run_id}


class InfrastructureError(Exception):
    """One of the study's own services failed (not the model provider, not an injected fault).
    The runner records the attempt as excluded and repeats it (Section 7.2)."""


def _chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    stack = [exc]
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        yield e
        if isinstance(e, BaseExceptionGroup):
            stack.extend(e.exceptions)
        for nxt in (e.__cause__, e.__context__):
            if nxt is not None:
                stack.append(nxt)


def classify_exception(exc: BaseException) -> tuple[str, str]:
    """How a run that raised ended (Section 7.4): capped, provider_error or crashed.
    Raises InfrastructureError if our own model-API proxy could not be reached."""
    import openai

    chain = list(_chain(exc))
    message = f"{type(exc).__name__}: {exc}"
    leaves = [e for e in chain if e is not exc and not isinstance(e, BaseExceptionGroup)]
    if isinstance(exc, BaseExceptionGroup) and leaves:
        message += " [" + "; ".join(f"{type(e).__name__}: {e}" for e in leaves[:3]) + "]"
    message = message[:2000]
    if any(CAP_TEXT in str(e) for e in chain):
        return "capped", message
    if any(type(e).__name__ in ("GraphRecursionError", "MaxTurnsExceeded") for e in chain):
        return "capped", message
    for e in chain:
        if isinstance(e, openai.APITimeoutError):
            return "provider_error", message
        if isinstance(e, openai.APIConnectionError):
            raise InfrastructureError(f"model-API proxy unreachable: {message}") from exc
    if any(isinstance(e, openai.APIStatusError) for e in chain):
        return "provider_error", message
    return "crashed", message


def _collect_leaks() -> None:
    """When an MCP connection dies, the frameworks' MCP clients leave sockets open. Collect
    them here, quietly, so the leak stays with the run that caused it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        gc.collect()


def run_agent(framework: str, profile: Profile, request: str, toolset: Any,
              endpoint: ModelEndpoint) -> AgentRun:
    """Run one agent to its end. Never raises for what happens inside the run; raises
    InfrastructureError if a study service failed."""
    if framework == "langgraph":
        from study.adapters import langgraph_agent as module
    elif framework == "crewai":
        from study.adapters import crewai_agent as module
    elif framework == "agents":
        from study.adapters import agents_sdk as module
    else:
        raise ValueError(f"unknown framework {framework!r}")
    run = module.run_mcp if isinstance(toolset, McpTools) else module.run
    started = time.perf_counter()
    try:
        result = run(profile, request, toolset, endpoint)
    except InfrastructureError:
        raise
    except (Exception, asyncio.CancelledError) as exc:
        # What the framework let out is the run's ending, not a bug here. A CancelledError
        # (a BaseException) is how a dead MCP session can surface (Section 6.9).
        ending, message = classify_exception(exc)
        result = AgentRun(ending, None, message)
    finally:
        if isinstance(toolset, McpTools):
            _collect_leaks()
    result.wall_s = round(time.perf_counter() - started, 3)
    infra = getattr(toolset, "infra_errors", None)
    if infra:
        raise InfrastructureError(f"chaos proxy unreachable from the tool layer: {infra[0]}")
    return result
