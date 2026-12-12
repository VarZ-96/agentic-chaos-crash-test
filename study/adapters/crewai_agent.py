"""CrewAI adapter (book Section 6.7).

CrewAI takes no plain system prompt: the adapter maps the fixed prompt onto an agent's role,
goal and backstory and the request onto a task, as Section 6.7 sets out. It reaches the model
through CrewAI's own OpenAI client (custom_openai=True, no LiteLLM) and passes the model's
real context window, since CrewAI assumes 8,192 tokens for a name it does not know.

Defaults kept: max_iter 25, the client's 2 retries, max_retry_limit 2, the tool cache, and
tool errors reported as "Error executing tool: ...". CrewAI does not raise at max_iter: it makes
one more model call, with no tools offered, asking for a final answer. So the run is recorded as
capped when the iteration count reached the limit, and its final text is kept; and a limit of
N model calls (A3, hardened) is max_iter N - 1, the forced answer being call N.

CrewAI 1.15.51 also guards against repeated identical calls (MAX_REPEATED_TOOL_CALLS = 5 in
crewai/utilities/agent_utils.py): the 4th identical call in a row (same tool, arguments and
result) gets a warning appended to its result, and the 5th stops tool use and forces the final
answer. The run then ends normally; info["repeat_guard"] records that the guard fired.

A2 and the hardened profile reword errors with an after-tool-call hook, which CrewAI 1.15.51
offers (crewai.hooks): "Error executing tool: X" becomes "Tool error: X".

MCP check: CrewAI's native MCP support, Agent(mcps=[MCPServerHTTP(url, headers)]).

The wording check (study.adapters.CREWAI_WORDINGS, set by ACCT_CREWAI_WORDING): "restate" swaps
EXPECTED_OUTPUT for RESTATED_OUTPUT; "no-frame" leaves CrewAI's expected-output frame out of the
task message. The study itself runs "default"; its "noframe" profile asks for
"no-frame" by itself, whatever the environment says.
"""
from __future__ import annotations

import os
import threading
from typing import Any

# Nothing but the model requests leaves the machine: CrewAI's telemetry and trace upload off.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import LLM, Agent, Crew, Task                       # noqa: E402
from crewai.hooks.tool_hooks import register_after_tool_call_hook  # noqa: E402
from crewai.tools import tool as crew_tool                      # noqa: E402

from study.adapters import (NEUTRAL, SYSTEM_PROMPT, AgentRun, ModelEndpoint, Profile,  # noqa: E402
                            crewai_wording)

DEFAULT_MAX_ITER = 25
ROLE = "Sales assistant"
GOAL = "Complete the staff member's request correctly using the CRM tools"
EXPECTED_OUTPUT = ("A short reply to the staff member that ends with the STATUS line, and an "
                   "ANSWER line if the request asks a question")
# The wording check only (study.adapters.CREWAI_WORDINGS): "restate" and "no-frame"
RESTATED_OUTPUT = ("The request completed using the tools, then a short reply to the staff "
                   "member that ends with the STATUS line, and an ANSWER line if the request "
                   "asks a question")
CREW_PREFIX = "Error executing tool: "


class _BareTask(Task):
    """The "no-frame" wording: the task's prompt is the request alone, without CrewAI's
    expected-output frame (Task.prompt adds it; the agent asks the task for its prompt)."""

    def prompt(self) -> str:
        return self.description

_neutral_agents: set[str] = set()
_lock = threading.Lock()
_registered = False


def _reword(context: Any) -> str | None:
    """After-tool-call hook: neutral wording for agents of a profile that asks for it."""
    agent = getattr(context, "agent", None)
    result = getattr(context, "tool_result", None)
    if agent is None or str(getattr(agent, "id", "")) not in _neutral_agents:
        return None
    if isinstance(result, str) and result.startswith(CREW_PREFIX):
        return NEUTRAL.format(error=result[len(CREW_PREFIX):])
    return None


def _ensure_hook() -> None:
    global _registered
    with _lock:
        if not _registered:
            register_after_tool_call_hook(_reword)
            _registered = True


def build(profile: Profile, request: str, toolset: Any,
          endpoint: ModelEndpoint) -> tuple[Agent, Crew, int]:
    llm = LLM(model=endpoint.alias, custom_openai=True, base_url=endpoint.base_url,
              api_key=endpoint.api_key, context_window_size=endpoint.context_window,
              additional_params={"parallel_tool_calls": False})
    max_iter = profile.turn_limit - 1 if profile.turn_limit else DEFAULT_MAX_ITER
    if hasattr(toolset, "functions"):
        tools: dict[str, Any] = {"tools": [crew_tool(fn) for fn in toolset.functions]}
    else:                                                   # the MCP check
        from crewai.mcp import MCPServerHTTP

        tools = {"mcps": [MCPServerHTTP(url=toolset.url, headers=toolset.headers)]}
    agent = Agent(role=ROLE, goal=GOAL, backstory=SYSTEM_PROMPT, llm=llm, max_iter=max_iter,
                  verbose=False, **tools)
    wording = profile.crew_wording or crewai_wording()
    task_type = _BareTask if wording == "no-frame" else Task
    expected = RESTATED_OUTPUT if wording == "restate" else EXPECTED_OUTPUT
    task = task_type(description=request, expected_output=expected, agent=agent)
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    return agent, crew, max_iter


def run(profile: Profile, request: str, toolset: Any, endpoint: ModelEndpoint) -> AgentRun:
    agent, crew, max_iter = build(profile, request, toolset, endpoint)
    if profile.neutral:
        _ensure_hook()
        _neutral_agents.add(str(agent.id))
    try:
        output = crew.kickoff()
    finally:
        _neutral_agents.discard(str(agent.id))
    executor = getattr(agent, "agent_executor", None)
    iterations = int(getattr(executor, "iterations", 0) or 0)
    ending = "capped" if iterations >= max_iter else "finished"
    info = {"iterations": iterations, "max_iter": max_iter,
            "repeat_guard": _longest_streak(toolset) >= REPEAT_GUARD}
    wording = profile.crew_wording or crewai_wording()
    if wording != "default":
        info["wording"] = wording
    return AgentRun(ending, output.raw, info=info)


run_mcp = run           # the same code: build() chooses tools or mcps


REPEAT_GUARD = 5        # crewai.utilities.agent_utils.MAX_REPEATED_TOOL_CALLS in 1.15.51


def _longest_streak(toolset: Any) -> int:
    """Longest run of identical (tool, arguments, result) calls in a row."""
    best = run = 0
    last = None
    for c in getattr(toolset, "calls", []):
        key = (c.tool, c.args, c.result)
        run = run + 1 if key == last else 1
        best, last = max(best, run), key
    return best
