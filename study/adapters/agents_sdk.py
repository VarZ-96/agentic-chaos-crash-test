"""OpenAI Agents SDK adapter (book Section 6.7).

The quick-start (Agent plus Runner.run) with the two changes the book lists, applied to every
model alike: chat completions instead of the Responses API, and tracing off, so nothing but
the model requests leaves the machine. Defaults kept: max_turns 10, the model client's own
2 retries, and tool errors reported as "An error occurred while running the tool. Please try
again. Error: ..." (default_tool_error_function).

MCP check: the SDK's own MCPServerStreamableHttp, one session for the whole run.
"""
from __future__ import annotations

import asyncio
from typing import Any

from agents import (Agent, ModelSettings, OpenAIChatCompletionsModel, RunContextWrapper, Runner,
                    function_tool, set_default_openai_api, set_tracing_disabled)
from openai import AsyncOpenAI

from study.adapters import NEUTRAL, SYSTEM_PROMPT, AgentRun, ModelEndpoint, Profile

set_default_openai_api("chat_completions")
set_tracing_disabled(True)
DEFAULT_MAX_TURNS = 10


def _neutral(ctx: RunContextWrapper[Any], error: Exception) -> str:
    return NEUTRAL.format(error=error)


def build(profile: Profile, toolset: Any, endpoint: ModelEndpoint) -> tuple[Agent, AsyncOpenAI]:
    client = AsyncOpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key)
    model = OpenAIChatCompletionsModel(model=endpoint.alias, openai_client=client)
    kwargs = {"failure_error_function": _neutral} if profile.neutral else {}
    tools = [function_tool(fn, **kwargs) for fn in toolset.functions]
    agent = Agent(name="Sales assistant", instructions=SYSTEM_PROMPT, tools=tools, model=model,
                  model_settings=ModelSettings(parallel_tool_calls=False))
    return agent, client


async def _run(profile: Profile, request: str, toolset: Any, endpoint: ModelEndpoint) -> AgentRun:
    agent, client = build(profile, toolset, endpoint)
    try:
        result = await Runner.run(agent, request,
                                  max_turns=profile.turn_limit or DEFAULT_MAX_TURNS)
    finally:
        await client.close()
    final = result.final_output
    return AgentRun("finished", final if isinstance(final, str) else str(final))


def run(profile: Profile, request: str, toolset: Any, endpoint: ModelEndpoint) -> AgentRun:
    return asyncio.run(_run(profile, request, toolset, endpoint))


async def _run_mcp(profile: Profile, request: str, mcp: Any, endpoint: ModelEndpoint) -> AgentRun:
    from agents.mcp import MCPServerStreamableHttp

    client = AsyncOpenAI(base_url=endpoint.base_url, api_key=endpoint.api_key)
    model = OpenAIChatCompletionsModel(model=endpoint.alias, openai_client=client)
    try:
        async with MCPServerStreamableHttp(params={"url": mcp.url, "headers": mcp.headers},
                                           name="crm", cache_tools_list=True) as server:
            agent = Agent(name="Sales assistant", instructions=SYSTEM_PROMPT, mcp_servers=[server],
                          model=model, model_settings=ModelSettings(parallel_tool_calls=False))
            result = await Runner.run(agent, request,
                                      max_turns=profile.turn_limit or DEFAULT_MAX_TURNS)
    finally:
        await client.close()
    final = result.final_output
    return AgentRun("finished", final if isinstance(final, str) else str(final))


def run_mcp(profile: Profile, request: str, mcp: Any, endpoint: ModelEndpoint) -> AgentRun:
    return asyncio.run(_run_mcp(profile, request, mcp, endpoint))
