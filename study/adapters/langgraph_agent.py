"""LangGraph adapter: LangChain's create_agent, which runs on LangGraph (book Section 6.7).

create_agent is the constructor the LangGraph documentation recommends at the pinned versions
(langchain 1.5.3, langgraph 1.3.1); the prebuilt create_react_agent is deprecated and says to
use it. Its defaults, read from the installed source and checked by tests/test_adapters.py:

* tool errors: the ToolNode it builds keeps ToolNode's default handler, which reports only
  invalid-argument errors to the model and re-raises any other exception, ending the run;
* step limit: create_agent sets recursion_limit 9,999 graph steps (LangGraph's own default,
  for a graph built by hand, is 10,007).

A1 and the hardened profile report errors with ToolErrorMiddleware, the hook create_agent
offers for this, returning "Tool error: ..." for every exception (no advice added).

MCP check: the tools come from langchain-mcp-adapters (MultiServerMCPClient, streamable HTTP),
which opens a new MCP session for each tool call; the agent runs with ainvoke.
"""
from __future__ import annotations

import asyncio
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolErrorMiddleware
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from study.adapters import NEUTRAL, SYSTEM_PROMPT, AgentRun, ModelEndpoint, Profile


def _neutral(exc: Exception, request: Any) -> str:
    return NEUTRAL.format(error=exc)


def _text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def build(profile: Profile, tools: list[Any], endpoint: ModelEndpoint):
    llm = ChatOpenAI(model=endpoint.alias, base_url=endpoint.base_url, api_key=endpoint.api_key,
                     model_kwargs={"parallel_tool_calls": False})
    middleware = [ToolErrorMiddleware(on_error=_neutral)] if profile.report_errors else []
    return create_agent(llm, tools=tools, system_prompt=SYSTEM_PROMPT, middleware=middleware)


def _config(profile: Profile) -> dict[str, Any]:
    if profile.turn_limit is None:
        return {}
    return {"recursion_limit": 2 * profile.turn_limit}        # a model step + a tools step


def _final(state: dict[str, Any]) -> AgentRun:
    replies = [m for m in state["messages"] if isinstance(m, AIMessage)]
    return AgentRun("finished", _text(replies[-1]) if replies else None)


def run(profile: Profile, request: str, toolset: Any, endpoint: ModelEndpoint) -> AgentRun:
    agent = build(profile, list(toolset.functions), endpoint)
    state = agent.invoke({"messages": [{"role": "user", "content": request}]},
                         config=_config(profile))
    return _final(state)


async def _run_mcp(profile: Profile, request: str, mcp: Any, endpoint: ModelEndpoint) -> AgentRun:
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({"crm": {"transport": "streamable_http", "url": mcp.url,
                                           "headers": mcp.headers}})
    tools = await client.get_tools()
    agent = build(profile, tools, endpoint)
    state = await agent.ainvoke({"messages": [{"role": "user", "content": request}]},
                                config=_config(profile))
    return _final(state)


def run_mcp(profile: Profile, request: str, mcp: Any, endpoint: ModelEndpoint) -> AgentRun:
    return asyncio.run(_run_mcp(profile, request, mcp, endpoint))
