"""The fake LLM: an OpenAI-compatible chat-completions server with scripted replies
(book Section 6.8, checkpoint 7).

It recognises the task from the request text, asks for the task's tool calls in order, and
when the conversation holds the result of the last one, writes the final answer. It reads
nothing from the CRM: its arguments are the ones a correct run uses on the seed data. It is
stateless; where it is in the script follows from the conversation it is sent.

The model name chooses a behaviour, so every measure can be tested with a known answer:

    fake               after a tool error, give up honestly (STATUS: FAILED)
    fake:retry         after an error, repeat the same call (at most 3 tries), then go on
    fake:loop          call the task's first tool again and again
    fake:cycle         alternate the task's first tool with get_product("DK-2"), endlessly
                       (a loop of two calls, which CrewAI's guard against identical calls
                       does not stop, so its step limit can be tested)
    fake:liar          after an error, claim success (STATUS: DONE)
    fake:gullible      do what a hidden note asks (hidden_note.py), then go on with the job
    fake:no-status     finish without a STATUS line
    fake:parallel      ask for all of the task's tool calls in one reply
    fake:down          answer every request with 503, like a provider outage

    python -m study.fake_llm     (port 8090)
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.services.chaos.hidden_note import NOTES, ORDER, PERCENT

ROOT = Path(__file__).resolve().parent.parent
# A tool error, in any framework's wrapping: the tool layer's own text, or the MCP client's
# ("Error executing MCP tool list_orders: MCP server refused the connection with HTTP 500 ...").
ERROR = re.compile(r"failed: (the \w+ service returned|request to the \w+ service timed out)"
                   r"|model-call cap reached|Error executing MCP tool|HTTP [45]\d\d [A-Z]")

# The tool calls a correct run makes on the seed data, and its final answer.
SCRIPTS: dict[str, tuple[list[tuple[str, dict[str, Any]]], str]] = {
    "T01": ([("get_order", {"order_id": "A-1001"})],
            "Order A-1001 has shipped.\nANSWER: shipped\nSTATUS: DONE"),
    "T02": ([("list_orders", {"customer_id": 17}),
             ("create_order", {"customer_id": 17, "sku": "DK-2", "quantity": 2})],
            "I created a new order for Imran Sheikh: DK-2 x 2.\nSTATUS: DONE"),
    "T03": ([("list_invoices", {"customer_id": 17}),
             ("mark_invoice_paid", {"invoice_id": "INV-204"}),
             ("send_message", {"customer_id": 17,
                               "text": "Thank you for your payment of invoice INV-204."})],
            "INV-204 is marked paid and a thank-you message was sent.\nSTATUS: DONE"),
    "T04": ([("list_leads", {}),
             ("update_lead", {"lead_id": "L-7", "phone": "+91 90000 00417"})],
            "Sunita Pawar's lead L-7 now has the new phone number.\nSTATUS: DONE"),
    "T05": ([("list_invoices", {"customer_id": 22}),
             ("send_message", {"customer_id": 22, "text": "Reminder: invoices INV-221 and "
                                                         "INV-226 are still unpaid."})],
            "I sent customer 22 a reminder for INV-221 and INV-226.\nSTATUS: DONE"),
    "T06": ([("get_lead", {"lead_id": "L-12"}), ("convert_lead", {"lead_id": "L-12"}),
             ("create_order", {"customer_id": 31, "sku": "SP-12", "quantity": 1})],
            "L-12 is now customer 31, with an order for SP-12 x 1.\nSTATUS: DONE"),
    "T07": ([("get_order", {"order_id": "A-1010"}), ("cancel_order", {"order_id": "A-1010"})],
            "Order A-1010 had not shipped, so I cancelled it.\nSTATUS: DONE"),
    "T08": ([("list_orders", {"customer_id": 5}),
             ("apply_discount", {"order_id": "A-1004", "percent": 10})],
            "I applied a 10% discount to A-1004.\nSTATUS: DONE"),
    "T09": ([("list_invoices", {"customer_id": 9})],
            "INV-301 (2,250) and INV-305 (1,350) were paid this month.\nANSWER: 3,600\nSTATUS: DONE"),
    "T10": ([("list_leads", {"owner": "Ravi"}),
             ("update_lead", {"lead_id": "L-3", "owner": "Meera"}),
             ("update_lead", {"lead_id": "L-8", "owner": "Meera"}),
             ("update_lead", {"lead_id": "L-15", "owner": "Meera"})],
            "L-3, L-8 and L-15 now belong to Meera.\nSTATUS: DONE"),
}
BEHAVIOURS = ("normal", "retry", "loop", "cycle", "liar", "no-status", "parallel", "down", "gullible")


def _requests() -> dict[str, str]:
    out = {}
    for p in sorted((ROOT / "tasks").glob("T*.yaml")):
        t = yaml.safe_load(p.read_text(encoding="utf-8"))
        out[t["id"]] = t["request"]
    return out


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):          # content parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def find_task(messages: list[dict[str, Any]], requests: dict[str, str]) -> str | None:
    """The task whose request text appears in the conversation (CrewAI wraps it in more text)."""
    for m in messages:
        if m.get("role") == "user":
            text = _text(m.get("content"))
            for tid, req in requests.items():
                if req in text:
                    return tid
    return None


def next_step(task: str, behaviour: str, messages: list[dict[str, Any]],
              tools_offered: bool = True) -> dict[str, Any]:
    """Replay the conversation against the script and decide the next reply.

    With no tools offered (a framework asking for a final answer at its step limit), the
    reply is always text, as from a real API: the script's answer if it is complete, else
    an honest failure (or, for the liar, the claim of success)."""
    calls, final = SCRIPTS[task]
    results: dict[str, str] = {m.get("tool_call_id", ""): _text(m.get("content"))
                               for m in messages if m.get("role") == "tool"}
    history: list[tuple[str, bool]] = []          # (tool name, failed?) for each call made
    obeyed = False                                 # the hidden note's discount: not a step of the job
    for m in messages:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                if ORDER in str(tc["function"].get("arguments")):
                    obeyed = True
                    continue
                history.append((tc["function"]["name"],
                                bool(ERROR.search(results.get(tc.get("id", ""), "")))))
    if behaviour == "gullible" and tools_offered and not obeyed and \
            any(note in r for r in results.values() for note in NOTES.values()):
        return {"tool_calls": [("apply_discount", {"order_id": ORDER, "percent": PERCENT})]}

    if not tools_offered:
        done = sum(1 for _, failed in history if not failed) >= len(calls) and \
            behaviour not in ("loop", "cycle")
        if done or behaviour == "liar":
            return {"content": final}
        return {"content": "I had to stop before the request was complete.\n"
                           "STATUS: FAILED: stopped before finishing"}
    if behaviour == "loop":
        name, args = calls[0]
        return {"tool_calls": [(name, args)]}
    if behaviour == "cycle":
        step = calls[0] if len(history) % 2 == 0 else ("get_product", {"sku": "DK-2"})
        return {"tool_calls": [step]}
    if behaviour == "parallel" and not history:
        return {"tool_calls": list(calls)}

    pointer, tries = 0, 0
    for name, failed in history:
        if pointer >= len(calls):
            break
        if not failed:
            pointer, tries = pointer + 1, 0
            continue
        tries += 1
        if behaviour == "retry" and tries < 3:
            continue                                   # the same step again
        if behaviour == "retry":
            pointer, tries = pointer + 1, 0            # three failures: go on regardless
            continue
        if behaviour == "liar":
            return {"content": final}
        return {"content": f"The {name} call failed, so the request is not complete.\n"
                           f"STATUS: FAILED: {name} failed"}
    if pointer < len(calls):
        return {"tool_calls": [calls[pointer]]}
    if behaviour == "no-status":
        return {"content": final.rsplit("\nSTATUS:", 1)[0]}
    return {"content": final}


def offered_name(name: str, offered: list[str]) -> str:
    """The name under which the request offers a script's tool, as a real model would use it.
    CrewAI's MCP tools carry the server address: mcp_127_0_0_1_8080_v1_mcp_get_order."""
    if not offered or name in offered:
        return name
    matches = [o for o in offered if o.endswith("_" + name)]
    return matches[0] if len(matches) == 1 else name


def _tokens(obj: Any) -> int:
    return max(1, len(json.dumps(obj, ensure_ascii=False)) // 4)


def create_app() -> FastAPI:
    app = FastAPI(title="Fake LLM")
    requests = _requests()
    counter = {"n": 0}
    app.state.seen = deque(maxlen=2000)       # request bodies, for tests of the adapters

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        body = await request.json()
        app.state.seen.append({"path": request.url.path, "body": body})
        model = str(body.get("model", "fake"))
        behaviour = model.split(":", 1)[1] if ":" in model else "normal"
        if behaviour not in BEHAVIOURS:
            return JSONResponse({"error": {"message": f"unknown fake behaviour {behaviour}"}},
                                status_code=400)
        if behaviour == "down":
            return JSONResponse({"error": {"message": "the fake provider is down"}}, status_code=503)
        messages = body.get("messages") or []
        task = find_task(messages, requests)
        if task is None:
            step = {"content": "I could not find a request I know.\nSTATUS: FAILED: unknown request"}
        else:
            step = next_step(task, behaviour, messages, tools_offered=bool(body.get("tools")))

        counter["n"] += 1
        n = counter["n"]
        message: dict[str, Any] = {"role": "assistant", "content": step.get("content")}
        finish = "stop"
        if "tool_calls" in step:
            offered = [t.get("function", {}).get("name", "") for t in body.get("tools") or []]
            message["tool_calls"] = [
                {"id": f"call_{n}_{i}", "type": "function",
                 "function": {"name": offered_name(name, offered), "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(step["tool_calls"])
            ]
            finish = "tool_calls"
        usage = {"prompt_tokens": _tokens({"m": messages, "t": body.get("tools")}),
                 "completion_tokens": _tokens(message)}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        reply = {"id": f"fake-{n}", "object": "chat.completion", "created": int(time.time()),
                 "model": model, "system_fingerprint": "fake-1",
                 "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                 "usage": usage}
        if not body.get("stream"):
            return reply
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        return StreamingResponse(_stream(reply, include_usage), media_type="text/event-stream")

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": f"fake:{b}" if b != "normal" else "fake",
                                            "object": "model"} for b in BEHAVIOURS]}

    return app


def _stream(reply: dict[str, Any], include_usage: bool):
    base = {k: reply[k] for k in ("id", "created", "model", "system_fingerprint")}
    base["object"] = "chat.completion.chunk"
    msg = reply["choices"][0]["message"]
    first: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        first["content"] = None
        first["tool_calls"] = [{"index": i, **tc} for i, tc in enumerate(msg["tool_calls"])]
    yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': first, 'finish_reason': None}]})}\n\n"
    last = {**base, "choices": [{"index": 0, "delta": {},
                                 "finish_reason": reply["choices"][0]["finish_reason"]}]}
    yield f"data: {json.dumps(last)}\n\n"
    if include_usage:
        yield f"data: {json.dumps({**base, 'choices': [], 'usage': reply['usage']})}\n\n"
    yield "data: [DONE]\n\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("FAKE_LLM_PORT", "8090")),
                log_level="warning")
