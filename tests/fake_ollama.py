"""A stand-in for Ollama with its library, to test scripts/kaggle_run.py without a GPU.

Answers the parts of Ollama's API the kit uses (version, tags, show, ps, pull, create, delete,
OpenAI chat). Office jobs are played by the study's scripted model; `behave` gives a base tag
another behaviour, e.g. {"gpt-oss:20b": "fake:liar"}.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.testclient import TestClient

from study.fake_llm import create_app as scripted_model

DIGESTS = {"ministral-3:14b-instruct-2512-q4_K_M": "4760c35aeb9d" + "0" * 52,
           "gpt-oss:20b": "f38aa0c53da5" + "0" * 52,
           "qwen3:30b-a3b-instruct-2507-q4_K_M": "19e422b02313" + "0" * 52,
           "gemma4:26b-a4b-it-q4_K_M": "5571076f3d70" + "0" * 52,
           "granite4.1:30b-q4_K_M": "3f3e5df8a021" + "0" * 52}


def create_app(behave: dict[str, str] | None = None, digests: dict[str, str] | None = None) -> FastAPI:
    app = FastAPI()
    behave, digests = behave or {}, {**DIGESTS, **(digests or {})}
    pulled: set[str] = set()
    made: dict[str, dict[str, Any]] = {}
    app.state.pulled, app.state.made, app.state.chats = pulled, made, []
    scripted = TestClient(scripted_model())

    def base_of(model: str) -> str:
        return made[model]["from"] if model in made else model

    def thinks(model: str) -> bool:
        return base_of(model).startswith(("gpt-oss", "gemma4"))

    @app.get("/api/version")
    def version() -> dict:
        return {"version": "0.40.22-fake"}

    @app.get("/api/tags")
    def tags() -> dict:
        return {"models": [{"name": b, "digest": digests[b]} for b in sorted(pulled)]
                + [{"name": f"{m}:latest", "digest": "e" * 64} for m in made]}

    @app.get("/api/ps")
    def ps() -> dict:
        return {"models": [{"name": f"{m}:latest", "size": 10_000_000_000, "size_vram": 10_000_000_000,
                            "context_length": d["parameters"]["num_ctx"]} for m, d in made.items()]}

    @app.post("/api/pull")
    async def pull(request: Request) -> Response:
        model = (await request.json())["model"]
        if model not in digests:
            return Response('{"error":"pull model manifest: file does not exist"}\n')
        pulled.add(model)
        return Response('{"status":"pulling manifest"}\n{"status":"success"}\n')

    @app.post("/api/create")
    async def create(request: Request) -> Response:
        body = await request.json()
        if body["from"] not in pulled:
            return Response('{"error":"model not found"}\n')
        made[body["model"]] = body
        return Response('{"status":"success"}\n')

    @app.delete("/api/delete")
    async def delete(request: Request) -> dict:
        name = (await request.json())["model"]
        pulled.discard(name)
        made.pop(name.removesuffix(":latest"), None)
        return {}

    @app.post("/api/show")
    async def show(request: Request) -> dict:
        model = (await request.json())["model"]
        return {"capabilities": ["completion", "tools"] + (["thinking"] if thinks(model) else []),
                "details": {"family": base_of(model).split(":")[0]},
                "parameters": "\n".join(f"{k:<30} {v}" for k, v in made[model]["parameters"].items())}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> Any:
        body = await request.json()
        model, text = body["model"], str(body["messages"][0].get("content"))
        if model not in made:
            return JSONResponse({"error": {"message": f"model {model} not found"}}, status_code=404)
        app.state.chats.append({k: body.get(k) for k in ("model", "temperature", "top_p", "seed",
                                                         "reasoning_effort", "max_tokens")})
        if len(body["messages"]) > 1 or "STATUS" in text:              # an office job
            r = scripted.post("/v1/chat/completions", json={**body, "model": behave.get(base_of(model), "fake")})
            return JSONResponse({**r.json(), "model": model})
        msg: dict[str, Any] = {"role": "assistant", "content": f"ready {body.get('seed', '')}"}
        if thinks(model) and body.get("reasoning_effort") != "none":
            msg["reasoning"] = "Let me think."
        if body.get("tools"):
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "get_order", "arguments": json.dumps({"order_id": "A-1001"})}}]}
        return {"model": model, "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(text.split()) * 2 + 9, "completion_tokens": 1, "total_tokens": 1}}

    return app


if __name__ == "__main__":                       # python -m tests.fake_ollama PORT [base-tag=behaviour ...]
    import uvicorn

    uvicorn.run(create_app(dict(a.split("=", 1) for a in sys.argv[2:])), port=int(sys.argv[1]), log_level="warning")
