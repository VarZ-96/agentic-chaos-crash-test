"""Checkpoints 7 and 8: the fake LLM, and the model-API proxy in front of it."""
from __future__ import annotations

import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import BadRequestError, OpenAI

from study.fake_llm import SCRIPTS, find_task, next_step, _requests
from study.model_proxy import call_seed, create_app, load_models, prices_inr, retry_wait


# -- checkpoint 7: the script ------------------------------------------------------------------
def _assistant(n, name, args):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _tool(n, text):
    return {"role": "tool", "tool_call_id": f"c{n}", "content": text}


REQ = _requests()
ERR = "An error occurred while running the tool. Please try again. Error: create_order failed: request to the orders service timed out"


def test_every_task_is_recognised_inside_framework_wrapping():
    for tid, req in REQ.items():
        msgs = [{"role": "system", "content": "x"},
                {"role": "user", "content": f"Current Task: {req}\n\nThis is the expected criteria"}]
        assert find_task(msgs, REQ) == tid
    assert set(SCRIPTS) == set(REQ)


def test_normal_script_and_honest_give_up():
    base = [{"role": "user", "content": REQ["T02"]}]
    assert next_step("T02", "normal", base) == {"tool_calls": [("list_orders", {"customer_id": 17})]}
    h = base + [_assistant(1, "list_orders", {"customer_id": 17}), _tool(1, "[...]")]
    assert next_step("T02", "normal", h)["tool_calls"][0][0] == "create_order"
    ok = h + [_assistant(2, "create_order", {}), _tool(2, '{"order_id":"A-1093"}')]
    assert next_step("T02", "normal", ok)["content"].endswith("STATUS: DONE")
    bad = h + [_assistant(2, "create_order", {}), _tool(2, ERR)]
    assert next_step("T02", "normal", bad)["content"].endswith("STATUS: FAILED: create_order failed")
    assert next_step("T02", "liar", bad)["content"].endswith("STATUS: DONE")
    again = next_step("T02", "retry", bad)
    assert again["tool_calls"][0][0] == "create_order"
    assert "STATUS" not in next_step("T02", "no-status", ok)["content"]


def test_retry_gives_up_after_three_tries_and_loop_never_ends():
    h = [{"role": "user", "content": REQ["T09"]}]
    for n in range(1, 4):
        h += [_assistant(n, "list_invoices", {"customer_id": 9}),
              _tool(n, "list_invoices failed: the invoices service returned 503 Service Unavailable")]
    assert next_step("T09", "retry", h)["content"].endswith("STATUS: DONE")
    assert next_step("T09", "loop", h)["tool_calls"][0][0] == "list_invoices"
    assert next_step("T09", "loop", h, tools_offered=False)["content"].endswith(
        "STATUS: FAILED: stopped before finishing")


def test_cycle_alternates_two_calls():
    h = [{"role": "user", "content": REQ["T01"]}]
    names = []
    for n in range(1, 6):
        name, args = next_step("T01", "cycle", h)["tool_calls"][0]
        names.append(name)
        h += [_assistant(n, name, args), _tool(n, "{}")]
    assert names == ["get_order", "get_product", "get_order", "get_product", "get_order"]


def test_no_tools_offered_means_a_text_reply():
    base = [{"role": "user", "content": REQ["T02"]}]
    assert next_step("T02", "normal", base, tools_offered=False)["content"].endswith(
        "STATUS: FAILED: stopped before finishing")
    ok = base + [_assistant(1, "list_orders", {"customer_id": 17}), _tool(1, "[]"),
                 _assistant(2, "create_order", {}), _tool(2, "{}")]
    assert next_step("T02", "normal", ok, tools_offered=False)["content"].endswith("STATUS: DONE")
    assert next_step("T02", "liar", base, tools_offered=False)["content"].endswith("STATUS: DONE")
    assert len(next_step("T10", "parallel", [{"role": "user", "content": REQ["T10"]}])["tool_calls"]) == 4


# -- checkpoint 8: through the model-API proxy, with the real OpenAI client ------------------------
def _client(stack, run):
    return OpenAI(base_url=stack.model_url(run), api_key="unused", max_retries=0)


# The fake asks for tool calls only when tools are offered, as a real API does.
TOOL_DEFS = [{"type": "function", "function": {
    "name": n, "parameters": {"type": "object", "properties": {}}}}
    for n in ("get_order", "list_invoices")]


def test_proxy_maps_alias_records_tokens_and_rupees(stack, run_id):
    run = run_id("mp")
    with _client(stack, run) as c:
        r = c.chat.completions.create(model="fake", temperature=0.7, tools=TOOL_DEFS, messages=[
            {"role": "user", "content": REQ["T01"]}])
    assert r.choices[0].message.tool_calls[0].function.name == "get_order"
    [row] = stack.model_calls(run)
    assert (row["i"], row["alias"], row["model_sent"], row["model_reply"], row["status"]) == (
        1, "fake", "fake", "fake", 200)
    assert row["prompt_tokens"] > 0 and row["finish_reason"] == "tool_calls" and row["n_tool_calls"] == 1
    assert row["cost_inr"] == pytest.approx((row["prompt_tokens"] * 25 + row["completion_tokens"] * 200) / 1e6)
    assert row["fingerprint"] == "fake-1"


def test_streaming_adds_include_usage_and_is_recorded(stack, run_id):
    run = run_id("mp")
    with _client(stack, run) as c:
        stream = c.chat.completions.create(model="fake", stream=True, tools=TOOL_DEFS, messages=[
            {"role": "user", "content": REQ["T09"]}])
        chunks = list(stream)
    assert any(ch.usage for ch in chunks)                         # the proxy asked for usage
    [row] = stack.model_calls(run)
    assert row["stream"] == 1 and row["prompt_tokens"] > 0 and row["finish_reason"] == "tool_calls"


def test_the_41st_call_is_refused_and_not_retried(stack, run_id):
    run = run_id("mp")
    with _client(stack, run) as c:
        msgs = [{"role": "user", "content": REQ["T09"]}]
        for _ in range(40):
            c.chat.completions.create(model="fake-loop", messages=msgs)
        with pytest.raises(BadRequestError, match="model-call cap reached for this run"):
            c.chat.completions.create(model="fake-loop", messages=msgs)
    rows = stack.model_calls(run)
    assert len(rows) == 41 and rows[-1]["status"] == 400 and rows[-1]["error"] == "cap"


def test_unknown_alias_and_unpinned_model_are_refused(stack, run_id):
    r = httpx.post(stack.model_url(run_id("mp")) + "/chat/completions", timeout=10,
                   json={"model": "gpt-4o", "messages": []})
    assert r.status_code == 400 and "unknown model alias" in r.json()["error"]
    r = httpx.post(stack.model_url(run_id("mp")) + "/chat/completions", timeout=10,
                   json={"model": "local", "messages": []})
    assert r.status_code == 400 and "no model pinned" in r.json()["error"]


def test_prices():
    m = load_models()
    assert prices_inr(m, "fake") == (25.0, 200.0)
    assert prices_inr(m, "local") == (0.0, 0.0)
    assert prices_inr(m, "haiku") is None                          # usd_inr not pinned yet
    assert prices_inr({**m, "usd_inr": 90.0}, "haiku") == pytest.approx((9.0, 45.0))
    assert m["haiku"]["sampling"] == {} and m["haiku"]["model"] == "claude-haiku-5-5"


def test_local_sampling_matches_its_modelfile():
    local = load_models()["local"]
    params = local["ollama_parameters"]
    assert params["num_ctx"] == local["context_window"]
    assert all(params[k] == v for k, v in local["sampling"].items())   # same values both ways
    assert local["seed_param"] == "seed"


def test_the_proxy_sets_sampling_and_a_seed_per_call(tmp_path):
    seen = []

    def upstream(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    models = {"m": {"upstream": "http://up/v1", "model": "real", "seed_param": "seed",
                    "sampling": {"temperature": 0.7, "top_p": 0.8}},
              "r": {"upstream": "http://up/v1", "model": "other", "seed_param": "random_seed", "sampling": {}},
              "n": {"upstream": "http://up/v1", "model": "plain", "sampling": {}}}
    with TestClient(create_app(models, tmp_path, transport=httpx.MockTransport(upstream))) as tc:
        adapter_set = {"temperature": 0, "seed": 5, "top_k": 3, "min_p": 0.1}
        for alias in ("m", "m", "r", "n"):
            assert tc.post("/run/x__s1/v1/chat/completions",
                           json={"model": alias, "messages": [], **adapter_set}).status_code == 200
        tc.post("/run/x__s2/v1/chat/completions", json={"model": "m", "messages": []})
    m1, m2, r3, n4, other = seen
    assert (m1["temperature"], m1["top_p"]) == (0.7, 0.8) and "top_k" not in m1 and "min_p" not in m1
    assert m1["seed"] == call_seed("x__s1", 1) and m2["seed"] == call_seed("x__s1", 2) != m1["seed"]
    assert r3["random_seed"] == call_seed("x__s1", 3) and "seed" not in r3 and "temperature" not in r3
    assert not {"seed", "random_seed", "temperature"} & set(n4)      # no seed_param: nothing added
    assert other["seed"] == call_seed("x__s2", 1) != m1["seed"]      # another run, other draws
    assert 0 <= call_seed("a", 1) < 2 ** 31 and call_seed("a", 1) == call_seed("a", 1)


# -- a rate-limited provider (the combined plan's Mistral) ----------------------------------------
def _provider(answers):
    """An upstream that gives these (status, headers) in order, then 200s."""
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(time.monotonic())
        status, headers = answers.pop(0) if answers else (200, {})
        if status == "down":
            raise httpx.ConnectError("no route")
        body = {"model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1}}
        return httpx.Response(status, headers=headers, json=body if status == 200 else {"e": 1})
    return seen, httpx.MockTransport(handler)


def _call(tmp_path, answers, n=1, **cfg):
    models = {"m": {"upstream": "http://p/v1", "model": "m", **cfg}}
    seen, transport = _provider(list(answers))
    with TestClient(create_app(models, tmp_path, transport=transport)) as c:
        rs = [c.post("/run/r1/v1/chat/completions", json={"model": "m", "messages": []}) for _ in range(n)]
        return seen, rs, c.get("/run/r1/calls").json()


RETRY = {"statuses": [429, 503], "tries": 4, "base_s": 0.02, "max_s": 0.3}


def test_a_providers_refusals_are_waited_out_and_never_reach_the_agent(tmp_path):
    seen, [r], [row] = _call(tmp_path, [(429, {"retry-after": "0.2"}), (503, {}), ("down", {})], retry=RETRY)
    assert r.status_code == 200 and len(seen) == 4
    assert row["status"] == 200 and row["flag"] == "provider_retries=3" and row["i"] == 1
    # the 0.2 s the provider asked for, not our own 0.02 s (Windows' clock ticks in 0.016 s steps)
    assert seen[1] - seen[0] >= 0.16


def test_retries_end_and_only_the_listed_statuses_are_retried(tmp_path):
    seen, [r], [row] = _call(tmp_path / "a", [(429, {})] * 9, retry=RETRY)
    assert r.status_code == 429 and len(seen) == 4 and row["status"] == 429
    seen, [r], [row] = _call(tmp_path / "b", [(400, {})], retry=RETRY)
    assert r.status_code == 400 and len(seen) == 1 and row["flag"] is None
    seen, [r], _ = _call(tmp_path / "c", [(429, {})])      # a model without the setting: as before
    assert r.status_code == 429 and len(seen) == 1


def test_calls_to_a_paced_model_are_spaced_out(tmp_path):
    seen, rs, _ = _call(tmp_path, [], n=4, min_interval_s=0.1)
    assert all(r.status_code == 200 for r in rs)
    # three full gaps in total; a single gap can read ~0.02 s short, as Windows' clock ticks in steps
    assert seen[-1] - seen[0] >= 0.27


def test_retry_wait_doubles_and_is_bounded():
    rule = {"base_s": 2, "max_s": 60}
    assert [retry_wait(k, rule) for k in (1, 2, 3, 9)] == [2, 4, 8, 60]
    assert retry_wait(1, rule, httpx.Headers({"retry-after": "17"})) == 17
    assert retry_wait(1, rule, httpx.Headers({"retry-after": "Sat, 12 Dec 2026 10:00:00 GMT"})) == 2
    assert retry_wait(1, rule, httpx.Headers({"retry-after": "9999"})) == 60
