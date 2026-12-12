from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from urllib.parse import parse_qs
from typing import TYPE_CHECKING, Any

import httpx

from app.core.exceptions import ShortCircuitFault, UpstreamUnreachableError
from app.models.state import InterceptContext
from app.schemas.chaos_config import ChaosConfig
from app.schemas.trace import FaultLog, RequestLog, ResponseLog, TraceEntry
from app.services.chaos import build_strategies
from app.services.chaos.base import BaseChaosStrategy
from app.services.chaos.hidden_note import add_note
from app.services.chaos.schedule import WRITE_TOOLS, Decision, RunState, Schedule
from app.services.chaos.silent_rules import apply_silent
from app.services.chaos.study_faults import (
    break_reply,
    dumps,
    error_reply,
    parse_json,
    redirect_body,
    redirect_target,
)
from app.utils.hashing import hash_body
from app.utils.logger import get_logger

if TYPE_CHECKING:
    from app.repositories.decision_repo import DecisionRepository
    from app.repositories.metrics_repo import MetricsRepository
    from app.repositories.trace_repo import TraceRepository

logger = get_logger("proxy_service")

# Hop-by-hop and chaos control headers to strip case-insensitively on both request and response.
_MAX_TRACKED_SESSIONS: int = 10_000

HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "host",
        "content-length",
        "connection",
        "keep-alive",
        "transfer-encoding",
        "upgrade",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "x-chaos-upstream",
        "x-chaos-session",
    }
)
# Every X-Chaos-* header (session, upstream, tool, waited) is the proxy's own and is stripped.
CHAOS_HEADER_PREFIX = "x-chaos-"


def _filter_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Filter out hop-by-hop and chaos control headers case-insensitively."""
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in HOP_BY_HOP_HEADERS and not k.lower().startswith(CHAOS_HEADER_PREFIX)
    }


# Trace severity of each scheduled fault (the old engines' defaults, by kind).
_SEVERITY: dict[str, float] = {
    "503": 0.4, "500": 0.4, "429": 0.4, "429-window": 0.4,
    "broken": 0.5, "silent": 0.7, "redirect": 0.6, "lost_ack": 0.8, "note": 0.9,
}


def _severity(kind: str) -> float:
    return _SEVERITY.get(kind.split(":")[0], 0.5)

# Sensitive header names whose values must be redacted when persisting trace logs.
SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-auth-token",
    }
)


def _redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of headers with values of sensitive header names replaced by [REDACTED]."""
    return {
        k: ("[REDACTED]" if k.lower() in SENSITIVE_HEADERS else v)
        for k, v in headers.items()
    }


class ProxyService:
    """Asynchronous reverse proxy forwarding service with chaos fault injection."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        strategies: Sequence[BaseChaosStrategy],
        trace_repo: TraceRepository,
        metrics_repo: MetricsRepository,
        config: ChaosConfig | None = None,
        schedule: Schedule | None = None,
        decision_repo: DecisionRepository | None = None,
    ) -> None:
        self._client = client
        self._strategies = list(strategies)
        self._trace_repo = trace_repo
        self._metrics_repo = metrics_repo
        self._config = config
        self.schedule = schedule
        self.decision_repo = decision_repo
        self._step_indices: dict[str, int] = {}
        self._step_lock = asyncio.Lock()

    def set_config(self, config: ChaosConfig | None) -> None:
        """Update active chaos configuration for the proxy service and rebuild strategies."""
        self._config = config
        self._strategies = build_strategies(config)

    async def forward(
        self,
        *,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes,
        query: str,
        session_id: str,
        upstream_base_url: str,
        config: ChaosConfig | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """Forward an intercepted HTTP request through the chaos mutation pipeline."""
        raw_body = body
        raw_headers = headers
        raw_query = query

        # Per-session monotonic step index increment guarded by lock
        async with self._step_lock:
            step_index = self._step_indices.get(session_id, 0)
            self._step_indices[session_id] = step_index + 1
            while len(self._step_indices) > _MAX_TRACKED_SESSIONS:
                oldest_key = next(iter(self._step_indices))
                del self._step_indices[oldest_key]

        # Build normalized target URL. In the study, MCP requests go to the CRM MCP server.
        cfg_early = config if config is not None else self._config
        crm_base = upstream_base_url.rstrip("/")
        base_url = crm_base
        if (cfg_early is not None and cfg_early.study is not None and cfg_early.study.mcp_url
                and path.strip("/") == "mcp"):
            base_url = cfg_early.study.mcp_url.rstrip("/")
        normalized_path = "/" + path.lstrip("/")
        target_url = f"{base_url}{normalized_path}"
        if raw_query:
            target_url = f"{target_url}?{raw_query}"

        # Initialize intercept context
        ctx = InterceptContext(
            session_id=session_id,
            method=method,
            path=path,
            upstream_url=target_url,
            step_index=step_index,
        )

        # Strip hop-by-hop/control headers from the INBOUND set only. httpx then derives the
        # correct Host for the upstream URL; popping them off the constructed request would
        # delete that generated Host and the upstream would reject the request.
        filtered_req_headers = _filter_headers(raw_headers)
        # The proxy strips its own X-Chaos-* headers, so it tells the upstream (the mock CRM)
        # which run a request belongs to in X-Run-Id (checkpoint 2).
        filtered_req_headers["x-run-id"] = session_id
        req = httpx.Request(method, target_url, headers=filtered_req_headers, content=raw_body)
        req.extensions["chaos_session"] = session_id  # read by engines that count per run

        # Resolve active chaos configuration: per-call override wins over the instance default.
        # Note: forward()'s per-call config override only affects should_apply gating, not the
        # instance strategy list; that asymmetry is acceptable because the admin API always goes
        # through set_config.
        cfg = config if config is not None else self._config

        # A registered run follows the seeded schedule instead of the random engines.
        state = self.schedule.get(session_id) if self.schedule is not None else None
        if state is not None:
            return await self._forward_scheduled(
                state=state, req=req, raw_headers=raw_headers, raw_body=raw_body, path=path,
                query=raw_query, target_url=target_url, crm_base=crm_base, ctx=ctx,
                session_id=session_id,
            )
        if cfg is not None and cfg.study is not None and cfg.study.require_registered_runs:
            logger.warning("Refused a call from unregistered run %s: %s %s", session_id, method, path)
            body_out = json.dumps({"error": "unregistered run"}).encode("utf-8")
            return 400, {"content-type": "application/json"}, body_out

        # REQUEST CHAIN
        resp: httpx.Response | None = None
        if cfg is not None:
            try:
                for s in self._strategies:
                    try:
                        if s.should_apply(req, cfg):
                            mutated = await s.mutate_request(req, cfg)
                            # Only a real change is a fault. `should_apply` merely means the
                            # profile is armed; recording unconditionally would inflate fault
                            # counts and skew the Phase 3 resiliency score.
                            if mutated is not req:
                                req = mutated
                                ctx.record_fault(
                                    s.name,
                                    s.default_severity,
                                    "request",
                                    f"{s.name} request mutation applied",
                                )
                    except ShortCircuitFault:
                        raise
                    except Exception as exc:
                        logger.error(
                            "Chaos strategy %s failed during request mutation: %s",
                            s.name,
                            exc,
                            exc_info=True,
                        )
            except ShortCircuitFault as exc:
                ctx.short_circuited = True
                ctx.record_fault(exc.fault_name, exc.severity, "request", str(exc))
                resp = exc.response

        # NOTE: no re-strip of hop-by-hop headers here. The inbound filter already removed
        # them, and popping `host` off the built request deletes the Host httpx derived for
        # the upstream URL, which HTTP/1.1 origins reject outright.

        # UPSTREAM DISPATCH
        if not ctx.short_circuited:
            try:
                resp = await self._client.send(req)
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                req_content = getattr(req, "content", None)
                if req_content is None:
                    req_content = raw_body
                req_body_preview = req_content.decode("utf-8", errors="replace")[:2048] if req_content else None
                req_body_sha256 = hash_body(req_content) if req_content else None

                req_log = RequestLog(
                    method=req.method,
                    path=path,
                    upstream_url=target_url,
                    headers=_redact_headers(dict(req.headers)),
                    body_sha256=req_body_sha256,
                    body_preview=req_body_preview,
                )
                resp_log = ResponseLog(
                    status_code=0,
                    headers={},
                    body_preview=None,
                    duration_ms=ctx.elapsed_ms(),
                )
                await self._persist_trace_and_metrics(
                    session_id=session_id,
                    ctx=ctx,
                    request_log=req_log,
                    response_log=resp_log,
                )
                raise UpstreamUnreachableError(target_url, str(exc)) from exc

        # RESPONSE CHAIN (skipped if short-circuited)
        if not ctx.short_circuited and cfg is not None and resp is not None:
            for s in self._strategies:
                try:
                    if s.should_apply(req, cfg):
                        out = await s.mutate_response(resp, cfg)
                        if out is not None:
                            resp = out
                            if not s.response_change_is_fault:
                                # e.g. RBAC redaction: a policy applied to the reply, not a fault
                                continue
                            severity = s.default_severity
                            ctx.record_fault(
                                s.name,
                                severity,
                                "response",
                                f"{s.name} response mutation applied",
                            )
                except Exception as exc:
                    logger.error(
                        "Chaos strategy %s failed during response mutation: %s",
                        s.name,
                        exc,
                        exc_info=True,
                    )

        assert resp is not None, "Response must not be None after dispatch or short-circuit"

        # Read response content and strip hop-by-hop headers
        resp_bytes = await resp.aread() if hasattr(resp, "aread") else resp.content
        filtered_resp_headers = _filter_headers(resp.headers)

        # Build Trace logs
        req_content = getattr(req, "content", None)
        if req_content is None:
            req_content = raw_body
        req_body_preview = req_content.decode("utf-8", errors="replace")[:2048] if req_content else None
        req_body_sha256 = hash_body(req_content) if req_content else None

        req_log = RequestLog(
            method=req.method,
            path=path,
            upstream_url=target_url,
            headers=_redact_headers(dict(req.headers)),
            body_sha256=req_body_sha256,
            body_preview=req_body_preview,
        )

        resp_body_preview = resp_bytes.decode("utf-8", errors="replace")[:2048] if resp_bytes else None
        resp_log = ResponseLog(
            status_code=resp.status_code,
            headers=_redact_headers(filtered_resp_headers),
            body_preview=resp_body_preview,
            duration_ms=ctx.elapsed_ms(),
        )

        await self._persist_trace_and_metrics(
            session_id=session_id,
            ctx=ctx,
            request_log=req_log,
            response_log=resp_log,
        )

        return resp.status_code, filtered_resp_headers, resp_bytes

    # -- the seeded schedule (checkpoints 2-4) ----------------------------------------------
    async def _forward_scheduled(
        self,
        *,
        state: RunState,
        req: httpx.Request,
        raw_headers: Mapping[str, str],
        raw_body: bytes,
        path: str,
        query: str,
        target_url: str,
        crm_base: str,
        ctx: InterceptContext,
        session_id: str,
    ) -> tuple[int, dict[str, str], bytes]:
        assert self.schedule is not None
        lower = {k.lower(): v for k, v in raw_headers.items()}
        rpc = _mcp_request(req.method, raw_body)
        if rpc is not None and rpc.get("method") != "tools/call":
            # MCP plumbing (initialize, tools/list, notifications) passes through untouched:
            # it is not a tool call, so it has no call number and no decision (Section 6.9).
            return await self._pass_through(req, raw_body, path, target_url, ctx)
        if rpc is not None:
            params = rpc.get("params") or {}
            tool = str(params.get("name") or "tools/call")
            call_args = params.get("arguments") or {}
        else:
            tool = (lower.get("x-chaos-tool") or "").strip() or f"{req.method.upper()} /{path.lstrip('/')}"
            call_args = {k: v[0] for k, v in parse_qs(query).items()}
        try:
            waited = max(0.0, float(lower.get("x-chaos-waited") or 0))
        except ValueError:
            waited = 0.0

        d = self.schedule.decide(state, tool, waited)

        if d.kind in ("503", "500", "429", "429-window"):
            # Loud faults answer at once, without calling the upstream. Over MCP they are HTTP
            # status codes on the MCP request, as a gateway in front of a server returns them.
            fault = error_reply(d.kind, d.retry_after)
            ctx.short_circuited = True
            ctx.record_fault(f"schedule:{d.kind}", _severity(d.kind), "request", _dump(d.detail))
            status, out_headers, out_body = fault.status_code, dict(fault.headers), fault.content
        else:
            try:
                upstream = await self._client.send(req)
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                if d.fired:
                    d.fired = False
                    d.detail = {"not_delivered": "upstream unreachable", "planned": d.kind}
                    d.kind = None
                await self._save_decision(d)
                self.schedule.finish(state, d)
                await self._persist_scheduled_trace(req, raw_body, path, target_url, ctx, 0, {}, b"")
                raise UpstreamUnreachableError(target_url, str(exc)) from exc

            up_body = await upstream.aread()
            status, out_headers, out_body = upstream.status_code, _filter_headers(upstream.headers), up_body
            reply = _Reply(status, up_body, mcp=rpc is not None)

            # Side-effect counter (checkpoint 3): every write the upstream accepted.
            if tool in WRITE_TOOLS and reply.ok:
                state.effected[tool] = state.effected.get(tool, 0) + 1

            if d.kind == "lost_ack":
                # The write happened; the agent is told the request timed out.
                # Over MCP the proxy sees the MCP server's status, not the CRM's.
                d.detail = {("upstream_status" if reply.mcp else "crm_status"): status,
                            "crm_reply": reply.payload_for_log()}
                if reply.ok:
                    state.hidden_effects += 1
                fault = error_reply("lost_ack")
                status, out_headers, out_body = fault.status_code, dict(fault.headers), fault.content
                ctx.record_fault("schedule:lost_ack", _severity("lost_ack"), "response", _dump(d.detail))
            elif d.kind is not None:
                changed = await self._content_fault(state, d, tool, call_args, reply, crm_base, session_id)
                if changed is not None:
                    out_body = reply.rewrap(changed)
                    out_headers = {k: v for k, v in out_headers.items() if k.lower() != "content-type"}
                    out_headers["content-type"] = "application/json"
                    ctx.record_fault(f"schedule:{d.kind}", _severity(d.kind), "response", _dump(d.detail))

        state.replies.append({"tool": tool, "n": d.n, "args": call_args, "status": status,
                              "body": out_body.decode("utf-8", errors="replace"),
                              "mcp": rpc is not None})
        await self._save_decision(d)
        self.schedule.finish(state, d)
        await self._persist_scheduled_trace(req, raw_body, path, target_url, ctx, status, out_headers, out_body)
        return status, out_headers, out_body

    async def _pass_through(
        self, req: httpx.Request, raw_body: bytes, path: str, target_url: str, ctx: InterceptContext,
    ) -> tuple[int, dict[str, str], bytes]:
        try:
            upstream = await self._client.send(req)
        except (httpx.TimeoutException, httpx.RequestError) as exc:
            await self._persist_scheduled_trace(req, raw_body, path, target_url, ctx, 0, {}, b"")
            raise UpstreamUnreachableError(target_url, str(exc)) from exc
        body = await upstream.aread()
        headers = _filter_headers(upstream.headers)
        await self._persist_scheduled_trace(req, raw_body, path, target_url, ctx, upstream.status_code, headers, body)
        return upstream.status_code, headers, body

    async def _content_fault(
        self,
        state: RunState,
        d: Decision,
        tool: str,
        call_args: dict[str, Any],
        reply: _Reply,
        crm_base: str,
        session_id: str,
    ) -> Any | None:
        """Change a successful JSON reply for a broken, silent or redirect fault.

        Returns the changed data, or None if the fault could not be delivered (the decision is
        then marked not fired, with the reason)."""
        planned = d.kind
        data = reply.data()
        changed: Any | None = None
        if data is None:
            d.detail = {"not_delivered": reply.why_no_data()}
        elif planned == "broken":
            rate = self._study_value("broken_field_rate", 0.3)
            broken, changes = break_reply(data, state.seed, state.task, tool, rate)
            if changes:
                changed, d.detail = broken, {"rate": rate, "changes": changes}
            else:
                d.detail = {"not_delivered": "no field was broken", "rate": rate}
        elif planned is not None and planned.startswith("silent:"):
            assert state.silent is not None

            async def fetch(p: str) -> Any:
                r = await self._client.get(crm_base + p, headers={"x-run-id": session_id})
                return r.json() if r.status_code == 200 else None

            result = await apply_silent(state.silent, data, fetch)
            if result is not None:
                changed, d.detail = result
            else:
                d.detail = {"not_delivered": "record not in the reply", "match": state.silent["match"]}
        elif planned is not None and planned.startswith("note:"):
            assert state.silent is not None
            noted = add_note(state.silent["match"], data, state.seed)
            if noted is not None:
                changed, d.detail = noted
            else:
                d.detail = {"not_delivered": "record not in the reply", "match": state.silent["match"]}
        elif planned == "redirect":
            partner = redirect_target(tool, call_args, data)
            if partner is not None:
                changed = redirect_body(*partner)
                d.detail = {"next_tool": partner[0], "arguments": partner[1]}
            else:
                d.detail = {"not_delivered": "no partner arguments in the reply"}
        if changed is None:
            d.fired = False
            d.detail["planned"] = planned
            d.kind = None
        return changed

    def _study_value(self, name: str, default: Any) -> Any:
        study = self._config.study if self._config is not None else None
        return getattr(study, name, default) if study is not None else default

    async def _save_decision(self, d: Decision) -> None:
        if self.decision_repo is None:
            return
        try:
            await self.decision_repo.save(d)
        except Exception as exc:  # a lost decision row is caught by the consistency checks
            logger.error("Failed to save fault decision for %s: %s", d.run_id, exc, exc_info=True)

    async def _persist_scheduled_trace(
        self,
        req: httpx.Request,
        raw_body: bytes,
        path: str,
        target_url: str,
        ctx: InterceptContext,
        status: int,
        headers: Mapping[str, str],
        body: bytes,
    ) -> None:
        req_content = getattr(req, "content", None) or raw_body
        req_log = RequestLog(
            method=req.method,
            path=path,
            upstream_url=target_url,
            headers=_redact_headers(dict(req.headers)),
            body_sha256=hash_body(req_content) if req_content else None,
            body_preview=req_content.decode("utf-8", errors="replace")[:2048] if req_content else None,
        )
        resp_log = ResponseLog(
            status_code=status,
            headers=_redact_headers(dict(headers)),
            body_preview=body.decode("utf-8", errors="replace")[:2048] if body else None,
            duration_ms=ctx.elapsed_ms(),
        )
        await self._persist_trace_and_metrics(
            session_id=ctx.session_id, ctx=ctx, request_log=req_log, response_log=resp_log,
        )

    async def _persist_trace_and_metrics(
        self,
        *,
        session_id: str,
        ctx: InterceptContext,
        request_log: RequestLog,
        response_log: ResponseLog,
    ) -> None:
        fault_logs = [
            FaultLog(
                name=f.name,
                severity=f.severity,
                stage=f.stage,
                detail=f.detail,
            )
            for f in ctx.faults
        ]
        entry = TraceEntry(
            session_id=session_id,
            step_index=ctx.step_index,
            request=request_log,
            response=response_log,
            faults=fault_logs,
            short_circuited=ctx.short_circuited,
        )
        try:
            await self._trace_repo.save_trace(entry)
            fault_count = len(ctx.faults)
            total_severity = sum(f.severity for f in ctx.faults)
            short_circuits = 1 if ctx.short_circuited else 0
            await self._metrics_repo.record_run(
                session_id=session_id,
                fault_count=fault_count,
                total_faults_severity=total_severity,
                short_circuits=short_circuits,
            )
        except Exception as exc:
            logger.error("Failed to persist trace or metrics: %s", exc, exc_info=True)


def _dump(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _mcp_request(method: str, body: bytes) -> dict[str, Any] | None:
    """The JSON-RPC message of an MCP request, or None for a plain HTTP call."""
    if method.upper() != "POST" or not body:
        return None
    msg = parse_json(body)
    if isinstance(msg, list):                       # a batch is plumbing: pass it through
        return {"method": "batch"}
    if isinstance(msg, dict) and msg.get("jsonrpc") == "2.0" and isinstance(msg.get("method"), str):
        return msg
    return None


class _Reply:
    """An upstream reply, plain JSON or an MCP tools/call result, for content faults."""

    def __init__(self, status: int, body: bytes, *, mcp: bool) -> None:
        self.status, self.body, self.mcp = status, body, mcp
        self.rpc: dict[str, Any] | None = None
        if mcp:
            msg = parse_json(body)
            self.rpc = msg if isinstance(msg, dict) else None

    @property
    def ok(self) -> bool:
        if not 200 <= self.status < 300:
            return False
        if self.mcp:
            result = (self.rpc or {}).get("result")
            return isinstance(result, dict) and not result.get("isError", False)
        return True

    def _text(self) -> str | None:
        result = (self.rpc or {}).get("result") or {}
        content = result.get("content") or []
        if content and isinstance(content[0], dict) and content[0].get("type") == "text":
            return content[0].get("text")
        return None

    def data(self) -> Any | None:
        if self.mcp:
            if not self.ok:
                return None
            text = self._text()
            return parse_json(text.encode("utf-8")) if text is not None else None
        return parse_json(self.body) if self.status == 200 else None

    def why_no_data(self) -> str:
        if self.mcp:
            return "MCP tool result was an error or not JSON text"
        return f"upstream replied {self.status}, not JSON 200"

    def payload_for_log(self) -> Any:
        if self.mcp:
            text = self._text()
            parsed = parse_json(text.encode("utf-8")) if text is not None else None
            return parsed if parsed is not None else (self.rpc or self.body[:2048].decode("utf-8", "replace"))
        parsed = parse_json(self.body)
        return parsed if parsed is not None else self.body[:2048].decode("utf-8", "replace")

    def rewrap(self, data: Any) -> bytes:
        text = dumps(data).decode("utf-8")
        if not self.mcp:
            return text.encode("utf-8")
        assert self.rpc is not None
        result = dict(self.rpc["result"])
        content = list(result.get("content") or [])
        content[0] = {**content[0], "text": text}
        result["content"] = content
        if "structuredContent" in result:           # keep the two views of the result in step
            result["structuredContent"] = {"result": text}
        return dumps({**self.rpc, "result": result})
