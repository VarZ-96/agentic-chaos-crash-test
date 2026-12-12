"""Run registration and per-run state (checkpoint 2).

POST /v1/chaos/runs                   register a run: {"run_id", "task", "condition", "seed"}
GET  /v1/chaos/runs/{run_id}          counters, virtual clock, side-effect counter
GET  /v1/chaos/runs/{run_id}/decisions   the run's fault_decisions rows, in order
GET  /v1/chaos/runs/{run_id}/replies     what the proxy returned for each scheduled call
DELETE /v1/chaos/runs/{run_id}           forget the run: its later calls are refused (400)
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from app.api import deps

if TYPE_CHECKING:
    from app.services.proxy_service import ProxyService

router = APIRouter(prefix="/chaos/runs", tags=["chaos-runs"])


class RunRegistration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(min_length=1, max_length=200)
    task: str
    condition: str
    seed: int = Field(ge=1)


def _schedule(proxy_service: ProxyService):
    if proxy_service.schedule is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No fault schedule is loaded")
    return proxy_service.schedule


@router.post("", status_code=status.HTTP_201_CREATED)
async def register_run(
    body: RunRegistration,
    proxy_service: ProxyService = Depends(deps.get_proxy_service),
) -> dict[str, Any]:
    schedule = _schedule(proxy_service)
    try:
        state = schedule.register(body.run_id, body.task, body.condition, body.seed)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return state.summary()


@router.get("/{run_id}")
async def get_run(
    run_id: str,
    proxy_service: ProxyService = Depends(deps.get_proxy_service),
) -> dict[str, Any]:
    state = _schedule(proxy_service).get(run_id)
    if state is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"run {run_id} is not registered")
    return state.summary()


@router.get("/{run_id}/decisions")
async def get_decisions(
    run_id: str,
    proxy_service: ProxyService = Depends(deps.get_proxy_service),
) -> list[dict[str, Any]]:
    if proxy_service.decision_repo is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No decision store")
    return await proxy_service.decision_repo.list_for_run(run_id)


@router.get("/{run_id}/replies")
async def get_replies(
    run_id: str,
    proxy_service: ProxyService = Depends(deps.get_proxy_service),
) -> list[dict[str, Any]]:
    state = _schedule(proxy_service).get(run_id)
    if state is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"run {run_id} is not registered")
    return state.replies


@router.delete("/{run_id}")
async def forget_run(
    run_id: str,
    proxy_service: ProxyService = Depends(deps.get_proxy_service),
) -> dict[str, Any]:
    """The runner forgets each run once collected (and at once after its time limit), so the
    proxy's memory stays small and a run that overran cannot reach the CRM any more."""
    return {"run_id": run_id, "forgotten": _schedule(proxy_service).forget(run_id)}
