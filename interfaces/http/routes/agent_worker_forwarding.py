import asyncio
import math
import os
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException, Response


_HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-connection",
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


async def forward_run_request(request, run_id: str, manager):
    owner_id = await _runtime_owner_worker_id(manager, run_id)
    worker_id = str(getattr(manager, "runtime_worker_id", "") or "")
    if not owner_id or owner_id == worker_id:
        return None

    registry = getattr(manager, "runtime_worker_registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Run owner worker is unavailable")

    secret = os.getenv("AGENT_HOST_INTERNAL_TOKEN", "").strip()
    if len(secret) < 32:
        raise HTTPException(status_code=503, detail="Runtime worker forwarding requires a 32-character internal token")
    if request.headers.get("x-agent-host-forward-token") == secret:
        raise HTTPException(status_code=503, detail="Request reached a non-owner Runtime worker")

    try:
        worker = await asyncio.to_thread(registry.get, owner_id)
    except Exception as error:
        raise HTTPException(status_code=503, detail="Runtime worker directory is unavailable") from error
    if not isinstance(worker, dict) or worker.get("status") != "online":
        raise HTTPException(status_code=503, detail="Run owner worker is offline")

    base_url = str(worker.get("base_url") or "").rstrip("/")
    parsed_url = urlsplit(base_url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
        or parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise HTTPException(status_code=503, detail="Run owner worker endpoint is invalid")

    try:
        timeout = float(os.getenv("AGENT_HOST_FORWARD_TIMEOUT_SECONDS", "30"))
    except (TypeError, ValueError):
        timeout = 30
    if not math.isfinite(timeout) or not 0 < timeout <= 300:
        timeout = 30

    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
    }
    headers["X-Agent-Host-Forward-Token"] = secret
    headers["X-Agent-Host-Forwarded-By"] = worker_id

    try:
        async with httpx.AsyncClient(
            trust_env=False,
            timeout=timeout,
            follow_redirects=False,
        ) as client:
            upstream = await client.request(
                request.method,
                f"{base_url}{request.url.path}",
                params=request.query_params,
                content=await request.body(),
                headers=headers,
            )
    except httpx.RequestError as error:
        raise HTTPException(status_code=503, detail="Run owner worker could not be reached") from error

    response_headers = {
        key: value
        for key, value in upstream.headers.items()
        if key.lower() not in _HOP_BY_HOP_HEADERS
    }
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers=response_headers,
    )


async def _runtime_owner_worker_id(manager, run_id: str) -> str | None:
    local = getattr(manager, "runs", {}).get(run_id)
    owner_id = local.get("runtime_owner_worker_id") if isinstance(local, dict) else None
    if getattr(manager, "run_store_backend", "file") != "redis":
        return str(owner_id) if owner_id else None

    store = getattr(manager, "shared_run_store", None)
    if store is None:
        raise HTTPException(status_code=503, detail="Shared Run state is unavailable")
    try:
        stored = await asyncio.to_thread(store.get, run_id)
    except Exception as error:
        raise HTTPException(status_code=503, detail="Shared Run state is unavailable") from error
    if stored is not None:
        _, snapshot = stored
        if isinstance(snapshot, dict) and snapshot.get("runtime_owner_worker_id"):
            owner_id = snapshot["runtime_owner_worker_id"]
    return str(owner_id) if owner_id else None
