import asyncio

from starlette.requests import Request
from starlette.responses import Response

from interfaces.http.request_limits import request_size_limit


def request_with_length(value):
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/v1/agents/runs",
        "headers": [(b"content-length", value)],
        "query_string": b"",
        "server": ("test", 80),
        "client": ("test", 1),
        "scheme": "http",
        "http_version": "1.1",
    })


def test_http_request_limit_rejects_oversized_content_length(monkeypatch):
    monkeypatch.setenv("MAX_HTTP_REQUEST_BODY_BYTES", "1024")
    called = []

    async def call_next(request):
        called.append(True)
        return Response("ok")

    result = asyncio.run(request_size_limit(request_with_length(b"1025"), call_next))

    assert result.status_code == 413
    assert called == []


def test_http_request_limit_rejects_invalid_content_length():
    async def call_next(request):
        return Response("ok")

    result = asyncio.run(request_size_limit(request_with_length(b"invalid"), call_next))

    assert result.status_code == 400


def test_http_request_limit_allows_payload_within_limit(monkeypatch):
    monkeypatch.setenv("MAX_HTTP_REQUEST_BODY_BYTES", "1024")

    async def call_next(request):
        return Response("ok")

    result = asyncio.run(request_size_limit(request_with_length(b"1024"), call_next))

    assert result.status_code == 200
