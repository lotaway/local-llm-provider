import os

from fastapi import Request
from fastapi.responses import JSONResponse


def max_request_body_bytes() -> int:
    try:
        value = int(os.getenv("MAX_HTTP_REQUEST_BODY_BYTES", "67108864"))
    except (TypeError, ValueError):
        value = 67108864
    return min(max(value, 1024), 67108864)


async def request_size_limit(request: Request, call_next):
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            return JSONResponse(status_code=400, content={"detail": "invalid_content_length"})
        if length < 0:
            return JSONResponse(status_code=400, content={"detail": "invalid_content_length"})
        if length > max_request_body_bytes():
            return JSONResponse(status_code=413, content={"detail": "request_body_too_large"})
    return await call_next(request)
