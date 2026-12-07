"""ASGI middleware: request IDs and the streaming upload size limit."""

from __future__ import annotations

import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.errors import ApiError, error_response

# Room for the multipart headers around the file, so a file of exactly the limit fits.
MULTIPART_OVERHEAD = 64 * 1024


class RequestIdMiddleware:
    """Give every request an ID: in request.state, the X-Request-ID header and 500 messages."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        rid = uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = rid

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = [*message["headers"], (b"x-request-id", rid.encode())]
            await send(message)

        await self.app(scope, receive, send_with_id)


class BodySizeLimitMiddleware:
    """Reject uploads over the limit while they stream in, not after they are fully received.

    A Content-Length over the limit is refused before reading anything. Otherwise (chunked
    uploads, or a lying header) bytes are counted as they arrive and reading stops at the limit.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_body = max_bytes + MULTIPART_OVERHEAD
        self.message = f"File is over {max_bytes // (1024 * 1024)} MB"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        length = dict(scope["headers"]).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.max_body:
            await error_response(413, "file_too_large", self.message)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body:
                    # Handled by the ApiError handler like any other error.
                    raise ApiError(413, "file_too_large", self.message)
            return message

        await self.app(scope, limited_receive, send)
