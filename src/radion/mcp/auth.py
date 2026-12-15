"""Authentication for the HTTP MCP transport.

``stdio`` inherits the trust of the process that started it: whoever can spawn the
server can already read the database. The HTTP transport is different, so it
carries the same credential as the JSON API - ``X-API-Key: <key>`` or
``Authorization: Bearer <key>`` - and refuses to start without one.
"""

from __future__ import annotations

from radion.security import secrets_match

_JSON = b"application/json"


def _header(scope: dict, name: str) -> bytes:
    """Raw header value: headers travel as latin-1, so compare bytes, not text."""
    wanted = name.encode("latin-1")
    for key, value in scope.get("headers") or []:
        if key.lower() == wanted:
            return value
    return b""


class ApiKeyMiddleware:
    """Reject any HTTP request that does not carry the configured API key.

    Raw ASGI so it composes with whatever Starlette app the MCP SDK builds.
    An empty ``expected`` key rejects everything: the server refuses to start
    without one, and if it ever gets here it fails closed.
    """

    def __init__(self, app, expected: str) -> None:  # noqa: ANN001 - ASGI app
        self.app = app
        self.expected = expected or ""

    async def __call__(self, scope: dict, receive, send) -> None:  # noqa: ANN001
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        given = _header(scope, "x-api-key")
        if not given:
            authorization = _header(scope, "authorization")
            if authorization.lower().startswith(b"bearer "):
                given = authorization[7:].strip()

        if secrets_match(given, self.expected):
            await self.app(scope, receive, send)
            return

        body = b'{"error":"invalid or missing API key"}'
        if scope.get("method") == "HEAD":
            body = b""
        await send(
            {
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    (b"content-type", _JSON),
                    (b"content-length", str(len(body)).encode()),
                    (b"www-authenticate", b'Bearer realm="radion"'),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = ["ApiKeyMiddleware"]
