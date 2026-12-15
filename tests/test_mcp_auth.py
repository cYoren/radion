"""MCP HTTP transport authentication.

The stdio transport needs no credential: it inherits the trust of the process that
started it. Anything reachable over a socket does, which is what these tests pin.
"""

from __future__ import annotations

import asyncio

import pytest

# The MCP extra is optional (``pip install -e ".[mcp]"``); without it the server
# module cannot import, and a collection error is not a useful answer.
pytest.importorskip("mcp")

from radion.config import reset_settings_cache  # noqa: E402
from radion.mcp.auth import ApiKeyMiddleware  # noqa: E402
from radion.mcp.server import run_mcp  # noqa: E402

KEY = "sekret"


class _Recorder:
    """Minimal ASGI app that records whether the request reached the tool surface."""

    def __init__(self) -> None:
        self.called = False

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        self.called = True
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


class _Response:
    def __init__(self) -> None:
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = b""

    async def __call__(self, message: dict) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.headers = {k.decode(): v.decode() for k, v in message["headers"]}
        elif message["type"] == "http.response.body":
            self.body += message.get("body", b"")


def call(headers: list[tuple[bytes, bytes]], expected: str = KEY) -> tuple[_Recorder, _Response]:
    """Drive the ASGI middleware directly: no server, no async test plugin needed."""
    inner = _Recorder()
    response = _Response()

    async def run() -> None:
        scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": headers}
        await ApiKeyMiddleware(inner, expected=expected)(scope, None, response)

    asyncio.run(run())
    return inner, response


def test_request_without_a_key_is_rejected():
    inner, response = call([])
    assert response.status == 401
    assert inner.called is False
    assert response.headers["www-authenticate"].startswith("Bearer")


def test_wrong_key_is_rejected():
    inner, response = call([(b"x-api-key", b"nope")])
    assert response.status == 401
    assert inner.called is False


def test_x_api_key_is_accepted():
    inner, response = call([(b"x-api-key", KEY.encode())])
    assert response.status == 200
    assert inner.called is True


def test_bearer_token_is_accepted():
    inner, response = call([(b"authorization", b"Bearer " + KEY.encode())])
    assert response.status == 200
    assert inner.called is True


def test_empty_expected_key_rejects_everything():
    inner, response = call([], expected="")
    assert response.status == 401
    assert inner.called is False


def test_non_http_scopes_pass_through():
    reached = False

    async def inner(scope, receive, send) -> None:  # noqa: ANN001
        nonlocal reached
        reached = True

    async def run() -> None:
        await ApiKeyMiddleware(inner, expected=KEY)({"type": "lifespan"}, None, None)

    asyncio.run(run())
    assert reached is True


def test_http_transport_refuses_to_start_without_a_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RADION_API_KEY", "")
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "a"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "w"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path))
    reset_settings_cache()
    try:
        # Returns before binding a socket, so this is safe to call in-process.
        assert run_mcp("streamable-http") == 2
    finally:
        reset_settings_cache()


def test_non_ascii_key_is_a_mismatch_not_a_crash():
    # hmac.compare_digest raises TypeError on non-ASCII str, which used to turn a
    # malformed header into a 500. Any bytes must be a plain mismatch.
    inner, response = call([(b"x-api-key", "këy".encode())])
    assert response.status == 401
    assert inner.called is False


def test_non_ascii_configured_key_still_matches():
    inner, response = call([(b"x-api-key", "clé-secrète".encode())], expected="clé-secrète")
    assert response.status == 200
    assert inner.called is True
