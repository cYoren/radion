"""Which web pages may talk to this server.

A browser sends requests on behalf of any page it has open, and the console has
no login of its own on a workstation, so reaching the port is not proof that the
console sent the request. Two checks run before any route, mount or handler:

* **Host.** A page on ``evil.example`` can point its own name at 127.0.0.1 (DNS
  rebinding) and then read answers as if it were the console. The browser still
  sends the name it used, so a name this install does not answer to is refused,
  for reads as well as writes. The port is not compared: a published container
  port or an SSH tunnel changes it, and it says nothing about who is asking.
* **Origin.** A page on another site can send a request without reading the
  answer. When ``Origin`` or ``Sec-Fetch-Site`` says that the page is not this
  console, the request is refused. Another port on the same machine is another
  origin. The one exception is a link that opens a console page.

A request with neither header is let through once its Host is accepted. Command
line tools and scripts send neither. Every current browser sends ``Origin`` with
a cross-site write and a page cannot remove it, so its absence does not hide one.

A valid API key replaces the Host check, not the Origin check: a rebound page
does not know the key, and scripts on other machines already prove themselves
with it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from urllib.parse import urlsplit

from radion.config import Settings, host_name

_DEFAULT_PORTS = {"http": 80, "https": 443}
_READS = frozenset({"GET", "HEAD"})
_OWN_SITE = frozenset({"same-origin", "none"})

HOST_REFUSED = (
    "This address is not a name that this radion console answers to. Open it at "
    "http://localhost or http://127.0.0.1 with the same port. If you serve radion to other "
    "machines, set RADION_ALLOWED_HOSTS to the names or addresses they use, separated by "
    "commas, and restart. A reverse proxy must pass the original Host header."
)
ORIGIN_REFUSED = (
    "This request came from a page that is not this radion console, so nothing was changed. "
    "If you did this in the console itself, the reverse proxy in front of it must pass the "
    "original Host header, including the port."
)


def _authority(value: str) -> tuple[str, int | None] | None:
    """``host[:port]`` as a comparable pair, or None when it is not one."""
    match = re.fullmatch(r"(\[[0-9A-Fa-f:.]+\]|[^\s:/@\[\]]+)(?::(\d{1,5}))?", value)
    if match is None:
        return None
    return host_name(match[1]), int(match[2]) if match[2] else None


def _same_origin(origin: str, host: tuple[str, int | None]) -> bool:
    """The scheme is not compared: behind TLS termination this process sees http."""
    scheme, _, rest = origin.partition("://")
    default = _DEFAULT_PORTS.get(scheme.lower())
    page = _authority(rest)
    if default is None or page is None:  # "null", an extension, or malformed
        return False
    return (page[0], page[1] or default) == (host[0], host[1] or default)


def allowed_hosts(settings: Settings) -> frozenset[str]:
    """Loopback names, plus every name the operator wrote in the settings."""
    names = {"localhost", "127.0.0.1", "::1"}
    # A wildcard bind is an instruction to the socket, not a name.
    names |= {host_name(settings.host)} - {"0.0.0.0", "::", ""}
    names |= {host_name(urlsplit(settings.public_base_url).hostname or "")} - {""}
    return frozenset(names | set(settings.allowed_host_names))


class OriginGuard:
    """Raw ASGI, outside the router, so no route can be added without it."""

    def __init__(
        self,
        app,  # noqa: ANN001 - ASGI app
        settings: Callable[[], Settings],
        has_api_key: Callable[[str | None, str | None], bool],
    ) -> None:
        self.app = app
        self.settings = settings
        self.has_api_key = has_api_key

    def _refusal(self, scope: dict) -> str | None:
        headers: dict[str, list[str]] = {}
        for key, value in scope.get("headers") or []:
            headers.setdefault(key.decode("latin-1").lower(), []).append(value.decode("latin-1"))

        def first(name: str) -> str | None:
            return headers.get(name, [None])[0]

        read = scope.get("method") in _READS and scope["type"] == "http"
        hosts = headers.get("host", [])
        host = _authority(hosts[0]) if len(hosts) == 1 else None
        known = host is not None and host[0] in allowed_hosts(self.settings())
        # Liveness says "ok" and nothing else, and a supervisor probes it by address.
        liveness = read and scope.get("path") == "/healthz"
        if not (known or liveness or self.has_api_key(first("x-api-key"), first("authorization"))):
            return HOST_REFUSED

        foreign_origin = any(
            host is None or not _same_origin(origin, host) for origin in headers.get("origin", [])
        )
        foreign_site = any(site not in _OWN_SITE for site in headers.get("sec-fetch-site", []))
        link = read and not foreign_origin and first("sec-fetch-mode") == "navigate"
        if (foreign_origin or foreign_site) and not link:
            return ORIGIN_REFUSED
        return None

    async def __call__(self, scope: dict, receive, send) -> None:  # noqa: ANN001
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        refusal = self._refusal(scope)
        if refusal is not None:
            if scope["type"] == "websocket":
                await receive()
                await send({"type": "websocket.close", "code": 1008})
                return
            body = json.dumps({"detail": refusal}).encode()
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"cache-control", b"no-store"),
            ]
            await send({"type": "http.response.start", "status": 403, "headers": headers})
            await send(
                {"type": "http.response.body", "body": b"" if scope["method"] == "HEAD" else body}
            )
            return

        async def send_unframed(message: dict) -> None:
            # Inside another site's frame, a click on "Sign" is the console's own
            # request and passes both checks. So no other site may frame it.
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [
                        *message.get("headers", []),
                        (b"content-security-policy", b"frame-ancestors 'self'"),
                    ],
                }
            await send(message)

        await self.app(scope, receive, send_unframed)


__all__ = ["HOST_REFUSED", "ORIGIN_REFUSED", "OriginGuard", "allowed_hosts"]
