"""Credential comparison.

``hmac.compare_digest`` raises ``TypeError`` on ``str`` arguments that contain
non-ASCII characters, and both credentials here can legitimately do that: a
console password typed on a phone keyboard, or a header value that arrived as
latin-1. Comparing bytes keeps the comparison constant time and turns a weird
password into a failed login instead of a 500.
"""

from __future__ import annotations

import hmac


def _as_bytes(value: str | bytes) -> bytes:
    if isinstance(value, bytes):
        return value
    return value.encode("utf-8", "surrogateescape")


def secrets_match(given: str | bytes | None, expected: str | bytes | None) -> bool:
    """Constant-time comparison of two secrets, ASCII or not, bytes or str."""
    if not given or not expected:
        return False
    return hmac.compare_digest(_as_bytes(given), _as_bytes(expected))


__all__ = ["secrets_match"]
