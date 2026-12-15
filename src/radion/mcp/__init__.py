"""MCP surface for the agent harness. See ``docs/AGENT-HARNESS-BRIEF.md``.

The SDK is imported lazily: ``radion.mcp.session`` and ``radion.mcp.tools`` are
usable without the ``mcp`` extra (the tests and the Python API do not need it).
"""

from __future__ import annotations

__all__ = ["build_server", "run_mcp"]


def __getattr__(name: str):
    if name in __all__:
        from . import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
