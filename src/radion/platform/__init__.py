"""The one place radion is allowed to care which operating system it runs on.

Feature code imports from these modules instead of asking ``sys.platform`` or
``os.name``; ``tests/test_platform_boundary.py`` fails the build when a platform
check appears anywhere else in ``src/radion``. That single rule is what keeps
Linux, Windows and macOS from drifting apart as the pipeline grows.

Nothing here fabricates a number. Where the OS cannot tell us something (for
example peak resident memory on a Windows build without PSAPI), the answer is
``None`` and the caller records an absent value, which is honest.
"""

from __future__ import annotations

from radion.platform import desktop, fs, paths, process

__all__ = ["desktop", "fs", "paths", "process"]
