"""The one rule that keeps three operating systems from drifting apart.

Every platform difference lives in ``src/radion/platform/``. This test greps the
rest of the package and fails if a platform check appears anywhere else, so a
future change cannot quietly reintroduce the class of bug this package removed -
a POSIX-only import or path that breaks on Windows and is only discovered at a
customer's first launch.

Each forbidden pattern carries the replacement, because the failure message is
the documentation.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "radion"
PLATFORM_DIR = SRC / "platform"

FORBIDDEN = (
    (r"sys\.platform", "radion.platform.paths.current_system()"),
    (r"\bos\.name\b", "radion.platform (paths / fs / process)"),
    (r"\bimport resource\b", "radion.platform.process.cpu_and_peak_rss()"),
    (r"win32", "radion/platform/"),
    (r"darwin", "radion/platform/"),
    (r"platform\.system\(\)", "radion.platform.process.platform_name()"),
    (r"/var/lib/radion", "radion.platform.paths.default_*"),
)


def _feature_sources() -> list[Path]:
    files = []
    for path in sorted(SRC.rglob("*.py")):
        if PLATFORM_DIR in path.parents:
            continue
        files.append(path)
    return files


def test_platform_package_is_the_only_place_that_asks_the_os():
    offenders: list[str] = []
    for path in _feature_sources():
        text = path.read_text(encoding="utf-8")
        for pattern, replacement in FORBIDDEN:
            for match in re.finditer(pattern, text):
                line = text.count("\n", 0, match.start()) + 1
                offenders.append(
                    f"{path.relative_to(SRC.parent.parent)}:{line}: {match.group(0)!r} "
                    f"-> use {replacement}"
                )
    assert not offenders, "platform checks belong in radion/platform/:\n" + "\n".join(offenders)


def test_the_scan_actually_looks_at_the_package():
    # A glob that silently matches nothing would make the test above vacuous.
    files = _feature_sources()
    assert len(files) > 50, f"expected the radion package, found {len(files)} files"
    assert (PLATFORM_DIR / "paths.py").is_file()
    assert (PLATFORM_DIR / "process.py").is_file()
    assert (PLATFORM_DIR / "fs.py").is_file()


@pytest.mark.parametrize("pattern,_replacement", FORBIDDEN)
def test_each_rule_would_catch_a_violation(pattern, _replacement):
    # Guards against a pattern that no longer matches the thing it names.
    samples = {
        r"sys\.platform": "if sys.platform == 'win32':",
        r"\bos\.name\b": "if os.name == 'nt':",
        r"\bimport resource\b": "import resource",
        r"win32": "sys.platform == 'win32'",
        r"darwin": "sys.platform == 'darwin'",
        r"platform\.system\(\)": "platform.system()",
        r"/var/lib/radion": "Path('/var/lib/radion/artifacts')",
    }
    assert re.search(pattern, samples[pattern])


def test_every_text_file_names_an_encoding():
    """Windows defaults text IO to cp1252, not UTF-8.

    A pack manifest with "pi" or an accented reviewer name raises
    UnicodeEncodeError at write time on Windows and nowhere else, which is
    exactly the failure that looks like "radion is broken on Windows" and is
    really a missing keyword.
    """
    offenders = []
    for path in _feature_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            attribute_call = isinstance(func, ast.Attribute)
            name = func.attr if attribute_call else getattr(func, "id", "")
            if name in ("write_text", "read_text"):
                if not any(keyword.arg == "encoding" for keyword in node.keywords):
                    offenders.append(f"{path.relative_to(SRC.parent.parent)}:{node.lineno}: {name}()")
                continue
            if name != "open":
                continue
            if not attribute_call:
                # open(path) / open(path, mode): the mode is the second argument.
                mode = _mode_of(node, index=1) or "r"
            else:
                # Path.open(mode) puts the mode first; Image.open(path) and
                # tarfile.open(path) put a path there, and open the file
                # themselves, so they are not this rule's business.
                mode = _mode_of(node, index=0)
                if mode is None:
                    continue
            if "b" in mode:
                continue
            if not any(keyword.arg == "encoding" for keyword in node.keywords):
                offenders.append(f"{path.relative_to(SRC.parent.parent)}:{node.lineno}: open()")
    assert not offenders, "text IO must name encoding='utf-8':\n" + "\n".join(offenders)


def _mode_of(node: ast.Call, *, index: int) -> str | None:
    """The mode string of an ``open`` call, or None when it cannot be read."""
    if len(node.args) > index and isinstance(node.args[index], ast.Constant):
        value = node.args[index].value
        if isinstance(value, str) and re.fullmatch(r"[rwxabt+]+", value):
            return value
    for keyword in node.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            value = keyword.value.value
            if isinstance(value, str):
                return value
    return None
