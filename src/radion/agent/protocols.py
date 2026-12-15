"""Read protocols: the method an agent follows, in a file a radiologist can edit.

A protocol is a Markdown file with YAML frontmatter — the Agent Skills shape
already used by ``skills/radiology-read/SKILL.md`` and listed in
``docs/REUSE.md``. ``name`` and ``description`` are required, ``author`` and
``version`` are optional, and any other key is ignored rather than fatal: a
protocol written for another harness must still load here.

Two roots, packaged first:

* ``src/radion/protocols/*.md`` — the defaults that ship with radion; the
  scripted policy's own steps written down so they can be read and changed;
* ``<data root>/protocols/*.md`` — where a site or a radiologist adds one, or
  overrides a packaged one **by name**. ``RADION_PROTOCOLS_DIR`` points that
  directory somewhere else.

A file that cannot be read is listed with the reason and never raises: a typo in
one protocol must not take the reading room down. A repository of protocols is
not a place where one bad file wins.

This is not ``radion.harness.templates``. A template says which sections a
report of an exam type must cover and what was not checked; a protocol says how
to do the read. Both are files; neither replaces the other.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

from radion.config import Settings, get_settings
from radion.platform import paths as platform_paths

PROTOCOL_DIR_ENV = "RADION_PROTOCOLS_DIR"
PROTOCOL_SUFFIX = ".md"
PACKAGED_DIR = Path(__file__).resolve().parents[1] / "protocols"

ProtocolSource = Literal["packaged", "site"]


class ReadProtocol(BaseModel):
    """One protocol file, parsed or explained.

    ``error`` is set instead of raised: a malformed file stays in the list, with
    what is wrong with it, so the radiologist can fix it where it lives.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str = ""
    body: str = ""
    author: str | None = None
    version: str | None = None
    source: ProtocolSource = "packaged"
    path: str = ""
    overrides: bool = False
    error: str | None = None

    @property
    def usable(self) -> bool:
        return self.error is None

    def as_dict(self) -> dict:
        payload = self.model_dump(mode="json")
        payload["usable"] = self.usable
        return payload


def site_dir(settings: Settings | None = None) -> Path:
    """Where a site or a user puts protocols: the data root, unless overridden."""
    override = os.environ.get(PROTOCOL_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    current = settings or get_settings()
    return (current.desktop_root or platform_paths.data_root()) / "protocols"


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _frontmatter(text: str) -> tuple[dict | None, str, str | None]:
    """Split frontmatter from body. Returns ``(meta, body, error)``, never raising."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text.strip(), "missing YAML frontmatter (the file must start with ---)"
    closing = next(
        (index for index, line in enumerate(lines[1:], start=1) if line.strip() in ("---", "...")),
        None,
    )
    if closing is None:
        return None, text.strip(), "frontmatter is not closed with a second ---"
    body = "\n".join(lines[closing + 1 :]).strip()
    try:
        meta = yaml.safe_load("\n".join(lines[1:closing])) or {}
    except yaml.YAMLError as exc:
        reason = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        return None, body, f"frontmatter is not valid YAML ({reason})"
    if not isinstance(meta, dict):
        return None, body, "frontmatter must be a YAML mapping, not a list or a scalar"
    return meta, body, None


def read_protocol_file(path: Path, *, source: ProtocolSource) -> ReadProtocol:
    """Parse one file. A file that cannot be parsed comes back with its reason."""
    stem = path.stem
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return ReadProtocol(
            name=stem,
            source=source,
            path=str(path),
            error=f"cannot read the file ({exc.__class__.__name__}: {exc.strerror or exc})",
        )
    meta, body, error = _frontmatter(text)
    meta = meta or {}
    name = _clean(meta.get("name")) or stem
    description = _clean(meta.get("description")) or ""
    if error is None:
        problems: list[str] = []
        if not _clean(meta.get("name")):
            problems.append("missing 'name' in the frontmatter")
        if not description:
            problems.append("missing 'description' in the frontmatter")
        if not body:
            problems.append("empty body: the file has no method text")
        error = "; ".join(problems) or None
    return ReadProtocol(
        name=name,
        description=description,
        body=body,
        author=_clean(meta.get("author")),
        version=_clean(meta.get("version")),
        source=source,
        path=str(path),
        error=error,
    )


def _files(directory: Path) -> list[Path]:
    try:
        if not directory.is_dir():
            return []
        return sorted(path for path in directory.glob(f"*{PROTOCOL_SUFFIX}") if path.is_file())
    except OSError:
        # An unreadable mount is "no protocols here", not a crash in the console.
        return []


def list_protocols(settings: Settings | None = None) -> list[ReadProtocol]:
    """Every protocol, packaged first, then the site's own, one per name.

    A usable site file with the same ``name`` replaces the packaged one in place
    and is marked ``overrides``, so the list shows the method that would actually
    run. A *malformed* site file never replaces a working default: it is listed
    after the defaults, with its reason, and the packaged method stays runnable.
    """
    packaged = [read_protocol_file(path, source="packaged") for path in _files(PACKAGED_DIR)]
    site = [read_protocol_file(path, source="site") for path in _files(site_dir(settings))]
    usable_site: dict[str, ReadProtocol] = {}
    broken_site: list[ReadProtocol] = []
    for entry in site:
        if entry.usable:
            usable_site[entry.name] = entry
        else:
            broken_site.append(entry)
    listed: list[ReadProtocol] = []
    for entry in packaged:
        winner = usable_site.pop(entry.name, None)
        listed.append(
            winner.model_copy(update={"overrides": True}) if winner is not None else entry
        )
    listed.extend(usable_site.values())
    listed.extend(broken_site)
    return listed


def resolve(name: str | None, settings: Settings | None = None) -> ReadProtocol | None:
    """The protocol a run may actually follow, or ``None``.

    A malformed file never resolves, even when its ``name`` matches: running a
    method whose own file says it is broken is worse than saying it is broken.
    """
    wanted = (name or "").strip()
    if not wanted:
        return None
    for entry in list_protocols(settings):
        if entry.name == wanted and entry.usable:
            return entry
    return None


def method_block(protocol: ReadProtocol) -> str:
    """A protocol as the block injected into the runner's first message."""
    return f"Read protocol: {protocol.name}\n{protocol.description}\n\n{protocol.body}"


__all__ = [
    "PACKAGED_DIR",
    "PROTOCOL_DIR_ENV",
    "PROTOCOL_SUFFIX",
    "ReadProtocol",
    "list_protocols",
    "method_block",
    "read_protocol_file",
    "resolve",
    "site_dir",
]
