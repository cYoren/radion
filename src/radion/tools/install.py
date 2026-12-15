"""Install a tool plugin without pip, a network or a new dependency.

A wheel is a zip file with its own metadata. That is all this module needs: it
reads the wheel's ``METADATA`` (distribution name and version) and its
``entry_points.txt``, refuses a package that declares no ``radion.tools`` entry
point, and unpacks the archive into ``<plugins>/<dist-name>-<version>/``.

Discovery then reads that folder back through ``importlib.metadata`` (see
``radion.tools.registry``), so the core never imports a plugin module it was not
told about and never has to know that pip exists.

Why not pip: the desktop bundle ships no compiler, no virtualenv and no network,
and a plugin must not be able to add, remove or upgrade the core's dependencies
(ADR 0009). Unpacking a wheel cannot touch site-packages, cannot run a build
backend and cannot pull anything.

Layout::

    plugins/
      radion-demo-plugin-0.1.0/            # UnpackedPlugin root (on sys.path)
        radion_demo_plugin/__init__.py
        radion_demo_plugin-0.1.0.dist-info/
          METADATA
          entry_points.txt                 # [radion.tools] demo = pkg:Adapter
      radion-demo-plugin-0.1.0-py3-none-any.whl   # ignored once installed
"""

from __future__ import annotations

import configparser
import re
import shutil
import zipfile
from dataclasses import dataclass
from email.parser import HeaderParser
from pathlib import Path, PurePosixPath

from radion.tools.registry import ENTRY_POINT_GROUP


class PluginError(RuntimeError):
    """A refusal with a reason the user can act on."""


class PluginAlreadyInstalled(PluginError):
    """The same distribution and version is already unpacked."""


@dataclass(frozen=True)
class WheelInfo:
    """What a wheel declares about itself, read without extracting it."""

    path: Path
    name: str
    version: str
    entry_points: tuple[str, ...]


@dataclass(frozen=True)
class InstalledPlugin:
    """One unpacked distribution inside the plugins folder."""

    name: str
    version: str
    path: Path
    entry_points: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        return f"{self.name} {self.version}".strip()


# ---------------------------------------------------------------------------
# Where plugins live
# ---------------------------------------------------------------------------


def plugins_dir_for(settings: object) -> Path:
    """The plugins folder for these settings.

    ``Settings`` resolves it already (desktop data root, or the platform data
    dir); this helper only survives an object that predates the field, so a
    caller cannot end up writing to the current working directory.
    """
    configured = getattr(settings, "plugins_dir", None)
    if configured:
        return Path(configured)
    root = getattr(settings, "desktop_root", None)
    if root:
        return Path(root) / "plugins"
    from radion.platform import paths

    return paths.data_root() / "plugins"


def _safe_name(name: str) -> str:
    """A folder name derived from a distribution name (PEP 503-ish)."""
    return re.sub(r"[-_.]+", "-", name).strip("-").lower() or "plugin"


def plugin_roots(plugins_dir: Path) -> list[Path]:
    """Every directory inside ``plugins_dir`` that holds a ``*.dist-info``.

    Also returns ``plugins_dir`` itself when a distribution was unpacked flat, so
    a hand-copied wheel keeps working.
    """
    root = Path(plugins_dir)
    if not root.is_dir():
        return []
    roots: list[Path] = []
    if any(root.glob("*.dist-info")):
        roots.append(root)
    roots.extend(sorted(path for path in root.iterdir() if path.is_dir() and any(path.glob("*.dist-info"))))
    return roots


# ---------------------------------------------------------------------------
# Reading a wheel
# ---------------------------------------------------------------------------


def _entry_point_names(text: str) -> dict[str, tuple[str, ...]]:
    """``entry_points.txt`` is INI: group -> entry-point names."""
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    parser.optionxform = str  # entry point names are case-sensitive
    try:
        parser.read_string(text)
    except configparser.Error as exc:
        raise PluginError(f"entry_points.txt is not readable: {exc}") from exc
    return {section: tuple(parser[section].keys()) for section in parser.sections()}


def inspect_wheel(wheel: Path) -> WheelInfo:
    """Validate a wheel and read its name, version and radion entry points.

    This is the licence-free part of the gate: a package that does not declare a
    ``radion.tools`` entry point is not a radion plugin, and unpacking it would
    put files on the import path for no reason.
    """
    path = Path(wheel)
    if not path.is_file():
        raise PluginError(f"{path} does not exist")
    if path.suffix != ".whl":
        raise PluginError(f"{path.name} is not a wheel (a .whl file is a zip of the package)")

    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            dist_info = next(
                (name.split("/")[0] for name in names if name.split("/")[0].endswith(".dist-info")),
                None,
            )
            if dist_info is None:
                raise PluginError(f"{path.name} has no .dist-info directory, so it is not a valid wheel")
            metadata_name = f"{dist_info}/METADATA"
            if metadata_name not in names:
                raise PluginError(f"{path.name} has no METADATA in {dist_info}/")
            headers = HeaderParser().parsestr(archive.read(metadata_name).decode("utf-8", "replace"))
            entry_points_name = f"{dist_info}/entry_points.txt"
            entry_points_text = (
                archive.read(entry_points_name).decode("utf-8", "replace")
                if entry_points_name in names
                else ""
            )
    except zipfile.BadZipFile as exc:
        raise PluginError(f"{path.name} is not a readable zip archive: {exc}") from exc

    name = (headers.get("Name") or "").strip()
    version = (headers.get("Version") or "").strip()
    if not name or not version:
        raise PluginError(f"{path.name} does not declare both Name and Version in METADATA")

    groups = _entry_point_names(entry_points_text)
    entry_points = groups.get(ENTRY_POINT_GROUP, ())
    if not entry_points:
        raise PluginError(
            f"{name} {version} declares no [{ENTRY_POINT_GROUP}] entry point; "
            "a radion plugin must register its adapter in that group "
            "(see docs/integration/adding-a-model.md)"
        )
    return WheelInfo(path=path, name=name, version=version, entry_points=entry_points)


# ---------------------------------------------------------------------------
# Install and remove
# ---------------------------------------------------------------------------


def _extract(archive: zipfile.ZipFile, staging: Path) -> None:
    """Unpack every member, refusing anything that would land outside."""
    base = staging.resolve()
    for member in archive.infolist():
        name = PurePosixPath(member.filename)
        if not name.parts or member.filename.startswith("/") or ".." in name.parts:
            raise PluginError(f"{archive.filename} contains an unsafe path: {member.filename!r}")
        destination = (staging / member.filename).resolve()
        if not destination.is_relative_to(base):
            raise PluginError(f"{archive.filename} contains an unsafe path: {member.filename!r}")
        if member.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)


def install_wheel(wheel: Path, plugins_dir: Path, *, replace: bool = False) -> InstalledPlugin:
    """Unpack one validated wheel into ``<plugins>/<dist-name>-<version>/``."""
    info = inspect_wheel(wheel)
    root = Path(plugins_dir)
    target = root / f"{_safe_name(info.name)}-{info.version}"
    if target.exists():
        if not replace:
            raise PluginAlreadyInstalled(
                f"{info.name} {info.version} is already installed at {target}; "
                f"remove it first with `radion plugin remove {info.name}`"
            )
        shutil.rmtree(target)

    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".{target.name}.installing"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        with zipfile.ZipFile(wheel) as archive:
            _extract(archive, staging)
        staging.rename(target)
    except Exception:
        # A half-unpacked folder would be discovered as a broken plugin on the
        # next start; leave nothing behind.
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return InstalledPlugin(
        name=info.name, version=info.version, path=target, entry_points=info.entry_points
    )


def add_source(source: Path, plugins_dir: Path, *, replace: bool = False) -> list[InstalledPlugin]:
    """Install a wheel, or every wheel found in a directory (a build output)."""
    path = Path(source)
    if path.is_dir():
        wheels = sorted(
            {*path.glob("*.whl"), *path.glob("dist/*.whl"), *path.glob("target/wheels/*.whl")}
        )
        if not wheels:
            raise PluginError(f"no wheel (*.whl) found in {path}; pass the wheel file itself")
        return [install_wheel(wheel, plugins_dir, replace=replace) for wheel in wheels]
    return [install_wheel(path, plugins_dir, replace=replace)]


def list_installed(plugins_dir: Path) -> list[InstalledPlugin]:
    """Every radion plugin distribution unpacked in this folder."""
    installed: list[InstalledPlugin] = []
    for plugin_root in plugin_roots(plugins_dir):
        for dist_info in sorted(plugin_root.glob("*.dist-info")):
            metadata = dist_info / "METADATA"
            if not metadata.is_file():
                continue
            headers = HeaderParser().parsestr(
                metadata.read_text(encoding="utf-8", errors="replace")
            )
            name = (headers.get("Name") or "").strip()
            if not name:
                continue
            entry_points: tuple[str, ...] = ()
            entry_points_file = dist_info / "entry_points.txt"
            if entry_points_file.is_file():
                groups = _entry_point_names(
                    entry_points_file.read_text(encoding="utf-8", errors="replace")
                )
                entry_points = groups.get(ENTRY_POINT_GROUP, ())
            if not entry_points:
                # Not a radion plugin (or a plugin that lost its entry points):
                # discovery skips it, and so does this list.
                continue
            installed.append(
                InstalledPlugin(
                    name=name,
                    version=(headers.get("Version") or "").strip(),
                    path=plugin_root,
                    entry_points=entry_points,
                )
            )
    return installed


def remove(name: str, plugins_dir: Path) -> Path:
    """Delete an installed plugin's folder. Never deletes outside it."""
    root = Path(plugins_dir)
    wanted = _safe_name(name)
    candidates = list_installed(root)
    matches = [plugin for plugin in candidates if _safe_name(plugin.name) == wanted]
    if not matches:
        # Allow the folder name too ("radion-demo-plugin-0.1.0").
        matches = [plugin for plugin in candidates if plugin.path.name == name or _safe_name(plugin.path.name) == wanted]
    if not matches:
        installed = ", ".join(plugin.label for plugin in candidates) or "nothing"
        raise PluginError(f"no plugin named {name!r} in {root}; installed: {installed}")
    if len(matches) > 1:
        raise PluginError(
            f"{name!r} matches {len(matches)} folders in {root}; remove the version you mean by "
            f"folder name ({', '.join(plugin.path.name for plugin in matches)})"
        )
    target = matches[0].path
    if target.resolve().parent != root.resolve():
        raise PluginError(f"refusing to remove {target}: it is not a folder directly inside {root}")
    shutil.rmtree(target)
    return target


def unpack_dropped_wheels(plugins_dir: Path) -> list[str]:
    """Unpack any wheel dropped straight into the folder.

    The documented desktop flow is "drop the wheel in, restart". Returns the
    problems, one line each, so discovery can surface a refused wheel on the
    Plugins page instead of failing startup.
    """
    root = Path(plugins_dir)
    if not root.is_dir():
        return []
    problems: list[str] = []
    for wheel in sorted(root.glob("*.whl")):
        try:
            install_wheel(wheel, root)
        except PluginAlreadyInstalled:
            continue
        except PluginError as exc:
            problems.append(f"{wheel.name}: {exc}")
        except Exception as exc:  # noqa: BLE001 - a bad wheel cannot stop startup
            problems.append(f"{wheel.name}: {type(exc).__name__}: {exc}")
    return problems
