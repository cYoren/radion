"""Tool registry and discovery.

Discovery is deliberately boring: builtin adapters are imported from a fixed
module list, third-party adapters can register through the ``radion.tools``
entry-point group, and an unpacked plugin in the plugins folder (ADR 0009) is
read through ``importlib.metadata``. No scanning of sys.path beyond that one
folder, no import side effects beyond the modules named here, and a broken
third-party plugin cannot prevent startup.
"""

from __future__ import annotations

import importlib
import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import Distribution, distributions, entry_points
from pathlib import Path

from radion.tools.base import BaseAdapter
from radion.tools.manifest import HealthReport, HealthStatus, ToolManifest

logger = logging.getLogger(__name__)

BUILTIN_ADAPTERS: tuple[str, ...] = (
    "radion.tools.builtin.acquisition:AcquisitionAdapter",
    "radion.tools.builtin.density:LungDensityAdapter",
    "radion.tools.builtin.nodules:NoduleCandidateAdapter",
    "radion.tools.builtin.blob_nodules:NoduleBlobAdapter",
)

ENTRY_POINT_GROUP = "radion.tools"
BUILTIN_ORIGIN = "builtin"
ENTRY_POINT_ORIGIN = "entry-point"
PLUGIN_ORIGIN = "plugin"


class RegistryError(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolEntry:
    manifest: ToolManifest
    adapter_cls: type[BaseAdapter]
    # Where the adapter came from: ``builtin`` (this repository) or ``plugin``
    # (an unpacked wheel in the plugins folder). Shown on the Plugins page.
    origin: str = BUILTIN_ORIGIN

    def instantiate(self) -> BaseAdapter:
        return self.adapter_cls()


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolEntry] = {}
        self._failures: dict[str, str] = {}

    # -- registration -----------------------------------------------------
    def register(self, adapter_cls: type[BaseAdapter], *, origin: str = BUILTIN_ORIGIN) -> ToolEntry:
        manifest = getattr(adapter_cls, "manifest", None)
        if not isinstance(manifest, ToolManifest):
            raise RegistryError(f"{adapter_cls.__name__} has no ToolManifest")
        existing = self._tools.get(manifest.id)
        if existing and existing.manifest.version != manifest.version:
            # Two versions of the same id in one process is a provenance
            # hazard: evidence could cite a version that never ran.
            raise RegistryError(
                f"tool id {manifest.id!r} already registered at version "
                f"{existing.manifest.version}; refusing to shadow with {manifest.version}"
            )
        entry = ToolEntry(manifest=manifest, adapter_cls=adapter_cls, origin=origin)
        self._tools[manifest.id] = entry
        return entry

    def load_builtin(self) -> None:
        self._load_paths(BUILTIN_ADAPTERS, required=True)

    def load_entry_points(self) -> None:
        try:
            eps = entry_points(group=ENTRY_POINT_GROUP)
        except Exception:  # pragma: no cover - very old importlib
            return
        for ep in eps:
            try:
                self.register(ep.load(), origin=_entry_point_origin(ep))
            except Exception as exc:  # noqa: BLE001 - never let a plugin kill startup
                self._failures[ep.name] = f"{type(exc).__name__}: {exc}"
                logger.warning("failed to load tool plugin %s: %s", ep.name, exc)

    def load_plugins(self, plugins_dir: Path | str | None) -> None:
        """Discover tool plugins unpacked in the plugins folder (ADR 0009).

        The folder holds one directory per distribution (see
        ``radion.tools.install``). Each root goes on ``sys.path`` and is read
        back through ``importlib.metadata.distributions(path=[...])``, so
        discovery sees exactly the packages that were installed there and not
        whatever happens to be importable. A wheel dropped into the folder is
        unpacked first; anything refused or broken is recorded in
        ``failures()`` and never stops startup.
        """
        if not plugins_dir:
            return
        root = Path(plugins_dir)
        if not root.is_dir():
            return

        # Imported here: install imports this module for ENTRY_POINT_GROUP.
        from radion.tools.install import plugin_roots, unpack_dropped_wheels

        for problem in unpack_dropped_wheels(root):
            self._failures[f"wheel:{problem.split(':', 1)[0]}"] = problem

        search_paths = list(dict.fromkeys([root, *plugin_roots(root)]))
        for path in search_paths:
            if str(path) not in sys.path:
                sys.path.append(str(path))
        try:
            dists = list(distributions(path=[str(path) for path in search_paths]))
        except Exception as exc:  # noqa: BLE001 - discovery must not fail startup
            self._failures[str(root)] = f"{type(exc).__name__}: {exc}"
            logger.warning("cannot read the plugins folder %s: %s", root, exc)
            return
        for dist in dists:
            self._load_distribution(dist)

    def _load_distribution(self, dist: Distribution) -> None:
        """Register every ``radion.tools`` entry point a distribution declares."""
        try:
            dist_name = dist.metadata["Name"] or dist.path.name
            version = dist.version or "0"
        except Exception:  # noqa: BLE001
            dist_name, version = getattr(dist, "path", "unknown").name, "0"
        origin = f"{PLUGIN_ORIGIN}:{dist_name}-{version}"
        try:
            eps = [ep for ep in dist.entry_points if ep.group == ENTRY_POINT_GROUP]
        except Exception as exc:  # noqa: BLE001
            self._failures[origin] = f"{type(exc).__name__}: {exc}"
            return
        for ep in eps:
            try:
                self.register(ep.load(), origin=origin)
            except Exception as exc:  # noqa: BLE001 - never let a plugin kill startup
                self._failures[f"{dist_name}:{ep.name}"] = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "failed to load plugin %s from %s: %s", ep.name, dist_name, exc
                )

    def _load_paths(self, paths: Iterable[str], required: bool) -> None:
        for path in paths:
            module_name, _, attr = path.partition(":")
            try:
                mod = importlib.import_module(module_name)
                target = getattr(mod, attr)
                # A module may publish several adapters (e.g. one head per
                # finding). An empty tuple means "no head cleared its gate",
                # which is a valid state, not a load failure.
                adapters = target if isinstance(target, (tuple, list)) else (target,)
                for adapter in adapters:
                    self.register(adapter)
            except Exception as exc:  # noqa: BLE001
                self._failures[path] = f"{type(exc).__name__}: {exc}"
                if required:
                    raise RegistryError(f"cannot load builtin tool {path}: {exc}") from exc
                logger.warning("failed to load %s: %s", path, exc)

    # -- access -----------------------------------------------------------
    def get(self, tool_id: str) -> ToolEntry:
        try:
            return self._tools[tool_id]
        except KeyError as exc:
            raise KeyError(f"unknown tool {tool_id!r}; known: {sorted(self._tools)}") from exc

    def all(self) -> list[ToolEntry]:
        return sorted(self._tools.values(), key=lambda e: e.manifest.id)

    def manifests(self) -> list[ToolManifest]:
        return [e.manifest for e in self.all()]

    def failures(self) -> dict[str, str]:
        return dict(self._failures)

    def health(self) -> list[HealthReport]:
        reports = []
        for entry in self.all():
            try:
                reports.append(entry.instantiate().healthcheck())
            except Exception as exc:  # noqa: BLE001
                reports.append(
                    HealthReport(
                        tool_id=entry.manifest.id,
                        status=HealthStatus.UNAVAILABLE,
                        detail=f"healthcheck raised {type(exc).__name__}: {exc}",
                    )
                )
        return reports

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, tool_id: object) -> bool:
        return tool_id in self._tools


_DEFAULT: ToolRegistry | None = None


def get_registry(reload: bool = False) -> ToolRegistry:
    """Process-wide registry. Builtins always load; plugins are optional."""
    global _DEFAULT
    if _DEFAULT is None or reload:
        registry = ToolRegistry()
        registry.load_builtin()
        registry.load_entry_points()
        registry.load_plugins(_configured_plugins_dir())
        _DEFAULT = registry
    return _DEFAULT


def _entry_point_origin(ep: object) -> str:
    """Where a globally installed entry point came from (pip, not the folder)."""
    dist = getattr(ep, "dist", None)
    try:
        name = dist.metadata["Name"] if dist is not None else None
    except Exception:  # noqa: BLE001
        name = None
    return f"{ENTRY_POINT_ORIGIN}:{name}" if name else ENTRY_POINT_ORIGIN


def _configured_plugins_dir() -> Path | None:
    """The plugins folder from settings; discovery survives settings failing."""
    try:
        from radion.config import get_settings
        from radion.tools.install import plugins_dir_for

        return plugins_dir_for(get_settings())
    except Exception as exc:  # noqa: BLE001 - a broken plugin folder cannot stop startup
        logger.debug("plugins folder unavailable: %s", exc)
        return None
