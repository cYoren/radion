"""Plugin install: a wheel in the folder, no pip, no new dependency.

The exit test for this package is literal: a wheel dropped into ``plugins/``
shows up healthy on the Plugins page and in the router. These tests build a real
wheel (a zip with ``METADATA`` and ``entry_points.txt``) in the test, so nothing
here depends on a package being published or on the package index.
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from radion.config import Settings, reset_settings_cache
from radion.tools import install as plugin_install
from radion.tools.install import (
    PluginAlreadyInstalled,
    PluginError,
    add_source,
    inspect_wheel,
    list_installed,
    remove,
)
from radion.tools.registry import get_registry

ADAPTER_SOURCE = '''
"""A minimal radion tool, used to prove the install path."""

from radion.domain.enums import BodyRegion, Modality, TaskKind
from radion.tools.base import BaseAdapter, ToolResult
from radion.tools.manifest import (
    Capability,
    HealthReport,
    HealthStatus,
    Maturity,
    ToolManifest,
)

MANIFEST = ToolManifest(
    id="{tool_id}",
    name="Demo plugin tool",
    version="{version}",
    description="A minimal plugin built inside tests/test_plugin_install.py.",
    adapter="{module}:DemoAdapter",
    capabilities=(
        Capability(
            task=TaskKind.MEASUREMENT,
            modalities=(Modality.CT,),
            body_regions=(BodyRegion.CHEST,),
        ),
    ),
    maturity=Maturity.EXPERIMENTAL,
    code_license="Apache-2.0",
)


class DemoAdapter(BaseAdapter):
    manifest = MANIFEST

    def healthcheck(self):
        return HealthReport(
            tool_id=self.manifest.id,
            status=HealthStatus.OK,
            detail="demo plugin installed in the plugins folder",
        )

    def analyze(self, ctx):
        return ToolResult()
'''


def build_wheel(
    destination: Path,
    *,
    distribution: str = "radion-demo-plugin",
    version: str = "0.1.0",
    module: str = "radion_demo_plugin",
    tool_id: str = "demo.plugin-tool",
    adapter_source: str | None = None,
    entry_point: str | None = "demo = {module}:DemoAdapter",
    extra_members: dict[str, str] | None = None,
) -> Path:
    """Write a wheel the way a build backend would, without one."""
    destination.mkdir(parents=True, exist_ok=True)
    wheel = destination / f"{distribution.replace('-', '_')}-{version}-py3-none-any.whl"
    dist_info = f"{distribution.replace('-', '_')}-{version}.dist-info"
    files = {
        f"{module}/__init__.py": adapter_source
        or ADAPTER_SOURCE.format(tool_id=tool_id, version=version, module=module),
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {distribution}\nVersion: {version}\n"
        ),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: tests/test_plugin_install.py\n"
            "Root-Is-Purelib: true\nTag: py3-none-any\n"
        ),
    }
    if entry_point is not None:
        files[f"{dist_info}/entry_points.txt"] = (
            f"[radion.tools]\n{entry_point.format(module=module)}\n"
        )
    files.update(extra_members or {})
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return wheel


def _forget(root: Path) -> None:
    """Undo a test's sys.path and sys.modules side effects."""
    prefix = str(root)
    for name in [entry for entry in sys.path if entry.startswith(prefix)]:
        while name in sys.path:
            sys.path.remove(name)
    for module_name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None) or ""
        if origin.startswith(prefix):
            del sys.modules[module_name]


@pytest.fixture
def plugins_dir(monkeypatch, tmp_path: Path):
    root = tmp_path / "plugins"
    monkeypatch.setenv("RADION_PLUGINS_DIR", str(root))
    monkeypatch.setenv(
        "RADION_DATABASE_URL",
        os.environ.get(
            "RADION_TEST_DATABASE_URL",
            "postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_test",
        ),
    )
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path / "inbox"))
    reset_settings_cache()
    yield root
    # Unset the folder *before* the registry reload below: settings still see the
    # monkeypatched environment until the fixture finishes, and a reload then
    # re-adds this test's plugin root to sys.path for the next test to find.
    monkeypatch.delenv("RADION_PLUGINS_DIR", raising=False)
    reset_settings_cache()
    get_registry(reload=True)
    _forget(tmp_path)
    reset_settings_cache()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_plugins_dir_defaults_to_the_data_root(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("RADION_PLUGINS_DIR", raising=False)
    assert Settings(desktop_root=tmp_path).plugins_dir == tmp_path / "plugins"
    # No desktop root (a server): the platform data dir, never the CWD.
    from radion.platform import paths

    assert Settings().plugins_dir == paths.data_root() / "plugins"


def test_plugins_dir_honours_the_environment(plugins_dir: Path) -> None:
    assert Settings().plugins_dir == plugins_dir


# ---------------------------------------------------------------------------
# Add / list / remove
# ---------------------------------------------------------------------------


def test_wheel_without_a_radion_entry_point_is_refused_with_a_reason(tmp_path: Path) -> None:
    wheel = build_wheel(tmp_path / "build", entry_point=None)
    with pytest.raises(PluginError) as refused:
        inspect_wheel(wheel)
    assert "[radion.tools] entry point" in str(refused.value)
    # And nothing was unpacked.
    plugins = tmp_path / "plugins"
    with pytest.raises(PluginError):
        add_source(wheel, plugins)
    assert not (plugins / "radion-demo-plugin-0.1.0").exists()


def test_wheel_with_an_unsafe_path_is_refused(tmp_path: Path) -> None:
    wheel = build_wheel(tmp_path / "build", extra_members={"../escaped.py": "print('no')\n"})
    with pytest.raises(PluginError) as refused:
        add_source(wheel, tmp_path / "plugins")
    assert "unsafe path" in str(refused.value)
    assert not (tmp_path / "plugins" / "escaped.py").exists()


def test_add_list_remove_a_wheel(plugins_dir: Path, tmp_path: Path) -> None:
    wheel = build_wheel(tmp_path / "build")

    [installed_plugin] = add_source(wheel, plugins_dir)
    assert installed_plugin.name == "radion-demo-plugin"
    assert installed_plugin.version == "0.1.0"
    assert installed_plugin.path == plugins_dir / "radion-demo-plugin-0.1.0"
    assert installed_plugin.entry_points == ("demo",)
    assert (installed_plugin.path / "radion_demo_plugin" / "__init__.py").is_file()

    listed = list_installed(plugins_dir)
    assert [(plugin.name, plugin.version) for plugin in listed] == [
        ("radion-demo-plugin", "0.1.0")
    ]

    # The same version twice is refused, with the command that fixes it.
    with pytest.raises(PluginAlreadyInstalled) as refused:
        add_source(wheel, plugins_dir)
    assert "radion plugin remove radion-demo-plugin" in str(refused.value)

    removed = remove("radion-demo-plugin", plugins_dir)
    assert removed == plugins_dir / "radion-demo-plugin-0.1.0"
    assert not removed.exists()
    assert list_installed(plugins_dir) == []
    with pytest.raises(PluginError):
        remove("radion-demo-plugin", plugins_dir)


def test_add_accepts_a_build_directory(plugins_dir: Path, tmp_path: Path) -> None:
    destination = tmp_path / "dist"
    build_wheel(destination)
    [installed_plugin] = add_source(destination, plugins_dir)
    assert installed_plugin.name == "radion-demo-plugin"


# ---------------------------------------------------------------------------
# Discovery, health and the page
# ---------------------------------------------------------------------------


def test_a_wheel_dropped_in_the_folder_is_discovered_and_healthy(
    plugins_dir: Path, tmp_path: Path
) -> None:
    # The documented desktop flow: drop the wheel in and restart. Writing the
    # file is the whole install step; discovery unpacks it.
    plugins_dir.mkdir(parents=True, exist_ok=True)
    wheel = build_wheel(tmp_path / "build")
    (plugins_dir / wheel.name).write_bytes(wheel.read_bytes())

    registry = get_registry(reload=True)

    entry = registry.get("demo.plugin-tool")
    assert entry.origin.startswith("plugin:radion-demo-plugin")
    health = {report.tool_id: report for report in registry.health()}
    assert health["demo.plugin-tool"].status.value == "ok"
    assert (plugins_dir / "radion-demo-plugin-0.1.0").is_dir()


def test_plugins_page_lists_manifest_facts_health_and_origin(
    plugins_dir: Path, tmp_path: Path
) -> None:
    add_source(build_wheel(tmp_path / "build"), plugins_dir)

    from radion.api.app import create_app

    with TestClient(create_app()) as client:
        response = client.get("/plugins")
        assert response.status_code == 200
        page = response.text

    assert "demo.plugin-tool" in page
    assert "0.1.0" in page
    assert "Apache-2.0" in page  # code licence
    assert "not declared" in page  # weights licence, honestly absent
    assert "experimental" in page  # maturity
    assert "state--ok" in page  # live healthcheck()
    assert "plugin" in page  # origin
    assert "radion plugin add" in page  # install instructions
    assert str(plugins_dir) in page
    # The nav folds the page into Settings and marks Settings current there.
    settings_nav = page.split('<a href="/settings"', 1)[1].split(">", 1)[0]
    assert 'aria-current="page"' in settings_nav


def test_removing_the_plugin_removes_it_from_the_router(
    plugins_dir: Path, tmp_path: Path
) -> None:
    add_source(build_wheel(tmp_path / "build"), plugins_dir)
    assert "demo.plugin-tool" in get_registry(reload=True)

    remove("radion-demo-plugin", plugins_dir)
    registry = get_registry(reload=True)
    assert "demo.plugin-tool" not in registry


def test_a_plugin_whose_import_raises_does_not_stop_the_app(
    plugins_dir: Path, tmp_path: Path
) -> None:
    wheel = build_wheel(
        tmp_path / "build",
        distribution="radion-broken-plugin",
        module="radion_broken_plugin",
        tool_id="demo.broken",
        adapter_source="raise ImportError('torch is not installed in the demo plugin')\n",
        entry_point="broken = {module}:Adapter",
    )
    add_source(wheel, plugins_dir)

    registry = get_registry(reload=True)
    assert "demo.broken" not in registry
    failures = registry.failures()
    assert any("radion-broken-plugin:broken" in key for key in failures)
    assert "ImportError" in " ".join(failures.values())

    from radion.api.app import create_app

    with TestClient(create_app()) as client:
        response = client.get("/plugins")
        assert response.status_code == 200
        assert "torch is not installed in the demo plugin" in response.text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_plugin_list_add_and_remove(plugins_dir: Path, tmp_path: Path, capsys) -> None:
    from radion.cli import main

    wheel = build_wheel(tmp_path / "build")

    assert main(["plugin", "add", str(wheel)]) == 0
    assert "installed radion-demo-plugin 0.1.0" in capsys.readouterr().out

    assert main(["plugin", "list"]) == 0
    listing = capsys.readouterr().out
    assert "demo.plugin-tool" in listing
    assert "plugin:radion-demo-plugin" in listing
    assert "ok" in listing

    assert main(["plugin", "remove", "radion-demo-plugin"]) == 0
    assert "removed" in capsys.readouterr().out
    assert main(["plugin", "list"]) == 0
    assert "demo.plugin-tool" not in capsys.readouterr().out


def test_cli_plugin_add_refuses_an_unrelated_wheel(
    plugins_dir: Path, tmp_path: Path, capsys
) -> None:
    from radion.cli import main

    wheel = build_wheel(tmp_path / "build", entry_point=None)
    assert main(["plugin", "add", str(wheel)]) == 2
    captured = capsys.readouterr()
    assert "refused:" in captured.err
    assert "[radion.tools] entry point" in captured.err


def test_unpack_dropped_wheels_reports_a_refusal_without_raising(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    root.mkdir()
    wheel = build_wheel(tmp_path / "build", entry_point=None)
    (root / wheel.name).write_bytes(wheel.read_bytes())
    problems = plugin_install.unpack_dropped_wheels(root)
    assert len(problems) == 1
    assert problems[0].startswith(wheel.name)
    assert "[radion.tools] entry point" in problems[0]
