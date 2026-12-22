"""The Microsoft Store manifest that tools/bundle.py --msix writes."""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("radion_bundle", REPO / "tools" / "bundle.py")
bundle = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bundle  # dataclasses look the module up
_spec.loader.exec_module(bundle)

NS = {"m": "http://schemas.microsoft.com/appx/manifest/foundation/windows10"}


def test_msix_version_has_four_parts_and_ends_in_zero() -> None:
    assert bundle.msix_version("0.1.1") == "0.1.1.0"
    assert bundle.msix_version("2.3") == "2.3.0.0"
    assert bundle.msix_version("1.02.3") == "1.2.3.0"


def test_manifest_carries_partner_center_identity() -> None:
    root = ET.fromstring(bundle.msix_manifest("0.1.1"))
    identity = root.find("m:Identity", NS)
    assert identity.get("Name") == "Medhub.Radion"
    assert identity.get("Publisher") == "CN=40A67A59-1CA1-4580-B2FD-6432C3C48584"
    assert identity.get("Version") == "0.1.1.0"
    assert identity.get("ProcessorArchitecture") == "x64"
    app = root.find("m:Applications/m:Application", NS)
    assert app.get("Executable") == "Radion.exe"
    assert app.get("EntryPoint") == "Windows.FullTrustApplication"


def test_manifest_assets_exist() -> None:
    """The manifest names the plain file; makepri resolves it to the qualified ones."""
    manifest = bundle.msix_manifest("0.1.1")
    assets = REPO / "desktop" / "msix" / "Assets"
    for name in ("StoreLogo", "Square150x150Logo", "Square44x44Logo", "Wide310x150Logo"):
        assert f"Assets\\{name}.png" in manifest
        assert (assets / f"{name}.scale-100.png").is_file()
        assert (assets / f"{name}.scale-200.png").is_file()
    for size in (16, 24, 32, 48, 256):
        assert (assets / f"Square44x44Logo.targetsize-{size}_altform-unplated.png").is_file()
