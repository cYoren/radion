"""Assemble the desktop download: ``dist/radion-<os>-<arch>/`` and its archive.

    python tools/bundle.py --target windows-x86_64
    python tools/bundle.py --target macos-arm64
    python tools/bundle.py --target linux-x86_64

Runs on any OS with ``uv`` on PATH (cross-building works: every input is a
binary download or a wheel). Every input is pinned: the Python and PostgreSQL
archives by SHA-256 below, the wheels by the hashes in
``tools/bundle-locks/<target>.txt``. Nothing is fetched at run time.

What goes in, and why each piece is the size it is:

- ``python/``: python-build-standalone 3.12, ``install_only_stripped``, with
  tkinter, idle, the test suite and pip removed. python.org's "embeddable" zip
  only exists for Windows and stopped at 3.12.10; this is the same idea on all
  three OSes and carries the 3.12 security releases.
- ``site-packages`` (inside ``python/``): the locked runtime wheels.
- ``pgsql/``: PostgreSQL 17 as zonky's embedded-postgres binaries on Maven
  Central: ``bin`` (initdb, pg_ctl, postgres), ``lib`` and ``share`` only. The
  Windows build still carries pgAdmin's wxWidgets DLLs; they are removed.
- the launcher: ``Radion.cmd`` (Windows, runs ``pythonw``), ``Radion.app``
  (macOS), ``radion`` + ``radion.desktop`` (Linux). All three run
  ``python -m radion.desktop``.

To refresh the locks (and then update nothing else here unless a URL moved):

    uv pip compile pyproject.toml --python-version 3.12 \\
        --python-platform x86_64-pc-windows-msvc \\
        --generate-hashes --no-header -o tools/bundle-locks/windows-x86_64.txt
    # linux-x86_64: --python-platform x86_64-unknown-linux-gnu
    # macos-arm64:  MACOSX_DEPLOYMENT_TARGET=14.0, --python-platform aarch64-apple-darwin
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LOCKS = REPO / "tools" / "bundle-locks"

_PBS = "https://github.com/astral-sh/python-build-standalone/releases/download/20261110/"
_ZONKY = "https://repo1.maven.org/maven2/io/zonky/test/postgres/"
_ELECTRON_VERSION = "45.7.0"  # Keep in sync with desktop/package.json.
_ELECTRON_WINDOWS_SHA256 = "911cf1d9f6f0af55971f53a3e316b5c22706eaba6c54095f976446932c3cfd82"
_ELECTRON_LINUX_SHA256 = "12d485d751fd7b301898d7186704f8826e639d9d246be12edc7f3bb0090e768d"


@dataclass(frozen=True)
class Target:
    name: str
    python_url: str
    python_sha256: str
    pg_url: str
    pg_sha256: str
    uv_platform: str
    windows: bool = False
    macos: bool = False


TARGETS = {
    "windows-x86_64": Target(
        name="windows-x86_64",
        python_url=_PBS + "cpython-3.12.16%2B20261110-x86_64-pc-windows-msvc-install_only_stripped.tar.gz",
        python_sha256="355ee61b8207b91574491b1c6dc9b0ebb4408fc56bfafe498f3ef439314b52dc",
        pg_url=_ZONKY + "embedded-postgres-binaries-windows-amd64/17.12.0/"
        "embedded-postgres-binaries-windows-amd64-17.12.0.jar",
        pg_sha256="bebadbe868ed53adb1c12033a381e41005915205ea9fedaa2349f5467fa7016b",
        uv_platform="x86_64-pc-windows-msvc",
        windows=True,
    ),
    "macos-arm64": Target(
        name="macos-arm64",
        python_url=_PBS + "cpython-3.12.16%2B20261110-aarch64-apple-darwin-install_only_stripped.tar.gz",
        python_sha256="2f11b8aa3726bdbd87dd9eb76568412faddf4f47e26913fa45d6a2e424972acd",
        pg_url=_ZONKY + "embedded-postgres-binaries-darwin-arm64v8/17.12.0/"
        "embedded-postgres-binaries-darwin-arm64v8-17.12.0.jar",
        pg_sha256="31fcf0b329fa909e050c1bc615bdb0fd6180add1043c2612f5acd5a086449c0b",
        uv_platform="aarch64-apple-darwin",
        macos=True,
    ),
    "linux-x86_64": Target(
        name="linux-x86_64",
        python_url=_PBS + "cpython-3.12.16%2B20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz",
        python_sha256="6a9e62dad033790aef722dbd370e0ce76ce17b73627ba3ae679f537049350b39",
        pg_url=_ZONKY + "embedded-postgres-binaries-linux-amd64/17.12.0/"
        "embedded-postgres-binaries-linux-amd64-17.12.0.jar",
        pg_sha256="7a8951dc117490f2d4161600836c8b1055306aff86e0a472aad55457651e5cbd",
        # The locked pylibjpeg wheels need manylinux_2_31/2_34; uv's generic
        # "unknown-linux-gnu" tag selects the sdist and builds a host-glibc
        # wheel that is rejected by --target.
        uv_platform="x86_64-manylinux_2_34",
    ),
}

# Not needed to run radion: GUI toolkits, the REPL IDE, CPython's own tests,
# headers and static libs for building extensions, pip (wheels are installed
# at build time, never on the workstation).
_PYTHON_TRIM_POSIX = (
    "include", "share", "lib/pkgconfig", "lib/itcl4.2.4", "lib/thread2.8.9",
    "lib/tcl8", "lib/tcl8.6", "lib/tk8.6",
    "lib/python3.12/test", "lib/python3.12/idlelib", "lib/python3.12/tkinter",
    "lib/python3.12/turtledemo", "lib/python3.12/ensurepip", "lib/python3.12/lib2to3",
    "lib/python3.12/site-packages/pip",
)
_PYTHON_TRIM_WINDOWS = (
    "include", "libs", "tcl", "Scripts", "Lib/test", "Lib/idlelib", "Lib/tkinter",
    "Lib/turtledemo", "Lib/ensurepip", "Lib/lib2to3", "Lib/site-packages/pip",
    "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll",
)


def _fetch(url: str, sha256: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[-1].replace("%2B", "+")
    if not path.exists() or _sha256(path) != sha256:
        print(f"  download {url}")
        with urllib.request.urlopen(url, timeout=600) as resp, path.open("wb") as out:
            shutil.copyfileobj(resp, out)
    found = _sha256(path)
    if found != sha256:
        path.unlink()
        raise SystemExit(f"checksum mismatch for {url}: {found} != {sha256}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _remove(base: Path, relatives: tuple[str, ...]) -> None:
    for rel in relatives:
        path = base / rel
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()


def _site_packages(python: Path, target: Target) -> Path:
    return python / "Lib" / "site-packages" if target.windows else python / "lib" / "python3.12" / "site-packages"


def add_python(target: Target, resources: Path, cache: Path) -> Path:
    archive = _fetch(target.python_url, target.python_sha256, cache)
    with tarfile.open(archive) as tar:
        tar.extractall(resources, filter="tar")  # top-level directory is python/
    python = resources / "python"
    _remove(python, _PYTHON_TRIM_WINDOWS if target.windows else _PYTHON_TRIM_POSIX)
    if not target.windows:
        for pattern in ("idle3*", "pydoc3*", "2to3*", "pip*"):
            for path in (python / "bin").glob(pattern):
                path.unlink()
    return python


def add_wheels(target: Target, python: Path) -> None:
    site = _site_packages(python, target)
    lock = LOCKS / f"{target.name}.txt"
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--target", str(site), "--python-platform", target.uv_platform, "--python-version", "3.12"]
        env = dict(os.environ)
        if target.macos:
            env["MACOSX_DEPLOYMENT_TARGET"] = "14.0"
        subprocess.run(
            ["uv", "pip", "install", "--quiet", "--no-deps", "--require-hashes", *common,
             "-r", str(lock)],
            check=True, env=env,
        )
        subprocess.run(["uv", "build", "--wheel", "--quiet", "--out-dir", tmp, str(REPO)], check=True)
        wheel = next(Path(tmp).glob("radion-*.whl"))
        subprocess.run(["uv", "pip", "install", "--quiet", "--no-deps", *common, str(wheel)], check=True, env=env)
    for cache_dir in site.rglob("__pycache__"):
        shutil.rmtree(cache_dir, ignore_errors=True)


def add_postgres(target: Target, resources: Path, cache: Path) -> None:
    jar = _fetch(target.pg_url, target.pg_sha256, cache)
    pgsql = resources / "pgsql"
    pgsql.mkdir()
    with zipfile.ZipFile(jar) as zf:
        inner = next(name for name in zf.namelist() if name.endswith(".txz"))
        with tarfile.open(fileobj=io.BytesIO(zf.read(inner)), mode="r:xz") as tar:
            tar.extractall(pgsql, filter="tar")
    if target.windows:
        # pgAdmin's GUI toolkit and a test plugin ship in the Windows build.
        for pattern in ("wx*.dll", "testplug.dll"):
            for path in (pgsql / "bin").glob(pattern):
                path.unlink()
    else:
        _dedupe(pgsql / "lib")


def _dedupe(directory: Path) -> None:
    """The archive stores ``libfoo.dylib``, ``.68`` and ``.68.2`` as three copies."""
    seen: dict[tuple[int, str], Path] = {}
    for path in sorted(directory.iterdir(), key=lambda p: (len(p.name), p.name), reverse=True):
        if not path.is_file() or path.is_symlink():
            continue
        key = (path.stat().st_size, _sha256(path))
        if key in seen:
            path.unlink()
            path.symlink_to(seen[key].name)
        else:
            seen[key] = path


_WINDOWS_START = '@echo off\r\nstart "" "%~dp0python\\pythonw.exe" -m radion.desktop %*\r\n'
_WINDOWS_DOCTOR = '@echo off\r\n"%~dp0python\\python.exe" -m radion.desktop --doctor\r\npause\r\n'
_POSIX_START = '#!/bin/sh\nHERE="$(cd "$(dirname "$0")" && pwd)"\nexec "$HERE/python/bin/python3" -m radion.desktop "$@"\n'
_MAC_START = (
    "#!/bin/sh\n"
    "# Finder starts this. radion runs in this process: macOS keeps what an app\n"
    "# started alive only while the app lives. --control keeps a dialog on screen\n"
    "# to open the worklist or stop radion, which is how the app is quit.\n"
    'R="$(cd "$(dirname "$0")/../Resources" && pwd)"\n'
    'exec "$R/python/bin/python3" -m radion.desktop --control "$@"\n'
)
_MAC_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Radion</string>
  <key>CFBundleIdentifier</key><string>org.radion.desktop</string>
  <key>CFBundleExecutable</key><string>radion</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>{version}</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSUIElement</key><true/>
</dict></plist>
"""
_LINUX_ENTRY = """[Desktop Entry]
Type=Application
Name=radion
Comment=Open the radion worklist
Exec=sh -c 'exec "$(dirname "$1")/radion"' sh %k
Terminal=false
Categories=Science;MedicalSoftware;
Actions=stop;

[Desktop Action stop]
Name=Stop radion
Exec=sh -c 'exec "$(dirname "$1")/radion" --stop' sh %k
"""


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.write_text(text, encoding="utf-8", newline="")
    if executable:
        path.chmod(0o755)


def _version() -> str:
    for line in (REPO / "pyproject.toml").read_text(encoding="utf-8").splitlines():
        if line.startswith("version"):
            return line.split('"')[1]
    return "0"


def build(target: Target, out_root: Path, cache: Path, *, installer: bool = False, msix: bool = False) -> Path:
    out = out_root / f"radion-{target.name}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    electron_linux = target.name == "linux-x86_64"
    if electron_linux:
        # The Linux download is the actual Electron desktop app: executable at
        # the root, app code and the Python/Postgres runtime under resources/.
        resources = out / "resources" / "runtime"
    elif target.macos:
        resources = out / "Radion.app" / "Contents" / "Resources"
    else:
        resources = out
    resources.mkdir(parents=True, exist_ok=True)

    print(f"[{target.name}] python")
    python = add_python(target, resources, cache)
    print(f"[{target.name}] wheels")
    add_wheels(target, python)
    print(f"[{target.name}] postgres")
    add_postgres(target, resources, cache)

    if installer:
        return build_windows_installer(out, cache)
    if msix:
        return build_windows_msix(out, cache)

    if electron_linux:
        print(f"[{target.name}] electron app")
        build_linux_electron(out, resources, cache)
    else:
        print(f"[{target.name}] launcher")
        if target.windows:
            _write(out / "Radion.cmd", _WINDOWS_START)
            _write(out / "Radion doctor.cmd", _WINDOWS_DOCTOR)
        elif target.macos:
            contents = out / "Radion.app" / "Contents"
            (contents / "MacOS").mkdir()
            _write(contents / "MacOS" / "radion", _MAC_START, executable=True)
            _write(contents / "Info.plist", _MAC_PLIST.format(version=_version()))
        else:
            _write(out / "radion", _POSIX_START, executable=True)
            _write(out / "radion.desktop", _LINUX_ENTRY, executable=True)

    print(f"[{target.name}] archive")
    if target.windows:
        archive = Path(shutil.make_archive(str(out), "zip", out_root, out.name))
    else:
        archive = out_root / f"{out.name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(out / "Radion.app" if target.macos else out, arcname="Radion.app" if target.macos else out.name)
    print(f"[{target.name}] {_size(out)} unpacked, {_mb(archive.stat().st_size)} download: {archive}")
    return archive


def _extract_zip_preserving_modes(archive_path: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            archive.extract(info, destination)
            mode = (info.external_attr >> 16) & 0o777
            if mode:
                (destination / info.filename).chmod(mode)


def build_linux_electron(out: Path, runtime: Path, cache: Path) -> None:
    """Turn the Linux runtime into the Electron desktop application."""
    desktop = REPO / "desktop"
    client = REPO / "client"
    subprocess.run(["npm", "run", "build"], cwd=desktop, check=True)
    subprocess.run(["npm", "run", "build"], cwd=client, check=True)
    site = runtime / "python" / "lib" / "python3.12" / "site-packages"
    client_target = site / "radion" / "api" / "static_client"
    if client_target.exists():
        shutil.rmtree(client_target)
    shutil.copytree(client / "dist", client_target)

    release = f"v{_ELECTRON_VERSION}"
    electron = _fetch(
        f"https://github.com/electron/electron/releases/download/{release}/"
        f"electron-{release}-linux-x64.zip",
        _ELECTRON_LINUX_SHA256,
        cache,
    )
    _extract_zip_preserving_modes(electron, out)
    (out / "electron").rename(out / "radion")
    (out / "radion").chmod(0o755)
    app = out / "resources" / "app"
    app.mkdir(parents=True, exist_ok=True)
    default_app = out / "resources" / "default_app.asar"
    if default_app.exists():
        default_app.unlink()
    shutil.copy2(desktop / "package.json", app)
    shutil.copytree(desktop / "dist", app / "dist")
    shutil.copytree(desktop / "assets", app / "assets")
    demo_data = REPO / "demo-data"
    demo_target = out / "resources" / "demo-data"
    if demo_data.is_dir() and not demo_target.exists():
        shutil.copytree(demo_data, demo_target)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    _write(out / "build-commit.txt", commit + "\n")
    shutil.copy2(REPO / "LICENSE", out / "RADION-LICENSE.txt")
    shutil.copy2(REPO / "NOTICE", out / "RADION-NOTICE.txt")
    print(f"[linux-x86_64] electron {release} commit {commit}")


def _windows_payload(runtime: Path, cache: Path, payload: Path) -> str:
    """Lay out the Windows Electron app in ``payload``; return the build commit.

    The NSIS installer and the Microsoft Store package ship this same tree:
    ``Radion.exe`` at the root, the app code under ``resources/app`` and the
    Python/PostgreSQL runtime under ``resources/runtime`` (moved there from
    ``runtime``).
    """
    desktop = REPO / "desktop"
    client = REPO / "client"
    npm = "npm.cmd" if sys.platform == "win32" else "npm"
    for project in (desktop, client):
        subprocess.run([npm, "run", "build"], cwd=project, check=True)
    shutil.copytree(client / "dist", runtime / "python/Lib/site-packages/radion/api/static_client")

    release = f"v{_ELECTRON_VERSION}"
    electron = _fetch(
        f"https://github.com/electron/electron/releases/download/{release}/electron-{release}-win32-x64.zip",
        _ELECTRON_WINDOWS_SHA256,
        cache,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    with zipfile.ZipFile(electron) as archive:
        archive.extractall(payload)
    (payload / "electron.exe").rename(payload / "Radion.exe")
    app = payload / "resources" / "app"
    app.mkdir()
    (app.parent / "default_app.asar").unlink()
    shutil.copy2(desktop / "package.json", app)
    shutil.copytree(desktop / "dist", app / "dist")
    shutil.copytree(desktop / "assets", app / "assets")
    demo_data = REPO / "demo-data"
    if demo_data.is_dir():
        shutil.copytree(demo_data, payload / "resources" / "demo-data")
    shutil.move(runtime, payload / "resources" / "runtime")
    _write(payload / "build-commit.txt", commit + "\n")
    shutil.copy2(REPO / "LICENSE", payload / "RADION-LICENSE.txt")
    shutil.copy2(REPO / "NOTICE", payload / "RADION-NOTICE.txt")
    return commit


def build_windows_installer(runtime: Path, cache: Path) -> Path:
    installer = runtime.parent / f"Radion-Setup-{_version()}-x64.exe"
    with tempfile.TemporaryDirectory(prefix="radion-installer-", dir=runtime.parent) as tmp:
        payload = Path(tmp) / "payload"
        commit = _windows_payload(runtime, cache, payload)
        define = "/D" if sys.platform == "win32" else "-D"
        subprocess.run(
            ["makensis", f"{define}PAYLOAD={payload}", f"{define}OUTPUT={installer}",
             f"{define}VERSION={_version()}", str(REPO / "desktop" / "windows.nsi")],
            check=True,
        )
    print(f"{installer}: {installer.stat().st_size} bytes, sha256 {_sha256(installer)}, commit {commit}")
    return installer


def msix_version(version: str) -> str:
    """MSIX wants four numeric parts and the Store wants the last one 0."""
    parts = [str(int(p)) for p in version.split(".")[:3]]
    parts += ["0"] * (3 - len(parts))
    return ".".join(parts + ["0"])


def msix_manifest(version: str) -> str:
    template = (REPO / "desktop" / "msix" / "AppxManifest.xml").read_text(encoding="utf-8")
    return template.replace("{version}", msix_version(version))


def find_makeappx() -> str | None:
    """makeappx.exe from MAKEAPPX, PATH or the newest Windows 10/11 SDK."""
    explicit = os.environ.get("MAKEAPPX")
    if explicit:
        return explicit
    found = shutil.which("makeappx")
    if found:
        return found
    kits = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Windows Kits" / "10" / "bin"
    candidates = sorted(
        kits.glob("10.*/x64/makeappx.exe"),
        key=lambda p: [int(x) for x in p.parent.parent.name.split(".")],
    )
    return str(candidates[-1]) if candidates else None


def find_makepri(makeappx: str) -> str | None:
    """makepri.exe from MAKEPRI, PATH or next to makeappx (same SDK)."""
    explicit = os.environ.get("MAKEPRI")
    if explicit:
        return explicit
    sibling = Path(makeappx).with_name("makepri.exe")
    if sibling.is_file():
        return str(sibling)
    return shutil.which("makepri")


def index_assets(makepri: str, payload: Path) -> None:
    """Write resources.pri so Windows can pick the scale- and targetsize- images.

    Only the manifest and Assets are indexed: indexing the whole runtime tree
    would add thousands of files to the resource index for nothing.
    """
    with tempfile.TemporaryDirectory() as work_dir:
        work = Path(work_dir)
        project = work / "project"
        shutil.copytree(payload / "Assets", project / "Assets")
        shutil.copy2(payload / "AppxManifest.xml", project / "AppxManifest.xml")
        config = work / "priconfig.xml"
        subprocess.run([makepri, "createconfig", "/cf", str(config), "/dq", "en-US", "/pv", "10.0.0", "/o"], check=True)
        subprocess.run(
            [makepri, "new", "/pr", str(project), "/cf", str(config),
             "/mn", str(project / "AppxManifest.xml"), "/of", str(payload / "resources.pri"), "/o"],
            check=True,
        )


def build_windows_msix(runtime: Path, cache: Path) -> Path:
    """Microsoft Store package: the installer's tree plus an AppxManifest.

    The unpacked tree stays next to the package (``radion-msix/``) so it can
    be launched with ``radion-msix\\Radion.exe`` before the package is
    uploaded. On Windows the bundled interpreter precompiles the standard
    library and site-packages, because the Store installs the package
    read-only and Python could not write its bytecode cache there.
    """
    makeappx = find_makeappx()
    if makeappx is None:
        sys.exit("makeappx.exe not found: install the Windows SDK or set MAKEAPPX")
    payload = runtime.parent / "radion-msix"
    if payload.exists():
        shutil.rmtree(payload)
    commit = _windows_payload(runtime, cache, payload)
    if sys.platform == "win32":
        python = payload / "resources" / "runtime" / "python" / "python.exe"
        # unchecked-hash: the Store does not keep source mtimes, so
        # timestamp-checked bytecode would be ignored on every start.
        subprocess.run([str(python), "-I", "-m", "compileall", "-q", "-j", "0",
                        "--invalidation-mode", "unchecked-hash", str(python.parent / "Lib")], check=False)
    shutil.copytree(REPO / "desktop" / "msix" / "Assets", payload / "Assets")
    _write(payload / "AppxManifest.xml", msix_manifest(_version()))
    makepri = find_makepri(makeappx)
    if makepri is None:
        sys.exit("makepri.exe not found: install the Windows SDK or set MAKEPRI")
    index_assets(makepri, payload)
    package = runtime.parent / f"Radion-{msix_version(_version())}-x64.msix"
    subprocess.run([makeappx, "pack", "/o", "/h", "SHA256", "/d", str(payload), "/p", str(package)], check=True)
    print(f"{package}: {package.stat().st_size} bytes, sha256 {_sha256(package)}, commit {commit}")
    return package


def _size(path: Path) -> str:
    total = sum(p.lstat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())
    return _mb(total)


def _mb(n: int) -> str:
    return f"{n / 1e6:.0f} MB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", choices=sorted(TARGETS), required=True)
    parser.add_argument("--out", type=Path, default=REPO / "dist")
    parser.add_argument("--cache", type=Path, default=REPO / ".bundle-cache")
    parser.add_argument("--installer", action="store_true", help="build a per-user Windows x64 NSIS installer")
    parser.add_argument("--msix", action="store_true",
                        help="build the Windows x64 Microsoft Store package (needs makeappx)")
    args = parser.parse_args(argv)
    if shutil.which("uv") is None:
        sys.exit("uv is needed to build a bundle (not to run one)")
    if args.installer and (args.target != "windows-x86_64" or shutil.which("makensis") is None):
        parser.error("--installer requires the windows-x86_64 target and makensis on PATH")
    if args.msix and (args.target != "windows-x86_64" or args.installer):
        parser.error("--msix requires the windows-x86_64 target and cannot be combined with --installer")
    if args.installer and subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO
    ):
        parser.error("commit tracked changes before building an installer")
    build(TARGETS[args.target], args.out.resolve(), args.cache.resolve(), installer=args.installer, msix=args.msix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
