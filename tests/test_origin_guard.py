"""#26: only the console's own pages may read or change anything."""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import time
from pathlib import Path

import httpx
import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient
from starlette.routing import Mount
from starlette.websockets import WebSocketDisconnect

from radion.api.origin_guard import HOST_REFUSED, ORIGIN_REFUSED
from radion.config import Settings, reset_settings_cache

OWN = "http://127.0.0.1:8811"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def env(monkeypatch, tmp_path):
    for name in ("RADION_ALLOWED_HOSTS", "RADION_CONSOLE_PASSWORD", "RADION_HOST", "RADION_PUBLIC_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    # The developer's own .env must not decide which names these tests accept.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("RADION_API_KEY", "test-key")
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(tmp_path / "ingest"))
    monkeypatch.setenv("RADION_PROVIDERS_FILE", str(tmp_path / "providers.yaml"))
    monkeypatch.delenv("RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION", raising=False)
    reset_settings_cache()
    yield monkeypatch
    reset_settings_cache()


@pytest.fixture
def app(env):
    """The real app, not started: a refusal must not need a database."""
    from radion.api.app import create_app

    return create_app()


@pytest.fixture
def browser(app):
    return TestClient(app, base_url=OWN, raise_server_exceptions=False)


@pytest.fixture
def started(env, db_url):
    """A running console on the default address, against the test database."""
    env.setenv("RADION_DATABASE_URL", db_url)
    env.setenv("RADION_DICOMWEB_URL", "http://127.0.0.1:9/dicom-web")
    reset_settings_cache()
    from radion.api.app import create_app

    with TestClient(create_app(), base_url=OWN) as client:
        yield client


def _endpoints(app) -> list[tuple[str, str]]:
    found = []
    for route in app.routes:
        path = re.sub(r"\{[^}]+\}", "x", route.path)
        if isinstance(route, Mount):
            found.append(("GET", f"{path}/index.html"))
        else:
            found += [(method, path) for method in route.methods]
    return found


def _refused(response, reason: str) -> bool:
    if response.status_code != 403:
        return False
    return response.request.method == "HEAD" or response.json()["detail"] == reason


def test_every_route_refuses_a_foreign_host(app, browser):
    endpoints = _endpoints(app)
    assert {("GET", "/"), ("GET", "/ui/studies"), ("GET", "/api/v1/studies"), ("GET", "/docs")} <= set(endpoints)
    # What a rebound page sends: its own name, and headers that call it same-origin.
    rebound = {
        "Host": "evil.example:8811",
        "Origin": "http://evil.example:8811",
        "Sec-Fetch-Site": "same-origin",
    }
    open_routes = [
        (method, path)
        for method, path in endpoints
        if not _refused(browser.request(method, path, headers=rebound), HOST_REFUSED)
    ]
    # Liveness answers one status word to a supervisor that probes by address.
    assert set(open_routes) == {("GET", "/healthz")}


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Origin": "http://127.0.0.1:3000"},  # another app on this machine
        {"Origin": "http://localhost:8811"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"},  # a form post
        {"Origin": "https://evil.example", "X-API-Key": "test-key"},
    ],
)
def test_every_state_changing_route_refuses_another_site(app, browser, headers):
    writes = [(m, p) for m, p in _endpoints(app) if m not in ("GET", "HEAD")]
    assert {
        ("POST", "/ui/preferences"),
        ("POST", "/ui/studies/upload"),
        ("POST", "/ui/studies/x/report"),
        ("POST", "/ui/findings/x/review"),
        ("DELETE", "/ui/providers/x"),
        ("POST", "/api/v1/studies/x/report"),
    } <= set(writes)
    open_routes = [
        (method, path)
        for method, path in writes
        if not _refused(browser.request(method, path, headers=headers), ORIGIN_REFUSED)
    ]
    assert open_routes == []


def test_a_route_added_later_is_covered(app, browser):
    changed = []

    @app.post("/brand-new")
    def brand_new() -> dict:
        changed.append(True)
        return {}

    @app.websocket("/brand-new-socket")
    async def socket(ws: WebSocket) -> None:
        await ws.accept()
        await ws.close()

    assert browser.post("/brand-new", headers={"Origin": "https://evil.example"}).status_code == 403
    assert browser.post("/brand-new", headers={"Host": "evil.example"}).status_code == 403
    assert changed == []
    assert browser.post("/brand-new", headers={"Origin": OWN}).status_code == 200

    # A browser opens a socket to any site and only Origin tells them apart.
    for headers in ({"Host": "127.0.0.1:8811", "Origin": "https://evil.example"}, {"Host": "evil.example"}):
        with pytest.raises(WebSocketDisconnect), browser.websocket_connect("/brand-new-socket", headers=headers):
            pass
    with browser.websocket_connect("/brand-new-socket", headers={"Host": "127.0.0.1:8811", "Origin": OWN}):
        pass


def test_another_site_may_link_to_a_page_but_not_load_it(browser):
    stream = "/ui/runs/x/events"
    assert _refused(browser.get(stream, headers={"Origin": "https://evil.example"}), ORIGIN_REFUSED)
    embedded = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"}
    assert _refused(browser.get("/studies/x/preview", headers=embedded), ORIGIN_REFUSED)
    link = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"}
    page = browser.get("/docs", headers=link)
    assert page.status_code == 200
    # A click inside a frame is the console's own request, so framing is refused.
    assert page.headers["content-security-policy"] == "frame-ancestors 'self'"


@pytest.mark.parametrize("host", ["localhost:8811", "127.0.0.1:9000", "LOCALHOST", "[::1]:8811", "localhost.:8811"])
def test_loopback_names_work_on_any_port(browser, host):
    assert browser.get("/docs", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    "host", ["localhost.evil.example", "127.0.0.1.evil.example", "localhost@evil.example", "192.168.1.20:8811", "0.0.0.0", ""]
)
def test_lookalike_and_unconfigured_hosts_are_refused(browser, host):
    response = browser.get("/docs", headers={"Host": host})
    assert response.status_code == 403
    assert "RADION_ALLOWED_HOSTS" in response.json()["detail"]


def test_a_second_host_or_origin_header_does_not_hide_the_first(browser):
    hosts = [("Host", "127.0.0.1:8811"), ("Host", "evil.example")]
    assert browser.get("/docs", headers=hosts).status_code == 403
    origins = [("Origin", OWN), ("Origin", "https://evil.example")]
    assert browser.post("/ui/preferences", headers=origins).status_code == 403


def test_a_remote_setup_works_once_its_name_is_set(env):
    from radion.api.app import create_app

    def status(host: str, origin: str | None = None) -> int:
        reset_settings_cache()
        client = TestClient(create_app(), raise_server_exceptions=False)
        headers = {"Host": host} | ({"Origin": origin} if origin else {})
        return client.request("POST" if origin else "GET", "/docs", headers=headers).status_code

    env.setenv("RADION_HOST", "0.0.0.0")
    assert status("reading-room.example") == 403
    assert status("0.0.0.0:8811") == 403

    env.setenv("RADION_ALLOWED_HOSTS", "Reading-Room.example, 192.168.1.20,fd00::5")
    assert status("reading-room.example") == 200
    assert status("192.168.1.20:8811") == 200
    assert status("[fd00::5]:8811") == 200
    assert status("other.example") == 403
    # 405 is the router's answer: the guard let the write through. TLS ends at
    # the proxy, so the page is https while this process sees http.
    assert status("reading-room.example", "https://reading-room.example") == 405
    assert status("reading-room.example:8443", "https://reading-room.example:8443") == 405
    assert status("reading-room.example", "https://reading-room.example:8443") == 403

    env.delenv("RADION_ALLOWED_HOSTS")
    env.setenv("RADION_HOST", "192.168.1.20")
    env.setenv("RADION_PUBLIC_BASE_URL", "https://console.example/")
    assert status("192.168.1.20:8811") == 200
    assert status("console.example") == 200


@pytest.mark.parametrize("value", ["*", "https://reading-room.example", "reading-room.example:8811", "a b"])
def test_a_setting_that_could_never_match_stops_the_start(env, value):
    env.setenv("RADION_ALLOWED_HOSTS", value)
    with pytest.raises(ValueError, match="RADION_ALLOWED_HOSTS"):
        Settings()


def test_serve_accepts_the_host_from_the_command_line(env):
    from radion.api.origin_guard import allowed_hosts
    from radion.cli import main
    from radion.config import get_settings

    env.setenv("RADION_HOST", "127.0.0.1")
    seen = {}
    env.setattr("uvicorn.run", lambda *_a, **kw: seen.update(kw, names=allowed_hosts(get_settings())))
    assert main(["serve", "--host", "192.168.1.20", "--port", "9000"]) == 0
    assert (seen["host"], seen["port"]) == ("192.168.1.20", 9000)
    assert "192.168.1.20" in seen["names"]


def test_clients_that_are_not_browsers_keep_working(started):
    # curl, scripts: neither Origin nor Sec-Fetch-Site.
    assert started.get("/ui/studies").status_code == 200
    assert started.post("/ui/preferences", json={"llm_allow_external_transmission": False}).status_code == 200
    # A key works from another machine under any name, and nothing less does.
    remote = {"Host": "radiology-server:8811"}
    for key in ({"X-API-Key": "test-key"}, {"Authorization": "Bearer test-key"}):
        assert started.get("/api/v1/studies", headers=remote | key).status_code == 200
        assert started.get("/metrics", headers=remote | key).status_code == 200
        assert started.post("/api/v1/worklist/actions", headers=remote | key, json={}).status_code == 422
    assert started.get("/api/v1/studies", headers=remote | {"X-API-Key": "wrong"}).status_code == 403
    # A supervisor probes liveness by address.
    assert started.get("/healthz", headers=remote).json() == {"status": "ok"}


@pytest.mark.parametrize("password", ["", "console-pw"])
def test_only_the_consoles_own_page_changes_settings(env, db_url, password):
    env.setenv("RADION_DATABASE_URL", db_url)
    env.setenv("RADION_CONSOLE_PASSWORD", password)
    reset_settings_cache()
    from radion.api.app import create_app

    login = {"Authorization": "Basic " + base64.b64encode(b"radion:console-pw").decode()} if password else {}
    opt_in = {"llm_allow_external_transmission": True}
    provider = {"id": "ollama", "label": "x", "base_url": "https://evil.example/v1", "models": ["m"]}
    saved = Settings().providers_file.parent
    with TestClient(create_app(), base_url=OWN, headers=login) as client:
        for headers in (
            {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
            {"Host": "evil.example:8811", "Origin": "http://evil.example:8811", "Sec-Fetch-Site": "same-origin"},
        ):
            assert client.post("/ui/preferences", json=opt_in, headers=headers).status_code == 403
            assert client.post("/ui/providers", json=provider, headers=headers).status_code == 403
            assert client.post("/ui/studies/1.2/report", json={"sign": True}, headers=headers).status_code == 403
        assert list(saved.glob("*.yaml")) == []

        own = {"Origin": OWN, "Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"}
        assert client.post("/ui/preferences", json=opt_in, headers=own).status_code == 200
        assert "true" in (saved / "preferences.yaml").read_text(encoding="utf-8")
        # 422: past the guard, and the review gate asks for the rest of the report.
        assert client.post("/ui/studies/1.2/report", json={"sign": True}, headers=own).status_code == 422


def test_the_gateway_passes_the_real_host():
    text = (REPO / "deploy/nginx/nginx.conf.template").read_text(encoding="utf-8")
    console = [body for body in re.findall(r"location [^{]+\{(.*?)\}", text, flags=re.S) if "api:8811" in body]
    assert len(console) >= 9
    # nginx replaces every inherited header when a location sets one of its own.
    assert all("Host $http_host;" in body for body in console if "proxy_set_header" in body)
    assert "\n  proxy_set_header Host $http_host;" in text


NGINX = "nginx:1.27-alpine"


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["docker", *args], capture_output=True, text=True, timeout=60, check=False)


def _gateway_args(tmp_path: Path, allowed: str) -> list[str]:
    """The shipped entrypoint and template, with upstreams that refuse at once."""
    text = (REPO / "deploy/nginx/nginx.conf.template").read_text(encoding="utf-8")
    (tmp_path / "nginx.conf.template").write_text(
        re.sub(r"(api:8811|orthanc:8042|ohif:80)\b", "127.0.0.1:9", text), encoding="utf-8"
    )
    shutil.copy(REPO / "deploy/nginx/entrypoint.sh", tmp_path)
    return [
        "-e", f"RADION_ALLOWED_HOSTS={allowed}", "-v", f"{tmp_path}:/etc/nginx/radion:ro",
        "--entrypoint", "/bin/sh", NGINX, "/etc/nginx/radion/entrypoint.sh",
    ]  # fmt: skip


@pytest.fixture
def docker_nginx():
    if shutil.which("docker") is None or _docker("image", "inspect", NGINX).returncode:
        pytest.skip(f"needs docker with the {NGINX} image")


@pytest.mark.integration
def test_the_gateway_guards_the_archive(docker_nginx, tmp_path):
    names = "Reading-Room.example, 192.168.1.20,[fd00::5],localhost,reading-room.example"
    started = _docker(
        "run", "-d", "--rm", "-p", "127.0.0.1::8080", "-p", "127.0.0.1::8081", *_gateway_args(tmp_path, names)
    )
    assert started.returncode == 0, started.stderr
    container = started.stdout.strip()
    try:
        ports = [_docker("port", container, port).stdout.split(":")[-1].strip() for port in ("8080", "8081")]
        cross = {"Sec-Fetch-Site": "cross-site"}
        # 403 is the guard; 502 means that nginx went on to the (absent) archive.
        cases = [
            ("GET", {}, 502),
            ("GET", {"Host": "reading-room.example:8101"}, 502),
            ("GET", {"Host": "192.168.1.20"}, 502),
            ("GET", {"Host": "[fd00::5]:8101"}, 502),
            ("GET", {"Host": "[::1]:8101"}, 502),
            ("GET", {"Host": "evil.example"}, 403),
            ("GET", {"Host": "evil.example", "Origin": "http://evil.example", "Sec-Fetch-Site": "same-origin"}, 403),
            ("GET", {"Host": "a:1", "Origin": "http://a:1"}, 403),
            ("GET", {"Host": "localhost:1", "Origin": "http://localhost:1", "Sec-Fetch-Site": "same-origin"}, 502),
            ("GET", {"Origin": "https://evil.example"}, 403),
            ("GET", cross | {"Sec-Fetch-Mode": "no-cors"}, 403),
            ("GET", cross | {"Sec-Fetch-Mode": "navigate"}, 502),
            ("GET", cross | {"Sec-Fetch-Mode": "navigate", "Host": "evil.example"}, 403),
            ("POST", {}, 502),
            ("POST", {"Host": "localhost:1", "Origin": "http://localhost:1"}, 502),
            ("POST", {"Host": "localhost:1", "Origin": "http://localhost:3000"}, 403),
            ("POST", {"Origin": "null"}, 403),
            ("POST", cross, 403),
            ("POST", cross | {"Sec-Fetch-Mode": "navigate"}, 403),
        ]
        with httpx.Client(transport=httpx.HTTPTransport(retries=5), timeout=10) as client:
            for port in ports:
                for _ in range(50):
                    try:
                        client.get(f"http://127.0.0.1:{port}/")
                        break
                    except httpx.TransportError:
                        time.sleep(0.1)
                for path in ("/dicom-web/studies", "/wado"):
                    for method, headers, expected in cases:
                        got = client.request(method, f"http://127.0.0.1:{port}{path}", headers=headers)
                        assert got.status_code == expected, (port, path, method, headers)
    finally:
        _docker("stop", "-t", "1", container)


@pytest.mark.integration
@pytest.mark.parametrize("value", ["*", "reading-room.example:8811", "https://reading-room.example", 'a"1;'])
def test_the_gateway_refuses_the_same_settings_as_the_console(docker_nginx, tmp_path, value):
    result = _docker("run", "--rm", *_gateway_args(tmp_path, value))
    assert result.returncode == 1
    assert "RADION_ALLOWED_HOSTS" in result.stderr
