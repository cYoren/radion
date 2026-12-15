"""Providers file and model picker (``docs/HARNESS-PLAN.md`` 3.1).

Exit test, verbatim: *pick a provider and model in the UI, run, the trace
records which model.* The HTTP tests at the bottom do exactly that against a
stub chat endpoint on loopback: no request leaves the machine.

The unit tests above them cover the contract the picker relies on: no key is
read from ``providers.yaml`` or sent to a browser, a provider that claims to be
local must be a loopback URL, and a remote provider is refused with the name of
the opt-in it is missing (ADR 0012/0014).
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from radion.agent.providers import (
    ProviderError,
    delete_provider,
    is_local_url,
    load_catalog,
    load_provider_keys,
    provider_keys_file,
    providers_file,
    resolve_endpoint,
    run_label,
    save_provider_key,
    upsert_provider,
)
from radion.config import Settings, reset_settings_cache

pytestmark = pytest.mark.slow

API_KEY = "providers-secret"


def _write(path: Path, providers: list[dict]) -> None:
    path.write_text(yaml.safe_dump(providers, sort_keys=False), encoding="utf-8")


def _settings(path: Path, **overrides) -> Settings:
    base = {
        "providers_file": path,
        "llm_base_url": "http://localhost:11434",
        "llm_model": "",
    }
    base.update(overrides)
    return Settings(**base)


LOCAL = {
    "id": "ollama",
    "label": "Ollama (this machine)",
    "kind": "local",
    "base_url": "http://localhost:11434",
    "models": ["qwen3-vl:8b", "qwen3-vl:32b"],
}
REMOTE = {
    "id": "deepseek",
    "label": "DeepSeek (remote)",
    "kind": "remote",
    "base_url": "https://api.deepseek.com",
    "models": ["deepseek-v4.1-flash"],
    "api_key_env": "RADION_TEST_DEEPSEEK_KEY",
}


# -- the file ----------------------------------------------------------------


def test_data_root_holds_the_providers_file(tmp_path: Path) -> None:
    settings = Settings(desktop_root=tmp_path / "desktop")
    assert providers_file(settings) == tmp_path / "desktop" / "providers.yaml"

    from_env = Settings(providers_file=tmp_path / "elsewhere.yaml")
    assert providers_file(from_env) == tmp_path / "elsewhere.yaml"


def test_catalog_reads_providers_and_never_carries_a_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RADION_TEST_DEEPSEEK_KEY", "sk-not-for-the-browser")
    path = tmp_path / "providers.yaml"
    _write(path, [LOCAL, REMOTE])

    catalog = load_catalog(_settings(path))
    assert [p.id for p in catalog.providers] == ["ollama", "deepseek"]
    assert catalog.default_id == "ollama"
    assert catalog.default_model == "qwen3-vl:8b"
    assert catalog.errors == ()

    public = catalog.public()
    assert "sk-not-for-the-browser" not in json.dumps(public)
    assert set(public["providers"][1]) == {
        "id",
        "label",
        "kind",
        "models",
        "local",
        "opt_in_required",
        "key_configured",
    }
    assert public["providers"][1]["opt_in_required"] is True
    assert public["providers"][0]["opt_in_required"] is False

    # The key is read where the entry says to read it, at run time only.
    endpoint = resolve_endpoint(_settings(path), provider="deepseek")
    assert endpoint.model == "deepseek-v4.1-flash"
    assert endpoint.api_key == "sk-not-for-the-browser"
    assert endpoint.is_local is False
    assert endpoint.provider_id == "deepseek"


def test_a_key_in_the_file_is_refused_with_a_reason(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    _write(path, [{**LOCAL, "api_key": "sk-typed-in-the-wrong-place"}])

    catalog = load_catalog(_settings(path))
    # One malformed entry never takes the picker down: it degrades to the
    # endpoint Settings describes, and says what to fix.
    assert [p.id for p in catalog.providers] == ["default"]
    assert any("keys never live in providers.yaml" in e for e in catalog.errors)
    assert any("api_key_env" in e for e in catalog.errors)
    assert "sk-typed-in-the-wrong-place" not in json.dumps(catalog.public())


def test_local_kind_must_point_at_a_loopback_url(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    _write(path, [{**LOCAL, "base_url": "https://api.example.com"}])

    catalog = load_catalog(_settings(path))
    assert [p.id for p in catalog.providers] == ["default"]
    assert any("use kind: remote" in e for e in catalog.errors)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:11434/v1", True),
        ("http://127.0.0.1:8000", True),
        ("http://[::1]:8000/v1", True),
        ("https://localhost.example.com/v1", False),
        ("ftp://localhost/v1", False),
    ],
)
def test_loopback_detection(url: str, expected: bool) -> None:
    assert is_local_url(url) is expected


def test_unknown_provider_and_unlisted_model_name_what_is_available(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"
    _write(path, [LOCAL, REMOTE])
    settings = _settings(path)

    with pytest.raises(ProviderError) as unknown:
        resolve_endpoint(settings, provider="nope")
    assert "ollama" in str(unknown.value) and "deepseek" in str(unknown.value)

    with pytest.raises(ProviderError) as model:
        resolve_endpoint(settings, provider="ollama", model="gpt-3")
    assert "qwen3-vl:8b" in str(model.value)


def test_no_provider_keeps_the_configured_endpoint_and_old_label(tmp_path: Path) -> None:
    path = tmp_path / "providers.yaml"  # does not exist
    settings = _settings(path, llm_provider="ollama", llm_model="qwen3-vl:8b", llm_api_key="k")

    endpoint = resolve_endpoint(settings)
    assert endpoint.base_url == "http://localhost:11434"
    assert endpoint.model == "qwen3-vl:8b"
    assert endpoint.api_key == "k"
    assert endpoint.provider_id is None
    # The trace keeps reading the same as before a provider was pickable.
    assert run_label(settings) == "qwen3-vl:8b"

    _write(path, [LOCAL])
    assert run_label(_settings(path), provider="ollama", model="qwen3-vl:32b") == (
        "ollama/qwen3-vl:32b"
    )
    # A provider with no model chosen resolves to the first model it offers, so
    # the label states the model that will actually answer.
    assert run_label(_settings(path), provider="ollama") == "ollama/qwen3-vl:8b"


def test_saved_provider_key_is_private_and_resolved(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "providers.yaml"
    settings = _settings(path)
    upsert_provider(settings, REMOTE)
    save_provider_key(settings, "deepseek", "sk-saved-in-private-store")
    keys_path = provider_keys_file(settings)
    assert keys_path.stat().st_mode & 0o777 == 0o600
    assert "sk-saved-in-private-store" in keys_path.read_text(encoding="utf-8")
    assert "sk-saved-in-private-store" not in path.read_text(encoding="utf-8")
    catalog = load_catalog(settings)
    assert catalog.get("deepseek").key_configured is True
    assert "sk-saved-in-private-store" not in json.dumps(catalog.public())
    assert resolve_endpoint(settings, provider="deepseek").api_key == "sk-saved-in-private-store"
    # An explicit environment variable still takes precedence.
    monkeypatch.setenv("RADION_TEST_DEEPSEEK_KEY", "sk-from-env")
    assert resolve_endpoint(settings, provider="deepseek").api_key == "sk-from-env"
    # Deleting the provider removes its saved key too.
    delete_provider(settings, "deepseek")
    assert "sk-saved-in-private-store" not in json.dumps(load_provider_keys(settings))


def test_saved_local_preference_applies_unless_env_wins(tmp_path: Path, monkeypatch) -> None:
    from radion.config import save_preferences

    path = tmp_path / "providers.yaml"
    settings = _settings(path)
    save_preferences(settings, {"llm_allow_external_transmission": True})
    fresh = Settings(providers_file=path, llm_base_url="http://localhost:11434", llm_model="")
    assert fresh.llm_allow_external_transmission is True
    monkeypatch.setenv("RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION", "false")
    overridden = Settings(providers_file=path, llm_base_url="http://localhost:11434", llm_model="")
    assert overridden.llm_allow_external_transmission is False


# -- the reading room --------------------------------------------------------


@pytest.fixture(scope="module")
def agent_room(db_url, phantom_dir, tmp_path_factory):
    """One analysed phantom study and one console, shared by the HTTP tests."""
    import io
    import zipfile

    root = tmp_path_factory.mktemp("agent-providers")
    provider_path = root / "providers.yaml"
    _write(provider_path, [LOCAL, REMOTE])

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RADION_DATABASE_URL", db_url)
        patch.setenv("RADION_ARTIFACTS_DIR", str(root / "artifacts"))
        patch.setenv("RADION_WORK_DIR", str(root / "work"))
        patch.setenv("RADION_INGEST_DIR", str(phantom_dir.parent))
        patch.setenv("RADION_BENCH_PACKS_DIR", str(root / "packs"))
        patch.setenv("RADION_BENCH_PRIVATE_DIR", str(root / "bench-private"))
        patch.setenv("RADION_API_KEY", API_KEY)
        patch.setenv("RADION_PROVIDERS_FILE", str(provider_path))
        patch.setenv("RADION_LLM_MODEL", "")
        patch.setenv("RADION_LLM_BASE_URL", "http://localhost:11434")
        patch.delenv("RADION_LLM_API_KEY", raising=False)
        patch.delenv("RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION", raising=False)
        patch.delenv("RADION_MCP_ALLOW_RESTRICTED", raising=False)
        patch.delenv("RADION_CONSOLE_PASSWORD", raising=False)
        reset_settings_cache()

        from radion.api.app import create_app

        with TestClient(create_app()) as client:
            client.headers.update({"X-API-Key": API_KEY})

            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as bundle:
                for dcm in sorted(phantom_dir.glob("*.dcm")):
                    bundle.write(dcm, arcname=dcm.name)
            uploaded = client.post(
                "/api/v1/studies/upload",
                files=[("files", ("phantom.zip", archive.getvalue(), "application/zip"))],
                data={"analyse": "false"},
            )
            assert uploaded.status_code == 200, uploaded.text
            study_uid = uploaded.json()["study_uid"]

            analysed = client.post(
                f"/api/v1/studies/{study_uid}/analyse",
                json={"source": "directory", "path": str(phantom_dir)},
                params={"sync": True},
            )
            assert analysed.status_code == 200, analysed.text
            yield client, study_uid, provider_path

        reset_settings_cache()


@pytest.fixture
def stub_llm():
    """A chat endpoint on loopback that records what it was asked for."""
    captured: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - stdlib name
            length = int(self.headers.get("Content-Length") or 0)
            captured.append(json.loads(self.rfile.read(length) or b"{}"))
            body = json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "Read complete."}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # keep pytest output clean
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", captured
    finally:
        server.shutdown()
        server.server_close()


def test_provider_catalogue_is_served_without_keys(agent_room) -> None:
    client, _, provider_path = agent_room
    _write(provider_path, [LOCAL, REMOTE])

    for url, headers in (("/api/v1/providers", {}), ("/ui/providers", {})):
        response = client.get(url, headers=headers)
        assert response.status_code == 200, response.text
        body = response.json()
        assert [p["id"] for p in body["providers"]] == ["ollama", "deepseek"]
        assert body["external_transmission"] is False
        assert body["errors"] == []
        assert "sk-" not in response.text
        assert "api_key" not in response.text

    # A broken file is reported, not fatal: the picker still renders a choice.
    provider_path.write_text("- id: [unclosed\n", encoding="utf-8")
    broken = client.get("/ui/providers").json()
    assert broken["errors"]
    assert [p["id"] for p in broken["providers"]] == ["default"]


def test_pick_a_provider_and_model_and_the_run_records_it(agent_room, stub_llm) -> None:
    client, study_uid, provider_path = agent_room
    base_url, captured = stub_llm
    _write(
        provider_path,
        [
            {
                "id": "stub",
                "label": "Stub (this machine)",
                "kind": "local",
                "base_url": base_url,
                "models": ["stub-small", "stub-large"],
            }
        ],
    )

    # What the picker offers, and what it posts.
    picker = client.get("/ui/providers").json()
    offered = next(p for p in picker["providers"] if p["id"] == "stub")
    assert offered["models"] == ["stub-small", "stub-large"]

    started = client.post(
        f"/ui/studies/{study_uid}/runs",
        json={
            "agent": "runner",
            "request": "Full systematic read",
            "provider": offered["id"],
            "model": offered["models"][1],
        },
        params={"sync": True},
    )
    assert started.status_code == 200, started.text
    finished = started.json()
    # The trace's own record of which provider and model read the study.
    assert finished["agent_label"] == "runner:stub/stub-large"
    assert finished["status"] == "answered", finished.get("note")
    assert finished["fallback"] in (None, "")

    # The run history the reading room lists says the same thing.
    listed = client.get(f"/api/v1/studies/{study_uid}/runs").json()["runs"]
    assert any(r["run_id"] == finished["run_id"] and r["agent_label"] == "runner:stub/stub-large" for r in listed)

    # And the model id reached the wire, not just the label.
    assert captured, "the runner never called the chosen endpoint"
    assert captured[0]["model"] == "stub-large"


def test_a_remote_provider_is_refused_with_the_missing_opt_in(agent_room) -> None:
    client, study_uid, provider_path = agent_room
    _write(provider_path, [REMOTE])

    response = client.post(
        f"/api/v1/studies/{study_uid}/runs",
        json={"agent": "runner", "provider": "deepseek", "model": "deepseek-v4.1-flash"},
        params={"sync": True},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "error"
    assert "RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION" in (body["note"] or "")
    assert body["fallback"] is None  # refused, not silently re-read by the scripted policy


def test_an_unknown_provider_is_a_422_with_the_list(agent_room) -> None:
    client, study_uid, provider_path = agent_room
    _write(provider_path, [LOCAL])

    response = client.post(
        f"/api/v1/studies/{study_uid}/runs",
        json={"agent": "runner", "provider": "nope"},
    )
    assert response.status_code == 422, response.text
    assert "ollama" in response.json()["detail"]


def test_the_reading_room_includes_the_picker(agent_room) -> None:
    client, study_uid, _ = agent_room
    page = client.get(f"/studies/{study_uid}")
    assert page.status_code == 200, page.text
    assert 'id="agent-provider"' in page.text
    assert 'id="agent-model"' in page.text
    assert "/ui/providers" in page.text


def test_settings_manages_providers_and_nav_is_radiologist_first(agent_room) -> None:
    client, _study_uid, provider_path = agent_room
    # Primary navigation has only the two radiologist-facing areas.
    worklist_page = client.get("/worklist").text
    nav = worklist_page.split('<nav class="side-nav"', 1)[1].split("</nav>", 1)[0]
    assert "Worklist" in nav and "Settings" in nav
    assert "Research" not in nav and "Agent runs" not in nav
    assert 'class="site-header"' not in worklist_page
    settings_page = client.get("/settings")
    assert settings_page.status_code == 200
    assert "Model providers" in settings_page.text
    assert "Advanced and research tools" in settings_page.text
    # Create a remote provider through the Settings API with a write-only key.
    created = client.post(
        "/ui/providers",
        json={
            "id": "ui-test-provider",
            "label": "UI test remote",
            "kind": "remote",
            "base_url": "https://api.example.com/v1",
            "models": "vision-a, vision-b",
            "api_key": "sk-created-in-settings",
        },
    )
    assert created.status_code == 200, created.text
    body = created.json()
    saved = next(p for p in body["providers"] if p["id"] == "ui-test-provider")
    assert saved["models"] == ["vision-a", "vision-b"]
    assert saved["key_configured"] is True
    assert "sk-created-in-settings" not in created.text
    assert "sk-created-in-settings" not in provider_path.read_text(encoding="utf-8")
    keys_path = provider_path.parent / "provider-keys.yaml"
    assert keys_path.stat().st_mode & 0o777 == 0o600
    # Explicit remote-transmission opt-in persists in the local preferences file.
    before = client.get("/ui/providers").json()["external_transmission"]
    toggled = client.post(
        "/ui/preferences", json={"llm_allow_external_transmission": not before}
    )
    assert toggled.status_code == 200, toggled.text
    assert toggled.json()["external_transmission"] is (not before)
    assert (provider_path.parent / "preferences.yaml").is_file()
    # Restore the default so later tests sharing the module fixture are unaffected.
    client.post("/ui/preferences", json={"llm_allow_external_transmission": before})
    # Remove the provider through the UI endpoint; its key is removed with it.
    deleted = client.delete("/ui/providers/ui-test-provider")
    assert deleted.status_code == 200, deleted.text
    assert all(p["id"] != "ui-test-provider" for p in deleted.json()["providers"])
    assert "ui-test-provider" not in load_provider_keys(Settings(providers_file=provider_path))
