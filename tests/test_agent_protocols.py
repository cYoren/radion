"""Read protocols as files (package 3.2 of docs/HARNESS-PLAN.md).

A protocol is a Markdown file with YAML frontmatter, the Agent Skills shape from
docs/REUSE.md. The exit test for this package is one line:

    a new ``protocols/my-read.md`` appears in the reading room's list
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from radion.agent import protocols as protocol_files
from radion.agent.protocols import ReadProtocol, list_protocols, method_block, resolve
from radion.agent.runner import _runner_user_content, create_study_run
from radion.bench.ledger import JsonlLedger
from radion.config import Settings, reset_settings_cache

GOOD = """---
name: my-read
description: My own chest CT method.
author: a radiologist
version: "2"
---

# My read

1. Check the acquisition.
2. Look at a montage.
"""


@pytest.fixture
def site(monkeypatch, tmp_path: Path) -> Path:
    """An empty site protocol folder, like the one a radiologist would own."""
    folder = tmp_path / "protocols"
    folder.mkdir(exist_ok=True)
    monkeypatch.setenv("RADION_PROTOCOLS_DIR", str(folder))
    return folder


def _names(entries: list[ReadProtocol]) -> list[str]:
    return [entry.name for entry in entries]


# -- the list ---------------------------------------------------------------


def test_packaged_protocols_ship_with_radion(site: Path):
    entries = list_protocols(Settings())
    names = _names(entries)

    assert names == ["chest-ct-systematic"]
    for entry in entries:
        assert entry.source == "packaged"
        assert entry.usable, entry.error
        assert entry.description
        assert "get_evidence" in entry.body
        assert Path(entry.path).parent == protocol_files.PACKAGED_DIR


def test_a_new_file_appears_in_the_list(site: Path):
    # The exit test: drop protocols/my-read.md in the folder, it is listed.
    (site / "my-read.md").write_text(GOOD, encoding="utf-8")

    entries = list_protocols(Settings())
    mine = [entry for entry in entries if entry.name == "my-read"]

    assert len(mine) == 1
    assert mine[0].source == "site"
    assert mine[0].usable
    assert mine[0].description == "My own chest CT method."
    assert mine[0].author == "a radiologist"
    assert mine[0].version == "2"
    assert mine[0].overrides is False
    assert _names(entries)[0] == "chest-ct-systematic"


def test_a_site_file_overrides_a_packaged_one_by_name_and_says_so(site: Path):
    (site / "chest.md").write_text(
        """---
name: chest-ct-systematic
description: This site reads chest CT its own way.
---

Our method: look at the montage, then measure only the index lesion.
""",
        encoding="utf-8",
    )

    entries = list_protocols(Settings())
    overrides = [entry for entry in entries if entry.name == "chest-ct-systematic"]

    assert len(overrides) == 1
    assert overrides[0].source == "site"
    assert overrides[0].overrides is True
    assert "index lesion" in overrides[0].body
    assert resolve("chest-ct-systematic", Settings()).body.startswith("Our method")


def test_unknown_frontmatter_keys_are_ignored_not_fatal(site: Path):
    (site / "borrowed.md").write_text(
        """---
name: borrowed
description: Written for another harness, still loadable here.
model: some-model
tools:
  allow: [render_view]
nested:
  anything: true
---

Read it in this order.
""",
        encoding="utf-8",
    )

    entry = resolve("borrowed", Settings())

    assert entry is not None
    assert entry.usable
    assert entry.body == "Read it in this order."


# -- malformed files --------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "text", "reason"),
    [
        ("broken.md", "---\nname: broken\ndescription: [unclosed\n---\n\nBody.\n", "not valid YAML"),
        ("noheader.md", "Just a method, no frontmatter.\n", "missing YAML frontmatter"),
        ("unclosed.md", "---\nname: unclosed\ndescription: no closing fence\n\nBody\n", "not closed"),
        (
            "nameless.md",
            "---\ndescription: no name here\n---\n\nBody.\n",
            "missing 'name'",
        ),
        (
            "nodesc.md",
            "---\nname: nodesc\n---\n\nBody.\n",
            "missing 'description'",
        ),
        ("empty.md", "---\nname: empty\ndescription: nothing to follow\n---\n\n", "empty body"),
    ],
)
def test_a_malformed_file_is_listed_with_its_reason_and_never_breaks_the_list(
    site: Path, filename: str, text: str, reason: str
):
    (site / filename).write_text(text, encoding="utf-8")

    entries = list_protocols(Settings())
    broken = [entry for entry in entries if not entry.usable]

    assert len(broken) == 1
    assert broken[0].error is not None
    assert reason in broken[0].error
    # The packaged defaults are unaffected by one bad file.
    assert resolve("chest-ct-systematic", Settings()) is not None
    # A malformed file never resolves into a run.
    assert resolve(broken[0].name, Settings()) is None


def test_a_malformed_site_file_does_not_hide_the_packaged_default(site: Path):
    # Same name, but broken: the packaged method is what would run, and the
    # broken file is reported next to it rather than replacing it.
    (site / "chest.md").write_text(
        "---\nname: chest-ct-systematic\n---\n\nBody with no description above.\n",
        encoding="utf-8",
    )

    entries = list_protocols(Settings())
    chest = [entry for entry in entries if entry.name == "chest-ct-systematic"]

    # The packaged default stays in its place; the broken file is reported after it.
    assert [entry.source for entry in chest] == ["packaged", "site"]
    chosen = resolve("chest-ct-systematic", Settings())
    assert chosen is not None
    assert chosen.source == "packaged"


def test_resolve_is_none_for_a_name_that_does_not_exist(site: Path):
    assert resolve("not-a-protocol", Settings()) is None
    assert resolve("", Settings()) is None
    assert resolve(None, Settings()) is None


def test_method_block_carries_the_name_the_description_and_the_body(site: Path):
    (site / "my-read.md").write_text(GOOD, encoding="utf-8")
    entry = resolve("my-read", Settings())
    assert entry is not None

    block = method_block(entry)

    assert block.startswith("Read protocol: my-read\nMy own chest CT method.\n")
    assert "1. Check the acquisition." in block


# -- the run ---------------------------------------------------------------


def test_the_runner_message_is_byte_identical_when_no_protocol_is_chosen():
    # Nothing about the prompt may change for a run that picked no protocol.
    expected = (
        "Study UID: 1.2.3\n"
        "Radiologist request: Full systematic read"
    )
    assert _runner_user_content("1.2.3", "Full systematic read") == expected
    assert _runner_user_content("1.2.3", "Full systematic read", None) == expected
    assert _runner_user_content("1.2.3", "Full systematic read", "") == expected


def test_the_method_is_appended_after_the_request():
    content = _runner_user_content("1.2.3", "Full systematic read", "Read protocol: x\nMethod.")
    assert content.startswith("Study UID: 1.2.3\nRadiologist request: Full systematic read\n\n")
    assert content.endswith("Read protocol: x\nMethod.")


def test_create_study_run_records_the_protocol_and_survives_the_ledger(tmp_path: Path):
    ledger = JsonlLedger(tmp_path / "ledger")
    settings = Settings(
        database_url="postgresql+psycopg://radion:radion@127.0.0.1:55432/radion_never_used",
        artifacts_dir=tmp_path / "artifacts",
        work_dir=tmp_path / "work",
        ingest_dir=tmp_path,
    )

    run = create_study_run(
        "1.2.3",
        agent="runner",
        request_text="Full systematic read",
        protocol="chest-ct-systematic",
        settings=settings,
        ledger=ledger,
    )
    stored = ledger.get_run(run.run_id)

    assert run.protocol == "chest-ct-systematic"
    assert stored is not None
    assert stored.protocol == "chest-ct-systematic"

    # A run with no protocol records nothing, rather than an empty string.
    plain = create_study_run("1.2.3", settings=settings, ledger=ledger)
    assert plain.protocol is None
    assert ledger.get_run(plain.run_id).protocol is None


# -- the two endpoints ------------------------------------------------------


@pytest.fixture
def console_client(monkeypatch, db_url, phantom_dir: Path, tmp_path: Path):
    monkeypatch.setenv("RADION_DATABASE_URL", db_url)
    monkeypatch.setenv("RADION_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RADION_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("RADION_INGEST_DIR", str(phantom_dir.parent))
    monkeypatch.setenv("RADION_BENCH_PACKS_DIR", str(tmp_path / "packs"))
    monkeypatch.setenv("RADION_BENCH_PRIVATE_DIR", str(tmp_path / "bench-private"))
    monkeypatch.setenv("RADION_PROTOCOLS_DIR", str(tmp_path / "protocols"))
    monkeypatch.setenv("RADION_API_KEY", "proto-secret")
    monkeypatch.delenv("RADION_CONSOLE_PASSWORD", raising=False)
    monkeypatch.delenv("RADION_LLM_MODEL", raising=False)
    reset_settings_cache()
    from radion.api.app import create_app

    (tmp_path / "protocols").mkdir(exist_ok=True)
    with TestClient(create_app()) as client:
        client.headers.update({"X-API-Key": "proto-secret"})
        yield client
    reset_settings_cache()


def test_both_endpoints_list_the_files(console_client, site: Path):
    (site / "my-read.md").write_text(GOOD, encoding="utf-8")

    api = console_client.get("/api/v1/protocols")
    console = console_client.get("/ui/protocols")

    assert api.status_code == 200 and console.status_code == 200
    for body in (api.json(), console.json()):
        names = [entry["name"] for entry in body["protocols"]]
        assert "my-read" in names
        assert body["usable"] == len(body["protocols"])
        assert body["directories"]["site"].endswith("protocols")


def test_a_broken_file_does_not_break_the_endpoints(console_client, site: Path):
    (site / "broken.md").write_text("---\nname: [unclosed\n---\n", encoding="utf-8")

    response = console_client.get("/api/v1/protocols")

    assert response.status_code == 200
    body = response.json()
    broken = [entry for entry in body["protocols"] if not entry["usable"]]
    assert len(broken) == 1
    assert broken[0]["error"]
    assert body["usable"] == len(body["protocols"]) - 1


def test_the_reading_room_page_carries_the_panel_and_the_new_file_is_in_its_list(
    console_client, site: Path, phantom_dir: Path
):
    # The exit test, through the wire: the file is on disk, the study page has the
    # panel, and the list the panel fetches contains the new protocol.
    (site / "my-read.md").write_text(GOOD, encoding="utf-8")
    created = console_client.post(
        "/api/v1/studies", json={"source": "directory", "path": str(phantom_dir)}
    )
    assert created.status_code == 200, created.text
    study_uid = created.json()["study_uid"]

    page = console_client.get(f"/studies/{study_uid}")

    assert page.status_code == 200
    assert 'id="agent-protocols"' in page.text
    assert "/ui/protocols" in page.text
    listed = console_client.get("/ui/protocols").json()
    assert "my-read" in [entry["name"] for entry in listed["protocols"]]


def test_an_unknown_protocol_is_refused_before_a_run_is_created(console_client):
    response = console_client.post(
        "/api/v1/studies/1.2.3/runs", json={"agent": "scripted", "protocol": "nope"}
    )
    assert response.status_code == 422
    assert "unknown read protocol" in response.json()["detail"]
