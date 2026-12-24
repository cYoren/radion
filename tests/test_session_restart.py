"""Study-session restart regression using a loopback-only deterministic model."""

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest

from radion.desktop import free_port

pytestmark = [pytest.mark.integration, pytest.mark.slow]


def wait_for(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.08)
    raise AssertionError("condition did not become true")


def test_restart_resumes_one_named_approval_without_repeating_model_or_tool(db_url, phantom_dir, tmp_path):
    permissions = tmp_path / "permissions.yaml"
    permissions.write_text("core: allow\n", encoding="utf-8")
    requests = []
    release_model = threading.Event()
    sent_view = {}

    def tool_call(name, args):
        return {"role": "assistant", "tool_calls": [{
            "id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)},
        }]}

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if len(requests) == 1:
                message = tool_call("render_view", {"slice_index": 25, "window": "lung"})
            elif len(requests) == 2:
                view = next(row for row in request["messages"] if row["role"] == "tool")
                sent_view.update(json.loads(view["content"]))
                message = tool_call("propose_finding", {
                    "concept": {"system": "SCT", "code": "786838002", "display": "Fixture finding"},
                    "view_refs": [sent_view["view_id"]],
                })
            elif len(requests) == 3:
                permissions.write_text("core: ask\n", encoding="utf-8")
                message = tool_call("draft_report", {"lines": [{
                    "text": "One synthetic slice was inspected.", "view_refs": [sent_view["view_id"]],
                }]})
            elif len(requests) == 4:
                return  # The request arrived; disconnect before returning its first response.
            else:
                # A provider may have accepted a turn even if its reply never arrives.
                release_model.wait(20)
                return
            payload = json.dumps({"choices": [{"message": message}], "usage": {"total_tokens": 11}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as model:
        thread = threading.Thread(target=model.serve_forever, daemon=True)
        thread.start()
        port = free_port(0)
        env = {
            **os.environ,
            "RADION_DATABASE_URL": db_url,
            "RADION_INGEST_DIR": str(phantom_dir),
            "RADION_WORK_DIR": str(tmp_path / "work"),
            "RADION_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "RADION_DESKTOP_ROOT": str(tmp_path),
            "RADION_DICOMWEB_URL": "",
            "RADION_API_KEY": "fixture-key",
            "RADION_CONSOLE_PASSWORD": "",
            "RADION_LLM_BASE_URL": f"http://127.0.0.1:{model.server_port}",
            "RADION_LLM_API_KEY": "",
            "RADION_LLM_MODEL": "synthetic-fixture",
            "RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION": "false",
            "RADION_PERMISSIONS_FILE": str(permissions),
            "RADION_PERMISSION_TIMEOUT_S": "90",
        }

        @contextmanager
        def api():
            with (tmp_path / "api.log").open("ab") as log:
                child = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "radion.api.app:create_app", "--factory", "--port", str(port)],
                    env=env, stdout=log, stderr=log,
                )
                try:
                    with httpx.Client(base_url=f"http://127.0.0.1:{port}",
                                      headers={"X-API-Key": "fixture-key"}, timeout=90) as client:
                        def healthy():
                            if child.poll() is not None:
                                raise AssertionError((tmp_path / "api.log").read_text())
                            try:
                                return client.get("/healthz").status_code == 200
                            except httpx.ConnectError:
                                return False

                        wait_for(healthy)
                        yield client
                finally:
                    child.kill()
                    child.wait(10)

        def checked(response):
            assert response.is_success, response.text
            return response.json()

        try:
            with api() as client:
                archive = tmp_path / "study.zip"
                with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
                    for path in sorted(phantom_dir.glob("*.dcm")):
                        zipped.write(path, path.name)
                with archive.open("rb") as study:
                    imported = checked(client.post("/api/v1/studies/upload", files={"files": study}))
                study_uid = imported["study_uid"]
                study_api = f"/api/v1/studies/{study_uid}"
                study_ui = f"/ui/studies/{study_uid}"
                denial = client.post(f"{study_api}/attest", json={"data_class": "public", "deidentified": True})
                assert denial.status_code == 422
                checked(client.post(f"{study_api}/attest", json={"data_class": "public", "deidentified": True, "actor": "test-reviewer"}))
                checked(client.post(f"{study_api}/analyse?sync=true",
                                    json={"source": "directory", "path": str(phantom_dir)}))
                run = checked(client.post(f"{study_api}/runs", json={"agent": "runner"}))["run_id"]
                events = f"/ui/runs/{run}/events"
                with client.stream("GET", events) as live:
                    assert live.is_success
                    first = None
                    for line in live.iter_lines():
                        if line.startswith("id: "):
                            first = line
                            break
                    assert first, checked(client.get(f"/api/v1/sessions/{run}"))["run"]
                pending_path = f"{study_ui}/permissions/pending"
                question = wait_for(lambda: checked(client.get(pending_path))["pending"])[0]
                cursor = checked(client.get(f"/api/v1/sessions/{run}"))["cursor"]

            with api() as client:
                resumed = checked(client.get(pending_path))["pending"][0]
                assert resumed["checkpoint_id"] == question["checkpoint_id"] and resumed["interrupted"]
                catch_up = client.get(events, headers={"Last-Event-ID": first.removeprefix("id: ")}).text
                assert f"{first}\n" not in catch_up and f"id: {cursor}\n" in catch_up
                assert '"status": "interrupted"' in catch_up
                answer = {"run_id": run, "approve": True, "checkpoint_id": question["checkpoint_id"]}
                decision = f"{study_ui}/permissions/decision"
                assert client.post(decision, json={**answer, "checkpoint_id": "approval-0"}).status_code == 409
                with ThreadPoolExecutor(max_workers=2) as pool:
                    responses = list(pool.map(lambda _: client.post(decision, json=answer), range(2)))
                success, conflict = sorted(responses, key=lambda response: response.status_code)
                assert checked(success)["status"] == "answered"
                assert conflict.status_code == 409
                assert client.post(decision, json=answer).status_code == 409
                trace = checked(client.get(f"/ui/runs/{run}"))
                assert len(trace["findings"]) == 1
                assert [row["tool"] for row in trace["calls"] if not row["error_code"]].count("draft_report") == 1
                assert len(requests) == 3
                assert checked(client.get(f"/api/v1/sessions/{run}"))["run"]["cost"]["tokens"] == 33
                assert client.get(f"/runs/{run}/replay").status_code == 200

                cancelled = checked(client.post(f"{study_api}/runs", json={"agent": "scripted"}))["run_id"]
                wait_for(lambda: checked(client.get(pending_path))["pending"])
                assert checked(client.post(f"/api/v1/sessions/{cancelled}/cancel"))["requested"]
                assert '"status": "cancelled"' in client.get(f"/ui/runs/{cancelled}/events").text

                disconnected = checked(client.post(f"{study_api}/runs", json={"agent": "runner"}))["run_id"]
                assert '"status": "interrupted"' in client.get(f"/ui/runs/{disconnected}/events").text
                trace = checked(client.get(f"/ui/runs/{disconnected}"))
                assert [row["tool"] for row in trace["calls"]] == ["model_turn_started"]
                assert not trace["findings"] and not trace["run"]["fallback"] and trace["run"]["report"] is None

                ambiguous = checked(client.post(f"{study_api}/runs", json={"agent": "runner"}))["run_id"]
                wait_for(lambda: len(requests) == 5)

            with api() as client:
                incomplete = checked(client.get(f"/api/v1/sessions/{ambiguous}"))
                assert incomplete["run"]["status"] == "interrupted"
                assert incomplete["approval_checkpoint"] is None
                assert client.post(decision, json={**answer, "run_id": ambiguous}).status_code == 409
                assert len(requests) == 5
        finally:
            release_model.set()
            model.shutdown()
            thread.join(5)
