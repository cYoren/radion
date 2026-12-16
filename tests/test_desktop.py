"""The desktop launcher's decisions, without starting Postgres or a server.

The end-to-end path (bundle -> Postgres -> assistant -> findings) is exercised on
real machines by docs/DESKTOP-RELEASE.md; these pin the parts that decide
whether a second click starts a second copy, and where the data goes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from radion import desktop
from radion.config import Settings
from radion.doctor import _check_paths, _check_ports, last_problem_line
from radion.platform import desktop as platform_desktop


def test_the_app_opens_on_the_assistant_start_screen():
    """The shell and the browser land on the assistant start page.

    The Electron readiness regex in ``desktop/src/main.ts`` matches this exact
    URL, so the two must always move together.
    """

    assert desktop.home_url(8811) == "http://127.0.0.1:8811/assistant"
    main_ts = Path(desktop.__file__).resolve().parents[2] / "desktop" / "src" / "main.ts"
    shell = main_ts.read_text(encoding="utf-8")
    assert "\\/assistant$" in shell, "the shell no longer waits for the assistant URL"
    assert "/worklist" not in shell, "the shell still waits for the old worklist URL"


def test_linux_desktop_root_is_per_user_and_server_root_is_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert platform_desktop.desktop_root("linux") == tmp_path / "radion"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert platform_desktop.desktop_root("linux") == Path.home() / ".local" / "share" / "radion"
    from radion.platform import paths

    assert paths.data_root("linux") == Path("/var/lib/radion")  # frozen server default


def test_windows_and_macos_desktop_root_is_the_platform_default():
    from radion.platform import paths

    for system in ("windows", "darwin"):
        assert platform_desktop.desktop_root(system) == paths.data_root(system)
    assert platform_desktop.executable("initdb", "windows") == "initdb.exe"
    assert platform_desktop.executable("initdb", "darwin") == "initdb"


def test_environment_keeps_everything_under_the_root_and_on_loopback(tmp_path):
    env = desktop.environment(desktop.Layout(tmp_path), pg_port=5, http_port=6, password="pw")
    assert env["RADION_HOST"] == "127.0.0.1"
    assert env["RADION_DATABASE_URL"] == "postgresql+psycopg://radion:pw@127.0.0.1:5/radion"
    for key, value in env.items():
        if key.endswith("_DIR") or key in ("HF_HOME", "RADION_DESKTOP_ROOT"):
            assert Path(value).is_relative_to(tmp_path), key
    settings = Settings(**{k.removeprefix("RADION_").lower(): v for k, v in env.items() if k.startswith("RADION_")})
    assert settings.desktop_root == tmp_path and settings.port == 6


def test_a_second_launch_cannot_claim_a_starting_install(tmp_path):
    layout = desktop.Layout(tmp_path)
    layout.create()
    assert desktop.running(layout) == ("down", None)
    assert desktop.claim_state(layout, http_port=1, pg_port=2)
    assert not desktop.claim_state(layout, http_port=3, pg_port=4)
    assert desktop.running(layout) == ("starting", None)  # nothing answers on port 1


def test_a_state_file_from_a_killed_run_is_stale(tmp_path):
    layout = desktop.Layout(tmp_path)
    layout.create()
    assert desktop.claim_state(layout, http_port=1, pg_port=2)
    old = time.time() - desktop.STARTING_GRACE_S - 5
    os.utime(layout.state_file, (old, old))
    assert desktop.running(layout) == ("stale", None)
    assert desktop.request_stop(layout, wait_s=0.1)  # nothing to wait for


def test_a_state_file_whose_launcher_died_is_stale_at_once(tmp_path):
    import json

    layout = desktop.Layout(tmp_path)
    layout.create()
    finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    layout.state_file.write_text(json.dumps({"pid": int(finished.stdout), "http_port": 1, "pg_port": 2}))
    assert desktop.running(layout) == ("stale", None)
    assert not platform_desktop.pid_alive(0) and not platform_desktop.pid_alive(-1)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows pipe and SciPy DLL regression")
def test_supervisor_pipe_does_not_block_scipy_import():
    import queue
    import threading

    script = """
import threading

from radion.platform.desktop import wait_for_supervisor_stop

stopped = threading.Event()

def supervise():
    wait_for_supervisor_stop(0)
    stopped.set()

threading.Thread(target=supervise, daemon=True).start()
assert not stopped.wait(0.2)
from scipy.linalg import blas
assert not stopped.is_set()
print('ready', flush=True)
assert stopped.wait(5), 'supervisor closed the pipe without stopping the runtime'
"""
    with subprocess.Popen(
        [sys.executable, "-c", script], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    ) as runtime:
        assert runtime.stdin is not None and runtime.stdout is not None
        messages: queue.Queue[str] = queue.Queue()

        def read_ready():
            messages.put(runtime.stdout.readline().strip())

        reader = threading.Thread(target=read_ready, daemon=True)
        reader.start()
        try:
            try:
                ready = messages.get(timeout=20)
            except queue.Empty:
                pytest.fail("the SciPy import did not finish with the supervisor pipe open")
            assert ready == "ready"
            runtime.stdin.close()
            assert runtime.wait(timeout=6) == 0
        finally:
            if runtime.poll() is None:
                runtime.kill()
            reader.join()


def test_a_stale_stop_request_is_cleared_before_a_new_launch(tmp_path, monkeypatch):
    layout = desktop.Layout(tmp_path)
    layout.create()
    layout.stop_file.write_text("12345\n", encoding="utf-8")
    monkeypatch.setattr(desktop, "free_port", lambda preferred: preferred)
    monkeypatch.setattr(desktop, "claim_state", lambda layout, **ports: True)

    assert desktop.running(layout) == ("down", None)
    # The cleanup happens before the server and watcher are started. Keep the
    # rest of serve out of this unit test by making the first setup step fail.
    def fail_after_cleanup(_layout):
        raise RuntimeError("stop after cleanup")

    monkeypatch.setattr(desktop, "_password", fail_after_cleanup)
    try:
        desktop.serve(layout, browser=False)
    except RuntimeError as exc:
        assert str(exc) == "stop after cleanup"
    assert not layout.stop_file.exists()


def test_free_port_falls_back_when_the_preferred_one_is_taken():
    import socket

    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        held.listen()
        taken = held.getsockname()[1]
        assert desktop.free_port(taken) != taken


def test_doctor_names_the_log_line_to_read(tmp_path):
    log = tmp_path / "postgres.log"
    assert "no log yet" in last_problem_line(log)
    log.write_text(
        "LOG:  starting\nFATAL:  could not create lock file \"postmaster.pid\": Permission denied\nLOG:  done\n",
        encoding="utf-8",
    )
    assert last_problem_line(log).startswith("FATAL:  could not create lock file")


def test_doctor_checks_the_desktop_root_and_only_the_console_port(tmp_path):
    settings = Settings(desktop_root=tmp_path, work_dir=tmp_path, port=1)
    root = next(c for c in _check_paths(settings) if c.name == "data root")
    assert root.status == "ok" and root.detail == str(tmp_path)
    assert [c.name for c in _check_ports(settings)] == ["port 1 (console)"]
    missing = Settings(desktop_root=tmp_path / "nope")
    assert next(c for c in _check_paths(missing) if c.name == "data root").status == "fail"
