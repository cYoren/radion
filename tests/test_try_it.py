"""Run the partner walkthrough with isolated paths and a synthetic key marker."""

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.slow
@pytest.mark.skipif(os.name != "posix", reason="Bash checkout walkthrough")
def test_phantom_walkthrough(tmp_path):
    root = Path(__file__).resolve().parents[1]
    if not (root / ".venv/bin/radion").is_file():
        pytest.skip("the walkthrough requires a checkout virtualenv")
    env = {
        **os.environ,
        "RADION_API_KEY": "synthetic-secret-marker",
        "RADION_BENCH_PACKS_DIR": str(tmp_path / "demo packs"),
        "RADION_BENCH_PRIVATE_DIR": str(tmp_path / "private"),
        "RADION_WORK_DIR": str(tmp_path / "work"),
        "RADION_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
    }

    def run(*args):
        return subprocess.run(
            [root / "scripts/try-it.sh", *args],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180, check=False,
        )

    demo = run()
    assert demo.returncode == 0, demo.stderr
    assert env["RADION_API_KEY"] not in demo.stdout + demo.stderr
    assert (tmp_path / "demo packs/phantom-chest-ct/pack.yaml").is_file()
    run_id = next(line.split()[-1] for line in demo.stdout.splitlines() if "score=1.0" in line)
    replay = run("--replay", run_id)
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["reproduced"] >= 1

    # A previous perfect score must not hide an unscored attempt.
    env["RADION_BENCH_PRIVATE_DIR"] = str(tmp_path / "missing answers")
    failed = run()
    assert failed.returncode != 0
    assert "Check the private answers" in failed.stderr
