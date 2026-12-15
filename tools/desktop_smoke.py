"""Drop one exam on a running desktop install and wait for its findings.

    <bundle python> tools/desktop_smoke.py http://127.0.0.1:8811 exam.zip

Does what the worklist's drop zone does (``POST /ui/studies/upload`` with
``analyse=true``), then polls the reading room's state until an analysis lands
and prints its findings. Standard library only, so the bundle's own Python runs
it on a machine with nothing else installed. Exit code 0 means findings arrived.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path


def _post_files(url: str, path: Path) -> dict:
    boundary = uuid.uuid4().hex
    body = b"".join(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{path.name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n".encode(),
            path.read_bytes(),
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="analyse"\r\n\r\ntrue\r\n'
            f"--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(request, timeout=300) as resp:
        return json.load(resp)


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def main(base: str, exam: str, timeout_s: float = 600.0) -> int:
    started = time.monotonic()
    uploaded = _post_files(f"{base}/ui/studies/upload", Path(exam))
    uid = uploaded["study_uid"]
    print(f"uploaded {exam} -> study {uid} in {time.monotonic() - started:.1f}s")
    while time.monotonic() - started < timeout_s:
        state = _get(f"{base}/ui/studies/{uid}/state")
        if state.get("bundle_id"):
            evidence = _get(f"{base}/runs/{state['bundle_id']}/evidence.json")
            findings = evidence["evidence"]["findings"]
            print(f"analysis {state['bundle_id']} landed after {time.monotonic() - started:.1f}s")
            print(f"{len(findings)} finding(s):")
            for finding in findings:
                print(f"  - {finding['summary']}")
            print(f"reading room: {base}/studies/{uid}")
            return 0 if findings else 1
        time.sleep(2)
    print(f"no analysis after {timeout_s:.0f}s")
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
