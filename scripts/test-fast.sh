#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
exec timeout --signal=TERM --kill-after=10s 300s .venv/bin/python -m pytest -q \
  -m "not slow and not integration and not network and not gpu and not postgres" \
  --durations=20 "$@"
