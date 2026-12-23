#!/usr/bin/env bash
# Keep the synthetic pack, private answers and ledger together across commands.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
VENV="$ROOT/.venv"
RADION="$VENV/bin/radion"
if [ ! -x "$RADION" ]; then
  echo "Create the virtualenv first with Python 3.12:" >&2
  echo "  python -m venv .venv && .venv/bin/pip install -e '.[dev,mcp]'" >&2
  exit 1
fi

export RADION_DATABASE_URL="${RADION_DATABASE_URL:-postgresql+psycopg://radion:radion@127.0.0.1:55432/radion}"
export RADION_ARTIFACTS_DIR="${RADION_ARTIFACTS_DIR:-$ROOT/var/artifacts}"
export RADION_WORK_DIR="${RADION_WORK_DIR:-$ROOT/var/work}"
export RADION_INGEST_DIR="${RADION_INGEST_DIR:-$ROOT/data/inbox}"
export RADION_BENCH_PACKS_DIR="${RADION_BENCH_PACKS_DIR:-$ROOT/packs}"
export RADION_BENCH_PRIVATE_DIR="${RADION_BENCH_PRIVATE_DIR:-$ROOT/bench-private}"
export RADION_MCP_TOOLSETS="${RADION_MCP_TOOLSETS:-core,benchmark}"

ensure_phantom_pack() {
  pack="$RADION_BENCH_PACKS_DIR/phantom-chest-ct"
  if [ ! -f "$pack/pack.yaml" ]; then
    "$RADION" bench build-phantom --out "$pack" >&2
  fi
}

case "${1:-}" in
  --replay) shift; exec "$RADION" bench replay "$@" ;;
  --calibration)
    ensure_phantom_pack
    exec "$RADION" bench calibration --pack phantom-chest-ct --mode hints
    ;;
  --http) exec "$RADION" mcp --transport http ;;
  --smoke)
    ensure_phantom_pack
    export RADION_BIN="$RADION"
    exec "$VENV/bin/python" scripts/mcp-smoke.py --harness try-it \
      --task phantom-chest-ct.nodule-01.locate
    ;;
  --serve|"") ensure_phantom_pack ;;
  *) echo 'Usage: try-it.sh [--replay RUN_ID | --calibration | --serve | --http | --smoke]' >&2; exit 2 ;;
esac

if [ "${1:-}" = --serve ]; then
  # stdout belongs exclusively to the MCP client.
  exec "$RADION" mcp --transport stdio
fi

"$RADION" bench run --pack phantom-chest-ct --agent oracle --mode hints --json \
  | "$VENV/bin/python" scripts/check-phantom.py

cat <<CONFIG
Replay another task: ./scripts/try-it.sh --replay RUN_ID
Calibration: ./scripts/try-it.sh --calibration
Check the MCP connection: ./scripts/try-it.sh --smoke

Claude Code:
  claude mcp add radion -- "$ROOT/scripts/try-it.sh" --serve
Claude Desktop:
  {"mcpServers":{"radion":{"command":"$ROOT/scripts/try-it.sh","args":["--serve"]}}}
Hermes Agent:
  mcp_servers:
    radion:
      command: "$ROOT/scripts/try-it.sh"
      args: [--serve]
Streamable HTTP (configure RADION_API_KEY first):
  ./scripts/try-it.sh --http
CONFIG
