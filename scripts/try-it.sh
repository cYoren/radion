#!/usr/bin/env bash
# Try radion's instruments and benchmark in one command, with nothing to install
# beyond this repository's own virtualenv.
#
# What it does, in order:
#   1. builds the phantom task pack if it is not there (no network, no data);
#   2. runs the oracle baseline, which is the standing proof that the
#      instruments themselves are correct;
#   3. prints the config line for every harness in docs/integration/agents.md,
#      with this checkout's absolute paths already filled in;
#   4. starts the MCP server over stdio, or prints the HTTP command.
#
# Safe to re-run: the pack is content-addressed and the baseline is idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."

ROOT="$(pwd)"
VENV="$ROOT/.venv"
RADION="$VENV/bin/radion"
if [ ! -x "$RADION" ]; then
  echo "no virtualenv at $VENV" >&2
  echo "create it first:" >&2
  echo "  python -m venv .venv && .venv/bin/pip install -e '.[dev,mcp]'" >&2
  exit 1
fi

# A workstation without Postgres is fine: the CLI, the pack build and the
# benchmark all work on files. Point the paths into the checkout so nothing is
# written outside it.
export RADION_DATABASE_URL="${RADION_DATABASE_URL:-postgresql+psycopg://radion:radion@127.0.0.1:55432/radion}"
export RADION_ARTIFACTS_DIR="${RADION_ARTIFACTS_DIR:-$ROOT/var/artifacts}"
export RADION_WORK_DIR="${RADION_WORK_DIR:-$ROOT/var/work}"
export RADION_INGEST_DIR="${RADION_INGEST_DIR:-$ROOT/data/inbox}"
export RADION_BENCH_PACKS_DIR="${RADION_BENCH_PACKS_DIR:-$ROOT/packs}"
export RADION_BENCH_PRIVATE_DIR="${RADION_BENCH_PRIVATE_DIR:-$ROOT/bench-private}"
export RADION_MCP_TOOLSETS="${RADION_MCP_TOOLSETS:-core,benchmark}"
export RADION_API_KEY="${RADION_API_KEY:-try-it}"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

say "1/3  Building the phantom task pack (synthetic CT, no patient data)"
if [ -f "$ROOT/packs/phantom-chest-ct/pack.yaml" ]; then
  echo "  already built at packs/phantom-chest-ct"
else
  "$RADION" bench build-phantom --out "$ROOT/packs/phantom-chest-ct" | sed 's/^/  /'
fi

say "2/3  Scoring the oracle baseline (the ceiling: reference mask into the real tool)"
"$RADION" bench run --pack phantom-chest-ct --agent oracle --mode hints 2>&1 | sed 's/^/  /'
echo
echo "  If any line above shows within < 1.0, the fault is in an instrument, a"
echo "  derivation or a definition, and the pack does not publish."

say "3/3  Connect a harness"
cat <<CONFIG
  Claude Code
    claude mcp add radion -- $RADION mcp --transport stdio

  Claude Desktop (claude_desktop_config.json)
    {"mcpServers": {"radion": {"command": "$RADION",
      "args": ["mcp", "--transport", "stdio"],
      "env": {"RADION_BENCH_PACKS_DIR": "$ROOT/packs",
              "RADION_MCP_TOOLSETS": "core,benchmark"}}}}

  Hermes Agent (~/.hermes/config.yaml) — the env block is required, because
  Hermes starts stdio servers with a filtered environment
    mcp_servers:
      radion:
        command: $RADION
        args: [mcp, --transport, stdio]
        env:
          RADION_BENCH_PACKS_DIR: $ROOT/packs
          RADION_BENCH_PRIVATE_DIR: $ROOT/bench-private
          RADION_MCP_TOOLSETS: core,benchmark
          RADION_API_KEY: $RADION_API_KEY

  Streamable HTTP (any client; the API key is required)
    $RADION mcp --transport http          # http://127.0.0.1:8812/mcp

  Verify a connection end to end
    $VENV/bin/python scripts/mcp-smoke.py --harness "try-it" \\
        --task phantom-chest-ct.nodule-01.locate
CONFIG

if [ "${1:-}" = "--serve" ]; then
  say "Serving MCP on stdio"
  exec "$RADION" mcp --transport stdio
fi
echo
echo "Re-run with --serve to start the stdio server now."
