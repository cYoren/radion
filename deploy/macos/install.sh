#!/usr/bin/env bash
# macOS: render the launchd agents and load them.
#
#   ./deploy/macos/install.sh --radion ~/radion/.venv/bin/radion
#
# Logs land in ~/Library/Logs/radion. Stop and remove with uninstall.sh.
set -euo pipefail

RADION=""
WORKDIR="$HOME/Library/Application Support/radion/work"
AGENTS="$HOME/Library/LaunchAgents"
LOGS="$HOME/Library/Logs/radion"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

while [ $# -gt 0 ]; do
  case "$1" in
    --radion) RADION="${2:-}"; shift 2 ;;
    --workdir) WORKDIR="${2:-}"; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$RADION" ]; then
  RADION="$(command -v radion || true)"
fi
if [ -z "$RADION" ] || [ ! -x "$RADION" ]; then
  echo "radion not found. Pass --radion /path/to/.venv/bin/radion" >&2
  exit 2
fi

mkdir -p "$AGENTS" "$LOGS" "$WORKDIR"

render() {
  local source="$1" target="$2"
  sed -e "s|__RADION__|$RADION|g" \
      -e "s|__WORKDIR__|$WORKDIR|g" \
      -e "s|__LOG__|$LOGS|g" \
      -e "s|__API_KEY_BLOCK__|${API_KEY_NAME:-RADION_API_KEY}|g" \
      -e "s|__API_KEY__|${RADION_API_KEY:-}|g" \
      "$source" > "$target"
  plutil -lint "$target" >/dev/null
  echo "wrote $target"
}

for name in serve worker mcp; do
  render "$HERE/io.radion.$name.plist" "$AGENTS/io.radion.$name.plist"
  launchctl unload "$AGENTS/io.radion.$name.plist" 2>/dev/null || true
  launchctl load "$AGENTS/io.radion.$name.plist"
  echo "loaded io.radion.$name"
done

echo
echo "Stop the worker politely: $RADION worker --stop"
echo "Logs: $LOGS"
