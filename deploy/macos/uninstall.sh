#!/usr/bin/env bash
# macOS: stop and remove the launchd agents installed by install.sh.
#
# The worker is asked to stop first (`radion worker --stop` writes the stop file
# its loop checks) so it finishes the job it is on; unloading is the fallback.
set -euo pipefail

RADION="${1:-$(command -v radion || true)}"
AGENTS="$HOME/Library/LaunchAgents"

# The stop file lives in the worker's work directory, so ask the plist which one
# the agent was given rather than assuming the caller's environment matches.
if [ -f "$AGENTS/io.radion.worker.plist" ]; then
  plist_workdir="$(/usr/libexec/PlistBuddy -c "Print :WorkingDirectory" \
    "$AGENTS/io.radion.worker.plist" 2>/dev/null || true)"
  if [ -n "$plist_workdir" ]; then export RADION_WORK_DIR="$plist_workdir"; fi
fi

if [ -n "$RADION" ] && [ -x "$RADION" ]; then
  "$RADION" worker --stop || true
  for _ in $(seq 1 60); do
    launchctl list | grep -q io.radion.worker || break
    sleep 2
  done
fi

for name in serve worker mcp; do
  plist="$AGENTS/io.radion.$name.plist"
  if [ -f "$plist" ]; then
    launchctl unload "$plist" 2>/dev/null || true
    rm -f "$plist"
    echo "removed io.radion.$name"
  fi
done
