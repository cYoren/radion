#!/usr/bin/env bash
# One-command demo: start the stack, load the public sample studies, analyse
# them, and print the URLs. Safe to re-run; ingestion and analysis are
# idempotent, and the chest-CT overlay export is content-addressed.
set -euo pipefail
cd "$(dirname "$0")/.."

GATEWAY_PORT="${RADION_GATEWAY_PORT:-8100}"
VIEWER_PORT="${RADION_VIEWER_PORT:-8101}"
MCP_PORT="${RADION_MCP_PORT:-8812}"
API_PORT="${RADION_API_PORT:-8811}"
TIMEOUT_S="${RADION_DEMO_TIMEOUT:-240}"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

# The API key is mandatory (an unset key is a 503, not an open API), and the MCP
# service exits without it. Generate one into .env the first time only, so a
# re-run keeps the key the browser and any MCP client already use.
if [ ! -f .env ]; then
  cp .env.example .env
fi
if ! grep -qE '^RADION_API_KEY=.+' .env; then
  key=$(openssl rand -hex 32)
  if grep -q '^RADION_API_KEY=' .env; then
    sed -i "s|^RADION_API_KEY=.*|RADION_API_KEY=${key}|" .env
  else
    printf 'RADION_API_KEY=%s\n' "$key" >> .env
  fi
  say "Generated RADION_API_KEY in .env"
fi

say "Starting the stack (first build takes a few minutes)..."
docker compose up --build -d

say "Waiting for the API to become healthy (up to ${TIMEOUT_S}s)..."
deadline=$(( $(date +%s) + TIMEOUT_S ))
until curl -fsS "http://localhost:${API_PORT}/healthz" >/dev/null 2>&1; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "API did not become healthy in time. Recent logs:" >&2
    docker compose logs --tail=40 api >&2
    exit 1
  fi
  sleep 3
done
echo "API healthy."

say "Generating a synthetic chest CT (3 nodules, known ground truth)..."
docker compose exec -T api radion phantom --out /data/inbox/phantom

say "Ingesting, analysing, and storing SEG/SR back to the archive..."
docker compose exec -T api radion ingest --dir /data/inbox/phantom --analyse --stow

CT_UID=$(docker compose exec -T db psql -U radion -d radion -tAc \
  "select study_uid from studies order by first_seen_at desc limit 1" | tr -d '[:space:]')

# Public, de-identified chest radiographs from the held-out NIH ChestX-ray14
# split. Checked into demo-data/ so the demo is offline and reproducible; the
# ground truth sidecar is never written into a DICOM header.
if [ -d demo-data/cxr/inbox ]; then
  say "Loading public chest radiographs from NIH ChestX-ray14..."
  docker compose exec -T api mkdir -p /data/inbox/cxr
  docker compose cp demo-data/cxr/inbox/. api:/data/inbox/cxr/
  # One directory per study: `radion ingest --dir` loads a single study.
  for study_dir in demo-data/cxr/inbox/*/; do
    name=$(basename "$study_dir")
    # Projections are stored but no SEG/SR is written (export refuses planar
    # geometry rather than inventing a frame of reference).
    docker compose exec -T api radion ingest --dir "/data/inbox/cxr/$name" --analyse --stow \
      >/dev/null
    echo "  imported $name"
  done
else
  say "No demo-data/cxr found; skipping the radiographs."
fi

say "Done."
cat <<EOF

  Worklist                        http://localhost:${GATEWAY_PORT}/worklist
  Evidence console                http://localhost:${GATEWAY_PORT}
  Benchmark scorecard             http://localhost:${GATEWAY_PORT}/scorecard
  Agent harness (scripted run)    http://localhost:${GATEWAY_PORT}/agent
  MCP endpoint (agents)           http://localhost:${MCP_PORT}/mcp
  Chest-CT study                  http://localhost:${GATEWAY_PORT}/studies/${CT_UID}
  OHIF viewer                     http://localhost:${VIEWER_PORT}/viewer?StudyInstanceUIDs=${CT_UID}
  API                             http://localhost:${API_PORT}/healthz

  Every finding links to a trace page with the observations, tool versions and
  weights digests, the mask digest, patient-space coordinates and the source
  SOP instances.

  Next steps:
    docker compose exec -T api radion agent --dir /data/inbox/phantom
    docker compose exec -T api radion phantom --out /data/inbox/emph --variant emphysema
    docker compose exec -T api radion ingest --dir /data/inbox/emph --analyse --stow
    pip install -e examples/radion-tool-laa910    # plug in a third-party tool
    python -m radion.evaluation                   # detection metrics on the phantom

EOF
