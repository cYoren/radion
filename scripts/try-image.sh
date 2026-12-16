#!/usr/bin/env bash
# Import and analyse one study, without changing environment variables.
#
#   ./scripts/try-image.sh ~/Pictures/chest.png
#   ./scripts/try-image.sh ~/dicom/one-study/          # a folder of DICOM files
#   ./scripts/try-image.sh ~/dicom/one.dcm
#
# A plain PNG/JPEG/TIFF is wrapped as a single DX DICOM with an *assumed*
# frontal chest view; the wrapper writes no identifiers and no physical pixel
# spacing. Start the stack first with ./scripts/demo.sh or docker compose up -d.
set -euo pipefail
cd "$(dirname "$0")/.."

path="${1:-}"
if [ -z "$path" ]; then
  echo "usage: $0 <image.png|image.jpg|file.dcm|dicom-folder>" >&2
  exit 2
fi
if [ ! -e "$path" ]; then
  echo "no such file or directory: $path" >&2
  exit 2
fi

API_PORT="${RADION_API_PORT:-8811}"
GATEWAY_PORT="${RADION_GATEWAY_PORT:-8100}"

if ! curl -fsS "http://localhost:${API_PORT}/healthz" >/dev/null 2>&1; then
  echo "the stack is not running. Start it with: docker compose up -d" >&2
  exit 1
fi

name="try-$(date +%Y%m%d-%H%M%S)"
ext="$(printf '%s' "${path##*.}" | tr '[:upper:]' '[:lower:]')"

docker compose exec -T api mkdir -p /data/inbox

case "$ext" in
  png|jpg|jpeg|tif|tiff|bmp|webp)
    echo "importing $(basename "$path") as an assumed frontal chest radiograph..."
    docker compose cp "$path" "api:/tmp/${name}.${ext}"
    docker compose exec -T api radion import-image \
      --file "/tmp/${name}.${ext}" --out "/data/inbox/$name"
    ;;
  *)
    if [ -d "$path" ]; then
      echo "copying $(basename "$path")/ into the ingest directory..."
      docker compose exec -T api mkdir -p "/data/inbox/$name"
      docker compose cp "$path/." "api:/data/inbox/$name/"
    else
      echo "copying $(basename "$path") into the ingest directory..."
      docker compose exec -T api mkdir -p "/data/inbox/$name"
      docker compose cp "$path" "api:/data/inbox/$name/"
    fi
    ;;
esac

echo "analysing with applicable tools..."
docker compose exec -T api radion ingest --dir "/data/inbox/$name" --analyse

study_uid="$(docker compose exec -T db psql -U radion -d radion -tAc \
  "select study_uid from studies order by last_analyzed_at desc nulls last limit 1" \
  | tr -d '[:space:]')"

cat <<EOF

  Study      http://localhost:${GATEWAY_PORT}/studies/${study_uid}
  Assistant  http://localhost:${GATEWAY_PORT}
  Worklist   http://localhost:${GATEWAY_PORT}/worklist


EOF
