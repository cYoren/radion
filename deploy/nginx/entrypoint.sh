#!/bin/sh
# Gateway entrypoint.
#
# Three jobs:
#  1. Inject HTTP Basic credentials for /dicom-web and /wado so the browser-based
#     OHIF viewer can talk to an authenticated Orthanc. OHIF v3 does not honour
#     static headers in its data-source config; a header-injecting proxy is the
#     documented way to authenticate a static viewer.
#  2. Turn RADION_ALLOWED_HOSTS into the names the archive routes answer to.
#  3. Render nginx.conf from the template with both.
#
# The credentials never leave this container's environment -> config file.
set -eu

: "${ORTHANC_USER:=radion}"
: "${ORTHANC_PASSWORD:=radion}"

# busybox base64 in nginx:alpine
RADION_ORTHANC_AUTH="Basic $(printf '%s:%s' "$ORTHANC_USER" "$ORTHANC_PASSWORD" | base64 | tr -d '\n')"
export RADION_ORTHANC_AUTH

# "a.example, 192.168.1.20" -> one `"name" 1;` map entry per line.
RADION_HOST_MAP=""
for name in $(printf '%s' "${RADION_ALLOWED_HOSTS:-}" | tr 'A-Z,' 'a-z ' | tr -d '[]'); do
  case "$name" in
    *[!a-z0-9.:_-]*) echo "RADION_ALLOWED_HOSTS: '$name' is not a host name or address" >&2; exit 1 ;;
    localhost|127.0.0.1|::1) continue ;;   # in the template; nginx refuses a duplicate
    *:*) name="[$name]" ;;   # nginx keeps the brackets of an IPv6 host
  esac
  case "$RADION_HOST_MAP" in *"\"$name\""*) continue ;; esac
  RADION_HOST_MAP="$RADION_HOST_MAP
    \"$name\" 1;"
done
export RADION_HOST_MAP

envsubst '${RADION_ORTHANC_AUTH} ${RADION_HOST_MAP}' \
  < /etc/nginx/radion/nginx.conf.template \
  > /etc/nginx/nginx.conf

exec nginx -g 'daemon off;'
