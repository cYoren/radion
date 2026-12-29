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

# "a.example, 192.168.1.20" -> one `"name" 1;` map entry per line. The same
# entries are refused as in radion/config.py: a wildcard, a URL, a port.
refuse_host() {
  echo "RADION_ALLOWED_HOSTS: '$1' is not a host name or address (no scheme, port or wildcard)" >&2
  exit 1
}
RADION_HOST_MAP=""
set -f   # an entry such as * must reach the check, not become file names
for name in $(printf '%s' "${RADION_ALLOWED_HOSTS:-}" | tr 'A-Z,' 'a-z ' | tr -d '[]'); do
  case "$name" in
    localhost|127.0.0.1|::1) continue ;;   # in the template; nginx refuses a duplicate
    *:*:*)
      case "$name" in *[!a-f0-9.:]*) refuse_host "$name" ;; esac
      name="[$name]" ;;   # nginx keeps the brackets of an IPv6 host
    *[!a-z0-9._-]*) refuse_host "$name" ;;
  esac
  case "$RADION_HOST_MAP" in *"\"$name\""*) continue ;; esac
  RADION_HOST_MAP="$RADION_HOST_MAP
    \"$name\" 1;"
done
set +f
export RADION_HOST_MAP

envsubst '${RADION_ORTHANC_AUTH} ${RADION_HOST_MAP}' \
  < /etc/nginx/radion/nginx.conf.template \
  > /etc/nginx/nginx.conf

exec nginx -g 'daemon off;'
