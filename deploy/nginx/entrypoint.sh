#!/bin/sh
# Gateway entrypoint.
#
# Two jobs:
#  1. Inject HTTP Basic credentials for /dicom-web and /wado so the browser-based
#     OHIF viewer can talk to an authenticated Orthanc. OHIF v3 does not honour
#     static headers in its data-source config; a header-injecting proxy is the
#     documented way to authenticate a static viewer.
#  2. Render nginx.conf from the template with those credentials.
#
# The credentials never leave this container's environment -> config file.
set -eu

: "${ORTHANC_USER:=radion}"
: "${ORTHANC_PASSWORD:=radion}"

# busybox base64 in nginx:alpine
RADION_ORTHANC_AUTH="Basic $(printf '%s:%s' "$ORTHANC_USER" "$ORTHANC_PASSWORD" | base64 | tr -d '\n')"
export RADION_ORTHANC_AUTH

envsubst '${RADION_ORTHANC_AUTH}' \
  < /etc/nginx/radion/nginx.conf.template \
  > /etc/nginx/nginx.conf

exec nginx -g 'daemon off;'
