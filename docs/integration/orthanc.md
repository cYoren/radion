# Orthanc integration

Status: current. Owner: Orthanc imaging gateway integration. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the owning code, adapter or upstream version changes. Index entry: `../README.md`.

Orthanc is the imaging gateway. It owns pixels; we own derived evidence. The
boundary is DICOMweb (QIDO-RS / WADO-RS / STOW-RS) plus DICOM C-STORE.

## Why Orthanc

One container, filesystem storage, DICOMweb, REST, and it is boring. dcm4chee-arc
is more complete but is WildFly + an LDAP-shaped config tree + Keycloak - see
`PROJECT_EVALUATION.md`.

## Configuration used

The compose stack uses `orthancteam/orthanc:26.9.1` with environment-based
configuration, so credentials never live in a file in the repository:

```yaml
ORTHANC__AUTHENTICATION_ENABLED: "true"
ORTHANC__REGISTERED_USERS: '{"radion": "..."}'
ORTHANC__REMOTE_ACCESS_ALLOWED: "true"
ORTHANC__DICOM_WEB__ENABLE: "true"
ORTHANC__DICOM_WEB__STUDIES_METADATA: Full      # required for SEG/SR in OHIF
ORTHANC__DICOM_WEB__SERIES_METADATA: Full
ORTHANC__DICOM_WEB__ENABLE_WADO: "true"
ORTHANC__DICOM_WEB__ENABLE_QIDO: "true"
ORTHANC__DICOM_WEB__ENABLE_STOW: "true"
ORTHANC__STORAGE_COMPRESSION: "true"
```

`StudiesMetadata: Full` is not optional: OHIF needs the full metadata
(`ReferencedSeriesSequence`, per-frame functional groups) to hydrate a SEG.

## Known limitations that our client works around

| Orthanc behaviour | Workaround |
|---|---|
| No `includefield=all` | we request explicit fields; OHIF sets `qidoSupportsIncludeField: false` |
| Returns a bare object instead of a one-element array for single results | `_as_list()` in our client |
| No sequence queries, no `/capabilities` | we do not rely on either |
| **No CORS at all** | all browser traffic goes through our gateway, same origin |
| STOW requires `StudyInstanceUID` matching | enforced by our export path; mismatch returns 409 |
| No HTTP client in the image | no container healthcheck; `/healthz` probes DICOMweb instead |
| Not fully DICOMweb conformant | acceptable; if conformance matters, swap for dcm4chee - our client does not change |

## Licensing note

Orthanc core is GPLv3+; several official plugins (PostgreSQL index, Python,
viewer) are AGPLv3+. **Calling Orthanc over HTTP/DICOM keeps our AGPL-3.0 code
independent of Orthanc's copyleft terms and deployment cycle.** Embedding our
logic in an Orthanc Python/Lua script would couple it to the plugin's terms -
the Python plugin requires publishing the script. Therefore:

* all product logic lives in our services;
* no Lua, no Python plugin inside Orthanc;
* select an archive study explicitly by UID using `radion analyse --study-uid`
  or the HTTP API.

## Operating it

```bash
# what is in the archive
curl -u radion:radion http://localhost:8810/dicom-web/studies

# push a folder of DICOM to the archive (also done by `radion ingest --stow`)
docker compose exec -T api radion ingest --dir /data/inbox/mystudy --stow

# modality push
#   AE title RADION, host <server>, port 4242
```

## Swapping it out

`DicomwebClient` is the only thing that knows Orthanc exists. Point
`RADION_DICOMWEB_URL` at dcm4chee-arc and everything else is unchanged, with two
caveats: dcm4chee's auth is different, and its QIDO JSON is fully conformant
(list-of-objects), which our parser already handles.
