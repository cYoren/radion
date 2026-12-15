# 0003. Orthanc as the imaging gateway; DICOMweb as the boundary

Date: 2026-10-25
Status: Accepted

## Context

We need to store studies, serve them to a viewer, and retrieve pixels for
inference. Building this is building a PACS, which the brief forbids and which
would take months to do badly.

## Decision

Use **Orthanc 1.13.0** in its own container and talk to it over **DICOMweb**
(QIDO-RS, WADO-RS, STOW-RS) plus DICOM C-STORE for modality push. A local
directory source exists only for tests and one-off imports.

Product logic never runs inside Orthanc. No Lua, no Python plugin, no custom
module.

## Rationale

* Orthanc is one container, filesystem-backed, with a REST API and DICOMweb.
* dcm4chee-arc is more complete (UPS-RS, storage commitment) but is WildFly +
  an LDAP-shaped config tree + Keycloak. Operational cost with no benefit at one
  site.
* The DICOMweb boundary means a future switch to dcm4chee does not touch our
  code.

## Licensing consequence (important)

Orthanc core is GPLv3+ and several official plugins are AGPLv3+. Calling it over
HTTP/DICOM keeps our AGPL-3.0 code independent of Orthanc's copyleft terms and
deployment cycle. Putting our logic inside an Orthanc Python script would couple
it to the plugin's terms - the plugin documentation requires publishing such
scripts. Hence the hard rule: **integration over protocols, never by
embedding**.

## Consequences

* Two sources of truth for pixel data: Orthanc owns images, we own derived masks
  (content-addressed, verifiable).
* Orthanc's DICOMweb is good but not fully conformant: no `includefield=all`, no
  sequence queries, no `/capabilities`, no CORS. The client tolerates the JSON
  shape variation and the gateway provides same-origin access.
* Select archive studies explicitly by study UID. Local batch import uses the
  watched inbox (ADR 0005). Analysis bundle IDs are content-derived.
