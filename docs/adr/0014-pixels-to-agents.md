# 0014. When rendered pixels may reach an agent

Date: 2026-11-12
Status: Accepted. Amends ADR 0012.

## Context

ADR 0012 assumed the LLM never sees images, and said that assumption must be
revisited explicitly if that changes. It has changed: `render_view` returns a
PNG to whatever agent is connected over MCP, and that agent is usually a remote
model. Two risks follow:

* **Identifiers in pixels.** Burned-in annotations can carry a name, a date or
  an accession number that no metadata scrub removes.
* **Instructions in pixels.** Text inside an image can be read by a vision
  model as an instruction.

The server cannot know where a connected agent's model runs, so the rule has to
be about the data, not the client.

## Decision

1. **Every study has a data class**: `public` (task packs, phantoms, public
   de-identified cohorts) or `restricted` (everything else, the default for
   anything ingested from an archive).
2. **`public` studies** are served to any MCP client.
3. **`restricted` studies** are served over MCP only when the operator has set
   an explicit opt-in. Without it, study tools return a refusal that names the
   setting. This is the same two-opt-in principle as ADR 0012, applied to
   pixels.
4. **Burned-in text blocks rendering of a restricted study** even with the
   opt-in: `BurnedInAnnotation = YES`, or the attribute absent on modalities
   where burned-in text is routine (ultrasound, secondary capture), is treated
   as burned-in. A de-identified copy with the attribute set to `NO` is the way
   through; radion does not build the de-identifier (roadmap, "not building").
5. **Text in pixels is data.** Tool descriptions say so, and no tool takes
   free text from an image as a command. The grounding contract limits the
   damage: an injected instruction still cannot create a finding without a
   measurement, and write tools stay behind `RADION_MCP_ALLOW_WRITES`.
6. **No identifiers in descriptors**, as today: views carry geometry and
   digests, never patient attributes.
7. The narrative rule of ADR 0012 is unchanged: structure is deterministic and
   invented numbers are rejected.

## Consequences

* Benchmark work on public packs needs no opt-in and no privacy review.
* A hospital can run an agent on its own exams only by a deliberate setting,
  and only on images without burned-in text.
* The data class and the refusal are code to write (brief, phase B6); until
  then the MCP server must be pointed only at public data.
* The opt-in is `RADION_MCP_ALLOW_RESTRICTED`. A study an admin has marked
  `deidentified` (`docs/READING-ROOM.md`) is still `restricted`; the mark
  records that someone took responsibility for its content.
* Rule 4 will refuse some harmless studies. That is the intended direction of
  error.
