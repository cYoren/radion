# 0012. The LLM writes narrative only, and only when explicitly enabled

Date: 2026-10-25
Status: Accepted. Amended by [0014](0014-pixels-to-agents.md): agents now receive rendered views.

## Context

A radiology report needs prose. Prose is exactly where a model can invent a
finding, a measurement, or a recommendation that no evidence supports. The brief
also requires provider independence and that no proprietary API be mandatory.

## Decision

Three hard separations:

1. **Structure is deterministic.** Sections, findings, measurements, grades and
   trace links come from the evidence graph via rules. An LLM never decides what
   exists.
2. **Narrative is optional and constrained.** The LLM receives a de-identified
   JSON summary (no UIDs, no pixels, no identifiers), may write at most three
   sentences, and its output is **rejected if it contains a number that is not
   present in the payload** (a cheap, effective guard against invented
   measurements). Rejected output is discarded and the rules-based impression
   stands.
3. **Transmission requires two opt-ins.** A remote provider must be configured
   *and* `RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION=true` must be set. Local
   providers (Ollama, llama.cpp server) are allowed by default because nothing
   leaves the machine.

Provider adapters: `none` (default), `ollama`, `openai_compatible`. Default
local model when enabled: Qwen3-4B (Apache-2.0, official GGUF), which fits in
4 GB when quantised.

## Consequences

* The system is fully functional with no LLM at all - the tests run that way.
* A hallucinated measurement cannot reach a report silently; the validator or the
  reviewer sees the rejection reason.
* Report quality with the rules engine is functional but terse. That is an
  acceptable trade for a research system whose main risk is over-claiming.
* Prompt-injection via image content is out of scope *because* the LLM never sees
  images; if a VLM is added, that assumption must be revisited explicitly.
