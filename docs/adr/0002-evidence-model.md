# 0002. A typed evidence graph, with derivation and conflict as first-class data

Date: 2026-10-25
Status: Accepted

## Context

The brief requires that a reader can ask "why did the system produce this
finding?" and that multi-model disagreement is preserved. The obvious design - a
list of findings with a confidence float and a model name - fails both: it cannot
distinguish a measured volume from a predicted nodule, and it has nowhere to put
a conflict except prose.

## Decision

A four-level graph, all frozen pydantic models, content-addressed ids:

```
ToolRun -> Observation -> GeometryRef -> InstanceRef
Finding -> Observation(s)
Conflict -> Finding + Observation(s)
```

with these invariants:

1. `derivation ∈ {measured, predicted, rule_based, imported}` on every
   observation. Grading treats measured and predicted differently.
2. `Confidence.kind` is typed; `kind=probability` **requires** a `calibration`
   string. Uncalibrated outputs must use `score` or `heuristic`.
3. `Quantity.uncertainty` cannot exist without `uncertainty_kind`.
4. `GeometryRef` carries the Frame of Reference, patient-space point/bbox, the
   exact SOP instances, and an optional mask digest + segment number.
5. `Finding` references observations and is never substituted for them.
6. `Conflict` records kind, involved observations and a magnitude.

## Consequences

* Reports can say "measured, grade B" versus "predicted, grade C, single tool".
* Disagreement survives into the UI and evidence JSON.
* Strictness costs typing effort in adapters (every observation needs a
  derivation, confidence kind and geometry decision).
* Storage is a JSONB document per run; querying across runs means JSONB
  operators rather than joins. Accepted: nobody joins evidence tables in
  practice, and an immutable document cannot disagree with itself.

## Alternatives rejected

* **DICOM SR as the internal model** - TID 1500 cannot express "two tools
  disagree" or per-run resource usage without contortions.
