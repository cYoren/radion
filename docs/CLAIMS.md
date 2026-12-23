# What radion has shown, what it simulates, what is planned

> **Counts source (added 2026-12-23):** this document cites counts; it does
> not own them. The single source for benchmark task counts is the generated
> report [`EVALUATION-AGENT.md`](EVALUATION-AGENT.md) (regenerate with
> `radion bench report`). README restatements point here and to that report.
> No count value was changed by this banner; verify dated counts against the
> current generated report before quoting them.

**Scope:** general Radion engineering. Verify dated counts against the current generated report before quoting them.

For anyone citing this project (a funding proposal, a paper, a reviewer). One
rule: cite only the first column as a result. Every number comes from
`radion bench` and can be regenerated; none is clinical validation.

## Built, tested and reproducible

| Claim | Where |
|---|---|
| Imaging instruments served as MCP tools (distance, caliper, area, ROI, mask, segmentation, probe, time curve, MPR, prior comparison, calculators) | `docs/TOOL-CATALOGUE.md`, `tests/` |
| Task packs from public data (CT organs, radiograph, MR) and a synthetic phantom, 185 tasks, answers kept in a private root | `radion bench packs` |
| Deterministic scoring with no language model: typed checks, harm rule, score formula, traps, cost | `docs/BENCH-SPEC.md` 11-15 |
| Oracle ceiling at zero error on every task (proves the plumbing, not the definitions) | `radion bench run --agent oracle` |
| Every answer carries an A-D evidence grade read from its ledger; accuracy by grade and a risk-coverage curve are computed | `docs/BENCH-SPEC.md` 16, `radion bench calibration` |
| A reading room where a radiologist runs, replays, corrects and exports | `docs/READING-ROOM.md` |
| A spend guard: no paid model can run without a printed estimate and an explicit flag | `docs/BENCH-SPEC.md` §14 |

## Simulated (shows the instrument works, says nothing about any model)

| Item | Why it is not a result |
|---|---|
| `standin-eyeball`, `standin-operator`, `standin-crosscheck` | scripted with seeded noise; their grades and scores follow from how they were built |
| The uplift of instruments over "alone" | measured between two stand-ins |
| Grade-versus-correctness rows for stand-ins | the grade separates them because they were written to differ |

## Planned, not done

- Live scalar/point alone adapter exists; actual real-model benchmark results and governed instrument-using comparisons still need reproducible runs. Do not claim model performance from adapter implementation.
- Testing whether the A-D grade predicts correctness for a model, and where it should abstain: the instrument exists (`calibration`), the experiment does not.
- Interpret tasks (labelled findings); no pack ships them.
- Hand-measured references beyond the phantom; clinical validation of any kind.
