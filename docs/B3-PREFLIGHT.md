# B3 local baseline preflight

> **Status: archived snapshot (historical evidence).** Last verified:
> 2026-12-23 (banner only; body not re-run). This records the 2026-11-27
> preflight at the pinned code and pack digests below. It is evidence of
> that run, not current results: regenerate the report before quoting
> numbers, and see [`docs/README.md`](README.md) for what is current.
> Source of truth for current counts: generated
> [`EVALUATION-AGENT.md`](EVALUATION-AGENT.md).

2026-11-27, Python 3.12.14, Radion `0.1.1`, code at `af5a8f0`, mode `hints`.
The CT, radiograph and MR pack digests were verified on load. Both subjects
ran on the same task sets in an isolated copy of the packs and scorer store.
No provider was called.

| Pack | Verified SHA-256 | Scripted answered | Oracle answered and passed |
|---|---|---:|---:|
| `ct-organ-msd` | `3796799f0ea5a3c921e914eb1efca97adf66c17845c5e7462b4e0352ec51a6b6` | 20/30 | 30/30 |
| `cxr-scr` | `b563915bde37b7a1ed865dd6a7a3a1bf3100ce1a8b37a749c15d1bdeb81e774a` | 0/80 | 80/80 |
| `mr-hippocampus-msd` | `2151c4b78adb4a9c237b030a69c9bfe1a0f3c6d1fea089fd075f021c398e549d` | 12/60 | 60/60 |

The scripted column counts answers, including answers outside tolerance. The
oracle supplies the reference mask to the instruments and checks the benchmark
plumbing. One sampled oracle run per modality replayed with no digest
differences: each re-executed the render and rehashed the stored measurement.

To reproduce, set `RADION_BENCH_PACKS_DIR` and `RADION_BENCH_PRIVATE_DIR` to the
matching test inputs and `RADION_WORK_DIR` and `RADION_ARTIFACTS_DIR` to fresh
scratch paths. Run the following from the pinned checkout:

```sh
radion bench packs --json
for pack in ct-organ-msd cxr-scr mr-hippocampus-msd; do
  radion bench run --pack "$pack" --agent scripted --mode hints --json
  radion bench run --pack "$pack" --agent oracle --mode hints --json
done
radion bench report --out "$RADION_WORK_DIR/b3-preflight.md"
```

Select one oracle run ID per modality from the generated ledger's `run.json`
records under `$RADION_WORK_DIR/bench/`, then use `radion bench replay <run_id>`.

The live CLI adapter now supports scalar and point tasks in the alone condition
through an OpenAI-compatible vision endpoint. It still requires a sourced
pricing entry in the [pricing registry](../src/radion/bench/pricing.yaml), and
the repository intentionally has no entries until a provider price is checked.
The preflight itself establishes the baselines; it does not verify a live model
or external client.
