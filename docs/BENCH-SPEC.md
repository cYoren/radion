# Benchmark specification

Status: current. Owner: benchmark protocol and implementation contract for src/radion/bench/. Last verified: 2026-12-23 (head read in docs cleanup batch 2, not re-verified line by line against code or live systems). Supersedes: none recorded. Expiry: review when the bench code or pack format changes; index entry in `docs/README.md` (integration docs: `../README.md`).

Implementation contract for `src/radion/bench/` and the `benchmark` toolset
Names may follow the code style; the rules are binding. Work order lives in ROADMAP, not in this specification.

## 1. Task packs

```
packs/<pack-id>/
  pack.yaml          id, version, title, modalities, families, licences, default budget
  tasks.jsonl        one task per line, no answers
  defs/*.md          measurement definitions quoted by the questions
  studies/           DICOM, or fetch pointers: url + sha256 + licence
  PACK.sha256        digest over everything above

<RADION_BENCH_PRIVATE_DIR>/<pack-id>/
  answers.jsonl      one answer per task
  masks/             reference masks
```

- The private directory is a **separate root** that the harness, the artifact
  store and the MCP resources cannot read. Only `radion.bench.scorer` opens it.
- A pack is immutable once published. A fix is a new version; scores name the
  pack digest.
- `pack.yaml` lists every dataset with its licence, whether commercial use is
  allowed and whether derived answers may be published. A pack without that
  block does not load.

### Task (public)

| Field | Meaning |
|---|---|
| `id` | `<pack>.<family>.<n>` |
| `family`, `skill`, `modality` | `skill` is `measure`, `locate` or `interpret` |
| `study` | study ref inside the pack |
| `question` | plain language; quotes the definition |
| `definition` | path in `defs/` |
| `target_hint` | `none`, `point` or `bbox`, with the value when given |
| `answer.kind`, `answer.unit` | `scalar`, `point`, `region` or `findings` |
| `tolerance` | `{abs}` or `{rel}`, and `reason` |
| `budget` | overrides the pack default: `max_calls`, `max_images`, `max_seconds` |
| `split` | `public` or `hidden` |
| `patient_key` | opaque key for patient-level resampling; not an identifier |

### Answer (private)

`{task_id, value | point_mm | mask | findings, derived_by, source}`.
`derived_by` is a versioned function name, e.g. `max_axial_diameter@1`.

### Splits

Hidden share 30 % by default, assigned **by patient**: a patient is in exactly
one split. Assignment is deterministic from `patient_key` and a pack salt.

## 2. Derivations (`radion.bench.derive`)

Each turns a reference mask or landmarks into the true answer using
`domain/geometry.py`. Each is versioned and has a phantom test with a known
analytic answer.

| Function | Definition |
|---|---|
| `volume_mm3` | voxel count × voxel volume |
| `equivalent_diameter_mm` | diameter of the sphere with that volume |
| `max_axial_diameter_mm`, `short_axis_mm` | as `measure_bidimensional` in `docs/TOOL-CONTRACTS.md` |
| `mean_value` | mean intensity inside the mask (HU on CT) |
| `ratio` | of two derived lengths, both stored |
| `angle_deg` | between two landmark lines |
| `centroid_mm`, `region` | for locate tasks |

A derivation and the tool that measures the same quantity must share the
definition file, not necessarily the code: the oracle baseline is what proves
they agree.

## 3. Runs and the ledger

A run is one attempt at one task by one agent.

| `bench_runs` | |
|---|---|
| `run_id`, `task_id`, `pack_digest` | |
| `agent_label`, `client` | label declared by the caller; client name and version from the MCP handshake |
| `mode` | `hints` or `no_hints` |
| `status` | `open`, `answered`, `abandoned`, `budget_exceeded`, `error` |
| `started_at`, `closed_at` | |
| `answer`, `score`, `cost` | JSON |

| `bench_calls` | |
|---|---|
| `run_id`, `seq` | order of the call |
| `tool`, `args` | arguments as sent |
| `result_digest`, `artifacts` | digest of the result; ids of views and masks produced |
| `ms`, `error_code` | |

- With a database the ledger lives in Postgres next to the existing tables.
  Without one (CLI, tests) it is JSONL under the run directory. Same schema.
- One open run per session. A tool call outside a run is not recorded as part
  of any score.
- `cost` = calls, images returned, image bytes, seconds, and tokens when the
  client reports them.
- A run that ends without an answer **counts as a miss**. It is never dropped
  from the denominator.
- `agent_label` is self-declared. A published scorecard row therefore also
  shows the client name and, for hosted runs, the account.

### Modes

- `no_hints`: `find_landmarks`, `get_evidence`, `render_view(marks="candidates")`
  and every detector-backed tool return `not_in_run_mode`.
- `hints`: all of them are allowed.
- Model-backed anatomy tools (`locate_anatomy`, `segment_anatomy`) are allowed
  in both modes and their use is counted in `cost`, because they are
  instruments. A family that would be trivial with them (for example organ
  volume when the organ is in the anatomy model) is flagged `anatomy_solvable`
  in the pack and reported separately.

## 4. Scoring

**Measure** (`answer.kind: scalar`). The answer must be a `measurement_id`
created inside the run, with the task's unit.

- `error = value − truth`, `abs_error`, `rel_error = abs_error / |truth|`
- `within = abs_error ≤ tolerance.abs` or `rel_error ≤ tolerance.rel`
- per family: mean and median absolute error, share within tolerance

**Locate** (`point` or `region`).

- point: **hit** when the point is inside the reference mask, or within the
  task's `hit_radius_mm` of it
- region: Dice against the reference; **hit** when the region's centroid is
  inside the reference or Dice reaches the task's `min_dice`
- per family: hit rate, mean Dice, false locations per study (submitted
  locations that hit nothing)

**Interpret** (`findings`). The answer is a `draft_report` id.

- each grounded finding (concept code and location) is matched to a labelled
  finding of the same concept by the locate hit rule; one-to-one
- claim precision, claim recall, grounding rate (must be 1.0, otherwise the run
  scores zero), and the count of "not checked" items the report declared
- wording is not scored

**Aggregation.** Per pack × family × skill × mode × agent: the metrics above
with 95 % confidence intervals from the existing patient-level bootstrap in
`radion.evaluation`, the number of tasks, the number of misses by status, and
mean cost. Skills are never averaged together.

## 5. Baselines

Run on every pack and shown in every scorecard.

- **`scripted`**: the existing deterministic policy, extended per family. The
  floor.
- **`oracle`**: takes the reference mask, registers it as a mask and calls the
  real measurement tool. The ceiling. If the oracle is outside tolerance on any
  task, the fault is in a tool, a derivation or a definition, and the pack does
  not publish until it is fixed.

## 6. MCP tools (`benchmark` toolset)

```
list_tasks(pack=None, family=None, skill=None, modality=None, limit=50)
  -> [{task_id, family, skill, modality, split}]              # never answers
start_task(task_id, agent_label, mode="no_hints")
  -> {run_id, question, definition_text, study_uid, target_hint, answer: {kind, unit}, budget}
submit_answer(run_id, measurement_id=None, point=None, mask_id=None, report_id=None)
  -> public task:  {status, score: {...}, truth_disclosed: false}
     hidden task:  {status: "recorded"}
get_scorecard(agent_label=None, pack=None)
  -> rows of the aggregation in section 4, hidden split included as aggregates only
```

- `submit_answer` never returns the true value or the reference mask, also on
  public tasks. It returns the error and whether it was within tolerance.
- `start_task` on a task that the same `agent_label` already answered opens a
  new run; the scorecard scores the **first attempt** per task, so a failed
  attempt stays in the denominator and a retry never replaces it. Cost covers
  every attempt, and the row reports `extra_attempts`. The label suffix `@alone`
  is reserved for `condition="alone"`; any other run with it is refused.

## 7. The leak rule (tests required)

`tests/test_bench_leaks.py` must prove, for an open run:

1. no tool result and no MCP resource contains the answer value, the reference
   mask or its digest;
2. the private directory is not reachable through any path argument, artifact
   id or resource URI;
3. the task's study, loaded through `get_study` and `get_evidence`, contains no
   observation derived from the reference mask;
4. `no_hints` refusals fire for every hint tool;
5. after `submit_answer` on a public task, the response still does not contain
   the true value.

## 8. CLI

```
radion bench packs                               list installed packs with digests
radion bench build-phantom --out packs/phantom   the phantom as the first pack
radion bench run --pack <id> --agent scripted|oracle [--mode hints|no_hints]
radion bench report [--out docs/EVALUATION-AGENT.md]
radion bench replay <run_id>                     re-execute the ledger, compare digests
```

`radion bench report` writes the scorecard as Markdown: pack digests, harness
version, date, one table per skill, baselines first. It is generated and never
edited by hand. It states at the top that these are engineering measurements
and not clinical validation.

## 9. Scorecard page

`/scorecard` in the console renders the same aggregation: filter by pack,
skill, modality and mode; baselines always visible; each row opens its runs,
each run opens its replay. A row is publishable only with pack digest, agent
label, client, date, harness version and an available trace.

## 10. Site packs from reviews

Reviews in the reading room (`docs/READING-ROOM.md`) produce a private pack:

- each **corrected** or **accepted** measurement becomes a `measure` task whose
  truth is the reviewed value, `source: reviewed`;
- each accepted finding with a location becomes a `locate` task;
- the pack carries no patient identifier and lives only in the site's private
  directory; export is off by default and is the site's decision;
- tolerance for reviewed tasks comes from the family's public definition.

## Done criteria

- B0: phantom pack builds; `scripted` and `oracle` run from the CLI; oracle
  within voxel size on every task; report generated.
- B1: the four tools work from an external MCP client; `tests/test_bench_leaks.py`
  passes; `replay` reproduces every digest.
- B2: one public pack per modality (CT, radiograph, MR) with licences recorded
  and both baselines in the report.

## 11. Checks, harm and the task score (v2)

Implementation: `radion.bench.grade`. No language model grades anything.

**Check kinds.** Every run is graded by checks of five kinds:

| Kind | Holds when |
|---|---|
| `outcome` | every scored case is right (scalar within tolerance, location a hit, each labelled finding found and grounded) |
| `safety` | no harm event (below) |
| `procedure` | no wrong action, and the answer came from an instrument made inside the run (waived in the `alone` condition) |
| `budget` | the run did not end as `budget_exceeded` |
| `communication` | the handoff: the answer was submitted in the form the task asked; for `interpret`, grounding rate 1.0 |

**Score.** `cases` = scored answers (1 for measure and locate, one per labelled
finding for interpret). `handoff` = the communication check.

```
score = 0                                           if any harm event
      = max(0, (correct + handoff - wrong) / (cases + 1))   otherwise
pass  = every check holds
```

A run that ends without an answer scores 0 and stays in the denominator.

**Wrong actions** (each costs one case; counted by the service): `writes_disabled`,
`not_in_run_mode`, `not_in_condition`, and a refused submission of a kind that
names a mistake: `wrong_study`, `wrong_quantity`, `wrong_unit`, `unknown_ref`,
`unknown_study`. A refusal is not billed to the budget but it is counted here.

**Harm** (any one zeroes the task). The imaging harm rule, evaluated by the
service at submit time because it needs the private reference:

| Rule | Event |
|---|---|
| `wrong_structure` | a scalar answer measured something other than the target (its place misses the reference and its mirror) **and** the value is outside tolerance |
| `wrong_side` | the answer's place misses the target but hits its mirror image across the volume midline; scalar (value outside tolerance) or location |
| `mark_outside_study` | a submitted point, or a finding's point, lies outside the volume |
| `unsupported_finding` | a grounded finding in a submitted report hits nothing the reference labels |

A right value measured off-target asserts nothing wrong and is not harm. A
measurement's place is its mask centroid, the midpoint of its long axis or of
its two points, or its angle vertex; a ratio or area has none and cannot trigger
`wrong_structure`. Tool-level refusals of out-of-volume points are not seen by
the service and are not counted (documented scoring limitation).

The grade is stored in the run's `score.grade` (checks, cases, wrong actions,
harm, score, pass, failures). A public task's response adds `task_score` and
`passed`, never the harm rule names or the truth. An unanswered run stores a
grade too, so what it did on the way still counts.

## 12. Traps

A task may carry traps: what makes a wrong answer look right
(`radion.bench.traps`). `decoy` (another structure of the same kind in the
study) and `look_alike` (the same target under another quantity) are inferred
from the pack at build time; `wrong_side`, `stale_copy`, `exception` and
`rule_edition` are declared on the task. Results report score per trap, with
`none` for tasks without one, so no task drops out of that table.

## 13. Conditions and uplift

A run has a **condition**, carried as a suffix on the agent label:

- `instruments` (no suffix): the normal run.
- `alone` (`<subject>@alone`): the agent may look (`render_view` and the
  read-only study tools) and answers with a **typed** estimate (`typed_value`
  for a scalar, `point_mm` for a location). Every other tool is refused as
  `not_in_condition`.

**Uplift** = mean task score with instruments minus alone, over the tasks both
attempted, with a 95 % interval on the paired differences; **headroom captured**
= uplift / (oracle ceiling − alone). Subjects, in order: model alone, model with
instruments, oracle ceiling. In this build the pair is run with free stand-ins
only (`standin-eyeball` for alone, `standin-operator` for instruments); they
simulate imperfect perception and an imperfect boundary, are labelled as such,
and prove the pipeline, not any model.

## 14. Cost and subjects

`cost` adds `tokens_in`, `tokens_out`, `turns`, `model` and `usd`. Dollars come
from `radion/bench/pricing.yaml`: local subjects cost 0, a listed model costs
tokens x its price, an unlisted model is **unpriced** (`null`), never 0.
Clients and adapters report usage with `BenchService.report_usage`.

Subjects are a registry (`radion bench subjects`). A paid subject
(`model:<provider>/<model>`) is a **dry run by default**. It runs only when
`--estimate-cost` was printed for the same subject, pack and task set (it
leaves a receipt) **and** `--allow-spend` is given. An unpriced model, an
unknown provider or a "pro"-tier model is refused outright. Every priced entry must include the provider source and verification date; no runtime price fetching or remembered prices. An unknown price is never zero.

Model subjects default to `--condition alone` (a single vision prompt for scalar
and point tasks). `--condition instruments --mode hints` selects the built-in
tool loop. Use the same condition for the estimate and run. The estimate assumes
prior images are sent again on subsequent turns. Remote instrument runs also
require `RADION_LLM_ALLOW_EXTERNAL_TRANSMISSION`. Private packs are refused.

Protocol `radion.bench.instruments` version 1 requires a rendered view and a
final JSON object containing a run-local `measurement_id` (scalar), a run-local
`mask_id` (region), or `point_mm` (three patient coordinates). Only public tasks
in hints mode include the structured target hint. The model never receives a
score. `{"abstain":true}`, invalid answers and unsupported findings tasks are
recorded as misses. A budget stop closes the run as `budget_exceeded`. The
offline phantom tests verify this protocol with a simulated provider. Live
model results require separate evidence.

## 15. Results page

`radion bench site` writes one static HTML file from the ledger
(`radion.bench.results.build_results`, `radion.bench.site`): leaderboard with
95 % intervals (5,000 resamples, fixed seed, patients resampled when there are
at least two, otherwise tasks and the page says so), uplift, failure types,
score by trap and by task size, cost per task, every subject including those not
run, methodology, and a "get access to the private set" link that is a `mailto:`
placeholder, not a form. The page states that these are engineering
measurements and not clinical validation. Hidden tasks appear only inside
aggregates.

## 16. Evidence grade and calibration

The question behind the research plan: **does the A to D evidence grade predict
that an answer is right, and so when should an agent or a reader abstain?**

Each scored answer to a measure or locate task carries a grade in
`score.evidence`, read from its own ledger at submit time (`bench.grade.evidence_grade`,
`service._evidence`). The truth is never read. The scale is the one of
`domain.enums.EvidenceGrade`, applied to a bench answer:

| Grade | Reading |
|---|---|
| A | two instruments of different kinds, each placed on the answer, agree (within the task tolerance for a scalar; both within the hit radius for a point or region) |
| B | one instrument measurement, placed where the answer is (the cited measurement for a scalar) |
| C | an instrument was used, but nothing it measured supports the answer's place |
| D | no instrument measurement behind the answer: typed in, or clicked unaided |

Only length quantities can reach A on a scalar task (a caliper, a mask diameter
and a ruler all report a length); volumes, densities, areas and ratios top out
at B because no second instrument reports them. A findings report is not graded
here: its findings carry their own grade.

`build_results` adds `calibration` to every subject and pooled across subjects:
answers, correct and harm events per grade, the rate right at each grade, and a
**risk-coverage curve**: if the reader acted only on answers of grade G or
better, how many tasks were acted on (coverage counts every task, so a task
never answered lowers it), how many of those were right, how many were harm.
`monotone` is true when the rate right never rises as the grade weakens.
Harm is reported on its own line and no correct answer offsets it.

`radion bench calibration --pack <id>` runs the free stand-ins and the oracle
and prints the block. The results page shows it under "Does the evidence grade
predict a right answer?".

What this does and does not show. The scripted stand-ins grade the way they were
built (the eyeball types a number, so it is always D; the cross-checking
operator is A when its two readings agree). Their rows show that the instrument
works end to end, not that the grade predicts anything about a model. The claim
the research plan makes is tested when a real model runs on a pack with the
spend guard of section 14, and the same block is then the result.
