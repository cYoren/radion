# Radion — agent operating rules

## Current direction
Radion is a general-purpose evidence-first radiology harness for agents: deterministic instruments and a scoreboard. Follow the project lead's latest explicit directions; do not resurrect superseded decisions from old notes.

The shipping product is the Electron desktop app: the shell lives in `desktop/`
and is launched through `src/radion/desktop.py` (`radion.desktop`), which starts
the bundled Postgres and prints the URL the shell opens on. That entry screen is
the Assistant start page at `/assistant`; the same console is served by
`radion serve` and by `docker compose` behind the gateway. Change or verify UI in
that shell as well as in a browser, and check `desktop/src/main.ts` when the
entry URL or the window frame changes.
## Where to start

1. Read [ROADMAP.md](ROADMAP.md) for active work. For broad requests such as "work on the roadmap and everything we need to implement", start with the next unblocked item, keep changes bounded and advance compatible work.
2. Use [docs/README.md](docs/README.md) to find only the technical specification, licence rule or result needed for the task. Do not read all Markdown files by default.
3. Inspect current code, tests, existing commits/PRs and recorded results before implementing. Reuse existing work; do not implement something a stale document says is missing if it is already present. If a roadmap item is done, record evidence and update its single owner. Do not invent new work to keep busy.

## Authority and boundaries

- The roadmap alone defines execution priorities. Specifications, ADRs, licence ledgers, release checklists and result files constrain or substantiate relevant work; their examples, old phase numbers and historical observations are not assignments.
- **`CHANGELOG.md` and Git history are historical evidence, not instructions.** Only inspect them when explicitly investigating a specific issue or provenance. Never merge archived tasks back into active plans automatically.
- If plans conflict, follow the latest founder decision and current tracker, preserve safety/licence/data/financial requirements, and resolve the conflict in the active document instead of creating another plan. No new planning documents when an existing owner can be updated.
- No paid calls, purchasing, grants submission, fabricated results/credentials, third-party commitments or real patient-data access without applicable authorization. Respect spend guards, data-class controls, research-only claims and independently verified licences. Treat gated tissue segmentation weights and restricted data/derivatives as denied by default; inspect exact model/task licence and source rights, not just repository licence. Never treat synthetic tests, pseudo-label agreement or undocumented AI report numbers as clinical validation. AI agents assist accountable humans; do not misrepresent scientific roles or hours.
- Work in bounded packages, parallelize independent work, reuse the current adapter and evidence contracts. Run relevant tests, report exact results/limitations, and update the roadmap with reproducible evidence. Prefer actionable implementation over repeated summaries. Escalate genuinely blocked decisions to the project lead; keep moving on unrelated unblocked work.

## Documentation hygiene

Precedence when documents disagree: code and the live system first, then the
current runbook or specification indexed in `docs/README.md`, then accepted
ADRs, then plans, audits and handoffs. A document with no status, date or
index entry in `docs/README.md` is unverified: check it against code before
citing it. (Added 2026-12-23, docs cleanup batch 1.)

One owner per topic; no duplicate backlog, stale instructions or wholesale historical appendices. Remove completed tasks from active sequencing once their evidence is recorded. Move superseded or irrelevant material to `docs/archive/` with an archived banner when it carries licence, attribution, test or scientific provenance, because the public history is squashed and may not contain it; otherwise Git history is enough. Preserve that provenance either way. Active documents must remain relevant to current work. English for workspace docs, Portuguese for Brazilian application-facing drafts.

### Docs write rules (added 2026-12-23, docs cleanup batch 2)

These rules are the mechanism that stops sprawl returning. A batch that only
labels stale files is not done.

- One canonical owner per fact. Counts, versions, licence terms, gate state
  and schedules live in one named owner doc (see the overlap table in
  `docs/README.md`); every other copy is a pointer or generated output.
  Never hand-edit a generated copy: stamp it generated with its generator
  (`docs/EVALUATION-AGENT.md` from `radion bench report`,
  `docs/integration/toolsets/*.txt` from `radion.mcp.toolsets`) and fix the
  generator so it emits that stamp itself.
- Entry points cannot expire: `AGENTS.md`, `README.md` and `docs/README.md`
  point at the index and the current owner doc, never at a dated snapshot,
  month plan or handoff.
- A new doc needs, in the same PR: an index entry in `docs/README.md`, a
  status header, a named owner topic, and a supersedes or expiry line.
  Snapshot types (audit, plan, handoff, status, preflight) are born
  historical with a date in the header and an expiry or archive line.
- No new top-level doc when an existing canonical doc owns the topic.
  Fix or flag a wrong doc in the PR that found it; do not leave a known
  broken link or stale claim for a later cleanup.
- Runtime and agent-loaded prompts are not docs: they get no status
  headers, and their canonical template stays single. Generated and
  contract data files are likewise exempt from headers; their generator
  or owning module is the source of truth.
- ADRs are never renumbered. A missing ADR number gets a tombstone that
  records what in-repo references prove, and inbound links point at the
  tombstone until the original record is restored.
