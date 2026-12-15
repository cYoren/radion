"""The public results page: one static HTML file generated from the ledger.

No script, no network, no live form. Everything on the page comes from
:func:`radion.bench.results.build_results`; this module only lays it out. The
page names every subject, including those that have not been run, and says in
words what the numbers are and are not.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from .results import build_results
from .service import BenchService

#: Placeholder on purpose: a real address is the owner's decision, not the generator's.
ACCESS_MAILTO = "mailto:CONTACT-TO-BE-SET@example.invalid?subject=radion%20bench%3A%20private%20set"

CSS = """
:root{--bg:#fff;--fg:#14181f;--mute:#5b6472;--line:#d9dde3;--card:#f5f6f8;--a:#2b6cb0;--b:#2f855a;--c:#6b46c1;--bad:#c53030}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--fg:#e6e9ee;--mute:#99a3b2;--line:#2a3140;--card:#171c25;--a:#63a4e8;--b:#5fc08a;--c:#a98bf0;--bad:#f08080}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.7rem;margin:.2em 0}h2{margin:2em 0 .4em;font-size:1.2rem}
p,li{max-width:70ch}.note{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);padding:12px 14px;border-radius:6px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.92rem}th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--mute);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.mute{color:var(--mute)}
.tag{font-size:.75rem;border:1px solid var(--line);border-radius:99px;padding:1px 8px;color:var(--mute)}
a.cta{display:inline-block;background:var(--a);color:#fff;padding:10px 16px;border-radius:6px;text-decoration:none;font-weight:600}
svg{max-width:100%;height:auto}code{background:var(--card);padding:1px 5px;border-radius:4px}
"""


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _ci(row: dict) -> str:
    ci = row.get("ci95")
    return "n/a" if not ci else f"{ci[0] * 100:.1f}% to {ci[1] * 100:.1f}%"


def _name(row: dict) -> str:
    """Row identity: the label and the run mode, so two experiments never share a name."""
    return f'{row["label"]} [{row["mode"]}]'


def _usd(value: float | None) -> str:
    return "unpriced" if value is None else ("$0" if value == 0 else f"${value:.2f}")


def _table(head: list[str], body: list[list[str]], numeric_from: int = 1) -> str:
    cells = "".join(
        f'<th class="{"n" if i >= numeric_from else ""}">{escape(h)}</th>' for i, h in enumerate(head)
    )
    rows = "".join(
        "<tr>" + "".join(f'<td class="{"n" if i >= numeric_from else ""}">{c}</td>' for i, c in enumerate(r)) + "</tr>"
        for r in body
    )
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{rows}</tbody></table></div>'


def _uplift_svg(rows: list[dict]) -> str:
    """Three bars per pair (alone, instruments, ceiling) with the uplift's interval as text."""
    if not rows:
        return "<p class='mute'>No paired runs yet.</p>"
    width, bar, gap = 640, 22, 10
    height = len(rows) * (3 * bar + 2 * 4 + gap + 18) + 10
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Mean score alone, with instruments, and ceiling">']
    y = 6
    for row in rows:
        parts.append(f'<text x="0" y="{y + 12}" fill="currentColor" font-size="13">{escape(row["instruments"])} vs {escape(row["alone"])}</text>')
        y += 18
        for label, value, colour in (
            ("alone", row["mean_alone"], "var(--c)"),
            ("with instruments", row["mean_instruments"], "var(--a)"),
            ("ceiling", row["ceiling"], "var(--b)"),
        ):
            span = 380 * (value or 0)
            parts.append(f'<rect x="130" y="{y}" width="{span:.1f}" height="{bar}" rx="3" fill="{colour}"/>')
            parts.append(f'<text x="0" y="{y + 15}" fill="currentColor" font-size="12">{label}</text>')
            parts.append(f'<text x="{136 + span:.1f}" y="{y + 15}" fill="currentColor" font-size="12">{_pct(value)}</text>')
            y += bar + 4
        y += gap
    parts.append("</svg>")
    return "".join(parts)


def render_page(data: dict) -> str:
    subjects = data["subjects"]
    leaderboard = _table(
        ["Subject", "Mode", "Condition", "Kind", "Tasks", "Mean score", "95% interval", "Interval over", "Passes", "Harm", "Wrong actions", "Cost / task"],
        [
            [
                escape(r["subject"]), escape(r["mode"]), escape(r["condition"]),
                f'<span class="tag">{escape(r["kind"])}</span>',
                str(r["tasks"]), _pct(r["mean_score"]), escape(_ci(r)), escape(r["ci_unit"]),
                f'{r["passes"]}/{r["tasks"]}', str(r["harm_tasks"]), str(r["wrong_actions"]),
                _usd(r["cost"]["usd_per_task"]),
            ]
            for r in subjects
        ],
        numeric_from=4,
    )
    uplift_rows = [
        [
            escape(u["instruments"]), escape(u["alone"]), escape(u["mode"]), str(u["tasks"]),
            _pct(u["mean_alone"]), _pct(u["mean_instruments"]), f'{(u["uplift"] or 0) * 100:+.1f} pts',
            escape("n/a" if not u["ci95"] else f'{u["ci95"][0] * 100:+.1f} to {u["ci95"][1] * 100:+.1f}'),
            escape(u["ci_unit"]),
            _pct(u["headroom_captured"]),
            "stand-in (simulation)" if u.get("standin") else "model",
        ]
        for u in data["uplift"]
    ]
    uplift_table = _table(
        ["With instruments", "Alone", "Mode", "Tasks", "Alone", "With", "Uplift", "95% interval (pts)", "Interval over", "Headroom captured", "Basis"],
        uplift_rows, numeric_from=3,
    ) if uplift_rows else "<p class='mute'>No paired runs yet.</p>"

    failure_names = sorted({f for r in subjects for f in r["failures"]})
    failures = _table(
        ["Subject"] + failure_names,
        [[escape(_name(r))] + [str(r["failures"].get(f, 0)) for f in failure_names] for r in subjects],
    ) if failure_names else "<p class='mute'>No failures recorded.</p>"

    trap_names = sorted({t for r in subjects for t in r["by_trap"]})
    by_trap = _table(
        ["Subject"] + trap_names,
        [[escape(_name(r))] + [_pct((r["by_trap"].get(t) or {}).get("mean_score")) for t in trap_names] for r in subjects],
    )
    size_names = sorted({s for r in subjects for s in r["by_size"]})
    by_size = _table(
        ["Subject"] + size_names,
        [[escape(_name(r))] + [_pct((r["by_size"].get(s) or {}).get("mean_score")) for s in size_names] for r in subjects],
    )
    cost = _table(
        ["Subject", "USD / task", "Tokens in", "Tokens out", "Turns", "Tool calls", "Images", "Seconds"],
        [
            [escape(_name(r)), _usd(r["cost"]["usd_per_task"]), f'{r["cost"]["tokens_in_per_task"]:g}',
             f'{r["cost"]["tokens_out_per_task"]:g}', f'{r["cost"]["turns_per_task"]:g}',
             f'{r["cost"]["tool_calls_per_task"]:g}', f'{r["cost"]["images_per_task"]:g}',
             f'{r["cost"]["seconds_per_task"]:g}']
            for r in subjects
        ],
    )
    cal = data["calibration"]
    cal_grade = _table(
        ["Subject", "Grade", "Answers", "Correct", "Right when graded this"],
        [
            [escape(_name(r)), g, str(c["answers"]), str(c["correct"]), _pct(c["correct_rate"])]
            for r in subjects
            for g, c in r["calibration"]["by_grade"].items()
            if c["answers"]
        ],
        numeric_from=2,
    )
    cal_curve = _table(
        ["Act only on", "Answers", "Coverage", "Right", "Harm events"],
        [
            [escape(c["acts_on"]), str(c["answers"]), _pct(c["coverage"]), _pct(c["correct_rate"]), str(c["harm"])]
            for c in cal["risk_coverage"]
        ],
    )
    grade_key = "".join(f"<li><b>{g}</b>: {escape(m)}</li>" for g, m in cal["grade_meaning"].items())
    ran = {r["subject"] for r in subjects}
    registry = "".join(
        f'<li><code>{escape(s["name"])}</code> <span class="tag">{escape(s["kind"])}</span> '
        f'{escape(s["description"])} {"" if s["name"] in ran else "<em>(not run)</em>"}</li>'
        for s in data["registry"]
    )
    harm = "".join(f"<li><code>{escape(k)}</code>: {escape(v)}</li>" for k, v in data["harm_rules"].items())
    wrong = "".join(f"<li><code>{escape(k)}</code>: {escape(v)}</li>" for k, v in data["wrong_actions"].items())
    trap = "".join(f"<li><code>{escape(k)}</code>: {escape(v)}</li>" for k, v in data["traps"].items())
    packs = "".join(
        f'<li><code>{escape(p["pack_id"])}</code> v{escape(p["version"])}, {p["tasks"]} tasks '
        f'({p["public"]} public, {p["hidden"]} hidden), digest <code>{escape(p["digest"][:16])}</code></li>'
        for p in data["packs"]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>radion bench results</title><style>{CSS}</style></head><body><main>
<h1>radion bench: results</h1>
<p class="mute">Generated {escape(data["generated"])} &middot; harness {escape(data["harness_version"])} &middot; {data["tasks"]} tasks, {data["hidden_tasks"]} hidden</p>
<p class="note"><strong>{escape(data["non_clinical"])}</strong></p>
<p>radion gives AI agents real instruments to measure and interpret imaging exams, and scores them against ground truth with deterministic checks. No language model grades anything.</p>

<h2>Leaderboard</h2>
<p class="mute">Score = {escape(data["score_formula"])}. A pass means every check holds. Intervals: {data["resamples"]:,} resamples of the unit named in "Interval over". Resampling tasks of a single patient understates the uncertainty.</p>
{leaderboard}

<h2>Uplift: what the instruments add</h2>
<p>The same tasks under the subject alone (it may look, then must estimate) and with the instruments. Headroom captured is the share of the gap to the oracle ceiling that the instruments close.</p>
{_uplift_svg(data["uplift"])}
{uplift_table}
<p class="mute">Rows marked stand-in are scripted simulations that prove the pipeline runs. They are not models and say nothing about any model.</p>

<h2>Does the evidence grade predict a right answer?</h2>
<p>Every answer carries an A to D grade read from its own ledger (what was measured, where, and whether a second instrument agreed), never from the truth. A useful grade is one where answers graded higher are right more often, so a reader can act on those and send the rest back.</p>
<ul>{grade_key}</ul>
{cal_grade}
<p class="mute">All subjects and run modes pooled (ask one mode with <code>radion bench calibration --mode</code>): if a reader acted only on answers of the grade shown or better. Coverage counts every task, so an unanswered task lowers it. Grades monotone: <b>{"yes" if cal["monotone"] else "no"}</b>; {cal["abstained"]} abstained, {cal["answers_ungraded"]} answers carry no grade.</p>
{cal_curve}
<p class="mute">Stand-in rows are scripted simulations; their grades follow from how they were built and are not evidence about any model.</p>

<h2>How subjects fail</h2>
<p class="mute">Count of tasks per failure type. <code>harm:*</code> zeroes the task, <code>wrong_action:*</code> costs a case.</p>
{failures}

<h2>Score by trap</h2>
<p class="mute">Mean score on tasks built around each kind of trap; a task can have several.</p>
{by_trap}

<h2>Score by task size</h2>
{by_size}

<h2>Cost per task</h2>
<p class="mute">Local subjects cost nothing. A model missing from the price table is shown as unpriced, never as zero.</p>
{cost}

<h2>Every subject</h2>
<ul>{registry}</ul>

<h2>Methodology</h2>
<ul>
<li>Tasks are private by default: answers live in a separate root only the scorer opens, hidden tasks are split by patient, and a published row never lists hidden tasks one by one.</li>
<li>Each task is graded by checks of five kinds: outcome, safety, procedure, budget, communication.</li>
<li>Any harm sets the task score to zero. Harm rules:</li></ul><ul>{harm}</ul>
<ul><li>Wrong actions, each costing one case:</li></ul><ul>{wrong}</ul>
<ul><li>Traps a task can carry:</li></ul><ul>{trap}</ul>
<p>Packs:</p><ul>{packs}</ul>

<h2>Private set</h2>
<p>The hidden tasks and the graded runs are available to teams that want to score an agent on them.</p>
<p><a class="cta" href="{ACCESS_MAILTO}">Get access to the private set</a></p>
<p class="mute">The address above is a placeholder until a contact is chosen. This page has no form and collects nothing.</p>
</main></body></html>
"""


def write_site(service: BenchService, out: str | Path, *, pack_id: str | None = None) -> Path:
    data = build_results(service, pack_id=pack_id)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_page(data), encoding="utf-8")
    return path


__all__ = ["ACCESS_MAILTO", "render_page", "write_site"]
