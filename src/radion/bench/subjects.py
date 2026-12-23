"""Subjects: who can be scored, and the guard that keeps paid ones from running.

A *subject* is anything that attempts tasks: the scripted floor, the oracle
ceiling, a stand-in that simulates a model, or a real model behind a provider.
The first three run here and cost nothing. A real model costs money, so its
adapter refuses to call the provider unless **both** hold:

1. ``--estimate-cost`` was run for exactly this subject, pack and task set and
   printed the dollar upper bound (that leaves a receipt on disk), and
2. ``--allow-spend`` was passed on the run.

Without them the run is a dry run: it prints the plan and the estimate and
makes no call. An unpriced model (not in ``pricing.yaml``) cannot be estimated
and therefore cannot run. Models default to the alone condition. Instruments
require a separate estimate for the multi-turn protocol.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from . import pricing
from .baselines import BaselineResult, BaselineRun, run_baseline
from .models import Pack, utcnow
from .service import BenchRefusal, BenchService

Kind = Literal["scripted", "oracle", "standin", "model"]

PROVIDERS = ("anthropic", "openai", "google", "deepseek", "openrouter")

#: Owner policy (never a "pro"-tier model): refused here as a last safety net,
#: before any price lookup or call.
FORBIDDEN_TIER_TOKENS = ("pro",)

#: Transparent assumptions behind ``--estimate-cost``. They are an upper bound:
#: every call is billed at the full budget, none is cut short.
ASSUMED = {"tokens_in_per_call": 6000, "tokens_out_per_call": 400, "tokens_per_image": 1500}

#: The simulated perceiver. Typed estimates scatter around the truth by this
#: relative standard deviation (scalars) or this many millimetres (locations).
#: It is a stand-in for "a model looking at pictures with no caliper", not a
#: measurement of any model.
EYEBALL_SIGMA_REL = 0.15
EYEBALL_SIGMA_MM = 6.0
EYEBALL_SEED = "radion-standin-v1"


class SpendRefused(RuntimeError):
    """A paid subject was asked to run without the guard being satisfied."""


@dataclass(frozen=True)
class Subject:
    name: str
    kind: Kind
    description: str
    provider: str | None = None
    model: str | None = None

    @property
    def paid(self) -> bool:
        return self.kind == "model"


REGISTRY: dict[str, Subject] = {
    "scripted": Subject(
        "scripted", "scripted", "the deterministic floor: detector seed, then the real tools"
    ),
    "oracle": Subject(
        "oracle", "oracle", "the ceiling: the reference mask through the real tools"
    ),
    "standin-eyeball": Subject(
        "standin-eyeball",
        "standin",
        "simulated perceiver for the 'model alone' condition: a typed estimate with seeded "
        f"noise (sigma {EYEBALL_SIGMA_REL:.0%} of the value, {EYEBALL_SIGMA_MM:g} mm for "
        "locations). Not a model.",
    ),
}
REGISTRY["standin-crosscheck"] = Subject(
    "standin-crosscheck",
    "standin",
    "the operator who checks with a second, different instrument before answering "
    "(independent one-voxel error). Not a model.",
)
REGISTRY["standin-operator"] = Subject(
    "standin-operator",
    "standin",
    "simulated model WITH the instruments: the right tool on the reference mask moved by one "
    "voxel in or out (seeded). Errors come from the boundary, not from perception. Not a model.",
)
for _provider in PROVIDERS:
    REGISTRY[f"model:{_provider}/*"] = Subject(
        f"model:{_provider}/*",
        "model",
        f"any {_provider} model through the MCP harness; paid, guarded, not wired in this build",
        provider=_provider,
    )


def get_subject(name: str) -> Subject:
    """A registered subject, or a ``model:<provider>/<model>`` of a known provider."""
    if name in REGISTRY:
        return REGISTRY[name]
    if name.startswith("model:") and "/" in name[6:]:
        provider, _, model = name[6:].partition("/")
        if provider not in PROVIDERS:
            raise SpendRefused(f"unknown provider {provider!r}; known: {', '.join(PROVIDERS)}")
        tokens = {part for part in model.lower().replace("_", "-").split("-")}
        if tokens & set(FORBIDDEN_TIER_TOKENS):
            raise SpendRefused(f"{name}: a 'pro'-tier model is not allowed here")
        return Subject(name, "model", f"{provider} model {model}", provider=provider, model=model)
    raise SpendRefused(f"unknown subject {name!r}; see `radion bench subjects`")


# -- cost estimate and receipt ----------------------------------------------


def estimate_cost(subject: Subject, pack: Pack, *, condition: str = "alone") -> dict:
    """The dollar upper bound for running ``subject`` over every task of ``pack``."""
    if not subject.paid:
        return {"subject": subject.name, "pack": pack.id, "usd_upper_bound": 0.0, "tasks": len(pack.tasks)}
    if condition not in ("alone", "instruments"):
        raise SpendRefused(f"unknown condition: {condition}")
    tokens_in = tokens_out = 0
    for task in pack.tasks:
        budget = task.budget or pack.meta.default_budget
        tokens_in += budget.max_calls * ASSUMED["tokens_in_per_call"]
        # Tool conversations resend previous images with every subsequent request.
        copies = budget.max_calls if condition == "instruments" else 1
        tokens_in += copies * budget.max_images * ASSUMED["tokens_per_image"]
        tokens_out += budget.max_calls * ASSUMED["tokens_out_per_call"]
    model = f"{subject.provider}/{subject.model}" if subject.model else None
    bound = pricing.usd(subject.name, model, tokens_in, tokens_out)
    digest = hashlib.sha256(
        json.dumps([subject.name, condition, pack.digest, sorted(t.id for t in pack.tasks), bound]).encode()
    ).hexdigest()[:16]
    return {
        "subject": subject.name,
        "condition": condition,
        "pack": pack.id,
        "pack_digest": pack.digest,
        "tasks": len(pack.tasks),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "usd_upper_bound": bound,
        "priced": bound is not None,
        "assumptions": ASSUMED,
        "receipt": digest,
    }


def _receipts_dir(service: BenchService) -> Path:
    return Path(service.settings.work_dir) / "bench-estimates"


def show_estimate(service: BenchService, subject: Subject, pack: Pack, *, condition: str = "alone") -> dict:
    """What ``--estimate-cost`` does: compute, leave a receipt, return it to print."""
    estimate = estimate_cost(subject, pack, condition=condition)
    if subject.paid and estimate["usd_upper_bound"] is not None:
        directory = _receipts_dir(service)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{estimate['receipt']}.json").write_text(
            json.dumps({**estimate, "shown_at": utcnow().isoformat()}, indent=2),
            encoding="utf-8",
        )
    return estimate


def _guard(service: BenchService, subject: Subject, pack: Pack, *, allow_spend: bool, condition: str) -> dict:
    estimate = estimate_cost(subject, pack, condition=condition)
    if estimate["usd_upper_bound"] is None:
        raise SpendRefused(
            f"{subject.name} has no entry in pricing.yaml, so its cost cannot be estimated and "
            "it will not run"
        )
    if not allow_spend:
        raise SpendRefused("a paid subject needs --allow-spend")
    if not (_receipts_dir(service) / f"{estimate['receipt']}.json").is_file():
        raise SpendRefused(
            "no estimate was shown for this subject, pack and task set: run --estimate-cost "
            f"first (upper bound ${estimate['usd_upper_bound']:.2f})"
        )
    return estimate


def _run_live_provider(
    service: BenchService, subject: Subject, pack: Pack, task, *, mode: str
) -> BaselineResult:
    """Run one task through the configured vision endpoint and score its typed answer."""
    from radion.agent.providers import ProviderError, resolve_endpoint

    from .live import LiveProviderError, answer_task, study_image

    key = f"{subject.name}-{task.id}"
    service.start_task(
        task.id,
        subject.name,
        session_key=key,
        mode=mode,
        condition="alone",
        client="radion.bench.live",
        client_version="0.1.1",
    )
    try:
        endpoint = resolve_endpoint(service.settings, provider=subject.provider, model=subject.model)
        image_url = study_image(pack.root, task.study)
        answer = answer_task(
            endpoint,
            task=task,
            definition=pack.definition_text(task),
            image_url=image_url,
            timeout=min(service.settings.llm_timeout_s, task.budget.max_seconds if task.budget else 600),
            mode=mode,
        )
        usage = answer["usage"]
        service.report_usage(
            key,
            tokens_in=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
            turns=1,
            model=endpoint.model,
        )
        parsed = answer["answer"]
        if task.answer.kind == "scalar":
            service.submit_answer(key, typed_value=float(parsed["value"]))
        else:
            service.submit_answer(key, point_mm=tuple(float(value) for value in parsed["point_mm"]))
        return BaselineResult(task.id, subject.name, True, calls=1)
    except (LiveProviderError, ProviderError, BenchRefusal, httpx.HTTPError, ValueError, OSError) as exc:
        if service.open_for(key) is not None:
            service.abandon(key, note=f"{task.id}: {exc}")
        return BaselineResult(task.id, subject.name, False, error=f"{type(exc).__name__}: {exc}")


# -- the stand-in and the dispatcher ----------------------------------------


class OperatorRun(BaselineRun):
    """Use the real tools on a mask that is one voxel too big or too small."""

    def _reference(self, task, truth):  # noqa: ANN001, ANN202
        from scipy import ndimage

        mask = super()._reference(task, truth)
        rng = random.Random(f"{EYEBALL_SEED}|operator|{task.id}")
        step = ndimage.binary_dilation if rng.random() < 0.5 else ndimage.binary_erosion
        moved = step(mask, iterations=1)
        return moved if moved.any() else mask

    def answer(self) -> BaselineResult:
        try:
            return self._answer_oracle(self.live.task)
        except BenchRefusal as exc:
            self.service.abandon(self.session_key, note=f"{self.live.task.id}: {exc.message}")
            return BaselineResult(self.live.task.id, self.agent, False, error=exc.message)


class CrosscheckRun(OperatorRun):
    """The operator, who checks the reading with a second instrument before answering.

    The second reading is of the same structure with an independent one-voxel error and
    comes from a different instrument (a mask for a caliper question, a caliper for a
    mask question, an ROI where the answer is a place). Whether the two agree is for
    the grade to say: nothing here makes them agree.
    """

    def _second_mask(self, task):  # noqa: ANN001, ANN202
        from scipy import ndimage

        truth = self.service.answers(self.live.pack)[task.id]
        mask = BaselineRun._reference(self, task, truth)
        rng = random.Random(f"{EYEBALL_SEED}|crosscheck|{task.id}")
        step = ndimage.binary_dilation if rng.random() < 0.5 else ndimage.binary_erosion
        moved = step(mask, iterations=1)
        return moved if moved.any() else mask

    def _measure_for(self, task, mask, *, label):  # noqa: ANN001, ANN202
        cited = super()._measure_for(task, mask, label=label)
        quantity = task.answer.quantity or "equivalent_diameter"
        if quantity == "equivalent_diameter":
            self._measure_bidimensional(self._second_mask(task), label="second reading")
        elif quantity in ("bidimensional_long", "bidimensional_short"):
            self._measure_mask(self._second_mask(task), label="second reading")
        return cited

    def _measure_mask(self, mask, *, label, artifact_id=""):  # noqa: ANN001, ANN202
        cited = super()._measure_mask(mask, label=label, artifact_id=artifact_id)
        if self.live.task.answer.kind != "scalar":
            self._measure_roi(self._second_mask(self.live.task), label="second reading")
        return cited


class EyeballRun(BaselineRun):
    """Look, then answer with a typed estimate that scatters around the truth."""

    def answer(self) -> BaselineResult:
        task = self.live.task
        truth = self.service.answers(self.live.pack)[task.id]
        rng = random.Random(f"{EYEBALL_SEED}|{task.id}")
        try:
            self._render_first_view()
            if task.answer.kind == "scalar" and truth.value is not None:
                value = float(truth.value) * (1.0 + rng.gauss(0.0, EYEBALL_SIGMA_REL))
                self.service.submit_answer(self.session_key, typed_value=value)
                return BaselineResult(task.id, self.agent, True, calls=self.live.calls)
            if task.answer.kind == "point" and truth.point_mm is not None:
                point = tuple(c + rng.gauss(0.0, EYEBALL_SIGMA_MM) for c in truth.point_mm)
                self.service.submit_answer(self.session_key, point_mm=point)
                return BaselineResult(task.id, self.agent, True, calls=self.live.calls)
        except BenchRefusal as exc:
            self.service.abandon(self.session_key, note=f"{task.id}: {exc.message}")
            return BaselineResult(task.id, self.agent, False, error=exc.message)
        self.service.abandon(self.session_key, note="the eyeball stand-in cannot answer this kind")
        return BaselineResult(task.id, self.agent, False, error="not answerable by eye")


def label_of(subject: Subject) -> str:
    """The agent label a subject's runs carry in the ledger."""
    return f"{subject.name}@alone" if subject.name == "standin-eyeball" else subject.name


def run_subject(
    service: BenchService,
    subject: Subject,
    *,
    pack_id: str | None = None,
    mode: str = "hints",
    condition: str = "alone",
    allow_spend: bool = False,
    dry_run: bool = True,
) -> dict:
    """Run one subject over a pack. Paid subjects are dry runs unless the guard passes."""
    pack = service.pack(pack_id)
    if subject.paid:
        if dry_run and not allow_spend:
            return {"dry_run": True, "estimate": estimate_cost(subject, pack, condition=condition), "results": []}
        estimate = _guard(service, subject, pack, allow_spend=allow_spend, condition=condition)
        if condition == "instruments":
            from .instruments import _run_instruments

            results = [
                _run_instruments(service, subject, pack, task, mode=mode,
                                 max_tokens=ASSUMED["tokens_out_per_call"])
                for task in pack.tasks
            ]
        else:
            results = [_run_live_provider(service, subject, pack, task, mode=mode) for task in pack.tasks]
        return {"dry_run": False, "estimate": estimate, "results": results}
    if subject.kind == "standin":
        runner, standin_condition = {
            "standin-operator": (OperatorRun, "instruments"),
            "standin-crosscheck": (CrosscheckRun, "instruments"),
        }.get(subject.name, (EyeballRun, "alone"))
        results = []
        for task in pack.tasks:
            key = f"{subject.name}-{task.id}"
            service.start_task(
                task.id, subject.name, session_key=key, mode=mode, condition=standin_condition,
                client="radion.bench.standin",
            )
            live = service.open_for(key)
            results.append(runner(service, live, key, agent=subject.name).answer())
        return {"dry_run": False, "estimate": estimate_cost(subject, pack), "results": results}
    results = run_baseline(service, pack_id=pack.id, agent=subject.name, mode=mode)  # type: ignore[arg-type]
    return {"dry_run": False, "estimate": estimate_cost(subject, pack), "results": results}


__all__ = [
    "ASSUMED",
    "CrosscheckRun",
    "REGISTRY",
    "EyeballRun",
    "OperatorRun",
    "SpendRefused",
    "Subject",
    "estimate_cost",
    "get_subject",
    "label_of",
    "run_subject",
    "show_estimate",
]
