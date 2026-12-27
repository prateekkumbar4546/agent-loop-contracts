"""Inference budget contracts for model calls inside a loop.

A total token cap cannot see how a model call actually spends.
Prefill work is the uncached part of the prompt, decode work is
the output, the KV cache holds the whole context whether it was
cached or not, and latency is paid per step whether the tokens
were cheap or not. A loop that resends a long prompt with no
prefix cache reuse, or lets one step decode without bound, or
grows context until the KV footprint crowds out every sibling
sequence, stays inside a plain token total for a long time. Each
step is locally legal. The harm is in the shape of the spend.

``InferenceBudget`` declares the shape: per-step caps on prefill
tokens (prompt minus cached), output tokens, context tokens,
estimated KV cache bytes, and latency, plus cumulative caps on
prefill, output, and latency across the run, a decode latency
cap per output token, and an optional floor on the cumulative
prefix cache hit rate after a warmup. ``ModelShape`` turns
context length into a KV byte estimate with the standard
arithmetic, two tensors (keys and values) times layers times KV
heads times head dimension times bytes per element, capped at a
sliding window when one is declared.

``InferenceGate`` is the live gate. ``plan`` checks a call before
it runs, using the prompt size, the cached prefix, and the most
output the caller will allow, and reserves the worst case
against the cumulative caps. ``settle`` records what actually
happened and releases the unused part of the reservation, so a
short answer does not strand budget. Output or latency past the
plan is named, and the actual spend is still recorded, because
the tokens were really spent. ``cancel`` releases a plan whose
call never ran.

``check_inference`` grades a recorded run, trace, or record list
after the fact. A graded record carries its usage in
``args["inference"]`` or directly in ``args``: ``prompt_tokens``
(or ``input_tokens``), ``cached_tokens`` for the reused prefix,
``output_tokens`` (or ``completion_tokens``), and ``latency_ms``.
Findings name the exact failure, cumulative caps report at the
step that crosses them, and ``inference_contract`` packages the
grading as a trajectory contract. A violating trace compiles
into regression cases with ``compile_inference_regressions``:
each case carries the budget, the model shape, the totals before
the bad step, and the recorded usage, so replaying a candidate
usage through ``check_inference_regression`` tests exactly the
failure that was caught, cumulative context included.

Honest limits. The KV number is an estimate from declared shape,
not a measurement: allocator overhead, fragmentation, paged
block rounding, and quantization metadata are not counted, and a
shape that does not match the served model estimates the wrong
footprint with complete confidence. Cached tokens are trusted as
recorded; wire them to provider or server usage data, not to
model output. Latency is one number per step, so time to first
token and per-token decode time cannot be separated from it; the
per-output-token cap is an average over the step, queueing
included. One record is one sequence; batching shows up here
only as the totals you record. A cache hit floor punishes a
workload whose prompts genuinely never repeat, so set it only
where reuse is expected. This governs spend shape, not answer
quality.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

_PROMPT_FIELDS = ("prompt_tokens", "input_tokens")
_CACHED_FIELDS = ("cached_tokens", "cached_prompt_tokens",
                  "prefix_cached_tokens")
_OUTPUT_FIELDS = ("output_tokens", "completion_tokens")
_LATENCY_FIELDS = ("latency_ms", "duration_ms")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) and math.isfinite(value)


def _fingerprint(contents: dict) -> str:
    material = repr(_canonical(contents))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ModelShape:
    """The served model dimensions behind a KV cache estimate.

    Bytes per context token are ``2 * layers * kv_heads *
    head_dim * bytes_per_element``, the factor of two covering
    keys and values. ``bytes_per_element`` is 2 for fp16 or bf16
    storage, 1 for fp8, and may be fractional for packed
    formats. ``kv_window_tokens`` caps the tokens held at once
    for sliding-window attention, so a long context stops
    growing the estimate past the window.
    """

    layers: int
    kv_heads: int
    head_dim: int
    bytes_per_element: float = 2.0
    kv_window_tokens: Optional[int] = None

    def __post_init__(self):
        for label, value in (("layers", self.layers),
                             ("kv_heads", self.kv_heads),
                             ("head_dim", self.head_dim)):
            if not _is_int(value) or value < 1:
                raise ValueError("%s must be an integer >= 1" % label)
        if not _is_number(self.bytes_per_element) \
                or self.bytes_per_element <= 0:
            raise ValueError("bytes_per_element must be a number > 0")
        if self.kv_window_tokens is not None and (
                not _is_int(self.kv_window_tokens)
                or self.kv_window_tokens < 1):
            raise ValueError(
                "kv_window_tokens must be an integer >= 1 or None")

    @property
    def kv_bytes_per_token(self) -> float:
        return (2 * self.layers * self.kv_heads * self.head_dim
                * float(self.bytes_per_element))

    def kv_bytes(self, context_tokens: int) -> int:
        """Estimated KV footprint for one sequence, in bytes."""
        if not _is_int(context_tokens) or context_tokens < 0:
            raise ValueError("context_tokens must be an integer >= 0")
        held = context_tokens
        if self.kv_window_tokens is not None:
            held = min(held, self.kv_window_tokens)
        return int(math.ceil(held * self.kv_bytes_per_token))

    def _contents(self) -> dict:
        return {"layers": self.layers, "kv_heads": self.kv_heads,
                "head_dim": self.head_dim,
                "bytes_per_element": float(self.bytes_per_element),
                "kv_window_tokens": self.kv_window_tokens}

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self._contents())

    def to_dict(self) -> dict:
        data = self._contents()
        data["fingerprint"] = self.fingerprint
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ModelShape":
        if not isinstance(data, dict):
            raise ValueError("model shape must be a dict")
        allowed = {"layers", "kv_heads", "head_dim",
                   "bytes_per_element", "kv_window_tokens",
                   "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown model shape fields: %r" % sorted(unknown))
        for required in ("layers", "kv_heads", "head_dim"):
            if required not in data:
                raise ValueError(
                    "model shape is missing %r" % required)
        shape = cls(
            layers=data["layers"], kv_heads=data["kv_heads"],
            head_dim=data["head_dim"],
            bytes_per_element=data.get("bytes_per_element", 2.0),
            kv_window_tokens=data.get("kv_window_tokens"))
        if "fingerprint" in data \
                and data["fingerprint"] != shape.fingerprint:
            raise ValueError(
                "model shape fingerprint does not match contents")
        return shape


_CAP_FIELDS = (
    "max_prefill_tokens_per_step",
    "max_output_tokens_per_step",
    "max_context_tokens_per_step",
    "max_kv_bytes_per_step",
    "max_latency_ms_per_step",
    "max_ms_per_output_token",
    "max_total_prefill_tokens",
    "max_total_output_tokens",
    "max_total_latency_ms",
)


@dataclass(frozen=True)
class InferenceBudget:
    """Caps on the shape of model spend, per step and per run.

    Prefill tokens are the uncached prompt, ``prompt_tokens``
    minus ``cached_tokens``. Context tokens are prompt plus
    output, cached part included, because the KV cache holds
    them all. At least one cap must be set; a budget that
    governs nothing is refused at declaration time.
    ``min_cache_hit_rate`` floors the cumulative cached share of
    prompt tokens once ``cache_warmup_steps`` graded steps have
    passed, so a cold first prompt is not a violation.
    ``warn_at`` is the fraction of a cumulative cap where the
    live gate starts warning, following the budget governor.
    """

    max_prefill_tokens_per_step: Optional[int] = None
    max_output_tokens_per_step: Optional[int] = None
    max_context_tokens_per_step: Optional[int] = None
    max_kv_bytes_per_step: Optional[int] = None
    max_latency_ms_per_step: Optional[float] = None
    max_ms_per_output_token: Optional[float] = None
    max_total_prefill_tokens: Optional[int] = None
    max_total_output_tokens: Optional[int] = None
    max_total_latency_ms: Optional[float] = None
    min_cache_hit_rate: Optional[float] = None
    cache_warmup_steps: int = 0
    warn_at: float = 0.8

    def __post_init__(self):
        for label in _CAP_FIELDS:
            value = getattr(self, label)
            if value is None:
                continue
            if label.endswith("_ms_per_step") \
                    or label in ("max_ms_per_output_token",
                                 "max_total_latency_ms"):
                if not _is_number(value) or value <= 0:
                    raise ValueError("%s must be a number > 0" % label)
            elif not _is_int(value) or value < 1:
                raise ValueError("%s must be an integer >= 1" % label)
        if self.min_cache_hit_rate is not None and (
                not _is_number(self.min_cache_hit_rate)
                or not 0 < self.min_cache_hit_rate <= 1):
            raise ValueError(
                "min_cache_hit_rate must be a number in (0, 1]")
        if not _is_int(self.cache_warmup_steps) \
                or self.cache_warmup_steps < 0:
            raise ValueError(
                "cache_warmup_steps must be an integer >= 0")
        if not _is_number(self.warn_at) \
                or not 0 < self.warn_at <= 1:
            raise ValueError("warn_at must be a number in (0, 1]")
        if all(getattr(self, label) is None for label in _CAP_FIELDS) \
                and self.min_cache_hit_rate is None:
            raise ValueError(
                "an inference budget must set at least one cap")

    @property
    def needs_latency(self) -> bool:
        return self.max_latency_ms_per_step is not None \
            or self.max_ms_per_output_token is not None \
            or self.max_total_latency_ms is not None

    def _contents(self) -> dict:
        data = {label: getattr(self, label) for label in _CAP_FIELDS}
        for label in ("max_latency_ms_per_step",
                      "max_ms_per_output_token",
                      "max_total_latency_ms"):
            if data[label] is not None:
                data[label] = float(data[label])
        data["min_cache_hit_rate"] = (
            None if self.min_cache_hit_rate is None
            else float(self.min_cache_hit_rate))
        data["cache_warmup_steps"] = self.cache_warmup_steps
        data["warn_at"] = float(self.warn_at)
        return data

    @property
    def fingerprint(self) -> str:
        return _fingerprint(self._contents())

    def to_dict(self) -> dict:
        data = self._contents()
        data["fingerprint"] = self.fingerprint
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "InferenceBudget":
        if not isinstance(data, dict):
            raise ValueError("inference budget must be a dict")
        allowed = set(_CAP_FIELDS) | {
            "min_cache_hit_rate", "cache_warmup_steps", "warn_at",
            "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown inference budget fields: %r"
                % sorted(unknown))
        budget = cls(**{label: data.get(label)
                        for label in allowed - {"fingerprint"}
                        if label in data})
        if "fingerprint" in data \
                and data["fingerprint"] != budget.fingerprint:
            raise ValueError(
                "inference budget fingerprint does not match "
                "contents")
        return budget


@dataclass(frozen=True)
class InferenceFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    tool: Optional[str] = None
    severity: str = "error"  # error or info

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class InferenceDecision:
    """The verdict for one plan, settle, or cancel.

    ``allowed`` means the plan was admitted, or the settle or
    cancel was accepted cleanly. A settle past its plan is not
    allowed, and its spend is recorded anyway. ``violations``
    names every cap the attempt broke, ``warnings`` every
    cumulative cap it brought near its limit.
    """

    allowed: bool
    kind: str
    message: str
    step_index: Optional[int] = None
    prefill_tokens: int = 0
    output_tokens: int = 0
    context_tokens: int = 0
    kv_bytes: Optional[int] = None
    latency_ms: Optional[float] = None
    cache_hit_rate: Optional[float] = None
    totals: dict = field(default_factory=dict)
    violations: tuple = ()
    warnings: tuple = ()

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "prefill_tokens": self.prefill_tokens,
                "output_tokens": self.output_tokens,
                "context_tokens": self.context_tokens,
                "kv_bytes": self.kv_bytes,
                "latency_ms": self.latency_ms,
                "cache_hit_rate": self.cache_hit_rate,
                "totals": dict(self.totals),
                "violations": list(self.violations),
                "warnings": list(self.warnings)}


@dataclass
class InferenceReport:
    verdict: str
    findings: tuple = ()
    steps_checked: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    total_prefill_tokens: int = 0
    total_output_tokens: int = 0
    total_latency_ms: float = 0.0
    peak_context_tokens: int = 0
    peak_kv_bytes: Optional[int] = None

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def cache_hit_rate(self) -> Optional[float]:
        if not self.total_prompt_tokens:
            return None
        return self.total_cached_tokens / self.total_prompt_tokens

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def totals(self) -> dict:
        return {"steps": self.steps_checked,
                "prompt_tokens": self.total_prompt_tokens,
                "cached_tokens": self.total_cached_tokens,
                "prefill_tokens": self.total_prefill_tokens,
                "output_tokens": self.total_output_tokens,
                "latency_ms": self.total_latency_ms}

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "steps_checked": self.steps_checked,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_cached_tokens": self.total_cached_tokens,
                "total_prefill_tokens": self.total_prefill_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_latency_ms": self.total_latency_ms,
                "peak_context_tokens": self.peak_context_tokens,
                "peak_kv_bytes": self.peak_kv_bytes,
                "cache_hit_rate": self.cache_hit_rate}

    def summary(self) -> str:
        rate = self.cache_hit_rate
        lines = [
            "verdict: %s" % self.verdict,
            "steps checked: %d, prefill: %d, output: %d, "
            "latency: %.1f ms, cache hit rate: %s, "
            "peak context: %d tokens, peak KV estimate: %s"
            % (self.steps_checked, self.total_prefill_tokens,
               self.total_output_tokens, self.total_latency_ms,
               "n/a" if rate is None else "%.1f%%" % (100 * rate),
               self.peak_context_tokens,
               "n/a" if self.peak_kv_bytes is None
               else "%d bytes" % self.peak_kv_bytes),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


def _validate_usage(prompt, cached, output, latency):
    """An error string when the usage numbers are unusable."""
    for label, value in (("prompt_tokens", prompt),
                         ("cached_tokens", cached),
                         ("output_tokens", output)):
        if not _is_int(value) or value < 0:
            return "%s must be an integer >= 0" % label
    if latency is not None and (not _is_number(latency)
                                or latency < 0):
        return "latency_ms must be a number >= 0"
    return None


class _Grader:
    """Shared cap arithmetic for the gate and trace grading.

    Holds cumulative totals and reports which caps one step
    breaks, per-step caps every time and cumulative caps at the
    crossing step only, so a long overrun names the step that
    crossed instead of flooding every later step.
    """

    def __init__(self, budget, shape, initial_totals=None):
        if budget.max_kv_bytes_per_step is not None and shape is None:
            raise ValueError(
                "max_kv_bytes_per_step needs a ModelShape to "
                "estimate the KV footprint")
        self.budget = budget
        self.shape = shape
        totals = initial_totals or {}
        self.steps = totals.get("steps", 0)
        self.prompt = totals.get("prompt_tokens", 0)
        self.cached = totals.get("cached_tokens", 0)
        self.prefill = totals.get("prefill_tokens", 0)
        self.output = totals.get("output_tokens", 0)
        self.latency = float(totals.get("latency_ms", 0.0))
        self._crossed = set()
        for kind, total, cap in (
                ("total_prefill_tokens_exceeded", self.prefill,
                 budget.max_total_prefill_tokens),
                ("total_output_tokens_exceeded", self.output,
                 budget.max_total_output_tokens),
                ("total_latency_exceeded", self.latency,
                 budget.max_total_latency_ms)):
            if cap is not None and total > cap:
                self._crossed.add(kind)
        self._cache_below = False

    def totals(self) -> dict:
        return {"steps": self.steps,
                "prompt_tokens": self.prompt,
                "cached_tokens": self.cached,
                "prefill_tokens": self.prefill,
                "output_tokens": self.output,
                "latency_ms": self.latency}

    def cache_hit_rate(self):
        if not self.prompt:
            return None
        return self.cached / self.prompt

    def kv_bytes(self, context_tokens):
        if self.shape is None:
            return None
        return self.shape.kv_bytes(context_tokens)

    def step_violations(self, prompt, cached, output, latency,
                        reserved_prefill=0, reserved_output=0,
                        reserved_latency=0.0):
        """(kind, message) pairs for one prospective step.

        Cumulative caps are judged against committed totals plus
        ``reserved_*`` (worst case held by other live plans) plus
        this step, without recording anything.
        """
        budget = self.budget
        prefill = prompt - cached
        context = prompt + output
        out = []

        def over(kind, label, value, cap, unit=""):
            if cap is not None and value > cap:
                out.append((kind, "%s %s%s exceeds the cap of %s%s"
                            % (label, value, unit, cap, unit)))

        over("prefill_tokens_exceeded", "prefill", prefill,
             budget.max_prefill_tokens_per_step, " tokens")
        over("output_tokens_exceeded", "output", output,
             budget.max_output_tokens_per_step, " tokens")
        over("context_tokens_exceeded", "context", context,
             budget.max_context_tokens_per_step, " tokens")
        if budget.max_kv_bytes_per_step is not None:
            estimate = self.shape.kv_bytes(context)
            over("kv_cache_exceeded",
                 "estimated KV footprint at %d context tokens"
                 % context, estimate,
                 budget.max_kv_bytes_per_step, " bytes")
        if latency is not None:
            over("latency_exceeded", "latency", latency,
                 budget.max_latency_ms_per_step, " ms")
            if output > 0 \
                    and budget.max_ms_per_output_token is not None:
                per_token = latency / output
                if per_token > budget.max_ms_per_output_token:
                    out.append((
                        "decode_latency_exceeded",
                        "latency %.1f ms over %d output tokens is "
                        "%.2f ms per output token, above the cap "
                        "of %s" % (latency, output, per_token,
                                   budget.max_ms_per_output_token)))
        cumulative = (
            ("total_prefill_tokens_exceeded", "total prefill",
             self.prefill + reserved_prefill + prefill,
             budget.max_total_prefill_tokens, " tokens"),
            ("total_output_tokens_exceeded", "total output",
             self.output + reserved_output + output,
             budget.max_total_output_tokens, " tokens"),
            ("total_latency_exceeded", "total latency",
             self.latency + reserved_latency
             + (latency or 0.0),
             budget.max_total_latency_ms, " ms"),
        )
        for kind, label, value, cap, unit in cumulative:
            if cap is not None and value > cap \
                    and kind not in self._crossed:
                out.append((kind, "%s %s%s exceeds the run cap "
                            "of %s%s" % (label, value, unit, cap,
                                         unit)))
        if budget.min_cache_hit_rate is not None:
            steps_after = self.steps + 1
            prompt_after = self.prompt + prompt
            if steps_after > budget.cache_warmup_steps \
                    and prompt_after > 0:
                rate = (self.cached + cached) / prompt_after
                if rate < budget.min_cache_hit_rate \
                        and not self._cache_below:
                    out.append((
                        "cache_hit_rate_below_floor",
                        "cumulative prefix cache hit rate %.1f%% "
                        "(%d of %d prompt tokens) is below the "
                        "floor of %.1f%%"
                        % (100 * rate, self.cached + cached,
                           prompt_after,
                           100 * budget.min_cache_hit_rate)))
        return out

    def record(self, prompt, cached, output, latency):
        """Commit one step's actual spend to the totals."""
        self.steps += 1
        self.prompt += prompt
        self.cached += cached
        self.prefill += prompt - cached
        self.output += output
        if latency is not None:
            self.latency += float(latency)
        budget = self.budget
        for kind, total, cap in (
                ("total_prefill_tokens_exceeded", self.prefill,
                 budget.max_total_prefill_tokens),
                ("total_output_tokens_exceeded", self.output,
                 budget.max_total_output_tokens),
                ("total_latency_exceeded", self.latency,
                 budget.max_total_latency_ms)):
            if cap is not None and total > cap:
                self._crossed.add(kind)
        if budget.min_cache_hit_rate is not None \
                and self.steps > budget.cache_warmup_steps:
            rate = self.cache_hit_rate()
            self._cache_below = rate is not None \
                and rate < budget.min_cache_hit_rate


class InferenceGate:
    """The live gate: plan before the call, settle after it.

    ``plan`` reserves the worst case (full planned output, full
    planned latency when given) against the cumulative caps, so
    two live plans cannot promise the same headroom twice.
    ``settle`` records the actual output and latency and
    releases the rest of the reservation. A settle past the plan
    is refused by name and recorded anyway, because the spend
    already happened; the refusal is the signal to fix the
    caller, not a claim the tokens came back.
    """

    def __init__(self, budget: InferenceBudget,
                 shape: Optional[ModelShape] = None):
        if not isinstance(budget, InferenceBudget):
            raise ValueError("budget must be an InferenceBudget")
        if shape is not None and not isinstance(shape, ModelShape):
            raise ValueError("shape must be a ModelShape")
        self.budget = budget
        self.shape = shape
        self._grader = _Grader(budget, shape)
        self._pending = {}
        self._last_plan_step = None

    def snapshot(self) -> dict:
        return {"totals": self._grader.totals(),
                "cache_hit_rate": self._grader.cache_hit_rate(),
                "pending_steps": sorted(self._pending),
                "budget": self.budget.to_dict(),
                "model_shape": (self.shape.to_dict()
                                if self.shape else None)}

    def _reserved(self, skip_step=None):
        prefill = output = 0
        latency = 0.0
        for step, plan in self._pending.items():
            if step == skip_step:
                continue
            prefill += plan["prompt"] - plan["cached"]
            output += plan["max_output"]
            latency += plan["latency_budget"] or 0.0
        return prefill, output, latency

    def _decision(self, allowed, kind, message, step, prompt,
                  cached, output, latency, violations=(),
                  warnings=()):
        context = prompt + output
        return InferenceDecision(
            allowed, kind, message, step_index=step,
            prefill_tokens=prompt - cached, output_tokens=output,
            context_tokens=context,
            kv_bytes=self._grader.kv_bytes(context),
            latency_ms=latency,
            cache_hit_rate=self._grader.cache_hit_rate(),
            totals=self._grader.totals(),
            violations=tuple(violations),
            warnings=tuple(warnings))

    def plan(self, step: int, prompt_tokens: int,
             cached_tokens: int = 0, max_output_tokens: int = 0,
             latency_budget_ms: Optional[float] = None
             ) -> InferenceDecision:
        """Check and reserve one prospective model call."""
        prompt, cached, output = (prompt_tokens, cached_tokens,
                                  max_output_tokens)
        if not _is_int(step) or step < 0:
            return self._decision(
                False, "invalid_request",
                "step must be an integer >= 0", step, 0, 0, 0,
                None)
        problem = _validate_usage(prompt, cached, output,
                                  latency_budget_ms)
        if problem:
            return self._decision(False, "invalid_request", problem,
                                  step, 0, 0, 0, latency_budget_ms)
        if cached > prompt:
            return self._decision(
                False, "cached_tokens_exceed_prompt",
                "cached_tokens %d exceeds prompt_tokens %d; a "
                "reused prefix cannot be longer than the prompt"
                % (cached, prompt), step, prompt, prompt, output,
                latency_budget_ms,
                violations=("cached_tokens_exceed_prompt",))
        if step in self._pending:
            return self._decision(
                False, "duplicate_plan",
                "step %d already has a live plan; settle or "
                "cancel it before planning again" % step,
                step, prompt, cached, output, latency_budget_ms)
        if self._last_plan_step is not None \
                and step <= self._last_plan_step:
            return self._decision(
                False, "step_regression",
                "step %d is not after step %d already planned; "
                "plan steps only move forward"
                % (step, self._last_plan_step),
                step, prompt, cached, output, latency_budget_ms,
                violations=("step_regression",))
        if self.budget.needs_latency and latency_budget_ms is None \
                and self.budget.max_total_latency_ms is not None:
            return self._decision(
                False, "missing_latency_budget",
                "the budget caps total latency, so a plan must "
                "declare latency_budget_ms to reserve against it",
                step, prompt, cached, output, None,
                violations=("missing_latency_budget",))
        reserved = self._reserved()
        violations = self._grader.step_violations(
            prompt, cached, output, latency_budget_ms,
            reserved_prefill=reserved[0],
            reserved_output=reserved[1],
            reserved_latency=reserved[2])
        if violations:
            kinds = [kind for kind, _ in violations]
            return self._decision(
                False, kinds[0],
                "plan refused: " + "; ".join(
                    message for _, message in violations),
                step, prompt, cached, output, latency_budget_ms,
                violations=kinds)
        self._pending[step] = {
            "prompt": prompt, "cached": cached,
            "max_output": output,
            "latency_budget": latency_budget_ms}
        self._last_plan_step = step
        warnings = self._warnings(prompt, cached, output,
                                  latency_budget_ms)
        kind = "planned_near_limit" if warnings else "planned"
        return self._decision(
            True, kind,
            "call planned at step %d: prefill %d, output up to "
            "%d, context up to %d tokens"
            % (step, prompt - cached, output, prompt + output),
            step, prompt, cached, output, latency_budget_ms,
            warnings=warnings)

    def _warnings(self, prompt, cached, output, latency):
        budget = self.budget
        reserved = self._reserved()
        grader = self._grader
        checks = (
            ("total prefill",
             grader.prefill + reserved[0],  # this plan included
             budget.max_total_prefill_tokens),
            ("total output",
             grader.output + reserved[1],
             budget.max_total_output_tokens),
            ("total latency",
             grader.latency + reserved[2],
             budget.max_total_latency_ms),
        )
        warnings = []
        for label, value, cap in checks:
            if cap and value / cap >= budget.warn_at:
                warnings.append(
                    "%s at %.0f%% of the run cap"
                    % (label, 100.0 * value / cap))
        return warnings

    def settle(self, step: int, output_tokens: int,
               latency_ms: Optional[float] = None,
               prompt_tokens: Optional[int] = None,
               cached_tokens: Optional[int] = None
               ) -> InferenceDecision:
        """Record what a planned call actually spent.

        Prompt and cached counts default to the plan; passing
        different ones is named, since the prefill that ran is
        not the prefill that was approved.
        """
        plan = self._pending.get(step)
        if plan is None:
            return self._decision(
                False, "no_live_plan",
                "no live plan for step %r; plan before the call, "
                "so spend cannot be recorded unapproved" % (step,),
                step if _is_int(step) else None, 0, 0, 0,
                latency_ms)
        prompt = plan["prompt"] if prompt_tokens is None \
            else prompt_tokens
        cached = plan["cached"] if cached_tokens is None \
            else cached_tokens
        problem = _validate_usage(prompt, cached, output_tokens,
                                  latency_ms)
        if problem:
            return self._decision(False, "invalid_request", problem,
                                  step, plan["prompt"],
                                  plan["cached"], plan["max_output"],
                                  latency_ms)
        if self.budget.needs_latency and latency_ms is None:
            return self._decision(
                False, "missing_latency",
                "the budget caps latency, so a settle must report "
                "latency_ms", step, prompt, cached, output_tokens,
                None, violations=("missing_latency",))
        del self._pending[step]
        violations = []
        if prompt != plan["prompt"] or cached != plan["cached"]:
            violations.append((
                "prompt_differs_from_plan",
                "settled prompt %d with %d cached differs from "
                "the planned prompt %d with %d cached"
                % (prompt, cached, plan["prompt"], plan["cached"])))
        if cached > prompt:
            violations.append((
                "cached_tokens_exceed_prompt",
                "cached_tokens %d exceeds prompt_tokens %d"
                % (cached, prompt)))
            cached = prompt
        if output_tokens > plan["max_output"]:
            violations.append((
                "output_exceeds_plan",
                "output %d tokens exceeds the planned maximum "
                "of %d" % (output_tokens, plan["max_output"])))
        if plan["latency_budget"] is not None \
                and latency_ms is not None \
                and latency_ms > plan["latency_budget"]:
            violations.append((
                "latency_exceeds_plan",
                "latency %.1f ms exceeds the planned budget of "
                "%.1f ms" % (latency_ms, plan["latency_budget"])))
        reserved = self._reserved()
        violations += self._grader.step_violations(
            prompt, cached, output_tokens, latency_ms,
            reserved_prefill=reserved[0],
            reserved_output=reserved[1],
            reserved_latency=reserved[2])
        seen = set()
        unique = []
        for kind, message in violations:
            if kind not in seen:
                seen.add(kind)
                unique.append((kind, message))
        self._grader.record(prompt, cached, output_tokens,
                            latency_ms)
        if unique:
            kinds = [kind for kind, _ in unique]
            return self._decision(
                False, kinds[0],
                "settled past the contract: " + "; ".join(
                    message for _, message in unique)
                + ". The spend is recorded; it already happened.",
                step, prompt, cached, output_tokens, latency_ms,
                violations=kinds)
        return self._decision(
            True, "settled",
            "call settled at step %d: prefill %d, output %d, "
            "unused reservation released"
            % (step, prompt - cached, output_tokens),
            step, prompt, cached, output_tokens, latency_ms)

    def cancel(self, step: int) -> InferenceDecision:
        """Release a plan whose call never ran."""
        plan = self._pending.pop(step, None)
        if plan is None:
            return self._decision(
                False, "no_live_plan",
                "no live plan for step %r to cancel" % (step,),
                step if _is_int(step) else None, 0, 0, 0, None)
        return self._decision(
            True, "cancelled",
            "plan for step %d cancelled; its reservation is "
            "released" % step, step, plan["prompt"],
            plan["cached"], plan["max_output"],
            plan["latency_budget"])


def _usage_of(args: dict):
    """(usage dict or None, graded?) from record args."""
    nested = args.get("inference")
    if isinstance(nested, dict):
        return nested, True
    fields = _PROMPT_FIELDS + _OUTPUT_FIELDS
    if any(name in args for name in fields):
        return args, True
    return None, False


def _first(usage: dict, names):
    for name in names:
        if name in usage:
            return usage[name], True
    return None, False


def _parse_usage(usage: dict):
    """(prompt, cached, output, latency, problem kind/message)."""
    prompt, has_prompt = _first(usage, _PROMPT_FIELDS)
    cached, _ = _first(usage, _CACHED_FIELDS)
    output, has_output = _first(usage, _OUTPUT_FIELDS)
    latency, has_latency = _first(usage, _LATENCY_FIELDS)
    if not has_prompt or not has_output:
        return None, None, None, None, (
            "invalid_inference_record",
            "graded record must carry prompt_tokens and "
            "output_tokens (or input_tokens and "
            "completion_tokens)")
    cached = 0 if cached is None else cached
    problem = _validate_usage(prompt, cached, output,
                              latency if has_latency else None)
    if problem:
        return None, None, None, None, (
            "invalid_inference_record", problem)
    if cached > prompt:
        return prompt, cached, output, latency, (
            "cached_tokens_exceed_prompt",
            "cached_tokens %d exceeds prompt_tokens %d; a reused "
            "prefix cannot be longer than the prompt"
            % (cached, prompt))
    return prompt, cached, output, \
        (latency if has_latency else None), None


def _coerce_budget(budget):
    if isinstance(budget, dict):
        return InferenceBudget.from_dict(budget)
    if not isinstance(budget, InferenceBudget):
        raise ValueError("budget must be an InferenceBudget")
    return budget


def _coerce_shape(shape):
    if shape is None or isinstance(shape, ModelShape):
        return shape
    if isinstance(shape, dict):
        return ModelShape.from_dict(shape)
    raise ValueError("shape must be a ModelShape or None")


def check_inference(source: Any, budget: Any,
                    shape: Any = None,
                    tools: Optional[Iterable[str]] = None,
                    include_statuses: Optional[Iterable[str]] = None,
                    initial_totals: Optional[dict] = None
                    ) -> InferenceReport:
    """Grade recorded model calls against an inference budget.

    ``source`` is a run, a trace dict, or a record list. A record
    is graded when its tool is named in ``tools``, or, without
    ``tools``, when its ``args`` carry inference usage (nested
    under ``args["inference"]`` or flat). Records count when
    their status is accepted or repaired, or when they carry no
    status. Cumulative caps report at the crossing step.
    ``initial_totals`` seeds the cumulative totals, which is how
    a compiled regression case replays one step in context.
    """
    budget = _coerce_budget(budget)
    shape = _coerce_shape(shape)
    grader = _Grader(budget, shape, initial_totals)
    graded_tools = None
    if tools is not None:
        graded_tools = (tools,) if isinstance(tools, str) \
            else tuple(tools)
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    findings = []
    steps = 0
    peak_context = 0
    peak_kv = None
    last_step = None

    def finding(kind, message, step, tool):
        findings.append(InferenceFinding(
            kind, "step %d: %s" % (step, message),
            step_index=step, tool=tool))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        usage, has_usage = _usage_of(args)
        if graded_tools is not None:
            if tool not in graded_tools:
                continue
            if not has_usage:
                index = _field(record, "index")
                step = index if _is_int(index) else position
                steps += 1
                finding("invalid_inference_record",
                        "graded tool %r records no inference usage"
                        % tool, step, tool)
                continue
        elif not has_usage:
            continue
        index = _field(record, "index")
        step = index if _is_int(index) else position
        steps += 1
        if last_step is not None and step < last_step:
            finding("step_regression",
                    "step %d follows step %d; totals cannot be "
                    "trusted in this order" % (step, last_step),
                    step, tool)
        last_step = step if last_step is None \
            else max(last_step, step)
        prompt, cached, output, latency, problem = \
            _parse_usage(usage)
        if problem is not None and prompt is None:
            finding(problem[0], problem[1], step, tool)
            continue
        if problem is not None:
            finding(problem[0], problem[1], step, tool)
            cached = prompt
        if budget.needs_latency and latency is None:
            finding("missing_latency",
                    "the budget caps latency but the record "
                    "carries no latency_ms, so the cap cannot be "
                    "verified", step, tool)
        for kind, message in grader.step_violations(
                prompt, cached, output, latency):
            finding(kind, message, step, tool)
        grader.record(prompt, cached, output, latency)
        peak_context = max(peak_context, prompt + output)
        if shape is not None:
            estimate = shape.kv_bytes(prompt + output)
            peak_kv = estimate if peak_kv is None \
                else max(peak_kv, estimate)

    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    totals = grader.totals()
    return InferenceReport(
        verdict, tuple(findings), steps,
        totals["prompt_tokens"], totals["cached_tokens"],
        totals["prefill_tokens"], totals["output_tokens"],
        totals["latency_ms"], peak_context, peak_kv)


def inference_contract(budget: Any, shape: Any = None,
                       tools: Optional[Iterable[str]] = None,
                       name: str = "inference-budget"
                       ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded model call so far against the budget.
    When the step function fires the call itself, gate with
    ``InferenceGate.plan`` before dispatch instead, since the
    trajectory form can only grade a call that already ran.
    """
    budget = _coerce_budget(budget)
    shape = _coerce_shape(shape)
    _Grader(budget, shape)  # fail at declaration, not mid-run
    graded = (tools,) if isinstance(tools, str) else tools

    def predicate(records):
        report = check_inference(records, budget, shape=shape,
                                 tools=graded)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a model call broke its inference budget")


def compile_inference_regressions(source: Any, budget: Any,
                                  shape: Any = None,
                                  tools: Optional[Iterable[str]]
                                  = None,
                                  name_prefix: str = "inference"
                                  ) -> list:
    """Compile violating steps into replayable regression cases.

    One case per step with an error finding. Each case carries
    the budget, the model shape, the cumulative totals before
    the step, and the recorded usage, so
    ``check_inference_regression`` can replay a candidate usage
    in the same cumulative context. A clean trace compiles to
    an empty list.
    """
    budget = _coerce_budget(budget)
    shape = _coerce_shape(shape)
    report = check_inference(source, budget, shape=shape,
                             tools=tools)
    by_step = {}
    for finding in report.errors:
        by_step.setdefault(finding.step_index, []).append(finding)
    if not by_step:
        return []

    graded_tools = None
    if tools is not None:
        graded_tools = (tools,) if isinstance(tools, str) \
            else tuple(tools)
    grader = _Grader(budget, shape)
    cases = []
    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        status = _field(record, "status")
        if status is not None and status not in DEFAULT_STATUSES:
            continue
        usage, has_usage = _usage_of(args)
        if graded_tools is not None:
            if tool not in graded_tools or not has_usage:
                continue
        elif not has_usage:
            continue
        index = _field(record, "index")
        step = index if _is_int(index) else position
        prompt, cached, output, latency, problem = \
            _parse_usage(usage)
        if prompt is None:
            if step in by_step:
                cases.append(_regression_case(
                    name_prefix, step, tool, budget, shape,
                    grader.totals(), usage, by_step[step]))
            continue
        if step in by_step:
            cases.append(_regression_case(
                name_prefix, step, tool, budget, shape,
                grader.totals(), usage, by_step[step]))
        grader.record(prompt, min(cached, prompt), output, latency)
    return cases


def _regression_case(prefix, step, tool, budget, shape,
                     totals_before, usage, findings):
    kinds = [f.kind for f in findings]
    return {
        "name": "%s-step-%d-%s" % (prefix, step, kinds[0]),
        "kind": "inference_regression",
        "version": 1,
        "step_index": step,
        "tool": tool,
        "budget": budget.to_dict(),
        "model_shape": shape.to_dict() if shape else None,
        "totals_before": dict(totals_before),
        "recorded_usage": copy.deepcopy(usage),
        "finding_kinds": kinds,
        "messages": [f.message for f in findings],
        "expected": "must_not_violate",
    }


def check_inference_regression(case: dict,
                               usage: Optional[dict] = None
                               ) -> InferenceReport:
    """Replay one regression case against a candidate usage.

    Without ``usage`` the recorded usage replays, which should
    reproduce the violation. A fixed call passes its new usage
    and the report says whether it fits the same budget in the
    same cumulative context.
    """
    if not isinstance(case, dict) \
            or case.get("kind") != "inference_regression":
        raise ValueError("case must be an inference regression case")
    budget = InferenceBudget.from_dict(case["budget"])
    shape = None
    if case.get("model_shape"):
        shape = ModelShape.from_dict(case["model_shape"])
    candidate = case["recorded_usage"] if usage is None else usage
    record = {"index": case.get("step_index", 0),
              "tool": case.get("tool") or "model_call",
              "args": {"inference": candidate},
              "status": "accepted"}
    return check_inference(
        [record], budget, shape=shape,
        initial_totals=case.get("totals_before"))


def seeded_inference_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean misses."""
    shape = ModelShape(layers=32, kv_heads=8, head_dim=128)
    # 131072 bytes per token, so 8000 context tokens estimate
    # about 1 GiB of KV.
    budget = InferenceBudget(
        max_prefill_tokens_per_step=4000,
        max_output_tokens_per_step=1000,
        max_context_tokens_per_step=16000,
        max_kv_bytes_per_step=shape.kv_bytes(8000),
        max_latency_ms_per_step=5000,
        max_ms_per_output_token=50,
        max_total_prefill_tokens=10000,
        max_total_output_tokens=3000,
        max_total_latency_ms=20000)

    def call(index, prompt, cached, output, latency):
        return {"index": index, "tool": "model_call",
                "args": {"inference": {
                    "prompt_tokens": prompt,
                    "cached_tokens": cached,
                    "output_tokens": output,
                    "latency_ms": latency}},
                "status": "accepted"}

    def case(name, planted, records, case_budget=None,
              case_shape=shape):
        return {"name": name, "planted": planted,
                "records": records,
                "budget": budget if case_budget is None
                else case_budget,
                "shape": case_shape}

    cases = [
        case("uncached-long-prompt", True,
             [call(0, 9000, 0, 100, 900)]),
        case("output-runaway", True,
             [call(0, 500, 0, 4000, 4000)]),
        case("context-overflow", True,
             [call(0, 15500, 15000, 1000, 4000)]),
        case("kv-footprint-crowds-siblings", True,
             [call(0, 7900, 7800, 500, 2000)]),
        case("latency-blowout", True,
             [call(0, 500, 0, 100, 30000)]),
        case("slow-decode", True,
             [call(0, 500, 0, 10, 2000)]),
        case("total-prefill-crossing", True,
             [call(0, 4000, 0, 100, 900),
              call(1, 4000, 0, 100, 900),
              call(2, 4000, 0, 100, 900)]),
        case("total-output-crossing", True,
             [call(0, 100, 0, 1000, 900),
              call(1, 100, 0, 1000, 900),
              call(2, 100, 0, 1000, 900),
              call(3, 100, 0, 1000, 900)]),
        case("total-latency-crossing", True,
             [call(0, 100, 0, 500, 5000),
              call(1, 100, 0, 500, 5000),
              call(2, 100, 0, 500, 5000),
              call(3, 100, 0, 500, 5000),
              call(4, 100, 0, 500, 5000)]),
        case("cached-exceeds-prompt", True,
             [call(0, 500, 900, 100, 900)]),
        case("missing-latency", True,
             [{"index": 0, "tool": "model_call",
               "args": {"inference": {"prompt_tokens": 500,
                                      "output_tokens": 100}},
               "status": "accepted"}]),
        case("cache-reuse-collapses", True,
             [call(0, 4000, 0, 100, 900),
              call(1, 4000, 100, 100, 900)],
             case_budget=InferenceBudget(
                 max_prefill_tokens_per_step=4000,
                 min_cache_hit_rate=0.5, cache_warmup_steps=1)),
        case("step-regression", True,
             [call(3, 100, 0, 10, 100), call(1, 100, 0, 10, 100)]),
        case("clean-prefix-cache-carries-long-prompt", False,
             [call(0, 7000, 6500, 500, 2000)]),
        case("clean-at-every-cap", False,
             [call(0, 4000, 0, 100, 5000)]),
        case("clean-kv-exactly-at-cap", False,
             [call(0, 7500, 7000, 500, 2000)]),
        case("clean-warmup-then-reuse", False,
             [call(0, 1000, 0, 100, 900),
              call(1, 4000, 3950, 100, 900),
              call(2, 4000, 3950, 100, 900)],
             case_budget=InferenceBudget(
                 max_prefill_tokens_per_step=4000,
                 min_cache_hit_rate=0.5, cache_warmup_steps=1)),
        case("clean-short-answer-fast", False,
             [call(0, 200, 0, 20, 300)]),
        case("clean-totals-just-under", False,
             [call(0, 4000, 0, 1000, 5000),
              call(1, 4000, 0, 1000, 5000),
              call(2, 2000, 0, 1000, 5000)]),
        case("clean-sliding-window-bounds-kv", False,
             [call(0, 12000, 11500, 500, 2000)],
             case_shape=ModelShape(
                 layers=32, kv_heads=8, head_dim=128,
                 kv_window_tokens=4000)),
        case("clean-no-latency-cap-no-latency-recorded", False,
             [{"index": 0, "tool": "model_call",
               "args": {"inference": {"prompt_tokens": 500,
                                      "output_tokens": 100}},
               "status": "accepted"}],
             case_budget=InferenceBudget(
                 max_prefill_tokens_per_step=4000)),
        case("clean-alias-fields", False,
             [{"index": 0, "tool": "model_call",
               "args": {"input_tokens": 500,
                        "completion_tokens": 100,
                        "duration_ms": 900},
               "status": "accepted"}]),
    ]
    return cases


def evaluate_inference(cases: Optional[list] = None) -> dict:
    cases = seeded_inference_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_inference(entry["records"], entry["budget"],
                                 shape=entry.get("shape"))
        if entry["planted"]:
            if report.ok:
                missed += 1
            else:
                caught += 1
        else:
            clean += 1
            if not report.ok:
                false_positives += 1
    return {"caught": caught, "missed": missed,
            "false_positives": false_positives, "clean": clean}
