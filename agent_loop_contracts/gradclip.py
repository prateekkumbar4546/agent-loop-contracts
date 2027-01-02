"""Gradient clipping contracts.

Global norm clipping is one line in most training loops
and almost every way to get it wrong is silent. Clipping
each parameter group to the cap on its own instead of
scaling every group by one shared coefficient changes
the direction of the update, not just its length, and
the run still trains. Computing the total norm as the
sum or the mean of the group norms instead of the
declared p-norm clips steps that did not need clipping
or lets oversized steps through. Clipping the loss
scaled gradients before unscaling them divides the
effective cap by the loss scale, so a mixed precision
run with a scale of 1024 is clipped a thousand times
harder than the configuration says. A group dropped
from the norm computation, for example a newly added
head that never joined the clipping list, is never
clipped at all. A non-finite gradient that is clipped
instead of skipping the step writes NaNs into the
weights. And a claimed total norm copied from the
previous step means the coefficient was computed from
a stale gradient while the log looks current.

The mechanism here is a step and finish record stream
checked against a declared policy. Each step records
the gradient norm of every parameter group, the loss
scale those norms were recorded under, and whatever
the loop claims it did: the total norm, the clip
coefficient, the post clip norm, whether it clipped,
and the per group post clip norms. The gate unscales
the group norms by the loss scale, recomputes the
total as the declared p-norm over groups (quadrature
for p of 2, the sum for p of 1, the largest group for
p of infinity), and recomputes the coefficient as
``min(1, max_norm / (total + eps))``, the usual
convention. Every claim must match that arithmetic.
Per group post clip norms must all carry the same
scale factor, which is what makes the clipping global:
one group scaled harder than the others is per group
clipping wearing a global norm label. A step with a
non-finite group norm must be recorded as skipped,
with no clip claims attached, or it is refused. Steps
for one run carry consecutive indices from zero, the
declared group set and any max norm or norm type
override are pinned, and finishing checks the claimed
step, clipped, and skipped counts and the clip rate.

``GradClipPolicy`` declares the gate. Policies
serialise with ``to_dict`` and ``from_dict``, unknown
fields rejected, fingerprint verified against contents.

``GradClipLedger`` is the live gate. ``verify_step``
and ``verify_finish`` check one record and either
accept it, advancing the run, or refuse it naming
every break found. The ``audit_`` variants run the
same checks without mutating anything.

``check_gradclip`` grades a recorded run, trace, or
record list after the fact. Records name
``gradclip_step`` or ``gradclip_finish``, or carry an
``action`` of step or finish in ``args``, nested under
``args["gradclip"]`` or flat. Findings name the
failure, and ``gradclip_contract`` packages the grading
as a trajectory contract.

Honest limits. These contracts grade recorded group
norms and claims, not tensors. A consistent record can
still come from gradients that were computed on the
wrong batch, the wrong loss, or weights that had
already diverged, and a group missing from both the
record and the declared group set is invisible, which
is why the declared set matters. The coefficient
convention is the declared one above; a stack that
clips by value, clips per group on purpose, or uses a
different epsilon will be refused even when its own
arithmetic is internally consistent, so the policy has
to match the training loop being graded. Nothing here
runs a trainer, a GPU, or a backward pass: the norms
are taken as recorded, and whether the optimiser then
applied the clipped gradients is outside the record.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _fingerprint(contents: dict) -> str:
    return hashlib.sha256(
        repr(_canonical(contents)).encode("utf-8")
    ).hexdigest()[:16]


def _norm_type_value(value: Any) -> Optional[float]:
    """A declared p for the total norm, or None."""
    if isinstance(value, str):
        if value in ("inf", "infinity"):
            return math.inf
        try:
            value = float(value)
        except ValueError:
            return None
    if isinstance(value, bool) or \
            not isinstance(value, (int, float)):
        return None
    value = float(value)
    if value in (1.0, 2.0) or math.isinf(value):
        return value
    return None


def total_norm(group_norms: Any,
               norm_type: float = 2.0) -> float:
    """The p-norm over per group gradient norms.

    ``group_norms`` is a mapping from group name to norm
    or an iterable of norms. Group norms combine in
    quadrature for p of 2, by sum for p of 1, and by
    largest group for p of infinity, matching how the
    norm of a concatenated gradient decomposes.
    """
    p = _norm_type_value(norm_type)
    if p is None:
        raise ValueError("norm_type must be 1, 2, or inf")
    if isinstance(group_norms, dict):
        values = list(group_norms.values())
    else:
        values = list(group_norms)
    for value in values:
        if not _is_number(value) or value < 0:
            raise ValueError(
                "group norms must be finite numbers >= 0")
    if not values:
        return 0.0
    if math.isinf(p):
        return float(max(values))
    if p == 1.0:
        return float(sum(values))
    return math.sqrt(sum(v * v for v in values))


def clip_coefficient(total: float, max_norm: float,
                     eps: float = 1e-6) -> float:
    """The shared scale factor global clipping applies."""
    if not _is_number(total) or total < 0:
        raise ValueError("total must be a finite number >= 0")
    if not _is_number(max_norm) or max_norm <= 0:
        raise ValueError("max_norm must be a finite number > 0")
    if not _is_number(eps) or eps < 0:
        raise ValueError("eps must be a finite number >= 0")
    return min(1.0, max_norm / (total + eps))


def post_clip_norm(total: float, max_norm: float,
                   eps: float = 1e-6) -> float:
    """The total norm after the coefficient is applied."""
    return total * clip_coefficient(total, max_norm, eps)


def scaled_group_norms(group_norms: dict,
                       coefficient: float) -> dict:
    """Every group norm under one shared scale factor."""
    if not _is_number(coefficient) or coefficient < 0:
        raise ValueError(
            "coefficient must be a finite number >= 0")
    return {name: value * coefficient
            for name, value in group_norms.items()}


@dataclass(frozen=True)
class GradClipPolicy:
    """The declared gradient clipping gate.

    ``max_norm`` is the cap on the total norm and
    ``norm_type`` the p the total is computed with, 1,
    2, or infinity. ``eps`` is the stabiliser in the
    coefficient denominator. ``expected_groups``, when
    declared, is the exact set of parameter groups every
    step must record, so a group dropped from the norm
    computation is named instead of silently unclipped.
    ``max_groups`` caps the recorded group count and
    ``max_steps_per_run`` caps one run.
    ``require_claimed_total_norm``,
    ``require_claimed_coefficient``,
    ``require_claimed_post_norm``, and
    ``require_per_group_post`` require those claims on
    every non skipped step. ``allow_nonfinite_skip``
    permits a step with a non-finite group norm to be
    recorded as skipped; without it such a step is
    refused outright. ``allow_max_norm_override`` and
    ``allow_norm_type_override`` permit a record to
    carry its own cap or p, and ``pin_settings`` then
    holds the first step's values for the whole run.
    ``max_clip_rate``, when declared, caps the share of
    clipped steps checked at finish. ``claim_tolerance``
    is the absolute tolerance for recomputed claims.
    """

    max_norm: float = 1.0
    norm_type: float = 2.0
    eps: float = 1e-6
    expected_groups: tuple = ()
    max_groups: Optional[int] = None
    max_steps_per_run: Optional[int] = None
    require_claimed_total_norm: bool = False
    require_claimed_coefficient: bool = False
    require_claimed_post_norm: bool = False
    require_per_group_post: bool = False
    allow_nonfinite_skip: bool = True
    allow_max_norm_override: bool = False
    allow_norm_type_override: bool = False
    pin_settings: bool = True
    max_clip_rate: Optional[float] = None
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_number(self.max_norm) or self.max_norm <= 0:
            raise ValueError("max_norm must be a number > 0")
        p = _norm_type_value(self.norm_type)
        if p is None:
            raise ValueError("norm_type must be 1, 2, or inf")
        object.__setattr__(self, "norm_type", p)
        if not _is_number(self.eps) or self.eps < 0:
            raise ValueError("eps must be a number >= 0")
        groups = tuple(self.expected_groups)
        for name in groups:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    "expected_groups must be non empty strings")
        if len(set(groups)) != len(groups):
            raise ValueError("expected_groups must not repeat")
        object.__setattr__(self, "expected_groups",
                           tuple(sorted(groups)))
        for name in ("max_groups", "max_steps_per_run"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None" % name)
        if self.max_groups is not None and groups and \
                self.max_groups < len(groups):
            raise ValueError(
                "max_groups is below the expected group count")
        for name in ("require_claimed_total_norm",
                     "require_claimed_coefficient",
                     "require_claimed_post_norm",
                     "require_per_group_post",
                     "allow_nonfinite_skip",
                     "allow_max_norm_override",
                     "allow_norm_type_override",
                     "pin_settings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError("%s must be a bool" % name)
        if self.max_clip_rate is not None and (
                not _is_number(self.max_clip_rate)
                or not 0 <= self.max_clip_rate <= 1):
            raise ValueError(
                "max_clip_rate must be a number in [0, 1] "
                "or None")
        if not _is_number(self.claim_tolerance) or \
                self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "max_norm": self.max_norm,
            "norm_type": ("inf" if math.isinf(self.norm_type)
                          else self.norm_type),
            "eps": self.eps,
            "expected_groups": list(self.expected_groups),
            "max_groups": self.max_groups,
            "max_steps_per_run": self.max_steps_per_run,
            "require_claimed_total_norm":
                self.require_claimed_total_norm,
            "require_claimed_coefficient":
                self.require_claimed_coefficient,
            "require_claimed_post_norm":
                self.require_claimed_post_norm,
            "require_per_group_post":
                self.require_per_group_post,
            "allow_nonfinite_skip": self.allow_nonfinite_skip,
            "allow_max_norm_override":
                self.allow_max_norm_override,
            "allow_norm_type_override":
                self.allow_norm_type_override,
            "pin_settings": self.pin_settings,
            "max_clip_rate": self.max_clip_rate,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "GradClipPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls()._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        contents["expected_groups"] = tuple(
            contents["expected_groups"])
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint({**contents,
                              "expected_groups":
                              list(contents[
                                  "expected_groups"])}):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class GradClipFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    run_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "run_id": self.run_id,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class GradClipDecision:
    """The verdict for one clipping record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    run_id: Optional[str] = None
    step: Optional[int] = None
    total_norm: float = 0.0
    recorded_total_norm: float = 0.0
    coefficient: float = 1.0
    clipped: bool = False
    post_norm: float = 0.0
    skipped: bool = False
    group_count: int = 0
    steps: int = 0
    clipped_steps: int = 0
    skipped_steps: int = 0
    clip_rate: float = 0.0
    finished: bool = False
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed,
                "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict()
                             for f in self.findings],
                "at": self.at,
                "run_id": self.run_id,
                "step": self.step,
                "total_norm": self.total_norm,
                "recorded_total_norm":
                    self.recorded_total_norm,
                "coefficient": self.coefficient,
                "clipped": self.clipped,
                "post_norm": self.post_norm,
                "skipped": self.skipped,
                "group_count": self.group_count,
                "steps": self.steps,
                "clipped_steps": self.clipped_steps,
                "skipped_steps": self.skipped_steps,
                "clip_rate": self.clip_rate,
                "finished": self.finished,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class GradClipReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    steps: int = 0
    finishes: int = 0
    clipped_steps: int = 0
    skipped_steps: int = 0
    runs: int = 0
    live_runs: int = 0
    finished_runs: int = 0

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings
                if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict()
                             for f in self.findings],
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected,
                "steps": self.steps,
                "finishes": self.finishes,
                "clipped_steps": self.clipped_steps,
                "skipped_steps": self.skipped_steps,
                "runs": self.runs,
                "live_runs": self.live_runs,
                "finished_runs": self.finished_runs}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "steps: %d, finishes: %d, clipped steps: %d, "
            "skipped steps: %d, runs: %d, live runs: %d, "
            "finished runs: %d"
            % (self.steps, self.finishes,
               self.clipped_steps, self.skipped_steps,
               self.runs, self.live_runs,
               self.finished_runs),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _empty_state() -> dict:
    return {"runs": {}}


def _nonfinite_value(value: Any) -> Optional[str]:
    """Name a non-finite marker, or None if finite shaped."""
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    if isinstance(value, str) and value.lower() in (
            "nan", "inf", "-inf", "infinity", "-infinity"):
        return value.lower()
    return None


class GradClipLedger:
    """The live gate for gradient clipping records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds each
    run's next step index, step, clipped, and skipped
    counts, pinned settings, the last accepted total
    norm, and whether it finished.
    """

    def __init__(self, policy: GradClipPolicy):
        if not isinstance(policy, GradClipPolicy):
            raise ValueError(
                "policy must be a GradClipPolicy")
        self.policy = policy
        self._state = _empty_state()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.steps = 0
        self.finishes = 0
        self.clipped_steps = 0
        self.skipped_steps = 0

    def _decision(self, allowed, kind, message, state,
                  run_id=None, **kw):
        run = state["runs"].get(run_id) if run_id else None
        steps = run["steps"] if run else 0
        clipped = run["clipped_steps"] if run else 0
        defaults = {
            "run_id": run_id,
            "steps": steps,
            "clipped_steps": clipped,
            "skipped_steps":
                run["skipped_steps"] if run else 0,
            "clip_rate": (clipped / steps) if steps else 0.0,
            "finished": bool(run and run["finished"]),
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return GradClipDecision(
            allowed=allowed, kind=kind, message=message,
            **defaults)

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    def _run(self, at, evaluate, counter, run_id=None,
             audit=False):
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        if audit:
            state = copy.deepcopy(self._state)
            findings, info = evaluate(state)
            info.pop("message", None)
            allowed = not findings
            return self._decision(
                allowed,
                "ok" if allowed else findings[0].kind,
                "audit: record would be %s"
                % ("accepted" if allowed else "refused"),
                state, run_id=run_id, at=at,
                findings=tuple(findings), **info)
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            finding = GradClipFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, run_id=run_id)
            return self._decision(
                False, finding.kind, finding.message,
                self._state, run_id=run_id, at=at,
                findings=(finding,))
        self._last_step = at
        state = copy.deepcopy(self._state)
        findings, info = evaluate(state)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._state,
                run_id=run_id, at=at,
                findings=tuple(findings), **info)
        self._state = state
        self.accepted += 1
        setattr(self, counter, getattr(self, counter) + 1)
        if info.get("clipped"):
            self.clipped_steps += 1
        if info.get("skipped"):
            self.skipped_steps += 1
        return self._decision(
            True, "ok", info.pop("message", "accepted"),
            self._state, run_id=run_id, at=at, **info)

    def _evaluate_step(self, state, at, run_id, step,
                       group_norms, extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(GradClipFinding(
                kind, message, step_index=at,
                run_id=run_id if isinstance(run_id, str)
                else None))

        info = {"step": step if _is_int(step) else None}
        if not isinstance(run_id, str) or not run_id:
            add("invalid_run_id",
                "run_id must be a non empty string")
            return findings, info
        if not _is_int(step) or step < 0:
            add("invalid_step",
                "step must be an integer >= 0")
            return findings, info
        run = state["runs"].get(run_id)
        if run is None:
            run = {"next_step": 0, "steps": 0,
                   "clipped_steps": 0, "skipped_steps": 0,
                   "finished": False, "pinned": None,
                   "last_total_norm": None}
            state["runs"][run_id] = run
        if run["finished"]:
            add("run_finished",
                "run %s already finished; step %d cannot "
                "follow" % (run_id, step))
        elif step != run["next_step"]:
            add("step_gap",
                "run %s expects step %d, got %d; steps "
                "run consecutively from zero"
                % (run_id, run["next_step"], step))
        if policy.max_steps_per_run is not None and \
                run["steps"] >= policy.max_steps_per_run:
            add("step_capacity_exceeded",
                "run %s already recorded %d steps, the "
                "declared cap" % (run_id, run["steps"]))

        # Settings: policy values, with declared overrides.
        max_norm = policy.max_norm
        if extra.get("max_norm") is not None:
            claimed_cap = extra["max_norm"]
            if not _is_number(claimed_cap) \
                    or claimed_cap <= 0:
                add("invalid_max_norm",
                    "max_norm must be a number > 0")
            elif not policy.allow_max_norm_override and \
                    not self._close(claimed_cap, max_norm):
                add("max_norm_mismatch",
                    "record carries max_norm %s but the "
                    "policy declares %s and overrides are "
                    "not allowed"
                    % (claimed_cap, max_norm))
            else:
                max_norm = float(claimed_cap)
        norm_type = policy.norm_type
        if extra.get("norm_type") is not None:
            claimed_p = _norm_type_value(extra["norm_type"])
            if claimed_p is None:
                add("invalid_norm_type",
                    "norm_type must be 1, 2, or inf")
            elif not policy.allow_norm_type_override and \
                    claimed_p != norm_type:
                add("norm_type_mismatch",
                    "record carries norm_type %s but the "
                    "policy declares %s and overrides are "
                    "not allowed"
                    % (extra["norm_type"], norm_type))
            else:
                norm_type = claimed_p
        settings = (max_norm, norm_type)
        if policy.pin_settings:
            if run["pinned"] is None:
                run["pinned"] = settings
            elif run["pinned"] != settings:
                add("settings_changed",
                    "run %s pinned max_norm %s and "
                    "norm_type %s on its first step; this "
                    "step carries %s and %s"
                    % (run_id, run["pinned"][0],
                       run["pinned"][1], max_norm,
                       norm_type))

        loss_scale = extra.get("loss_scale", 1.0)
        if loss_scale is None:
            loss_scale = 1.0
        if not _is_number(loss_scale) or loss_scale <= 0:
            add("invalid_loss_scale",
                "loss_scale must be a number > 0")
            loss_scale = 1.0
        loss_scale = float(loss_scale)

        # Group norms as recorded, before unscaling.
        recorded = {}
        nonfinite = []
        if not isinstance(group_norms, dict):
            add("invalid_gradclip_record",
                "group_norms must be a mapping from group "
                "name to gradient norm")
            group_norms = {}
        for name, value in group_norms.items():
            if not isinstance(name, str) or not name:
                add("invalid_group_name",
                    "group names must be non empty strings, "
                    "got %r" % (name,))
                continue
            marker = _nonfinite_value(value)
            if marker is not None:
                nonfinite.append(name)
                continue
            if not _is_number(value):
                add("invalid_gradclip_record",
                    "group %s norm must be a finite number "
                    "or a non-finite marker" % name)
                continue
            if value < 0:
                add("negative_group_norm",
                    "group %s norm is %s; a norm cannot "
                    "be negative" % (name, value))
                continue
            recorded[name] = float(value)
        named = set(recorded) | set(nonfinite)
        if not named:
            add("empty_groups",
                "step records no parameter groups; there "
                "is nothing to clip")
        if policy.max_groups is not None and \
                len(named) > policy.max_groups:
            add("group_capacity_exceeded",
                "step records %d groups, past the "
                "declared cap of %d"
                % (len(named), policy.max_groups))
        if policy.expected_groups:
            expected = set(policy.expected_groups)
            for name in sorted(expected - named):
                add("missing_group",
                    "group %s is declared but missing "
                    "from the step; an unrecorded group "
                    "is never clipped" % name)
            for name in sorted(named - expected):
                add("unexpected_group",
                    "group %s is recorded but not in the "
                    "declared group set" % name)

        skipped = extra.get("skipped", False)
        if not isinstance(skipped, bool):
            add("invalid_gradclip_record",
                "skipped must be a bool")
            skipped = False
        info["group_count"] = len(named)
        info["skipped"] = bool(skipped and nonfinite)

        if nonfinite:
            if not policy.allow_nonfinite_skip:
                add("nonfinite_gradient",
                    "group(s) %s have non-finite gradient "
                    "norms and the policy does not allow "
                    "skipping the step"
                    % ", ".join(sorted(nonfinite)))
            elif not skipped:
                add("nonfinite_not_skipped",
                    "group(s) %s have non-finite gradient "
                    "norms but the step is not recorded "
                    "as skipped; clipping a non-finite "
                    "gradient writes it into the weights"
                    % ", ".join(sorted(nonfinite)))
            else:
                for claim in ("claimed_total_norm",
                              "claimed_coefficient",
                              "claimed_post_norm",
                              "claimed_clipped",
                              "claimed_group_post_norms"):
                    if extra.get(claim) is not None:
                        add("claims_on_skipped_step",
                            "skipped step carries %s; a "
                            "step that did not run has no "
                            "clip outcome to claim" % claim)
                        break
            if not findings:
                run["next_step"] = step + 1
                run["steps"] += 1
                run["skipped_steps"] += 1
                info["message"] = (
                    "step %d skipped on a non-finite "
                    "gradient" % step)
            return findings, info
        if skipped:
            add("skipped_without_nonfinite",
                "step is recorded as skipped but every "
                "group norm is finite; a healthy step "
                "dropped without a reason is a lost "
                "update")
            return findings, info

        # Unscale, then the declared arithmetic.
        unscaled = {name: value / loss_scale
                    for name, value in recorded.items()}
        total = total_norm(unscaled, norm_type)
        recorded_total = total_norm(recorded, norm_type)
        coefficient = clip_coefficient(
            total, max_norm, policy.eps)
        clipped = coefficient < 1.0
        post = total * coefficient
        info.update({"total_norm": total,
                     "recorded_total_norm": recorded_total,
                     "coefficient": coefficient,
                     "clipped": clipped,
                     "post_norm": post})

        claimed_total = extra.get("claimed_total_norm")
        if claimed_total is None:
            if policy.require_claimed_total_norm:
                add("missing_claimed_total_norm",
                    "policy requires a claimed total norm "
                    "on every step")
        elif not self._close(claimed_total, total):
            if loss_scale != 1.0 and self._close(
                    claimed_total, recorded_total):
                add("scaled_total_norm_claimed",
                    "claimed total norm %s is the loss "
                    "scaled total; unscaled by the loss "
                    "scale %s the total is %s, and "
                    "clipping the scaled value divides "
                    "the effective cap by the scale"
                    % (claimed_total, loss_scale, total))
            elif run["last_total_norm"] is not None and \
                    self._close(claimed_total,
                                run["last_total_norm"]):
                add("stale_total_norm_claimed",
                    "claimed total norm %s matches the "
                    "previous step's total, not this "
                    "step's %s; the coefficient was "
                    "computed from a stale gradient"
                    % (claimed_total, total))
            else:
                add("claimed_total_norm_mismatch",
                    "claimed total norm %s does not "
                    "recompute from the group norms; the "
                    "declared p-norm is %s"
                    % (claimed_total, total))

        claimed_clipped = extra.get("claimed_clipped")
        if claimed_clipped is not None:
            if not isinstance(claimed_clipped, bool):
                add("invalid_gradclip_record",
                    "claimed_clipped must be a bool")
            elif claimed_clipped and not clipped:
                add("clip_applied_when_not_needed",
                    "step claims it clipped but the total "
                    "norm %s is within max_norm %s; "
                    "shrinking a healthy step changes "
                    "the effective learning rate"
                    % (total, max_norm))
            elif not claimed_clipped and clipped:
                add("clip_not_applied",
                    "step claims it did not clip but the "
                    "total norm %s exceeds max_norm %s"
                    % (total, max_norm))

        claimed_coef = extra.get("claimed_coefficient")
        if claimed_coef is None:
            if policy.require_claimed_coefficient:
                add("missing_claimed_coefficient",
                    "policy requires a claimed clip "
                    "coefficient on every step")
        elif not _is_number(claimed_coef):
            add("invalid_gradclip_record",
                "claimed_coefficient must be a finite "
                "number")
        elif claimed_coef > 1.0 and not self._close(
                claimed_coef, 1.0):
            add("coefficient_above_one",
                "claimed coefficient %s is above one; "
                "clipping only shrinks, it never "
                "amplifies" % claimed_coef)
        elif not self._close(claimed_coef, coefficient):
            if clipped and self._close(claimed_coef, 1.0):
                add("clip_not_applied",
                    "claimed coefficient is one but the "
                    "total norm %s exceeds max_norm %s; "
                    "the coefficient should be %s"
                    % (total, max_norm, coefficient))
            elif not clipped and claimed_coef < 1.0:
                add("clip_applied_when_not_needed",
                    "claimed coefficient %s shrinks a "
                    "step whose total norm %s is within "
                    "max_norm %s"
                    % (claimed_coef, total, max_norm))
            else:
                add("claimed_coefficient_mismatch",
                    "claimed coefficient %s does not "
                    "recompute; max_norm over total plus "
                    "eps is %s"
                    % (claimed_coef, coefficient))

        claimed_post = extra.get("claimed_post_norm")
        if claimed_post is None:
            if policy.require_claimed_post_norm:
                add("missing_claimed_post_norm",
                    "policy requires a claimed post clip "
                    "norm on every step")
        elif not _is_number(claimed_post) \
                or claimed_post < 0:
            add("invalid_gradclip_record",
                "claimed_post_norm must be a finite "
                "number >= 0")
        elif claimed_post > max_norm and not self._close(
                claimed_post, max_norm):
            add("post_norm_above_max",
                "claimed post clip norm %s is still "
                "above max_norm %s; the step that ran "
                "was not clipped to the cap"
                % (claimed_post, max_norm))
        elif not self._close(claimed_post, post):
            add("claimed_post_norm_mismatch",
                "claimed post clip norm %s does not "
                "recompute; total times coefficient "
                "is %s" % (claimed_post, post))

        claimed_groups = extra.get(
            "claimed_group_post_norms")
        if claimed_groups is None:
            if policy.require_per_group_post:
                add("missing_per_group_post",
                    "policy requires claimed per group "
                    "post clip norms on every step")
        elif not isinstance(claimed_groups, dict):
            add("invalid_gradclip_record",
                "claimed_group_post_norms must be a "
                "mapping from group name to norm")
        else:
            for name in sorted(set(unscaled)
                               - set(claimed_groups)):
                add("group_post_missing",
                    "no claimed post clip norm for group "
                    "%s" % name)
            for name in sorted(set(claimed_groups)
                               - set(unscaled)):
                add("group_post_unexpected",
                    "claimed post clip norm names group "
                    "%s, which the step does not record"
                    % name)
            ratios = {}
            bad_value = False
            for name, value in claimed_groups.items():
                if name not in unscaled:
                    continue
                if not _is_number(value) or value < 0:
                    add("invalid_gradclip_record",
                        "claimed post clip norm for group "
                        "%s must be a finite number >= 0"
                        % name)
                    bad_value = True
                    continue
                if unscaled[name] > 0:
                    ratios[name] = value / unscaled[name]
                elif not self._close(value, 0.0):
                    add("claimed_group_post_mismatch",
                        "group %s had a zero gradient "
                        "norm but claims a post clip "
                        "norm of %s" % (name, value))
            if ratios and not bad_value:
                spread = max(ratios.values()) \
                    - min(ratios.values())
                if spread > max(
                        policy.claim_tolerance,
                        policy.claim_tolerance
                        * max(ratios.values())):
                    add("nonuniform_group_scaling",
                        "per group scale factors run "
                        "from %s to %s; global clipping "
                        "applies one shared coefficient "
                        "and preserves direction, so "
                        "uneven factors mean groups were "
                        "clipped on their own"
                        % (min(ratios.values()),
                           max(ratios.values())))
                else:
                    for name, ratio in ratios.items():
                        if not self._close(ratio,
                                           coefficient):
                            add(
                                "claimed_group_post_"
                                "mismatch",
                                "group %s post clip norm "
                                "implies a scale factor "
                                "of %s, not the shared "
                                "coefficient %s"
                                % (name, ratio,
                                   coefficient))
                            break

        if not findings:
            run["next_step"] = step + 1
            run["steps"] += 1
            if clipped:
                run["clipped_steps"] += 1
            run["last_total_norm"] = total
            info["message"] = (
                "step %d accepted: total norm %.6g, "
                "coefficient %.6g, post norm %.6g"
                % (step, total, coefficient, post))
        return findings, info

    def verify_step(self, at, run_id, step, group_norms,
                    **extra):
        """Check one clipping step and advance the run."""
        return self._run(
            at,
            lambda state: self._evaluate_step(
                state, at, run_id, step, group_norms,
                extra),
            "steps", run_id=run_id)

    def audit_step(self, at, run_id, step, group_norms,
                   **extra):
        """Check one clipping step without mutating."""
        return self._run(
            at,
            lambda state: self._evaluate_step(
                state, at, run_id, step, group_norms,
                extra),
            "steps", run_id=run_id, audit=True)

    def _evaluate_finish(self, state, at, run_id, extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(GradClipFinding(
                kind, message, step_index=at,
                run_id=run_id if isinstance(run_id, str)
                else None))

        info = {}
        if not isinstance(run_id, str) or not run_id:
            add("invalid_run_id",
                "run_id must be a non empty string")
            return findings, info
        run = state["runs"].get(run_id)
        if run is None:
            add("unknown_run",
                "run %s has no recorded steps" % run_id)
            return findings, info
        if run["finished"]:
            add("run_finished",
                "run %s already finished" % run_id)
        claims = (("claimed_steps", run["steps"],
                   "claimed_steps_mismatch"),
                  ("claimed_clipped_steps",
                   run["clipped_steps"],
                   "claimed_clipped_steps_mismatch"),
                  ("claimed_skipped_steps",
                   run["skipped_steps"],
                   "claimed_skipped_steps_mismatch"))
        for name, actual, kind in claims:
            claimed = extra.get(name)
            if claimed is None:
                continue
            if not _is_int(claimed) or claimed < 0:
                add("invalid_gradclip_record",
                    "%s must be an integer >= 0" % name)
            elif claimed != actual:
                add(kind,
                    "%s is %d but the run recorded %d"
                    % (name, claimed, actual))
        rate = (run["clipped_steps"] / run["steps"]
                if run["steps"] else 0.0)
        claimed_rate = extra.get("claimed_clip_rate")
        if claimed_rate is not None and not self._close(
                claimed_rate, rate):
            add("claimed_clip_rate_mismatch",
                "claimed clip rate %s does not "
                "recompute; %d of %d steps clipped"
                % (claimed_rate, run["clipped_steps"],
                   run["steps"]))
        if policy.max_clip_rate is not None and \
                rate > policy.max_clip_rate and \
                not self._close(rate,
                                policy.max_clip_rate):
            add("clip_rate_exceeded",
                "clip rate %.6g is past the declared "
                "cap of %s; clipping this often usually "
                "means the cap or the learning rate is "
                "wrong, not that every step spiked"
                % (rate, policy.max_clip_rate))
        if not findings:
            run["finished"] = True
            info["message"] = (
                "run %s finished: %d steps, %d "
                "clipped, %d skipped"
                % (run_id, run["steps"],
                   run["clipped_steps"],
                   run["skipped_steps"]))
        return findings, info

    def verify_finish(self, at, run_id, **extra):
        """Check a finish record and close the run."""
        return self._run(
            at,
            lambda state: self._evaluate_finish(
                state, at, run_id, extra),
            "finishes", run_id=run_id)

    def audit_finish(self, at, run_id, **extra):
        """Check a finish record without mutating."""
        return self._run(
            at,
            lambda state: self._evaluate_finish(
                state, at, run_id, extra),
            "finishes", run_id=run_id, audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("gradclip")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_STEP_KEYS = (
    "loss_scale", "max_norm", "norm_type", "skipped",
    "claimed_total_norm", "claimed_coefficient",
    "claimed_post_norm", "claimed_clipped",
    "claimed_group_post_norms",
)

_FINISH_KEYS = (
    "claimed_steps", "claimed_clipped_steps",
    "claimed_skipped_steps", "claimed_clip_rate",
)


def check_gradclip(source: Any,
                   policy: GradClipPolicy) -> GradClipReport:
    """Grade a recorded run against clipping rules."""
    ledger = GradClipLedger(policy)
    findings: list = []
    tools = {"gradclip_step": "step",
             "gradclip_finish": "finish"}
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("step", "finish"):
            continue
        at = args.get("at", args.get("step_index", index))
        try:
            if action == "step":
                meta = {key: args[key] for key in _STEP_KEYS
                        if key in args}
                decision = ledger.verify_step(
                    at, args.get("run_id"), args.get("step"),
                    args.get("group_norms"), **meta)
            else:
                meta = {key: args[key]
                        for key in _FINISH_KEYS
                        if key in args}
                decision = ledger.verify_finish(
                    at, args.get("run_id"), **meta)
        except (ValueError, TypeError) as exc:
            findings.append(GradClipFinding(
                "invalid_gradclip_record",
                "record %d is not a valid clipping "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(GradClipFinding(
                finding.kind, finding.message,
                step_index=index,
                run_id=finding.run_id,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    runs = ledger._state["runs"]
    finished = sum(1 for r in runs.values()
                   if r["finished"])
    return GradClipReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        steps=ledger.steps, finishes=ledger.finishes,
        clipped_steps=ledger.clipped_steps,
        skipped_steps=ledger.skipped_steps,
        runs=len(runs),
        live_runs=len(runs) - finished,
        finished_runs=finished)


def gradclip_contract(policy: GradClipPolicy,
                      name: str = "gradclip-contracts",
                      severity: str = "error"
                      ) -> TrajectoryContract:
    """Package clipping grading as a contract."""
    def predicate(records):
        report = check_gradclip(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("gradclip contract broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


_BASE_GROUPS = {"embed": 3.0, "blocks": 4.0}


def _seed_policy(**overrides):
    return GradClipPolicy(**overrides)


def _record(tool, at, **args):
    args["at"] = at
    return {"tool": tool, "args": args}


def _step(at, step=0, run_id="run", groups=None,
          claims=True, policy=None, **extra):
    """A step record with claims recomputed to match.

    Planted cases override one claim or setting after
    the fact, so the planted break is the only break.
    """
    policy = policy or _seed_policy()
    raw = dict(_BASE_GROUPS if groups is None else groups)
    args = {"run_id": run_id, "step": step,
            "group_norms": raw}
    args.update(extra)
    if claims and not extra.get("skipped"):
        scale = extra.get("loss_scale", 1.0)
        cap = extra.get("max_norm", policy.max_norm)
        p = extra.get("norm_type", policy.norm_type)
        unscaled = {name: value / scale
                    for name, value in raw.items()
                    if _is_number(value)}
        total = total_norm(unscaled, p)
        coefficient = clip_coefficient(
            total, cap, policy.eps)
        args.setdefault("claimed_total_norm", total)
        args.setdefault("claimed_coefficient", coefficient)
        args.setdefault("claimed_post_norm",
                        total * coefficient)
        args.setdefault("claimed_clipped",
                        coefficient < 1.0)
        args.setdefault(
            "claimed_group_post_norms",
            scaled_group_norms(unscaled, coefficient))
    return _record("gradclip_step", at, **args)


def _finish(at, run_id="run", **extra):
    return _record("gradclip_finish", at, run_id=run_id,
                   **extra)


def seeded_gradclip_cases() -> list:
    """Planted clipping breaks and clean near misses."""
    policy = _seed_policy()
    cases = []

    def planted(name, kind, records, pol=policy):
        cases.append({"name": name, "planted": True,
                      "kind": kind, "records": records,
                      "policy": pol})

    def clean(name, records, pol=policy):
        cases.append({"name": name, "planted": False,
                      "kind": None, "records": records,
                      "policy": pol})

    def override(record, **changes):
        record["args"].update(changes)
        return record

    # Clean near misses first.
    clean("clipped-to-cap", [
        _step(0), _finish(1, claimed_steps=1,
                          claimed_clipped_steps=1,
                          claimed_clip_rate=1.0)])
    clean("within-cap-no-clip", [
        _step(0, groups={"embed": 0.3, "blocks": 0.4}),
        _finish(1, claimed_steps=1,
                claimed_clipped_steps=0)])
    clean("exactly-at-cap", [
        _step(0, groups={"embed": 0.6, "blocks": 0.8}),
        _finish(1, claimed_steps=1)])
    clean("zero-gradients", [
        _step(0, groups={"embed": 0.0, "blocks": 0.0}),
        _finish(1, claimed_steps=1)])
    clean("single-group", [
        _step(0, groups={"only": 2.5}),
        _finish(1, claimed_steps=1)])
    clean("loss-scale-unscaled", [
        _step(0, groups={"embed": 24.0, "blocks": 32.0},
              loss_scale=8.0),
        _finish(1, claimed_steps=1)])
    clean("nonfinite-skipped", [
        _step(0, groups={"embed": "inf", "blocks": 4.0},
              claims=False, skipped=True),
        _step(1, step=1),
        _finish(2, claimed_steps=2,
                claimed_skipped_steps=1)])
    p1 = _seed_policy(norm_type=1.0)
    clean("p1-total", [
        _step(0, policy=p1), _finish(1, claimed_steps=1)],
        pol=p1)
    pinf = _seed_policy(norm_type="inf")
    clean("pinf-total", [
        _step(0, policy=pinf),
        _finish(1, claimed_steps=1)], pol=pinf)
    expected = _seed_policy(
        expected_groups=("embed", "blocks"))
    clean("expected-groups-exact", [
        _step(0, policy=expected),
        _finish(1, claimed_steps=1)], pol=expected)
    rate = _seed_policy(max_clip_rate=0.5)
    clean("clip-rate-at-cap", [
        _step(0, policy=rate),
        _step(1, step=1, policy=rate,
              groups={"embed": 0.3, "blocks": 0.4}),
        _finish(2, claimed_steps=2,
                claimed_clip_rate=0.5)], pol=rate)
    required = _seed_policy(
        require_claimed_total_norm=True,
        require_claimed_coefficient=True,
        require_claimed_post_norm=True,
        require_per_group_post=True)
    clean("all-claims-present", [
        _step(0, policy=required),
        _finish(1, claimed_steps=1)], pol=required)

    # Planted breaks, one fault family each.
    planted("total-as-sum", "claimed_total_norm_mismatch",
            [override(_step(0), claimed_total_norm=7.0)])
    planted("total-as-mean", "claimed_total_norm_mismatch",
            [override(_step(0), claimed_total_norm=3.5)])
    planted("total-as-max-group",
            "claimed_total_norm_mismatch",
            [override(_step(0), claimed_total_norm=4.0)])
    planted("scaled-total-claimed",
            "scaled_total_norm_claimed",
            [override(_step(0, groups={"embed": 24.0,
                                       "blocks": 32.0},
                            loss_scale=8.0),
                      claimed_total_norm=40.0)])
    planted("stale-total-claimed",
            "stale_total_norm_claimed",
            [_step(0),
             override(_step(1, step=1,
                            groups={"embed": 6.0,
                                    "blocks": 8.0}),
                      claimed_total_norm=5.0)])
    planted("clip-not-applied-flag", "clip_not_applied",
            [override(_step(0), claimed_clipped=False)])
    planted("clip-not-applied-coefficient",
            "clip_not_applied",
            [override(_step(0), claimed_coefficient=1.0)])
    small = {"embed": 0.3, "blocks": 0.4}
    planted("clip-when-not-needed-flag",
            "clip_applied_when_not_needed",
            [override(_step(0, groups=small),
                      claimed_clipped=True)])
    planted("clip-when-not-needed-coefficient",
            "clip_applied_when_not_needed",
            [override(_step(0, groups=small),
                      claimed_coefficient=0.5)])
    planted("coefficient-wrong",
            "claimed_coefficient_mismatch",
            [override(_step(0), claimed_coefficient=0.1)])
    planted("coefficient-above-one",
            "coefficient_above_one",
            [override(_step(0), claimed_coefficient=1.5)])
    planted("post-above-max", "post_norm_above_max",
            [override(_step(0), claimed_post_norm=2.0)])
    planted("post-mismatch", "claimed_post_norm_mismatch",
            [override(_step(0), claimed_post_norm=0.5)])
    planted("per-group-clipping",
            "nonuniform_group_scaling",
            [override(_step(0),
                      claimed_group_post_norms={
                          "embed": 1.0, "blocks": 1.0})])
    planted("group-post-uniform-wrong-scale",
            "claimed_group_post_mismatch",
            [override(_step(0),
                      claimed_group_post_norms={
                          "embed": 0.3, "blocks": 0.4})])
    planted("group-post-missing", "group_post_missing",
            [override(_step(0),
                      claimed_group_post_norms={
                          "embed": 0.6})])
    planted("group-post-unexpected",
            "group_post_unexpected",
            [override(_step(0),
                      claimed_group_post_norms={
                          "embed": 0.6, "blocks": 0.8,
                          "head": 0.1})])
    planted("missing-group", "missing_group",
            [_step(0, groups={"embed": 3.0},
                   policy=expected)], pol=expected)
    planted("unexpected-group", "unexpected_group",
            [_step(0, groups={"embed": 3.0, "blocks": 4.0,
                              "head": 1.0},
                   policy=expected)], pol=expected)
    planted("nonfinite-not-skipped",
            "nonfinite_not_skipped",
            [_step(0, groups={"embed": float("nan"),
                              "blocks": 4.0},
                   claims=False)])
    planted("nonfinite-skip-not-allowed",
            "nonfinite_gradient",
            [_step(0, groups={"embed": "inf",
                              "blocks": 4.0},
                   claims=False, skipped=True)],
            pol=_seed_policy(allow_nonfinite_skip=False))
    planted("skipped-without-nonfinite",
            "skipped_without_nonfinite",
            [_step(0, claims=False, skipped=True)])
    planted("claims-on-skipped-step",
            "claims_on_skipped_step",
            [_step(0, groups={"embed": "inf",
                              "blocks": 4.0},
                   claims=False, skipped=True,
                   claimed_coefficient=0.2)])
    planted("step-gap", "step_gap",
            [_step(0), _step(1, step=2)])
    planted("step-after-finish", "run_finished",
            [_step(0), _finish(1), _step(2, step=1)])
    planted("finish-steps-mismatch",
            "claimed_steps_mismatch",
            [_step(0), _finish(1, claimed_steps=2)])
    planted("finish-clipped-mismatch",
            "claimed_clipped_steps_mismatch",
            [_step(0),
             _finish(1, claimed_clipped_steps=0)])
    planted("finish-skipped-mismatch",
            "claimed_skipped_steps_mismatch",
            [_step(0),
             _finish(1, claimed_skipped_steps=1)])
    planted("finish-clip-rate-mismatch",
            "claimed_clip_rate_mismatch",
            [_step(0), _finish(1, claimed_clip_rate=0.5)])
    planted("clip-rate-over-cap", "clip_rate_exceeded",
            [_step(0, policy=rate),
             _finish(1, claimed_steps=1)], pol=rate)
    planted("max-norm-override", "max_norm_mismatch",
            [_step(0, max_norm=5.0)])
    planted("norm-type-override", "norm_type_mismatch",
            [_step(0, norm_type=1.0)])
    planted("negative-group-norm", "negative_group_norm",
            [_step(0, groups={"embed": -3.0,
                              "blocks": 4.0},
                   claims=False)])
    planted("empty-groups", "empty_groups",
            [_step(0, groups={}, claims=False)])
    planted("invalid-loss-scale", "invalid_loss_scale",
            [_step(0, claims=False, loss_scale=0.0)])
    planted("unknown-run-finish", "unknown_run",
            [_finish(0, run_id="ghost")])
    planted("missing-required-total",
            "missing_claimed_total_norm",
            [_step(0, claims=False, policy=required)],
            pol=required)
    planted("missing-required-coefficient",
            "missing_claimed_coefficient",
            [override(_step(0, policy=required),
                      claimed_coefficient=None)],
            pol=required)
    planted("missing-required-post",
            "missing_claimed_post_norm",
            [override(_step(0, policy=required),
                      claimed_post_norm=None)],
            pol=required)
    planted("missing-required-group-post",
            "missing_per_group_post",
            [override(_step(0, policy=required),
                      claimed_group_post_norms=None)],
            pol=required)
    over = _seed_policy(max_groups=1)
    planted("group-capacity", "group_capacity_exceeded",
            [_step(0, policy=over)], pol=over)
    capped = _seed_policy(max_steps_per_run=1)
    planted("step-capacity", "step_capacity_exceeded",
            [_step(0, policy=capped),
             _step(1, step=1, policy=capped)], pol=capped)
    return cases


def evaluate_gradclip(cases: Optional[list] = None) -> dict:
    cases = seeded_gradclip_cases() if cases is None \
        else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_gradclip(entry["records"],
                                entry["policy"])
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
            "false_positives": false_positives,
            "clean": clean}
