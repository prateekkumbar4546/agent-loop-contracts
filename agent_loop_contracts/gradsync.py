"""Data-parallel gradient synchronisation contracts.

Data-parallel training replicates the weights on every rank,
computes a gradient on each rank's shard, and synchronises
the gradients before the optimiser step. The failures are
quiet because every rank still produces a plausible gradient.
One rank is missing from the all-reduce, so the update is
computed from a subset of the batch while the logs claim the
full batch. A rank contributes a gradient computed at an old
weight version, so the update mixes gradients from different
models. Shards are uneven and each rank averages over its own
shard before a mean all-reduce, so a sample on a small shard
counts more than a sample on a large shard, and the loss the
run reports is not the loss it optimised. Ranks disagree on
the dynamic loss scale, so their scaled gradients are not in
the same units. After the sync the replicas hold different
checksums, so the next step starts from different weights on
different ranks and no later check can see where they split.

``GradientSyncPolicy`` declares the synchronisation shape:
how many ranks, how stale a contributed gradient may be in
weight versions, how wide the version spread inside one
step may be, the weighting the synchronised gradient must
realise (``sample_weighted``, so every sample counts alike,
``equal``, so every participating rank counts alike, or
``sum``, so local mean gradients are summed), whether a
partial all-reduce may stand and with how many participants
at minimum, whether post-sync replica checksums and dynamic
loss scales must agree, an optional bound on the recorded
gradient norm, and an optional bound on shard size
imbalance. Weighting is checked as arithmetic, not as a
named mode: a rank whose local mean gradient is multiplied
by ``scale`` before a reduction that divides by ``divisor``
has effective weight ``scale / divisor``, and that must
equal the declared target weight for the rank, so the same
update written with a mean all-reduce and corrected scales,
or with a sum all-reduce and fractional scales, both pass,
and an uncorrected uneven shard fails under either spelling.

``GradientSyncLedger`` is the live gate. ``begin_step``
opens an optimiser step, ``contribute`` records one rank's
gradient with the weight version it was computed at, its
shard size, its pre-sync scale, and optionally its gradient
norm, loss scale, and local checksum, and ``seal_step``
freezes the step only after checking that the participant
set is complete or a declared partial set at or above the
minimum, that claimed participants, missing ranks, and total
samples match the recorded contributions exactly, that every
gradient is inside the staleness bound and the version
spread bound against the weight version this update applies
to, that effective weights match the declared weighting,
that loss scales and post-sync checksums agree where the
policy requires it, and that the claimed new weight version
is exactly one past the version the update applied to.
Steps seal in the order they began, a sealed step cannot be
replayed, and a refused seal mutates nothing, so the step
stays open to be corrected.

``check_gradient_sync`` grades a recorded run, trace, or
record list after the fact. Records name
``begin_grad_step``, ``contribute_gradient``, or
``seal_grad_step``, or carry an ``action`` of begin_step,
contribute, or seal in ``args``, nested under
``args["gradsync"]`` or flat. Findings name the failure, and
``gradient_sync_contract`` packages the grading as a
trajectory contract.

Honest limits. Ranks, weight versions, shard sizes, scales,
norms, loss scales, and checksums are trusted as recorded;
this checks the arithmetic and bookkeeping around them, not
whether a gradient points the right way, whether a checksum
really hashes the weights, or whether a shard really held
the samples claimed. Two ranks can agree on a checksum and
both be wrong. The norm of the synchronised gradient cannot
be derived from per-rank norms, so only a declared per-rank
bound is checked, never a claimed global norm. A step with
no checksum policy passes with no checksums recorded, and
differing loss scales pass when agreement is not declared;
the policy is the declaration, and what it does not declare
is not judged. Staleness counts weight versions, not wall
time, and one record is one rank in one step, so bucketed
or overlapped communication inside a step is invisible here.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

ACTIONS = ("begin_step", "contribute", "seal")

_TOOL_ACTIONS = {
    "begin_grad_step": "begin_step",
    "contribute_gradient": "contribute",
    "seal_grad_step": "seal",
}

WEIGHTINGS = ("sample_weighted", "equal", "sum")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) \
        and math.isfinite(value)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fingerprint(contents: dict) -> str:
    material = repr(_canonical(contents))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class GradientSyncPolicy:
    """The declared synchronisation shape for one run.

    ``world_size`` ranks each contribute at most once per
    step. A contribution computed at weight version ``v``
    may join the update that applies to version ``base``
    only when ``0 <= base - v <= max_staleness``, and the
    versions inside one step may span at most
    ``max_version_spread`` (defaulting to ``max_staleness``).
    ``weighting`` is the target effective weight per rank:
    ``sample_weighted`` gives a rank ``samples / total``
    over participating ranks, ``equal`` gives
    ``1 / participants``, and ``sum`` gives ``1``, the sum
    of local mean gradients. A partial all-reduce stands
    only when ``allow_partial`` is set, at least
    ``min_participants`` ranks contributed (defaulting to
    the full world, or a majority when partial steps are
    allowed), and the missing ranks are exactly the ranks
    that did not contribute.
    """

    world_size: int
    max_staleness: int = 0
    max_version_spread: Optional[int] = None
    weighting: str = "sample_weighted"
    allow_partial: bool = False
    min_participants: Optional[int] = None
    require_checksum_agreement: bool = False
    require_loss_scale_agreement: bool = False
    max_grad_norm: Optional[float] = None
    max_sample_imbalance: Optional[float] = None
    scale_tolerance: float = 1e-9
    initial_weight_version: int = 0

    def __post_init__(self):
        if not _is_int(self.world_size) or self.world_size < 2:
            raise ValueError(
                "world_size must be an integer >= 2; one "
                "rank has nothing to synchronise with")
        if not _is_int(self.max_staleness) \
                or self.max_staleness < 0:
            raise ValueError(
                "max_staleness must be an integer >= 0")
        if self.max_version_spread is None:
            object.__setattr__(
                self, "max_version_spread", self.max_staleness)
        if not _is_int(self.max_version_spread) \
                or self.max_version_spread < 0:
            raise ValueError(
                "max_version_spread must be an integer >= 0")
        if self.weighting not in WEIGHTINGS:
            raise ValueError(
                "weighting must be one of %s"
                % ", ".join(WEIGHTINGS))
        for label in ("allow_partial",
                      "require_checksum_agreement",
                      "require_loss_scale_agreement"):
            if not isinstance(getattr(self, label), bool):
                raise ValueError("%s must be a bool" % label)
        if self.min_participants is None:
            object.__setattr__(
                self, "min_participants",
                self.world_size // 2 + 1 if self.allow_partial
                else self.world_size)
        if not _is_int(self.min_participants) \
                or not 1 <= self.min_participants \
                <= self.world_size:
            raise ValueError(
                "min_participants must be an integer in "
                "[1, world_size]")
        if not self.allow_partial \
                and self.min_participants != self.world_size:
            raise ValueError(
                "min_participants below world_size needs "
                "allow_partial; otherwise every rank must "
                "contribute")
        if self.max_grad_norm is not None and (
                not _is_number(self.max_grad_norm)
                or self.max_grad_norm <= 0):
            raise ValueError(
                "max_grad_norm must be a number > 0 or None")
        if self.max_sample_imbalance is not None and (
                not _is_number(self.max_sample_imbalance)
                or self.max_sample_imbalance < 1):
            raise ValueError(
                "max_sample_imbalance must be a number >= 1 "
                "or None; the largest shard is never below "
                "the smallest")
        if not _is_number(self.scale_tolerance) \
                or self.scale_tolerance < 0:
            raise ValueError(
                "scale_tolerance must be a number >= 0")
        if not _is_int(self.initial_weight_version) \
                or self.initial_weight_version < 0:
            raise ValueError(
                "initial_weight_version must be an integer "
                ">= 0")

    def expected_weight(self, sample_count: int,
                        total_samples: int,
                        participants: int) -> float:
        """Target effective weight for one rank."""
        if self.weighting == "sample_weighted":
            return sample_count / total_samples
        if self.weighting == "equal":
            return 1.0 / participants
        return 1.0

    def _contents(self) -> dict:
        return {
            "world_size": self.world_size,
            "max_staleness": self.max_staleness,
            "max_version_spread": self.max_version_spread,
            "weighting": self.weighting,
            "allow_partial": self.allow_partial,
            "min_participants": self.min_participants,
            "require_checksum_agreement":
                self.require_checksum_agreement,
            "require_loss_scale_agreement":
                self.require_loss_scale_agreement,
            "max_grad_norm": self.max_grad_norm,
            "max_sample_imbalance": self.max_sample_imbalance,
            "scale_tolerance": self.scale_tolerance,
            "initial_weight_version":
                self.initial_weight_version,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "GradientSyncPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(world_size=2)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "world_size" not in data:
            raise ValueError("policy needs world_size")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        return cls(**contents)


@dataclass(frozen=True)
class GradientContribution:
    """One rank's gradient in one step, as the ledger holds it."""

    rank: int
    weight_version: int
    sample_count: int
    scale: float = 1.0
    grad_norm: Optional[float] = None
    loss_scale: Optional[float] = None
    checksum: Optional[str] = None

    def to_dict(self) -> dict:
        return {"rank": self.rank,
                "weight_version": self.weight_version,
                "sample_count": self.sample_count,
                "scale": self.scale,
                "grad_norm": self.grad_norm,
                "loss_scale": self.loss_scale,
                "checksum": self.checksum}


@dataclass(frozen=True)
class GradientSyncStep:
    """One synchronisation step, as currently held."""

    step_id: int
    sealed: bool
    contributions: tuple
    participants: tuple
    missing: tuple
    total_samples: int
    weight_versions: tuple
    new_weight_version: Optional[int]

    def to_dict(self) -> dict:
        return {"step_id": self.step_id, "sealed": self.sealed,
                "contributions": [c.to_dict()
                                  for c in self.contributions],
                "participants": list(self.participants),
                "missing": list(self.missing),
                "total_samples": self.total_samples,
                "weight_versions": list(self.weight_versions),
                "new_weight_version": self.new_weight_version}


@dataclass
class _Step:
    step_id: int
    contributions: dict = field(default_factory=dict)
    sealed: bool = False
    new_weight_version: Optional[int] = None

    @property
    def participants(self) -> tuple:
        return tuple(sorted(self.contributions))

    @property
    def total_samples(self) -> int:
        return sum(c.sample_count
                   for c in self.contributions.values())


@dataclass(frozen=True)
class GradientSyncFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    step_id: Optional[int] = None
    rank: Optional[int] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "step_id": self.step_id, "rank": self.rank,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class GradientSyncDecision:
    """The verdict for one synchronisation action.

    ``participants`` and ``missing`` describe the step so
    far, ``total_samples`` is the shard total recorded, and
    ``effective_weight`` against ``expected_weight`` shows
    the weighting arithmetic for the acted-on rank where it
    applies, so a refusal still reports exactly what was
    counted.
    """

    allowed: bool
    kind: str
    message: str
    step_id: Optional[int] = None
    rank: Optional[int] = None
    participants: tuple = ()
    missing: tuple = ()
    total_samples: int = 0
    current_weight_version: int = 0
    steps_sealed: int = 0
    effective_weight: Optional[float] = None
    expected_weight: Optional[float] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "step_id": self.step_id, "rank": self.rank,
                "participants": list(self.participants),
                "missing": list(self.missing),
                "total_samples": self.total_samples,
                "current_weight_version":
                    self.current_weight_version,
                "steps_sealed": self.steps_sealed,
                "effective_weight": self.effective_weight,
                "expected_weight": self.expected_weight}


@dataclass
class GradientSyncReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    steps_begun: int = 0
    steps_sealed: int = 0
    contributions_recorded: int = 0
    total_samples: int = 0
    partial_steps: int = 0
    current_weight_version: int = 0
    max_staleness_observed: Optional[int] = None
    unsealed_steps: tuple = ()

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "actions_checked": self.actions_checked,
                "steps_begun": self.steps_begun,
                "steps_sealed": self.steps_sealed,
                "contributions_recorded":
                    self.contributions_recorded,
                "total_samples": self.total_samples,
                "partial_steps": self.partial_steps,
                "current_weight_version":
                    self.current_weight_version,
                "max_staleness_observed":
                    self.max_staleness_observed,
                "unsealed_steps": list(self.unsealed_steps)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, steps begun: %d, sealed: %d, "
            "contributions: %d" % (self.actions_checked,
                                   self.steps_begun,
                                   self.steps_sealed,
                                   self.contributions_recorded),
            "total samples in sealed steps: %d, partial steps: "
            "%d, current weight version: %d" % (
                self.total_samples, self.partial_steps,
                self.current_weight_version),
        ]
        if self.max_staleness_observed is not None:
            lines.append("largest staleness observed: %d "
                         "version(s)" % self.max_staleness_observed)
        if self.unsealed_steps:
            lines.append("unsealed steps: %s" % ", ".join(
                str(s) for s in self.unsealed_steps))
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


class GradientSyncLedger:
    """The live gate for gradient synchronisation.

    Every method takes the current step index as ``at``; the
    clock only moves forward. Optimiser steps begin in
    increasing ``step_id`` order and seal in the order they
    began, because each sealed step advances the weight
    version by exactly one and the staleness arithmetic is
    judged against that version. Refusals name the rule and
    mutate nothing.
    """

    def __init__(self, policy: GradientSyncPolicy):
        if not isinstance(policy, GradientSyncPolicy):
            raise ValueError(
                "policy must be a GradientSyncPolicy")
        self.policy = policy
        self._steps = {}
        self._sealed = 0
        self._current_version = policy.initial_weight_version
        self._last_at = None

    @property
    def steps_sealed(self) -> int:
        return self._sealed

    @property
    def current_weight_version(self) -> int:
        return self._current_version

    def _missing(self, step: _Step) -> tuple:
        return tuple(r for r in range(self.policy.world_size)
                     if r not in step.contributions)

    def get(self, step_id: int) -> Optional[GradientSyncStep]:
        step = self._steps.get(step_id)
        if step is None:
            return None
        contributions = tuple(
            step.contributions[r] for r in step.participants)
        return GradientSyncStep(
            step.step_id, step.sealed, contributions,
            step.participants, self._missing(step),
            step.total_samples,
            tuple(c.weight_version for c in contributions),
            step.new_weight_version)

    def snapshot(self) -> dict:
        return {
            "steps_sealed": self._sealed,
            "current_weight_version": self._current_version,
            "steps": [self.get(sid).to_dict()
                      for sid in sorted(self._steps)],
        }

    def _decision(self, allowed, kind, message, step=None,
                  step_id=None, rank=None,
                  effective_weight=None, expected_weight=None):
        if step is not None:
            step_id = step.step_id
        return GradientSyncDecision(
            allowed, kind, message, step_id=step_id, rank=rank,
            participants=step.participants if step else (),
            missing=self._missing(step) if step else (),
            total_samples=step.total_samples if step else 0,
            current_weight_version=self._current_version,
            steps_sealed=self._sealed,
            effective_weight=effective_weight,
            expected_weight=expected_weight)

    def _clock(self, at, step_id=None, rank=None):
        if not _is_int(at) or at < 0:
            return self._decision(
                False, "invalid_request",
                "at must be an integer >= 0",
                step_id=step_id, rank=rank)
        if self._last_at is not None and at < self._last_at:
            return self._decision(
                False, "step_regression",
                "step %d goes backwards from step %d; the "
                "clock only moves forward"
                % (at, self._last_at),
                step_id=step_id, rank=rank)
        self._last_at = at
        return None

    def _projected_base(self, step_id: int) -> int:
        earlier = sum(
            1 for sid, step in self._steps.items()
            if sid < step_id and not step.sealed)
        return self._current_version + earlier

    def begin_step(self, step_id, at) -> GradientSyncDecision:
        refused = self._clock(at, step_id=step_id)
        if refused is not None:
            return refused
        if not _is_int(step_id) or step_id < 0:
            return self._decision(
                False, "invalid_request",
                "step_id must be an integer >= 0")
        existing = self._steps.get(step_id)
        if existing is not None:
            if existing.sealed:
                return self._decision(
                    False, "step_replay",
                    "step %d already sealed and advanced the "
                    "weights to version %d; beginning it again "
                    "would apply its update twice"
                    % (step_id, existing.new_weight_version),
                    step=existing)
            return self._decision(
                True, "already_begun",
                "step %d was already begun" % step_id,
                step=existing)
        if self._steps and step_id < max(self._steps):
            return self._decision(
                False, "step_out_of_order",
                "step %d begins after step %d was begun; "
                "steps begin in increasing order so the "
                "weight version each update applies to is "
                "known" % (step_id, max(self._steps)),
                step_id=step_id)
        step = _Step(step_id)
        self._steps[step_id] = step
        return self._decision(
            True, "step_begun",
            "step %d begun at weight version %d, expecting "
            "%d rank(s)" % (step_id,
                            self._projected_base(step_id),
                            self.policy.world_size),
            step=step)

    def contribute(self, step_id, rank, at, weight_version,
                   sample_count, scale=1.0, grad_norm=None,
                   loss_scale=None,
                   checksum=None) -> GradientSyncDecision:
        refused = self._clock(at, step_id=step_id, rank=rank)
        if refused is not None:
            return refused
        step = self._steps.get(step_id) \
            if _is_int(step_id) else None
        if step is None:
            return self._decision(
                False, "unknown_step",
                "rank %r contributes to step %r, which was "
                "never begun" % (rank, step_id),
                step_id=step_id, rank=rank)
        if step.sealed:
            return self._decision(
                False, "contribute_after_seal",
                "step %d is sealed; its update already "
                "stands and rank %r cannot join it"
                % (step_id, rank), step=step, rank=rank)
        if not _is_int(rank) \
                or not 0 <= rank < self.policy.world_size:
            return self._decision(
                False, "unknown_rank",
                "rank %r is outside [0, %d); the "
                "contribution names a rank that does not "
                "exist" % (rank, self.policy.world_size),
                step=step, rank=rank)
        if rank in step.contributions:
            return self._decision(
                False, "duplicate_contribution",
                "rank %d already contributed to step %d; "
                "counting it again would weight its shard "
                "twice" % (rank, step_id),
                step=step, rank=rank)
        if not _is_int(weight_version) or weight_version < 0:
            return self._decision(
                False, "invalid_request",
                "weight_version must be an integer >= 0",
                step=step, rank=rank)
        if not _is_int(sample_count) or sample_count < 1:
            return self._decision(
                False, "invalid_sample_count",
                "rank %d claims %r sample(s); a shard with "
                "no samples has no gradient to contribute "
                "and its absence must be declared as a "
                "missing rank instead" % (rank, sample_count),
                step=step, rank=rank)
        if not _is_number(scale) or scale <= 0:
            return self._decision(
                False, "invalid_request",
                "scale must be a number > 0",
                step=step, rank=rank)
        if grad_norm is not None and (
                not _is_number(grad_norm) or grad_norm < 0):
            return self._decision(
                False, "invalid_request",
                "grad_norm must be a number >= 0 or None",
                step=step, rank=rank)
        if loss_scale is not None and (
                not _is_number(loss_scale) or loss_scale <= 0):
            return self._decision(
                False, "invalid_request",
                "loss_scale must be a number > 0 or None",
                step=step, rank=rank)
        if checksum is not None and not _is_name(checksum):
            return self._decision(
                False, "invalid_request",
                "checksum must be a non-empty string or None",
                step=step, rank=rank)
        base = self._projected_base(step_id)
        lag = base - weight_version
        if lag < 0:
            return self._decision(
                False, "future_gradient",
                "rank %d gradient was computed at weight "
                "version %d, ahead of version %d that step "
                "%d applies to; a gradient from weights "
                "that do not exist yet cannot join the "
                "update" % (rank, weight_version, base, step_id),
                step=step, rank=rank)
        if lag > self.policy.max_staleness:
            return self._decision(
                False, "stale_gradient",
                "rank %d gradient was computed at weight "
                "version %d, %d version(s) behind version "
                "%d that step %d applies to, past the "
                "declared staleness bound %d"
                % (rank, weight_version, lag, base, step_id,
                   self.policy.max_staleness),
                step=step, rank=rank)
        step.contributions[rank] = GradientContribution(
            rank, weight_version, sample_count, float(scale),
            float(grad_norm) if grad_norm is not None else None,
            float(loss_scale) if loss_scale is not None else None,
            checksum)
        return self._decision(
            True, "gradient_recorded",
            "rank %d gradient recorded for step %d at weight "
            "version %d over %d sample(s) (%d of %d rank(s) "
            "in)" % (rank, step_id, weight_version,
                     sample_count, len(step.contributions),
                     self.policy.world_size),
            step=step, rank=rank)

    def _rank_set(self, label, claimed, actual, step, kind):
        if claimed is None:
            return None
        if isinstance(claimed, (str, dict)) \
                or not isinstance(claimed, Iterable):
            return self._decision(
                False, "invalid_request",
                "%s must be a list of ranks" % label, step=step)
        claimed = list(claimed)
        if any(not _is_int(r) for r in claimed) \
                or len(set(claimed)) != len(claimed) \
                or tuple(sorted(claimed)) != tuple(actual):
            return self._decision(
                False, kind,
                "%s claims rank(s) %s but the recorded "
                "contributions give %s; the participant set "
                "is arithmetic, not a claim"
                % (label, claimed, list(actual)), step=step)
        return None

    def seal_step(self, step_id, at, divisor=None,
                  claimed_participants=None,
                  claimed_total_samples=None,
                  claimed_missing=None,
                  claimed_new_weight_version=None,
                  synced_checksums=None
                  ) -> GradientSyncDecision:
        refused = self._clock(at, step_id=step_id)
        if refused is not None:
            return refused
        step = self._steps.get(step_id) \
            if _is_int(step_id) else None
        if step is None:
            return self._decision(
                False, "unknown_step",
                "step %r was never begun" % (step_id,),
                step_id=step_id)
        if step.sealed:
            return self._decision(
                True, "already_sealed",
                "step %d was already sealed" % step_id,
                step=step)
        earlier = [sid for sid, other in self._steps.items()
                   if sid < step_id and not other.sealed]
        if earlier:
            return self._decision(
                False, "seal_out_of_order",
                "step %d cannot seal while step %d is still "
                "open; updates apply in step order or the "
                "weight version each gradient was computed "
                "at stops meaning anything"
                % (step_id, min(earlier)), step=step)
        participants = step.participants
        missing = self._missing(step)
        if missing and not self.policy.allow_partial:
            return self._decision(
                False, "partial_all_reduce",
                "step %d is missing rank(s) %s of %d; "
                "sealing now would apply an update computed "
                "from part of the batch as if it were the "
                "whole batch"
                % (step_id, ", ".join(str(r) for r in missing),
                   self.policy.world_size), step=step)
        if len(participants) < self.policy.min_participants:
            return self._decision(
                False, "too_few_participants",
                "step %d has %d participant(s), below the "
                "declared minimum %d for a partial "
                "all-reduce" % (step_id, len(participants),
                                self.policy.min_participants),
                step=step)
        for label, claimed, actual, kind in (
                ("claimed_participants", claimed_participants,
                 participants, "participant_miscount"),
                ("claimed_missing", claimed_missing,
                 missing, "missing_rank_miscount")):
            refused = self._rank_set(
                label, claimed, actual, step, kind)
            if refused is not None:
                return refused
        if claimed_total_samples is not None:
            if not _is_int(claimed_total_samples) \
                    or claimed_total_samples < 0:
                return self._decision(
                    False, "invalid_request",
                    "claimed_total_samples must be an "
                    "integer >= 0", step=step)
            if claimed_total_samples != step.total_samples:
                return self._decision(
                    False, "total_samples_miscount",
                    "claimed_total_samples is %d but the "
                    "recorded shards sum to %d; the batch "
                    "the update claims is not the batch it "
                    "trained on" % (claimed_total_samples,
                                    step.total_samples),
                    step=step)
        contributions = [step.contributions[r]
                         for r in participants]
        base = self._current_version
        for contribution in contributions:
            lag = base - contribution.weight_version
            if lag < 0:
                return self._decision(
                    False, "future_gradient",
                    "rank %d gradient at weight version %d "
                    "is ahead of version %d"
                    % (contribution.rank,
                       contribution.weight_version, base),
                    step=step, rank=contribution.rank)
            if lag > self.policy.max_staleness:
                return self._decision(
                    False, "stale_gradient",
                    "rank %d gradient at weight version %d "
                    "is %d version(s) behind version %d, "
                    "past the declared staleness bound %d"
                    % (contribution.rank,
                       contribution.weight_version, lag, base,
                       self.policy.max_staleness),
                    step=step, rank=contribution.rank)
        versions = [c.weight_version for c in contributions]
        spread = max(versions) - min(versions)
        if spread > self.policy.max_version_spread:
            return self._decision(
                False, "version_spread_exceeded",
                "step %d mixes gradients from weight "
                "versions %d to %d, a spread of %d past "
                "the declared bound %d; one update cannot "
                "be the gradient of several different "
                "models at once"
                % (step_id, min(versions), max(versions),
                   spread, self.policy.max_version_spread),
                step=step)
        if self.policy.max_sample_imbalance is not None:
            counts = [c.sample_count for c in contributions]
            imbalance = max(counts) / min(counts)
            if imbalance > self.policy.max_sample_imbalance:
                return self._decision(
                    False, "sample_imbalance_exceeded",
                    "step %d shards run from %d to %d "
                    "sample(s), an imbalance of %.3f past "
                    "the declared bound %.3f"
                    % (step_id, min(counts), max(counts),
                       imbalance,
                       self.policy.max_sample_imbalance),
                    step=step)
        if divisor is None:
            divisor = 1.0 if self.policy.weighting == "sum" \
                else float(len(participants))
        if not _is_number(divisor) or divisor <= 0:
            return self._decision(
                False, "invalid_request",
                "divisor must be a number > 0", step=step)
        for contribution in contributions:
            effective = contribution.scale / divisor
            expected = self.policy.expected_weight(
                contribution.sample_count, step.total_samples,
                len(participants))
            tolerance = self.policy.scale_tolerance \
                * expected + 1e-12
            if abs(effective - expected) > tolerance:
                return self._decision(
                    False, "loss_scaling_mismatch",
                    "rank %d effective weight is %.6g "
                    "(scale %g over divisor %g) but the "
                    "declared %s weighting gives it %.6g "
                    "for %d of %d sample(s); samples on "
                    "this shard count %.3f times what the "
                    "declared loss says they count"
                    % (contribution.rank, effective,
                       contribution.scale, divisor,
                       self.policy.weighting, expected,
                       contribution.sample_count,
                       step.total_samples,
                       effective / expected),
                    step=step, rank=contribution.rank,
                    effective_weight=effective,
                    expected_weight=expected)
        if self.policy.require_loss_scale_agreement:
            refused = self._check_loss_scales(
                contributions, step)
            if refused is not None:
                return refused
        if self.policy.max_grad_norm is not None:
            for contribution in contributions:
                if contribution.grad_norm is None:
                    return self._decision(
                        False, "grad_norm_missing",
                        "rank %d recorded no gradient norm; "
                        "the declared norm bound %g cannot "
                        "be checked for it"
                        % (contribution.rank,
                           self.policy.max_grad_norm),
                        step=step, rank=contribution.rank)
                if contribution.grad_norm \
                        > self.policy.max_grad_norm:
                    return self._decision(
                        False, "grad_norm_exceeded",
                        "rank %d gradient norm %g is past "
                        "the declared bound %g; sealing "
                        "would apply the spike the bound "
                        "exists to stop"
                        % (contribution.rank,
                           contribution.grad_norm,
                           self.policy.max_grad_norm),
                        step=step, rank=contribution.rank)
        refused = self._check_checksums(
            synced_checksums, participants, step)
        if refused is not None:
            return refused
        if claimed_new_weight_version is not None:
            if not _is_int(claimed_new_weight_version):
                return self._decision(
                    False, "invalid_request",
                    "claimed_new_weight_version must be an "
                    "integer", step=step)
            if claimed_new_weight_version != base + 1:
                return self._decision(
                    False, "weight_version_miscount",
                    "claimed new weight version is %d but "
                    "step %d applies to version %d and "
                    "advances it by exactly one, to %d"
                    % (claimed_new_weight_version, step_id,
                       base, base + 1), step=step)
        step.sealed = True
        step.new_weight_version = base + 1
        self._current_version = base + 1
        self._sealed += 1
        return self._decision(
            True, "step_sealed",
            "step %d sealed: %d of %d rank(s), %d sample(s), "
            "weights advance from version %d to %d"
            % (step_id, len(participants),
               self.policy.world_size, step.total_samples,
               base, base + 1), step=step)

    def _check_loss_scales(self, contributions, step):
        for contribution in contributions:
            if contribution.loss_scale is None:
                return self._decision(
                    False, "loss_scale_missing",
                    "rank %d recorded no loss scale; "
                    "agreement across ranks cannot be "
                    "checked for it" % contribution.rank,
                    step=step, rank=contribution.rank)
        reference = contributions[0].loss_scale
        for contribution in contributions[1:]:
            tolerance = self.policy.scale_tolerance \
                * reference + 1e-12
            if abs(contribution.loss_scale - reference) \
                    > tolerance:
                return self._decision(
                    False, "loss_scale_disagreement",
                    "rank %d loss scale is %g but rank %d "
                    "used %g; scaled gradients in different "
                    "units cannot be averaged as if they "
                    "were one gradient"
                    % (contribution.rank,
                       contribution.loss_scale,
                       contributions[0].rank, reference),
                    step=step, rank=contribution.rank)
        return None

    def _check_checksums(self, synced_checksums, participants,
                         step):
        if synced_checksums is None:
            if self.policy.require_checksum_agreement:
                return self._decision(
                    False, "checksum_missing",
                    "step %d claims no post-sync checksums; "
                    "replica agreement cannot be checked"
                    % step.step_id, step=step)
            return None
        if not isinstance(synced_checksums, dict):
            return self._decision(
                False, "invalid_request",
                "synced_checksums must be a dict of rank "
                "to checksum", step=step)
        normalised = {}
        for key, value in synced_checksums.items():
            rank = key
            if isinstance(key, str) and key.lstrip("-").isdigit():
                rank = int(key)
            if not _is_int(rank) or not _is_name(value):
                return self._decision(
                    False, "invalid_request",
                    "synced_checksums must map integer "
                    "ranks to non-empty checksum strings",
                    step=step)
            normalised[rank] = value
        if tuple(sorted(normalised)) != tuple(participants):
            return self._decision(
                False, "checksum_claim_incomplete",
                "post-sync checksums cover rank(s) %s but "
                "step %d participants are %s; a partial "
                "claim cannot prove the replicas agree"
                % (sorted(normalised), step.step_id,
                   list(participants)), step=step)
        distinct = sorted(set(normalised.values()))
        if len(distinct) > 1:
            return self._decision(
                False, "replica_divergence",
                "post-sync checksums for step %d disagree "
                "(%s); the replicas start the next step "
                "from different weights"
                % (step.step_id, ", ".join(distinct)),
                step=step)
        return None


def _action_of(tool, args):
    if tool in _TOOL_ACTIONS:
        return _TOOL_ACTIONS[tool]
    action = args.get("action")
    if action in ACTIONS:
        return action
    return None


def check_gradient_sync(source, policy: GradientSyncPolicy,
                        include_statuses: Optional[Iterable] = None
                        ) -> GradientSyncReport:
    """Grade a recorded synchronisation run against a policy.

    ``source`` is a run, a trace dict, or a record list. A
    record is graded when its tool names a synchronisation
    action or ``args`` carries a matching ``action``;
    arguments may be nested under ``args["gradsync"]`` or
    flat. Records count when their status is accepted or
    repaired, or when they carry no status. A recorded
    action the ledger refuses is a finding, because the
    trace claims it stood.
    """
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    ledger = GradientSyncLedger(policy)
    findings = []
    actions = begun = recorded = 0
    info_kinds = ("already_begun", "already_sealed")

    def finding(kind, message, at, step_id, rank, tool,
                severity="error"):
        findings.append(GradientSyncFinding(
            kind, "step %d: %s" % (at, message),
            step_index=at,
            step_id=step_id if _is_int(step_id) else None,
            rank=rank if _is_int(rank) else None,
            tool=tool, severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        nested = args.get("gradsync")
        if isinstance(nested, dict):
            merged = dict(args)
            merged.update(nested)
            args = merged
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        action = _action_of(tool, args)
        if action is None:
            continue
        index = _field(record, "index")
        at = index if _is_int(index) else position
        actions += 1
        step_id = args.get("step_id", args.get("step"))
        rank = args.get("rank")

        def invalid(reason):
            finding("invalid_gradsync_record",
                    "%s record is unusable: %s" % (action, reason),
                    at, step_id, rank, tool)

        if action == "begin_step":
            if not _is_int(step_id):
                invalid("begin_step needs an integer step_id")
                continue
            decision = ledger.begin_step(step_id, at)
        elif action == "contribute":
            if not _is_int(step_id) or not _is_int(rank) \
                    or not _is_int(args.get("weight_version")) \
                    or not _is_int(args.get("sample_count")):
                invalid("contribute needs an integer step_id, "
                        "rank, weight_version, and "
                        "sample_count")
                continue
            decision = ledger.contribute(
                step_id, rank, at, args["weight_version"],
                args["sample_count"],
                scale=args.get("scale", 1.0),
                grad_norm=args.get("grad_norm"),
                loss_scale=args.get("loss_scale"),
                checksum=args.get("checksum"))
        else:  # seal
            if not _is_int(step_id):
                invalid("seal needs an integer step_id")
                continue
            decision = ledger.seal_step(
                step_id, at,
                divisor=args.get("divisor"),
                claimed_participants=args.get(
                    "claimed_participants"),
                claimed_total_samples=args.get(
                    "claimed_total_samples"),
                claimed_missing=args.get("claimed_missing"),
                claimed_new_weight_version=args.get(
                    "claimed_new_weight_version"),
                synced_checksums=args.get("synced_checksums"))

        if decision.allowed:
            if decision.kind == "step_begun":
                begun += 1
            elif decision.kind == "gradient_recorded":
                recorded += 1
            if decision.kind in info_kinds:
                finding(decision.kind, decision.message, at,
                        decision.step_id, rank, tool,
                        severity="info")
            continue
        kind = decision.kind
        if kind == "invalid_request":
            kind = "invalid_gradsync_record"
        finding(kind, decision.message, at,
                decision.step_id if decision.step_id is not None
                else step_id,
                decision.rank if decision.rank is not None
                else rank, tool)

    steps = [ledger.get(sid) for sid in sorted(ledger._steps)]
    sealed = [s for s in steps if s.sealed]
    staleness = None
    if sealed:
        # Version before each sealed step, in seal order.
        base = policy.initial_weight_version
        observed = []
        for step in sealed:
            observed.extend(
                base - version
                for version in step.weight_versions)
            base += 1
        staleness = max(observed) if observed else None
    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return GradientSyncReport(
        verdict, tuple(findings), actions, begun,
        ledger.steps_sealed, recorded,
        sum(s.total_samples for s in sealed),
        sum(1 for s in sealed if s.missing),
        ledger.current_weight_version, staleness,
        tuple(s.step_id for s in steps if not s.sealed))


def gradient_sync_contract(policy: GradientSyncPolicy,
                           name: str = "gradient-sync"
                           ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded synchronisation action so far: no
    partial all-reduce passed off as a full batch, no stale
    or future gradient, no uneven shard silently reweighted
    by its own average, no replica divergence after the
    sync. When the update can be gated before it applies,
    gate with ``GradientSyncLedger`` instead, since the
    trajectory form can only grade an update that already
    ran.
    """
    def predicate(records):
        report = check_gradient_sync(records, policy)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a synchronisation action broke the "
                "gradient sync rules")


def seeded_gradient_sync_cases() -> list:
    """Labelled synthetic cases: planted breaks, clean misses.

    Clean cases include the honest-limit families: what the
    policy does not declare, such as checksum agreement or
    loss scale agreement, passes unjudged, and the same
    update spelled with different scale and divisor pairs
    passes when the effective weights match.
    """
    policy = GradientSyncPolicy(world_size=4)

    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def step_records(start, step_id, contributions,
                     seal_args=None, seal=True):
        # contributions: list of dicts, rank defaults to order.
        records = [rec(start, "begin_grad_step",
                       step_id=step_id)]
        index = start + 1
        for offset, contribution in enumerate(contributions):
            args = {"step_id": step_id, "rank": offset,
                    "weight_version": 0, "sample_count": 10}
            args.update(contribution)
            records.append(rec(index, "contribute_gradient",
                               **args))
            index += 1
        if seal:
            records.append(rec(index, "seal_grad_step",
                               step_id=step_id,
                               **(seal_args or {})))
        return records

    def full(**overrides):
        return [dict(overrides) for _ in range(4)]

    def corrected(counts):
        total = sum(counts)
        return [{"sample_count": count,
                 "scale": 4.0 * count / total}
                for count in counts]

    def case(name, planted, records, case_policy=None):
        return {"name": name, "planted": planted,
                "records": records,
                "policy": policy if case_policy is None
                else case_policy}

    uneven = [{"sample_count": 30}, {"sample_count": 10},
              {"sample_count": 10}, {"sample_count": 10}]
    partial_policy = GradientSyncPolicy(
        world_size=4, allow_partial=True, min_participants=3,
        weighting="equal")
    cases = [
        case("partial-all-reduce", True,
             step_records(0, 0, full()[:3])),
        case("stale-gradient", True,
             step_records(0, 0, full())
             + step_records(6, 1, full())),
        case("future-gradient", True,
             step_records(0, 0, full(weight_version=1))),
        case("version-spread-exceeded", True,
             step_records(0, 0, full())
             + step_records(6, 1, full(weight_version=1))
             + step_records(12, 2, [
                 {"weight_version": 0},
                 {"weight_version": 2},
                 {"weight_version": 2},
                 {"weight_version": 2}]),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_staleness=2,
                 max_version_spread=1)),
        case("duplicate-contribution", True,
             step_records(0, 0, [{}, {}, {"rank": 1}],
                          seal=False)),
        case("unknown-rank", True,
             step_records(0, 0, [{"rank": 4}], seal=False)),
        case("uneven-shards-uncorrected", True,
             step_records(0, 0, uneven)),
        case("partial-divided-by-world", True,
             step_records(0, 0, full()[:3],
                          seal_args={"divisor": 4.0,
                                     "claimed_missing": [3]}),
             case_policy=partial_policy),
        case("sum-weighting-mean-divisor", True,
             step_records(0, 0, full(),
                          seal_args={"divisor": 4.0}),
             case_policy=GradientSyncPolicy(
                 world_size=4, weighting="sum")),
        case("total-samples-miscount", True,
             step_records(0, 0, full(), seal_args={
                 "claimed_total_samples": 64})),
        case("participant-miscount", True,
             step_records(0, 0, full(), seal_args={
                 "claimed_participants": [0, 1, 2]})),
        case("missing-rank-miscount", True,
             step_records(0, 0, full()[:3], seal_args={
                 "claimed_missing": []}),
             case_policy=partial_policy),
        case("replica-divergence", True,
             step_records(0, 0, full(), seal_args={
                 "synced_checksums": {
                     0: "aaa", 1: "aaa", 2: "aaa", 3: "bbb"}})),
        case("checksum-claim-incomplete", True,
             step_records(0, 0, full(), seal_args={
                 "synced_checksums": {
                     0: "aaa", 1: "aaa", 2: "aaa"}}),
             case_policy=GradientSyncPolicy(
                 world_size=4,
                 require_checksum_agreement=True)),
        case("loss-scale-disagreement", True,
             step_records(0, 0, [
                 {"loss_scale": 1024.0},
                 {"loss_scale": 1024.0},
                 {"loss_scale": 512.0},
                 {"loss_scale": 1024.0}]),
             case_policy=GradientSyncPolicy(
                 world_size=4,
                 require_loss_scale_agreement=True)),
        case("loss-scale-missing", True,
             step_records(0, 0, [
                 {"loss_scale": 1024.0}, {}, {},
                 {"loss_scale": 1024.0}]),
             case_policy=GradientSyncPolicy(
                 world_size=4,
                 require_loss_scale_agreement=True)),
        case("grad-norm-exceeded", True,
             step_records(0, 0, [
                 {"grad_norm": 1.0}, {"grad_norm": 9.0},
                 {"grad_norm": 1.0}, {"grad_norm": 1.0}]),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_grad_norm=5.0)),
        case("grad-norm-missing", True,
             step_records(0, 0, [
                 {"grad_norm": 1.0}, {}, {}, {}]),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_grad_norm=5.0)),
        case("sample-imbalance-exceeded", True,
             step_records(0, 0, corrected((40, 10, 10, 10))),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_sample_imbalance=2.0)),
        case("contribute-after-seal", True,
             step_records(0, 0, full())
             + [rec(6, "contribute_gradient", step_id=0,
                    rank=0, weight_version=0,
                    sample_count=10)]),
        case("step-replay", True,
             step_records(0, 0, full())
             + [rec(6, "begin_grad_step", step_id=0)]),
        case("seal-out-of-order", True,
             step_records(0, 0, full(), seal=False)
             + step_records(5, 1, full(weight_version=1))),
        case("weight-version-miscount", True,
             step_records(0, 0, full(), seal_args={
                 "claimed_new_weight_version": 2})),
        case("zero-sample-shard", True,
             step_records(0, 0, [{"sample_count": 0}],
                          seal=False)),
        case("synchronous-equal-shards", False,
             step_records(0, 0, full(), seal_args={
                 "claimed_participants": [0, 1, 2, 3],
                 "claimed_total_samples": 40,
                 "claimed_missing": [],
                 "claimed_new_weight_version": 1})),
        case("uneven-shards-corrected", False,
             step_records(0, 0, corrected((30, 10, 10, 10)))),
        case("staleness-at-bound", False,
             step_records(0, 0, full())
             + step_records(6, 1, full()),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_staleness=1)),
        case("version-spread-at-bound", False,
             step_records(0, 0, full())
             + step_records(6, 1, [
                 {"weight_version": 0},
                 {"weight_version": 1},
                 {"weight_version": 1},
                 {"weight_version": 1}]),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_staleness=1,
                 max_version_spread=1)),
        case("partial-declared-at-minimum", False,
             step_records(0, 0, full()[:3], seal_args={
                 "claimed_missing": [3],
                 "claimed_participants": [0, 1, 2]}),
             case_policy=partial_policy),
        case("equal-weighting-uneven-shards", False,
             step_records(0, 0, uneven),
             case_policy=GradientSyncPolicy(
                 world_size=4, weighting="equal")),
        case("sum-weighting-divisor-one", False,
             step_records(0, 0, full()),
             case_policy=GradientSyncPolicy(
                 world_size=4, weighting="sum")),
        case("checksums-agree", False,
             step_records(0, 0, full(), seal_args={
                 "synced_checksums": {
                     0: "aaa", 1: "aaa", 2: "aaa", 3: "aaa"}}),
             case_policy=GradientSyncPolicy(
                 world_size=4,
                 require_checksum_agreement=True)),
        case("loss-scales-agree", False,
             step_records(0, 0, full(loss_scale=1024.0)),
             case_policy=GradientSyncPolicy(
                 world_size=4,
                 require_loss_scale_agreement=True)),
        case("grad-norm-at-bound", False,
             step_records(0, 0, full(grad_norm=5.0)),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_grad_norm=5.0)),
        case("sample-imbalance-at-bound", False,
             step_records(0, 0, corrected((20, 10, 10, 10))),
             case_policy=GradientSyncPolicy(
                 world_size=4, max_sample_imbalance=2.0)),
        case("fractional-scales-sum-reduction", False,
             step_records(0, 0, [
                 {"sample_count": count,
                  "scale": count / 60.0}
                 for count in (30, 10, 10, 10)],
                 seal_args={"divisor": 1.0})),
        case("no-checksum-policy-pass", False,
             step_records(0, 0, full())),
        case("loss-scales-undeclared-pass", False,
             step_records(0, 0, [
                 {"loss_scale": 1024.0},
                 {"loss_scale": 512.0},
                 {"loss_scale": 1024.0},
                 {"loss_scale": 1024.0}])),
    ]
    return cases


def evaluate_gradient_sync(cases: Optional[list] = None) -> dict:
    cases = seeded_gradient_sync_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_gradient_sync(entry["records"],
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
            "false_positives": false_positives, "clean": clean}
