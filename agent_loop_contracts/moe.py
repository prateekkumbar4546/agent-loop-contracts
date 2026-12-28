"""MoE routing contracts for inference and training.

A mixture-of-experts layer sends each token to a few of many
experts. The router is where the quiet failures live. One
expert attracts far more than its share while others starve,
so the capacity the model paid for in parameters is not the
capacity it uses. An expert buffer fills and the overflow
tokens are dropped, which is a declared trade in some
designs, but the drop count goes unreported, so a run that
discarded a tenth of its tokens reads exactly like a run
that discarded none. A capacity factor is configured and
then not enforced, so one expert quietly processes more
than its buffer was sized for and the latency or memory
bound built on that factor is fiction. The same batch,
routed again under the same router, lands on different
experts, so a replay, a retry, or a resumed run is not
reproducing the computation it claims to reproduce.

``MoePolicy`` declares the routing shape: how many experts,
how many each token selects (``top_k``), the capacity factor
that sizes each expert buffer, load balance bounds (the
hottest and coldest expert share of selected assignments,
and the ratio of the hottest load to the mean load), the
share of assignments and of fully dropped tokens a batch
may lose, and whether gate weights must be present and
normalised per token. Expert capacity for a batch is
``ceil(capacity_factor * tokens * top_k / num_experts)``,
the usual Switch-style sizing generalised to top-k: the
mean assignments per expert, scaled by the factor.

``MoeLedger`` is the live gate. ``begin_batch`` opens a
batch with a declared token count, an optional input
fingerprint, and a router version. ``route`` records one
token-to-expert assignment, accepted or dropped, and
refuses an accepted assignment past expert capacity, a
duplicate assignment, a token selecting more than ``top_k``
experts, and a token beyond the declared count.
``seal_batch`` freezes a complete batch only after checking
that every token selected exactly ``top_k`` experts, that
claimed accepted, dropped, fully dropped, and per-expert
load counts match the recorded assignments exactly, that
no assignment was dropped while its expert still had room,
that dropped shares and load balance sit inside the
declared bounds, that gate weights satisfy the declaration,
and that a batch with the same input fingerprint under the
same router version routed identically before. Every
assignment is therefore accounted: accepted plus dropped
equals tokens times top_k, and a dropped token that lost
every expert is counted separately from one that lost a
single assignment. ``replay_batch`` re-checks a claimed
re-routing of a sealed batch assignment by assignment.

``check_moe_routing`` grades a recorded run, trace, or
record list after the fact. Records name ``begin_moe_batch``,
``route_to_expert``, ``seal_moe_batch``, or
``replay_moe_batch``, or carry an ``action`` of begin_batch,
route, seal, or replay in ``args``, nested under
``args["moe"]`` or flat. Findings name the failure, and
``moe_contract`` packages the grading as a trajectory
contract.

Honest limits. Token ids, expert choices, gate weights,
dropped flags, input fingerprints, and router versions are
trusted as recorded; this checks the arithmetic and the
bookkeeping around them, not whether the router chose well
or whether a fingerprint really identifies the input.
Determinism is judged on recorded assignments for the same
fingerprint and router version, so a router that is
nondeterministic in ways the record does not show, such as
tie-breaking inside an expert, is invisible here. Load
balance bounds are shares of selected assignments in one
batch; they say nothing about balance across layers, across
devices, or over a training run, and a batch small enough
that one assignment moves a share by more than the bound
will trip it on arithmetic alone. Capacity is counted in
assignments, not bytes or time, so experts with different
costs need their own declaration. Nothing here judges
whether dropping tokens was a good trade, only that every
drop was counted and inside the declared share.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

ACTIONS = ("begin_batch", "route", "seal", "replay")

_TOOL_ACTIONS = {
    "begin_moe_batch": "begin_batch",
    "route_to_expert": "route",
    "seal_moe_batch": "seal",
    "replay_moe_batch": "replay",
}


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
class MoePolicy:
    """The declared routing shape for one MoE layer.

    ``num_experts`` experts each hold a buffer of
    ``capacity_for(token_count)`` accepted assignments.
    Load balance is measured on selected assignments, dropped
    ones included, because selection is what the router
    decided: ``max_expert_share`` bounds the hottest expert,
    ``min_expert_share`` bounds the coldest, so a dead expert
    is refused rather than silently carried, and
    ``max_load_imbalance`` bounds the hottest load over the
    mean load. ``max_dropped_share`` bounds dropped
    assignments over all assignments, and
    ``max_fully_dropped_share`` bounds tokens that lost every
    selected expert over all tokens. A drop recorded while
    the expert still had capacity at seal time is refused
    unless ``allow_unnecessary_drops`` is set, for routers
    that drop by priority or by design rather than overflow.
    """

    num_experts: int
    top_k: int = 1
    capacity_factor: float = 1.0
    max_expert_share: Optional[float] = None
    min_expert_share: Optional[float] = None
    max_load_imbalance: Optional[float] = None
    max_dropped_share: float = 0.0
    max_fully_dropped_share: Optional[float] = None
    require_gate_weights: bool = False
    normalize_gate_weights: bool = False
    gate_weight_tolerance: float = 1e-6
    allow_unnecessary_drops: bool = False

    def __post_init__(self):
        if not _is_int(self.num_experts) or self.num_experts < 2:
            raise ValueError(
                "num_experts must be an integer >= 2; one "
                "expert is not a mixture")
        if not _is_int(self.top_k) \
                or not 1 <= self.top_k <= self.num_experts:
            raise ValueError(
                "top_k must be an integer in [1, num_experts]")
        if not _is_number(self.capacity_factor) \
                or self.capacity_factor <= 0:
            raise ValueError(
                "capacity_factor must be a number > 0")
        uniform = 1.0 / self.num_experts
        if self.max_expert_share is not None and (
                not _is_number(self.max_expert_share)
                or not uniform <= self.max_expert_share <= 1):
            raise ValueError(
                "max_expert_share must be a number in "
                "[1/num_experts, 1] or None; the hottest "
                "expert always holds at least the mean share")
        if self.min_expert_share is not None and (
                not _is_number(self.min_expert_share)
                or not 0 <= self.min_expert_share <= uniform):
            raise ValueError(
                "min_expert_share must be a number in "
                "[0, 1/num_experts] or None; the coldest "
                "expert always holds at most the mean share")
        if self.max_load_imbalance is not None and (
                not _is_number(self.max_load_imbalance)
                or self.max_load_imbalance < 1):
            raise ValueError(
                "max_load_imbalance must be a number >= 1 "
                "or None; the hottest load is never below "
                "the mean")
        if not _is_number(self.max_dropped_share) \
                or not 0 <= self.max_dropped_share <= 1:
            raise ValueError(
                "max_dropped_share must be a number in [0, 1]")
        if self.max_fully_dropped_share is not None and (
                not _is_number(self.max_fully_dropped_share)
                or not 0 <= self.max_fully_dropped_share <= 1):
            raise ValueError(
                "max_fully_dropped_share must be a number "
                "in [0, 1] or None")
        for label in ("require_gate_weights",
                      "normalize_gate_weights",
                      "allow_unnecessary_drops"):
            if not isinstance(getattr(self, label), bool):
                raise ValueError("%s must be a bool" % label)
        if not _is_number(self.gate_weight_tolerance) \
                or self.gate_weight_tolerance < 0:
            raise ValueError(
                "gate_weight_tolerance must be a number >= 0")

    def capacity_for(self, token_count: int) -> int:
        """Accepted assignments one expert may hold.

        The mean assignments per expert scaled by the
        capacity factor, rounded up, never below one and
        never above every assignment in the batch.
        """
        if not _is_int(token_count) or token_count < 1:
            raise ValueError(
                "token_count must be an integer >= 1")
        total = token_count * self.top_k
        scaled = self.capacity_factor * total / self.num_experts
        return max(1, min(total, math.ceil(scaled)))

    def _contents(self) -> dict:
        return {
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "capacity_factor": self.capacity_factor,
            "max_expert_share": self.max_expert_share,
            "min_expert_share": self.min_expert_share,
            "max_load_imbalance": self.max_load_imbalance,
            "max_dropped_share": self.max_dropped_share,
            "max_fully_dropped_share":
                self.max_fully_dropped_share,
            "require_gate_weights": self.require_gate_weights,
            "normalize_gate_weights":
                self.normalize_gate_weights,
            "gate_weight_tolerance": self.gate_weight_tolerance,
            "allow_unnecessary_drops":
                self.allow_unnecessary_drops,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "MoePolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(num_experts=2)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "num_experts" not in data:
            raise ValueError("policy needs num_experts")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        return cls(**contents)


@dataclass(frozen=True)
class MoeAssignment:
    """One token-to-expert assignment, as the ledger holds it."""

    token_id: str
    expert: int
    weight: Optional[float] = None
    dropped: bool = False

    def to_dict(self) -> dict:
        return {"token_id": self.token_id, "expert": self.expert,
                "weight": self.weight, "dropped": self.dropped}


@dataclass(frozen=True)
class MoeBatch:
    """One routing batch and its accounting, as currently held."""

    batch_id: str
    token_count: int
    router_version: int
    input_fingerprint: Optional[str]
    sealed: bool
    capacity: int
    assignments: tuple
    accepted: int
    dropped: int
    fully_dropped_tokens: int
    accepted_loads: tuple
    selected_loads: tuple

    def to_dict(self) -> dict:
        return {"batch_id": self.batch_id,
                "token_count": self.token_count,
                "router_version": self.router_version,
                "input_fingerprint": self.input_fingerprint,
                "sealed": self.sealed, "capacity": self.capacity,
                "assignments": [a.to_dict()
                                for a in self.assignments],
                "accepted": self.accepted,
                "dropped": self.dropped,
                "fully_dropped_tokens":
                    self.fully_dropped_tokens,
                "accepted_loads": list(self.accepted_loads),
                "selected_loads": list(self.selected_loads)}


@dataclass
class _Batch:
    batch_id: str
    token_count: int
    router_version: int
    input_fingerprint: Optional[str]
    capacity: int
    assignments: dict = field(default_factory=dict)
    sealed: bool = False

    @property
    def tokens(self) -> dict:
        out = {}
        for assignment in self.assignments.values():
            out.setdefault(assignment.token_id, []).append(
                assignment)
        return out

    @property
    def accepted(self) -> int:
        return sum(1 for a in self.assignments.values()
                   if not a.dropped)

    @property
    def dropped(self) -> int:
        return sum(1 for a in self.assignments.values()
                   if a.dropped)

    @property
    def fully_dropped_tokens(self) -> int:
        return sum(1 for group in self.tokens.values()
                   if group and all(a.dropped for a in group))

    def loads(self, num_experts: int, dropped: bool) -> list:
        out = [0] * num_experts
        for assignment in self.assignments.values():
            if dropped or not assignment.dropped:
                out[assignment.expert] += 1
        return out

    def signature(self) -> tuple:
        return tuple(sorted(
            (a.token_id, a.expert, a.dropped, a.weight)
            for a in self.assignments.values()))


@dataclass(frozen=True)
class MoeFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    batch_id: Optional[str] = None
    token_id: Optional[str] = None
    expert: Optional[int] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "batch_id": self.batch_id,
                "token_id": self.token_id, "expert": self.expert,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class MoeDecision:
    """The verdict for one routing action.

    ``capacity`` is the per-expert buffer for the batch,
    ``expert_accepted`` and ``expert_selected`` describe the
    acted-on expert, and ``accepted``, ``dropped``, and
    ``fully_dropped_tokens`` are the batch accounting so far,
    so a refusal still reports exactly what was counted.
    """

    allowed: bool
    kind: str
    message: str
    batch_id: Optional[str] = None
    token_id: Optional[str] = None
    expert: Optional[int] = None
    capacity: Optional[int] = None
    expert_accepted: Optional[int] = None
    expert_selected: Optional[int] = None
    accepted: int = 0
    dropped: int = 0
    fully_dropped_tokens: int = 0
    batches_sealed: int = 0
    replays_verified: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "batch_id": self.batch_id,
                "token_id": self.token_id, "expert": self.expert,
                "capacity": self.capacity,
                "expert_accepted": self.expert_accepted,
                "expert_selected": self.expert_selected,
                "accepted": self.accepted,
                "dropped": self.dropped,
                "fully_dropped_tokens":
                    self.fully_dropped_tokens,
                "batches_sealed": self.batches_sealed,
                "replays_verified": self.replays_verified}


@dataclass
class MoeReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    batches_begun: int = 0
    batches_sealed: int = 0
    assignments_recorded: int = 0
    accepted: int = 0
    dropped: int = 0
    fully_dropped_tokens: int = 0
    replays_verified: int = 0
    max_expert_share: Optional[float] = None
    dead_experts: tuple = ()
    unsealed_batches: tuple = ()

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
                "batches_begun": self.batches_begun,
                "batches_sealed": self.batches_sealed,
                "assignments_recorded":
                    self.assignments_recorded,
                "accepted": self.accepted,
                "dropped": self.dropped,
                "fully_dropped_tokens":
                    self.fully_dropped_tokens,
                "replays_verified": self.replays_verified,
                "max_expert_share": self.max_expert_share,
                "dead_experts": list(self.dead_experts),
                "unsealed_batches": list(self.unsealed_batches)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, batches begun: %d, sealed: %d, "
            "assignments: %d" % (self.actions_checked,
                                 self.batches_begun,
                                 self.batches_sealed,
                                 self.assignments_recorded),
            "accepted: %d, dropped: %d, fully dropped tokens: "
            "%d, replays verified: %d" % (
                self.accepted, self.dropped,
                self.fully_dropped_tokens, self.replays_verified),
        ]
        if self.max_expert_share is not None:
            lines.append("hottest expert share: %.3f"
                         % self.max_expert_share)
        if self.dead_experts:
            lines.append("dead experts: %s" % ", ".join(
                str(e) for e in self.dead_experts))
        if self.unsealed_batches:
            lines.append("unsealed batches: %s"
                         % ", ".join(self.unsealed_batches))
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


class MoeLedger:
    """The live gate for MoE routing.

    Every method takes the current step index; the step clock
    only moves forward. Refusals name the rule and mutate
    nothing, so a refused seal leaves the batch open to be
    corrected and sealed again, and a refused assignment is
    never half counted.
    """

    def __init__(self, policy: MoePolicy):
        if not isinstance(policy, MoePolicy):
            raise ValueError("policy must be a MoePolicy")
        self.policy = policy
        self._batches = {}
        self._seen_inputs = {}
        self._sealed = 0
        self._replays = 0
        self._last_step = None

    @property
    def batches_sealed(self) -> int:
        return self._sealed

    @property
    def replays_verified(self) -> int:
        return self._replays

    def get(self, batch_id: str) -> Optional[MoeBatch]:
        batch = self._batches.get(batch_id)
        if batch is None:
            return None
        return MoeBatch(
            batch.batch_id, batch.token_count,
            batch.router_version, batch.input_fingerprint,
            batch.sealed, batch.capacity,
            tuple(batch.assignments.values()), batch.accepted,
            batch.dropped, batch.fully_dropped_tokens,
            tuple(batch.loads(self.policy.num_experts, False)),
            tuple(batch.loads(self.policy.num_experts, True)))

    def snapshot(self) -> dict:
        return {
            "batches_sealed": self._sealed,
            "replays_verified": self._replays,
            "batches": [self.get(bid).to_dict()
                        for bid in sorted(self._batches)],
        }

    def _decision(self, allowed, kind, message, batch=None,
                  batch_id=None, token_id=None, expert=None):
        if batch is not None:
            batch_id = batch.batch_id
        expert_accepted = expert_selected = None
        if batch is not None and _is_int(expert) \
                and 0 <= expert < self.policy.num_experts:
            expert_accepted = batch.loads(
                self.policy.num_experts, False)[expert]
            expert_selected = batch.loads(
                self.policy.num_experts, True)[expert]
        return MoeDecision(
            allowed, kind, message, batch_id=batch_id,
            token_id=token_id, expert=expert,
            capacity=batch.capacity if batch is not None else None,
            expert_accepted=expert_accepted,
            expert_selected=expert_selected,
            accepted=batch.accepted if batch is not None else 0,
            dropped=batch.dropped if batch is not None else 0,
            fully_dropped_tokens=(
                batch.fully_dropped_tokens
                if batch is not None else 0),
            batches_sealed=self._sealed,
            replays_verified=self._replays)

    def _clock(self, step, batch_id=None, token_id=None,
               expert=None):
        if not _is_int(step) or step < 0:
            return self._decision(
                False, "invalid_request",
                "step must be an integer >= 0",
                batch_id=batch_id, token_id=token_id,
                expert=expert)
        if self._last_step is not None and step < self._last_step:
            return self._decision(
                False, "step_regression",
                "step %d goes backwards from step %d; the "
                "clock only moves forward"
                % (step, self._last_step),
                batch_id=batch_id, token_id=token_id,
                expert=expert)
        self._last_step = step
        return None

    def begin_batch(self, batch_id, step, token_count,
                    input_fingerprint=None,
                    router_version=0) -> MoeDecision:
        refused = self._clock(step, batch_id=batch_id)
        if refused is not None:
            return refused
        if not _is_name(batch_id):
            return self._decision(
                False, "invalid_request",
                "batch_id must be a non-empty string")
        if not _is_int(token_count) or token_count < 1:
            return self._decision(
                False, "invalid_request",
                "token_count must be an integer >= 1",
                batch_id=batch_id)
        if input_fingerprint is not None \
                and not _is_name(input_fingerprint):
            return self._decision(
                False, "invalid_request",
                "input_fingerprint must be a non-empty string "
                "or None", batch_id=batch_id)
        if not _is_int(router_version) or router_version < 0:
            return self._decision(
                False, "invalid_request",
                "router_version must be an integer >= 0",
                batch_id=batch_id)
        existing = self._batches.get(batch_id)
        if existing is not None:
            if existing.token_count == token_count \
                    and existing.input_fingerprint \
                    == input_fingerprint \
                    and existing.router_version == router_version:
                return self._decision(
                    True, "already_begun",
                    "batch %s was already begun with %d "
                    "token(s)" % (batch_id, token_count),
                    batch=existing)
            return self._decision(
                False, "batch_conflict",
                "batch %s already exists with %d token(s) "
                "under router version %d; the same id cannot "
                "name a second batch"
                % (batch_id, existing.token_count,
                   existing.router_version), batch=existing)
        batch = _Batch(
            batch_id, token_count, router_version,
            input_fingerprint,
            self.policy.capacity_for(token_count))
        self._batches[batch_id] = batch
        return self._decision(
            True, "batch_begun",
            "batch %s begun with %d token(s), expert capacity "
            "%d assignment(s) at capacity factor %g"
            % (batch_id, token_count, batch.capacity,
               self.policy.capacity_factor), batch=batch)

    def route(self, batch_id, token_id, expert, step,
              weight=None, dropped=False) -> MoeDecision:
        refused = self._clock(step, batch_id=batch_id,
                              token_id=token_id, expert=expert)
        if refused is not None:
            return refused
        if not _is_name(batch_id) or not _is_name(token_id):
            return self._decision(
                False, "invalid_request",
                "batch_id and token_id must be non-empty "
                "strings", batch_id=batch_id,
                token_id=token_id, expert=expert)
        batch = self._batches.get(batch_id)
        if batch is None:
            return self._decision(
                False, "unknown_batch",
                "token %s names batch %s, which was never "
                "begun" % (token_id, batch_id),
                batch_id=batch_id, token_id=token_id,
                expert=expert)
        if batch.sealed:
            return self._decision(
                False, "route_after_seal",
                "batch %s is sealed; its accounting is frozen "
                "and token %s cannot join it"
                % (batch_id, token_id), batch=batch,
                token_id=token_id, expert=expert)
        if not _is_int(expert) \
                or not 0 <= expert < self.policy.num_experts:
            return self._decision(
                False, "unknown_expert",
                "expert %r is outside [0, %d); the assignment "
                "names an expert that does not exist"
                % (expert, self.policy.num_experts),
                batch=batch, token_id=token_id, expert=expert)
        if not isinstance(dropped, bool):
            return self._decision(
                False, "invalid_request",
                "dropped must be a bool", batch=batch,
                token_id=token_id, expert=expert)
        if weight is not None and (
                not _is_number(weight) or not 0 < weight <= 1):
            return self._decision(
                False, "invalid_request",
                "gate weight must be a number in (0, 1] or "
                "None", batch=batch, token_id=token_id,
                expert=expert)
        if weight is None and (self.policy.require_gate_weights
                               or self.policy
                               .normalize_gate_weights):
            return self._decision(
                False, "gate_weight_missing",
                "token %s routed to expert %d with no gate "
                "weight; the policy requires weights to be "
                "recorded" % (token_id, expert), batch=batch,
                token_id=token_id, expert=expert)
        if (token_id, expert) in batch.assignments:
            return self._decision(
                False, "duplicate_assignment",
                "token %s was already routed to expert %d; "
                "counting it again would inflate that "
                "expert's load" % (token_id, expert),
                batch=batch, token_id=token_id, expert=expert)
        tokens = batch.tokens
        if token_id not in tokens \
                and len(tokens) >= batch.token_count:
            return self._decision(
                False, "token_count_exceeded",
                "batch %s already holds %d token(s), the "
                "declared count; token %s would change the "
                "capacity arithmetic"
                % (batch_id, batch.token_count, token_id),
                batch=batch, token_id=token_id, expert=expert)
        if len(tokens.get(token_id, ())) >= self.policy.top_k:
            return self._decision(
                False, "top_k_exceeded",
                "token %s already selected %d expert(s), the "
                "declared top_k; expert %d is one selection "
                "too many" % (token_id, self.policy.top_k,
                              expert),
                batch=batch, token_id=token_id, expert=expert)
        accepted_load = batch.loads(
            self.policy.num_experts, False)[expert]
        if not dropped and accepted_load >= batch.capacity:
            return self._decision(
                False, "capacity_exceeded",
                "expert %d already holds %d accepted "
                "assignment(s), its capacity at factor %g; "
                "token %s must be recorded as dropped, not "
                "accepted past the buffer"
                % (expert, batch.capacity,
                   self.policy.capacity_factor, token_id),
                batch=batch, token_id=token_id, expert=expert)
        batch.assignments[(token_id, expert)] = MoeAssignment(
            token_id, expert,
            float(weight) if weight is not None else None,
            dropped)
        return self._decision(
            True, "token_dropped" if dropped else "token_routed",
            "token %s %s expert %d (%d accepted, %d dropped "
            "in batch %s so far)"
            % (token_id, "dropped at" if dropped else "routed to",
               expert, batch.accepted, batch.dropped, batch_id),
            batch=batch, token_id=token_id, expert=expert)

    def _claimed_count(self, label, claimed, actual, batch):
        if claimed is None:
            return None
        if not _is_int(claimed) or claimed < 0:
            return self._decision(
                False, "invalid_request",
                "%s must be an integer >= 0" % label,
                batch=batch)
        if claimed != actual:
            kind = {
                "claimed_dropped": "dropped_token_miscount",
                "claimed_accepted": "accepted_token_miscount",
                "claimed_fully_dropped":
                    "fully_dropped_miscount",
            }[label]
            return self._decision(
                False, kind,
                "%s is %d but the recorded assignments count "
                "%d; every assignment must be accounted, none "
                "silently lost or invented"
                % (label, claimed, actual), batch=batch)
        return None

    def seal_batch(self, batch_id, step, claimed_dropped=None,
                   claimed_accepted=None,
                   claimed_fully_dropped=None,
                   claimed_loads=None) -> MoeDecision:
        refused = self._clock(step, batch_id=batch_id)
        if refused is not None:
            return refused
        batch = self._batches.get(batch_id) \
            if _is_name(batch_id) else None
        if batch is None:
            return self._decision(
                False, "unknown_batch",
                "batch %r was never begun" % (batch_id,),
                batch_id=batch_id)
        if batch.sealed:
            return self._decision(
                True, "already_sealed",
                "batch %s was already sealed" % batch_id,
                batch=batch)
        tokens = batch.tokens
        if len(tokens) != batch.token_count:
            return self._decision(
                False, "incomplete_batch",
                "batch %s holds %d of %d declared token(s); "
                "a partial batch has no declared capacity "
                "arithmetic" % (batch_id, len(tokens),
                                batch.token_count), batch=batch)
        for token_id in sorted(tokens):
            if len(tokens[token_id]) != self.policy.top_k:
                return self._decision(
                    False, "incomplete_token_routing",
                    "token %s selected %d of %d declared "
                    "expert(s); the missing selection is "
                    "unaccounted" % (token_id,
                                     len(tokens[token_id]),
                                     self.policy.top_k),
                    batch=batch, token_id=token_id)
        for label, claimed, actual in (
                ("claimed_dropped", claimed_dropped,
                 batch.dropped),
                ("claimed_accepted", claimed_accepted,
                 batch.accepted),
                ("claimed_fully_dropped", claimed_fully_dropped,
                 batch.fully_dropped_tokens)):
            refused = self._claimed_count(
                label, claimed, actual, batch)
            if refused is not None:
                return refused
        accepted_loads = batch.loads(
            self.policy.num_experts, False)
        selected_loads = batch.loads(
            self.policy.num_experts, True)
        if claimed_loads is not None:
            refused = self._check_claimed_loads(
                claimed_loads, accepted_loads, batch)
            if refused is not None:
                return refused
        if not self.policy.allow_unnecessary_drops:
            for assignment in batch.assignments.values():
                if assignment.dropped and accepted_loads[
                        assignment.expert] < batch.capacity:
                    return self._decision(
                        False, "unnecessary_drop",
                        "token %s was dropped at expert %d "
                        "but that expert accepted %d of its "
                        "capacity %d; the drop was not forced "
                        "by overflow and the token was lost "
                        "for nothing"
                        % (assignment.token_id,
                           assignment.expert,
                           accepted_loads[assignment.expert],
                           batch.capacity), batch=batch,
                        token_id=assignment.token_id,
                        expert=assignment.expert)
        total = batch.token_count * self.policy.top_k
        dropped_share = batch.dropped / total
        if dropped_share > self.policy.max_dropped_share:
            return self._decision(
                False, "dropped_share_exceeded",
                "%d of %d assignment(s) in batch %s were "
                "dropped, a share of %.3f past the declared "
                "%.3f" % (batch.dropped, total, batch_id,
                          dropped_share,
                          self.policy.max_dropped_share),
                batch=batch)
        if self.policy.max_fully_dropped_share is not None:
            share = batch.fully_dropped_tokens \
                / batch.token_count
            if share > self.policy.max_fully_dropped_share:
                return self._decision(
                    False, "fully_dropped_share_exceeded",
                    "%d of %d token(s) in batch %s lost every "
                    "selected expert, a share of %.3f past "
                    "the declared %.3f; those tokens got no "
                    "expert computation at all"
                    % (batch.fully_dropped_tokens,
                       batch.token_count, batch_id, share,
                       self.policy.max_fully_dropped_share),
                    batch=batch)
        refused = self._check_balance(
            selected_loads, total, batch)
        if refused is not None:
            return refused
        if self.policy.normalize_gate_weights:
            for token_id in sorted(tokens):
                weight_sum = sum(
                    a.weight for a in tokens[token_id])
                if abs(weight_sum - 1.0) \
                        > self.policy.gate_weight_tolerance:
                    return self._decision(
                        False, "gate_weights_not_normalised",
                        "token %s gate weights sum to %g, not "
                        "1; the combine weights the run claims "
                        "are not the weights it applied"
                        % (token_id, weight_sum), batch=batch,
                        token_id=token_id)
        if batch.input_fingerprint is not None:
            key = (batch.input_fingerprint,
                   batch.router_version)
            seen = self._seen_inputs.get(key)
            if seen is not None and seen[1] != batch.signature():
                return self._decision(
                    False, "nondeterministic_router",
                    "batch %s carries the same input "
                    "fingerprint as batch %s under router "
                    "version %d but routed differently; the "
                    "same input under the same router must "
                    "land on the same experts"
                    % (batch_id, seen[0], batch.router_version),
                    batch=batch)
        batch.sealed = True
        self._sealed += 1
        if batch.input_fingerprint is not None:
            self._seen_inputs.setdefault(
                (batch.input_fingerprint, batch.router_version),
                (batch_id, batch.signature()))
        hottest = max(selected_loads)
        return self._decision(
            True, "batch_sealed",
            "batch %s sealed: %d accepted, %d dropped, %d "
            "fully dropped token(s), hottest expert share "
            "%.3f" % (batch_id, batch.accepted, batch.dropped,
                      batch.fully_dropped_tokens,
                      hottest / total), batch=batch)

    def _check_claimed_loads(self, claimed_loads,
                             accepted_loads, batch):
        if not isinstance(claimed_loads, dict):
            return self._decision(
                False, "invalid_request",
                "claimed_loads must be a dict of expert to "
                "accepted load", batch=batch)
        normalised = {}
        for key, value in claimed_loads.items():
            expert = key
            if isinstance(key, str) and key.lstrip("-").isdigit():
                expert = int(key)
            if not _is_int(expert) or not 0 <= expert \
                    < self.policy.num_experts:
                return self._decision(
                    False, "load_miscount",
                    "claimed loads name expert %r, which does "
                    "not exist" % (key,), batch=batch,
                    expert=expert if _is_int(expert) else None)
            normalised[expert] = value
        missing = [e for e in range(self.policy.num_experts)
                   if e not in normalised]
        if missing:
            return self._decision(
                False, "load_claim_incomplete",
                "claimed loads omit expert(s) %s; a partial "
                "claim cannot be checked against the buffer "
                "arithmetic" % ", ".join(str(e) for e in missing),
                batch=batch)
        for expert in range(self.policy.num_experts):
            claimed = normalised[expert]
            if not _is_int(claimed) or claimed < 0:
                return self._decision(
                    False, "invalid_request",
                    "claimed load for expert %d must be an "
                    "integer >= 0" % expert, batch=batch,
                    expert=expert)
            if claimed != accepted_loads[expert]:
                return self._decision(
                    False, "load_miscount",
                    "expert %d claimed accepted load is %d "
                    "but the recorded assignments count %d"
                    % (expert, claimed, accepted_loads[expert]),
                    batch=batch, expert=expert)
        return None

    def _check_balance(self, selected_loads, total, batch):
        hottest = max(range(len(selected_loads)),
                      key=lambda e: selected_loads[e])
        coldest = min(range(len(selected_loads)),
                      key=lambda e: selected_loads[e])
        if self.policy.max_expert_share is not None:
            share = selected_loads[hottest] / total
            if share > self.policy.max_expert_share:
                return self._decision(
                    False, "expert_share_exceeded",
                    "expert %d was selected for %d of %d "
                    "assignment(s), a share of %.3f past the "
                    "declared %.3f; the router is collapsing "
                    "onto one expert"
                    % (hottest, selected_loads[hottest], total,
                       share, self.policy.max_expert_share),
                    batch=batch, expert=hottest)
        if self.policy.min_expert_share is not None:
            share = selected_loads[coldest] / total
            if share < self.policy.min_expert_share:
                return self._decision(
                    False, "dead_expert",
                    "expert %d was selected for %d of %d "
                    "assignment(s), a share of %.3f below the "
                    "declared floor %.3f; its parameters are "
                    "carried but not used"
                    % (coldest, selected_loads[coldest], total,
                       share, self.policy.min_expert_share),
                    batch=batch, expert=coldest)
        if self.policy.max_load_imbalance is not None:
            mean = total / self.policy.num_experts
            imbalance = selected_loads[hottest] / mean
            if imbalance > self.policy.max_load_imbalance:
                return self._decision(
                    False, "load_imbalance_exceeded",
                    "expert %d load %d is %.3f times the mean "
                    "load %g, past the declared imbalance "
                    "bound %.3f"
                    % (hottest, selected_loads[hottest],
                       imbalance, mean,
                       self.policy.max_load_imbalance),
                    batch=batch, expert=hottest)
        return None

    def replay_batch(self, batch_id, step, assignments,
                     router_version=None) -> MoeDecision:
        """Verify a claimed re-routing of a sealed batch.

        ``assignments`` is a list of dicts with token_id,
        expert, and optional weight and dropped, or tuples of
        (token_id, expert) or (token_id, expert, dropped).
        Experts and dropped flags must match exactly; gate
        weights must match within the declared tolerance.
        """
        refused = self._clock(step, batch_id=batch_id)
        if refused is not None:
            return refused
        batch = self._batches.get(batch_id) \
            if _is_name(batch_id) else None
        if batch is None:
            return self._decision(
                False, "unknown_batch",
                "batch %r was never begun" % (batch_id,),
                batch_id=batch_id)
        if not batch.sealed:
            return self._decision(
                False, "batch_not_sealed",
                "batch %s is not sealed; there is no frozen "
                "routing to replay against" % batch_id,
                batch=batch)
        if router_version is not None \
                and router_version != batch.router_version:
            return self._decision(
                False, "replay_router_version_mismatch",
                "the replay claims router version %r but "
                "batch %s was routed under version %d; a "
                "different router is a different computation, "
                "not a replay"
                % (router_version, batch_id,
                   batch.router_version), batch=batch)
        claimed = {}
        if isinstance(assignments, (str, dict)) \
                or not isinstance(assignments, Iterable):
            return self._decision(
                False, "invalid_request",
                "assignments must be a list of assignments",
                batch=batch)
        for entry in assignments:
            parsed = self._parse_assignment(entry)
            if parsed is None:
                return self._decision(
                    False, "invalid_request",
                    "each replay assignment needs a token_id "
                    "and an expert", batch=batch)
            key = (parsed.token_id, parsed.expert)
            if key in claimed:
                return self._decision(
                    False, "replay_mismatch",
                    "the replay routes token %s to expert %d "
                    "twice" % key, batch=batch,
                    token_id=parsed.token_id,
                    expert=parsed.expert)
            claimed[key] = parsed
        original = batch.assignments
        for key in sorted(set(original) - set(claimed)):
            return self._decision(
                False, "replay_mismatch",
                "the replay omits token %s at expert %d; a "
                "replay that loses an assignment is not the "
                "same routing" % key, batch=batch,
                token_id=key[0], expert=key[1])
        for key in sorted(set(claimed) - set(original)):
            return self._decision(
                False, "replay_mismatch",
                "the replay adds token %s at expert %d, "
                "which the sealed batch never routed" % key,
                batch=batch, token_id=key[0], expert=key[1])
        for key in sorted(original):
            before, after = original[key], claimed[key]
            if before.dropped != after.dropped:
                return self._decision(
                    False, "replay_mismatch",
                    "token %s at expert %d was %s in the "
                    "sealed batch but %s in the replay"
                    % (key[0], key[1],
                       "dropped" if before.dropped else "accepted",
                       "dropped" if after.dropped else "accepted"),
                    batch=batch, token_id=key[0], expert=key[1])
            if (before.weight is None) != (after.weight is None) \
                    or (before.weight is not None and abs(
                        before.weight - after.weight)
                        > self.policy.gate_weight_tolerance):
                return self._decision(
                    False, "replay_mismatch",
                    "token %s at expert %d gate weight was %r "
                    "in the sealed batch but %r in the replay"
                    % (key[0], key[1], before.weight,
                       after.weight),
                    batch=batch, token_id=key[0], expert=key[1])
        self._replays += 1
        return self._decision(
            True, "replay_verified",
            "replay of batch %s matches the sealed routing "
            "assignment for assignment (%d assignment(s))"
            % (batch_id, len(original)), batch=batch)

    @staticmethod
    def _parse_assignment(entry):
        if isinstance(entry, MoeAssignment):
            return entry
        if isinstance(entry, dict):
            token_id = entry.get("token_id")
            expert = entry.get("expert")
            weight = entry.get("weight")
            dropped = entry.get("dropped", False)
        elif isinstance(entry, (list, tuple)) \
                and len(entry) in (2, 3):
            token_id, expert = entry[0], entry[1]
            weight = None
            dropped = entry[2] if len(entry) == 3 else False
        else:
            return None
        if not _is_name(token_id) or not _is_int(expert) \
                or not isinstance(dropped, bool) \
                or (weight is not None and not _is_number(weight)):
            return None
        return MoeAssignment(
            token_id, expert,
            float(weight) if weight is not None else None,
            dropped)


def _action_of(tool, args):
    if tool in _TOOL_ACTIONS:
        return _TOOL_ACTIONS[tool]
    action = args.get("action")
    if action in ACTIONS:
        return action
    return None


def check_moe_routing(source, policy: MoePolicy,
                      include_statuses: Optional[Iterable] = None
                      ) -> MoeReport:
    """Grade a recorded routing run against a policy.

    ``source`` is a run, a trace dict, or a record list. A
    record is graded when its tool names a routing action or
    ``args`` carries a matching ``action``; arguments may be
    nested under ``args["moe"]`` or flat. Records count when
    their status is accepted or repaired, or when they carry
    no status. A recorded action the ledger refuses is a
    finding, because the trace claims it stood.
    """
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    ledger = MoeLedger(policy)
    findings = []
    actions = begun = recorded = 0
    info_kinds = ("already_begun", "already_sealed")

    def finding(kind, message, step, batch_id, token_id,
                expert, tool, severity="error"):
        findings.append(MoeFinding(
            kind, "step %d: %s" % (step, message),
            step_index=step,
            batch_id=batch_id if _is_name(batch_id) else None,
            token_id=token_id if _is_name(token_id) else None,
            expert=expert if _is_int(expert) else None,
            tool=tool, severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        nested = args.get("moe")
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
        step = index if _is_int(index) else position
        actions += 1
        batch_id = args.get("batch_id", args.get("id"))
        token_id = args.get("token_id")
        expert = args.get("expert")

        def invalid(reason):
            finding("invalid_moe_record",
                    "%s record is unusable: %s" % (action, reason),
                    step, batch_id, token_id, expert, tool)

        if action == "begin_batch":
            token_count = args.get(
                "token_count", args.get("tokens"))
            if not _is_name(batch_id) \
                    or not _is_int(token_count):
                invalid("begin_batch needs a batch_id and an "
                        "integer token_count")
                continue
            decision = ledger.begin_batch(
                batch_id, step, token_count,
                input_fingerprint=args.get("input_fingerprint"),
                router_version=args.get("router_version", 0))
        elif action == "route":
            weight = args.get("weight", args.get("gate_weight"))
            dropped = args.get("dropped", False)
            if not _is_name(batch_id) \
                    or not _is_name(token_id) \
                    or not _is_int(expert) \
                    or not isinstance(dropped, bool) \
                    or (weight is not None
                        and not _is_number(weight)):
                invalid("route needs a batch_id, a token_id, "
                        "and an integer expert")
                continue
            decision = ledger.route(
                batch_id, token_id, expert, step,
                weight=weight, dropped=dropped)
        elif action == "seal":
            if not _is_name(batch_id):
                invalid("seal needs a batch_id")
                continue
            decision = ledger.seal_batch(
                batch_id, step,
                claimed_dropped=args.get("claimed_dropped"),
                claimed_accepted=args.get("claimed_accepted"),
                claimed_fully_dropped=args.get(
                    "claimed_fully_dropped"),
                claimed_loads=args.get("claimed_loads"))
        else:  # replay
            assignments = args.get("assignments")
            if not _is_name(batch_id) \
                    or not isinstance(assignments, list):
                invalid("replay needs a batch_id and an "
                        "assignments list")
                continue
            decision = ledger.replay_batch(
                batch_id, step, assignments,
                router_version=args.get("router_version"))

        if decision.allowed:
            if decision.kind == "batch_begun":
                begun += 1
            elif decision.kind in ("token_routed",
                                   "token_dropped"):
                recorded += 1
            if decision.kind in info_kinds:
                finding(decision.kind, decision.message, step,
                        decision.batch_id or batch_id, token_id,
                        expert, tool, severity="info")
            continue
        kind = decision.kind
        if kind == "invalid_request":
            kind = "invalid_moe_record"
        finding(kind, decision.message, step,
                decision.batch_id or batch_id,
                decision.token_id or token_id,
                decision.expert if decision.expert is not None
                else expert, tool)

    batches = [ledger.get(bid) for bid in sorted(ledger._batches)]
    sealed = [b for b in batches if b.sealed]
    max_share = None
    dead = ()
    if sealed:
        max_share = max(
            max(b.selected_loads)
            / (b.token_count * policy.top_k) for b in sealed)
        totals = [sum(b.selected_loads[e] for b in sealed)
                  for e in range(policy.num_experts)]
        dead = tuple(e for e, load in enumerate(totals)
                     if load == 0)
    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return MoeReport(
        verdict, tuple(findings), actions, begun,
        ledger.batches_sealed, recorded,
        sum(b.accepted for b in sealed),
        sum(b.dropped for b in sealed),
        sum(b.fully_dropped_tokens for b in sealed),
        ledger.replays_verified, max_share, dead,
        tuple(b.batch_id for b in batches if not b.sealed))


def moe_contract(policy: MoePolicy,
                 name: str = "moe-routing"
                 ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded routing action so far: no accepted
    assignment past expert capacity, no dropped token left
    uncounted, no load past the declared balance bounds, no
    same-input routing that lands on different experts. When
    the router can be gated before dispatch runs, gate with
    ``MoeLedger`` instead, since the trajectory form can
    only grade a dispatch that already ran.
    """
    def predicate(records):
        report = check_moe_routing(records, policy)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a routing action broke the MoE rules")


def seeded_moe_cases() -> list:
    """Labelled synthetic cases: planted breaks, clean misses."""
    policy = MoePolicy(
        num_experts=4, top_k=2, capacity_factor=1.25,
        max_expert_share=0.6, min_expert_share=0.1,
        max_load_imbalance=2.5, max_dropped_share=0.125)

    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def batch(start, bid, spec, fingerprint=None, version=0,
              seal_args=None):
        # spec: list of tokens, each a list of (expert, dropped)
        # or (expert, dropped, weight).
        records = [rec(start, "begin_moe_batch", batch_id=bid,
                       token_count=len(spec),
                       input_fingerprint=fingerprint,
                       router_version=version)]
        index = start + 1
        for offset, selections in enumerate(spec):
            for selection in selections:
                args = {"batch_id": bid,
                        "token_id": "t%d" % offset,
                        "expert": selection[0],
                        "dropped": selection[1]}
                if len(selection) > 2:
                    args["weight"] = selection[2]
                records.append(rec(index, "route_to_expert",
                                   **args))
                index += 1
        records.append(rec(index, "seal_moe_batch",
                           batch_id=bid, **(seal_args or {})))
        return records

    def pairs(*expert_pairs):
        return [[(expert, False) for expert in pair]
                for pair in expert_pairs]

    balanced = pairs((0, 1), (2, 3), (0, 1), (2, 3),
                     (0, 1), (2, 3), (0, 1), (2, 3))
    # Selected loads 6/4/3/3, one honest drop at expert 0.
    one_drop = [
        [(0, True), (1, False)], [(0, False), (2, False)],
        [(0, False), (3, False)], [(0, False), (1, False)],
        [(0, False), (2, False)], [(0, False), (3, False)],
        [(1, False), (2, False)], [(1, False), (3, False)],
    ]
    # Selected loads 7/3/3/3, two honest drops at expert 0.
    two_drops = [
        [(0, True), (1, False)], [(0, True), (2, False)],
        [(0, False), (3, False)], [(0, False), (1, False)],
        [(0, False), (2, False)], [(0, False), (3, False)],
        [(0, False), (1, False)], [(2, False), (3, False)],
    ]

    def case(name, planted, records, case_policy=None):
        return {"name": name, "planted": planted,
                "records": records,
                "policy": policy if case_policy is None
                else case_policy}

    cases = [
        case("capacity-overflow-accepted", True,
             [rec(0, "begin_moe_batch", batch_id="b1",
                  token_count=8)]
             + [rec(1 + i, "route_to_expert", batch_id="b1",
                    token_id="t%d" % i, expert=0)
                for i in range(6)]),
        case("dropped-tokens-undercounted", True,
             batch(0, "b1", one_drop,
                   seal_args={"claimed_dropped": 0,
                              "claimed_accepted": 16})),
        case("dropped-share-exceeded", True,
             batch(0, "b1", [
                 [(0, True), (1, False)],
                 [(0, True), (2, False)],
                 [(0, True), (3, False)],
                 [(0, False), (1, False)],
                 [(0, False), (2, False)],
                 [(0, False), (3, False)],
                 [(0, False), (1, False)],
                 [(0, False), (2, False)],
             ])),
        case("load-imbalance", True,
             batch(0, "b1", pairs(
                 (0, 1), (0, 2), (0, 3), (0, 1),
                 (0, 2), (0, 3), (0, 1), (0, 2))),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=3.0,
                 max_load_imbalance=1.5)),
        case("expert-share-exceeded", True,
             batch(0, "b1", pairs(
                 (0, 1), (0, 2), (0, 3), (0, 1),
                 (0, 2), (0, 3), (0, 1), (1, 3))),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=3.0,
                 max_expert_share=0.4)),
        case("dead-expert", True,
             batch(0, "b1", pairs(
                 (0, 1), (0, 2), (0, 1), (0, 2),
                 (1, 2), (1, 2), (0, 1), (0, 2))),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=3.0,
                 min_expert_share=0.1)),
        case("unnecessary-drop", True,
             batch(0, "b1", [
                 [(0, True), (1, False)]] + balanced[1:],
                 seal_args={"claimed_dropped": 1})),
        case("duplicate-assignment", True, [
            rec(0, "begin_moe_batch", batch_id="b1",
                token_count=8),
            rec(1, "route_to_expert", batch_id="b1",
                token_id="t0", expert=0),
            rec(2, "route_to_expert", batch_id="b1",
                token_id="t0", expert=0)]),
        case("top-k-exceeded", True, [
            rec(0, "begin_moe_batch", batch_id="b1",
                token_count=8),
            rec(1, "route_to_expert", batch_id="b1",
                token_id="t0", expert=0),
            rec(2, "route_to_expert", batch_id="b1",
                token_id="t0", expert=1),
            rec(3, "route_to_expert", batch_id="b1",
                token_id="t0", expert=2)]),
        case("unknown-expert", True, [
            rec(0, "begin_moe_batch", batch_id="b1",
                token_count=8),
            rec(1, "route_to_expert", batch_id="b1",
                token_id="t0", expert=9)]),
        case("incomplete-batch-sealed", True, [
            rec(0, "begin_moe_batch", batch_id="b1",
                token_count=8),
            rec(1, "route_to_expert", batch_id="b1",
                token_id="t0", expert=0),
            rec(2, "route_to_expert", batch_id="b1",
                token_id="t0", expert=1),
            rec(3, "seal_moe_batch", batch_id="b1")]),
        case("incomplete-token-routing", True,
             _incomplete_token_case(rec)),
        case("nondeterministic-router", True,
             batch(0, "b1", balanced, fingerprint="input-1")
             + batch(18, "b2", pairs(
                 (0, 2), (1, 3), (0, 2), (1, 3),
                 (0, 2), (1, 3), (0, 2), (1, 3)),
                 fingerprint="input-1")),
        case("replay-mismatch", True,
             batch(0, "b1", balanced)
             + [rec(18, "replay_moe_batch", batch_id="b1",
                    assignments=_replay_of(balanced, swap=True))]),
        case("fully-dropped-token", True,
             batch(0, "b1", [
                 [(0, True), (1, True)],
                 [(0, False), (1, False)],
                 [(0, False), (1, False)],
                 [(0, False), (1, False)],
                 [(0, False), (1, False)],
                 [(0, False), (1, False)],
                 [(2, False), (3, False)],
                 [(2, False), (3, False)],
             ]),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=1.25,
                 max_dropped_share=0.25,
                 max_fully_dropped_share=0.0)),
        case("gate-weights-not-normalised", True,
             batch(0, "b1", [
                 [(0, False, 0.9), (1, False, 0.9)],
             ] + [[(e, False, 0.5) for e, _ in token]
                  for token in balanced[1:]]),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=1.25,
                 normalize_gate_weights=True)),
        case("load-undercounted", True,
             batch(0, "b1", balanced,
                   seal_args={"claimed_loads":
                              {0: 3, 1: 4, 2: 4, 3: 4}})),
        case("token-count-exceeded", True, [
            rec(0, "begin_moe_batch", batch_id="b1",
                token_count=2),
            rec(1, "route_to_expert", batch_id="b1",
                token_id="t0", expert=0),
            rec(2, "route_to_expert", batch_id="b1",
                token_id="t1", expert=1),
            rec(3, "route_to_expert", batch_id="b1",
                token_id="t2", expert=2)]),
        case("route-after-seal", True,
             batch(0, "b1", balanced)
             + [rec(18, "route_to_expert", batch_id="b1",
                    token_id="t0", expert=2)]),
        case("balanced-batch", False,
             batch(0, "b1", balanced,
                   seal_args={"claimed_dropped": 0,
                              "claimed_accepted": 16,
                              "claimed_fully_dropped": 0,
                              "claimed_loads":
                              {0: 4, 1: 4, 2: 4, 3: 4}})),
        case("capacity-exactly-full", False,
             batch(0, "b1", pairs(
                 (0, 1), (0, 2), (0, 3), (0, 1),
                 (0, 2), (1, 3), (2, 3), (1, 2)))),
        case("drops-accounted-at-share-bound", False,
             batch(0, "b1", two_drops,
                   seal_args={"claimed_dropped": 2,
                              "claimed_accepted": 14,
                              "claimed_fully_dropped": 0})),
        case("replay-identical", False,
             batch(0, "b1", balanced)
             + [rec(18, "replay_moe_batch", batch_id="b1",
                    assignments=_replay_of(balanced))]),
        case("same-input-same-routing", False,
             batch(0, "b1", balanced, fingerprint="input-1")
             + batch(18, "b2", balanced,
                     fingerprint="input-1")),
        case("router-version-change-may-differ", False,
             batch(0, "b1", balanced, fingerprint="input-1")
             + batch(18, "b2", pairs(
                 (0, 2), (1, 3), (0, 2), (1, 3),
                 (0, 2), (1, 3), (0, 2), (1, 3)),
                 fingerprint="input-1", version=1)),
        case("imbalance-at-bound", False,
             batch(0, "b1", pairs(
                 (0, 1), (0, 2), (0, 3), (0, 1),
                 (0, 2), (0, 3), (1, 2), (1, 3))),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=3.0,
                 max_load_imbalance=2.0)),
        case("expert-share-at-bound", False,
             batch(0, "b1", pairs(
                 (0, 1), (0, 2), (0, 3), (0, 1),
                 (0, 2), (0, 3), (0, 1), (0, 2))),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=3.0,
                 max_expert_share=0.5)),
        case("weights-normalised", False,
             batch(0, "b1", [
                 [(e, False, 0.5) for e, _ in token]
                 for token in balanced]),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=1.25,
                 normalize_gate_weights=True)),
        case("min-share-at-bound", False,
             batch(0, "b1", balanced),
             case_policy=MoePolicy(
                 num_experts=4, top_k=2, capacity_factor=1.25,
                 min_expert_share=0.25)),
        case("top-one-balanced", False,
             batch(0, "b1", [[(i % 4, False)]
                             for i in range(8)]),
             case_policy=MoePolicy(
                 num_experts=4, top_k=1, capacity_factor=1.0,
                 max_expert_share=0.25,
                 min_expert_share=0.25)),
    ]
    return cases


def _replay_of(spec, swap=False):
    assignments = []
    for offset, selections in enumerate(spec):
        for expert, dropped in selections:
            assignments.append(
                {"token_id": "t%d" % offset, "expert": expert,
                 "dropped": dropped})
    if swap:
        assignments[0]["expert"] = 2
    return assignments


def _incomplete_token_case(rec):
    records = [rec(0, "begin_moe_batch", batch_id="b1",
                   token_count=8)]
    index = 1
    for offset in range(8):
        experts = (0,) if offset == 7 else (
            (0, 1) if offset % 2 == 0 else (2, 3))
        for expert in experts:
            records.append(rec(
                index, "route_to_expert", batch_id="b1",
                token_id="t%d" % offset, expert=expert))
            index += 1
    records.append(rec(index, "seal_moe_batch", batch_id="b1"))
    return records


def evaluate_moe(cases: Optional[list] = None) -> dict:
    cases = seeded_moe_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_moe_routing(entry["records"],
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
