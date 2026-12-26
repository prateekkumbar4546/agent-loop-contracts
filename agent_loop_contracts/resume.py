"""Checkpoint and resume contracts: a resumed run is the same run.

Loops crash, deploy, and restart. The resume path is where quiet
damage happens. The checkpoint restores a state that is almost the
state the run left, so a refund is computed against a balance that
was already spent. The step counter restarts, so steps are replayed
or skipped. The budget governor starts fresh, so a run that had
already spent most of its envelope gets a second full envelope. The
effect ledger is empty, so a charge that already stood is issued
again under the same idempotency key. Every resumed state can be
legal on its own. The harm is that the resumed run is not the run
that was checkpointed, and no invariant on one state can see it.

A ``Checkpoint`` is a claim about a run at a point in it: the run
id, the next step index, the state, the tokens and cost already
spent, and the idempotency keys of effects that already stood. The
claim carries a fingerprint over all of it, chained to the previous
checkpoint fingerprint when there is one, so editing the stored
state or counters after capture breaks verification instead of
quietly redefining where the run left off.

``check_resume`` grades a resumed segment against that claim:

- Integrity. The checkpoint fingerprint must verify, and its schema
  version must be one this library understands.
- State continuity. The first resumed step must start from the
  checkpoint state, key for key and type for type, apart from
  volatile keys the caller names, such as a clock reading. Each
  later step must start where the previous step ended.
- Step continuity. In global index mode the first resumed index
  must be exactly the checkpoint next step: lower is a replay,
  higher is a skip, and a gap or repeat inside the segment is a
  finding either way. Local index mode is for a runner whose
  records restart at zero; the offset is the checkpoint next step.
- Budget carryover. Token, cost, and step caps are checked against
  checkpoint spend plus resumed spend, so a fresh governor cannot
  hand the run a second envelope. When a step records cumulative
  counters in its arguments, they must agree with checkpoint plus
  segment; a lower cumulative total is a budget reset.
- Effect carryover. A resumed step must not re-issue an idempotency
  key the checkpoint says already stood, unless the caller declares
  that key safe to replay because the server dedupes it.
- Identity. A step that records a run id must record this run id.

``check_resume_equivalence`` grades the whole split: the segment
before the checkpoint, the checkpoint, and the resumed segment. The
checkpoint must match where the first segment actually ended, in
state, counters, effect keys, and next step, and the resumed
segment must then continue it. That is the statement worth making:
the split run is equivalent to the uninterrupted run, at every
seam that was recorded.

``resume_contract`` packages the resumed-segment check as a
trajectory contract, so a runner resuming from a checkpoint rolls
back the first step that drifts, replays, or overspends the carried
envelope. ``Checkpoint.from_run`` captures a checkpoint from a run
or trace, and ``checkpoint.advance(segment)`` captures the next
checkpoint in the chain after a resumed segment.

Honest limits. The fingerprint is tamper evidence, not a signature:
anyone who can edit the checkpoint can recompute it, so store
checkpoints where the loop cannot rewrite its own history, or sign
the fingerprint outside this library. Equivalence is over recorded
steps, recorded counters, and recorded keys. An effect the first
segment fired without recording its key is invisible, exactly as in
the effect ledger. State comparison is exact apart from named
volatile keys; a state that legitimately changes shape across a
deploy needs those keys named, or a migration recorded as a step.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import DEFAULT_KEY_FIELD, _canonical, _field, _records_of

# Same convention as the other trajectory graders: denied, violated,
# and errored steps never stood, so they neither spend nor resume.
# A raw record with no status is counted.
DEFAULT_STATUSES = ("accepted", "repaired")

INDEX_MODES = ("global", "local")
SCHEMA_VERSION = 1

_EPSILON = 1e-9


def _check_number(name: str, value: Any, integer: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a number, got %r" % (name, value))
    if integer and int(value) != value:
        raise ValueError("%s must be a whole number, got %r" % (name, value))
    if value < 0:
        raise ValueError("%s must be >= 0, got %r" % (name, value))


def _key_set(value: Any, role: str) -> tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        value = (value,)
    keys = tuple(sorted(set(value)))
    for key in keys:
        if not key or not isinstance(key, str):
            raise ValueError("%s must be non-empty strings" % role)
    return keys


def checkpoint_state_fingerprint(state: dict) -> str:
    """Stable, type-sensitive fingerprint of one state dict.

    Dict order does not matter. ``1``, ``1.0``, ``True``, and ``"1"``
    fingerprint differently, because a resume that restores a flag
    as a count has not restored the state.
    """
    material = repr(_canonical(state))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class Checkpoint:
    """One run at one point: state, counters, effects, next step.

    Build with ``Checkpoint.capture`` or ``Checkpoint.from_run``, or
    directly; the fingerprint is computed at construction when not
    supplied. A supplied fingerprint is kept as supplied, so a
    checkpoint loaded from storage can be verified against what was
    stored. ``effect_keys`` are the idempotency keys of effects that
    already stood before this point.
    """

    run_id: str
    next_step: int
    state: dict
    tokens_spent: int = 0
    cost_spent_usd: float = 0.0
    effect_keys: tuple = ()
    previous_fingerprint: Optional[str] = None
    schema_version: int = SCHEMA_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.run_id or not isinstance(self.run_id, str):
            raise ValueError("run_id must be a non-empty string")
        _check_number("next_step", self.next_step, integer=True)
        object.__setattr__(self, "next_step", int(self.next_step))
        if not isinstance(self.state, dict):
            raise ValueError("checkpoint state must be a dict")
        object.__setattr__(self, "state", copy.deepcopy(self.state))
        _check_number("tokens_spent", self.tokens_spent, integer=True)
        object.__setattr__(self, "tokens_spent", int(self.tokens_spent))
        _check_number("cost_spent_usd", self.cost_spent_usd, integer=False)
        object.__setattr__(
            self, "effect_keys", _key_set(self.effect_keys, "effect keys")
        )
        if self.previous_fingerprint is not None and (
            not isinstance(self.previous_fingerprint, str)
            or not self.previous_fingerprint
        ):
            raise ValueError("previous_fingerprint must be a string or None")
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version < 1
        ):
            raise ValueError(
                "schema_version must be an int >= 1, got %r"
                % (self.schema_version,)
            )
        if not self.fingerprint:
            object.__setattr__(self, "fingerprint", self.compute_fingerprint())

    def compute_fingerprint(self) -> str:
        """Fingerprint over the whole claim, chained to the previous."""
        material = repr(
            _canonical(
                {
                    "run_id": self.run_id,
                    "next_step": self.next_step,
                    "state": self.state,
                    "tokens_spent": self.tokens_spent,
                    "cost_spent_usd": self.cost_spent_usd,
                    "effect_keys": list(self.effect_keys),
                    "previous_fingerprint": self.previous_fingerprint,
                    "schema_version": self.schema_version,
                }
            )
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]

    def verify(self) -> bool:
        """True when the stored fingerprint matches the claim."""
        return self.fingerprint == self.compute_fingerprint()

    @classmethod
    def capture(cls, run_id: str, next_step: int, state: dict, **kw: Any):
        """Capture a checkpoint; keyword arguments match the fields."""
        return cls(run_id=run_id, next_step=next_step, state=state, **kw)

    @classmethod
    def from_run(
        cls,
        source: Any,
        run_id: str,
        effect_key_field: str = DEFAULT_KEY_FIELD,
        include_statuses: Optional[Iterable[str]] = None,
    ) -> "Checkpoint":
        """Capture where a recorded run or trace actually ended.

        State is the last standing step's ``state_after``, or the
        initial state when no step stood. Counters sum the standing
        steps, effect keys collect their recorded idempotency keys,
        and the next step follows the last recorded index.
        """
        records = _standing(source, include_statuses)
        state = _initial_state(source)
        tokens = 0
        cost = 0.0
        keys = []
        next_step = 0
        for position, record in enumerate(records):
            after = _field(record, "state_after")
            if isinstance(after, dict):
                state = after
            tokens += _number(_field(record, "tokens"), 0)
            cost += _number(_field(record, "cost_usd"), 0.0)
            key = _effect_key(record, effect_key_field)
            if key is not None:
                keys.append(key)
            index = _field(record, "index")
            next_step = (
                index + 1
                if isinstance(index, int) and not isinstance(index, bool)
                else position + 1
            )
        return cls(
            run_id=run_id,
            next_step=next_step,
            state=copy.deepcopy(state),
            tokens_spent=int(tokens),
            cost_spent_usd=cost,
            effect_keys=tuple(keys),
        )

    def advance(
        self,
        source: Any,
        effect_key_field: str = DEFAULT_KEY_FIELD,
        include_statuses: Optional[Iterable[str]] = None,
    ) -> "Checkpoint":
        """Capture the next checkpoint after a resumed segment.

        Counters and effect keys carry over and add the segment, the
        next step advances by the standing steps, and the new
        fingerprint chains to this checkpoint. Grade the segment
        with ``check_resume`` first; advancing does not grade it.
        """
        records = _standing(source, include_statuses)
        state = self.state
        tokens = self.tokens_spent
        cost = self.cost_spent_usd
        keys = list(self.effect_keys)
        for record in records:
            after = _field(record, "state_after")
            if isinstance(after, dict):
                state = after
            tokens += _number(_field(record, "tokens"), 0)
            cost += _number(_field(record, "cost_usd"), 0.0)
            key = _effect_key(record, effect_key_field)
            if key is not None:
                keys.append(key)
        return Checkpoint(
            run_id=self.run_id,
            next_step=self.next_step + len(records),
            state=copy.deepcopy(state),
            tokens_spent=int(tokens),
            cost_spent_usd=cost,
            effect_keys=tuple(keys),
            previous_fingerprint=self.fingerprint,
            schema_version=self.schema_version,
        )

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "next_step": self.next_step,
            "state": copy.deepcopy(self.state),
            "tokens_spent": self.tokens_spent,
            "cost_spent_usd": self.cost_spent_usd,
            "effect_keys": list(self.effect_keys),
            "previous_fingerprint": self.previous_fingerprint,
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Checkpoint":
        if not isinstance(data, dict):
            raise ValueError(
                "checkpoint must be a dict, got %r" % type(data).__name__
            )
        known = {
            "run_id",
            "next_step",
            "state",
            "tokens_spent",
            "cost_spent_usd",
            "effect_keys",
            "previous_fingerprint",
            "schema_version",
            "fingerprint",
        }
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                "checkpoint has unknown fields: %s" % ", ".join(unknown)
            )
        for required in ("run_id", "next_step", "state"):
            if required not in data:
                raise ValueError("checkpoint is missing %r" % required)
        return cls(
            run_id=data["run_id"],
            next_step=data["next_step"],
            state=data["state"],
            tokens_spent=data.get("tokens_spent", 0),
            cost_spent_usd=data.get("cost_spent_usd", 0.0),
            effect_keys=data.get("effect_keys") or (),
            previous_fingerprint=data.get("previous_fingerprint"),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            fingerprint=data.get("fingerprint") or "",
        )


@dataclass(frozen=True)
class ResumeFinding:
    """One resume problem, attributed to a step when it has one."""

    contract: str
    kind: str
    message: str
    severity: str = "error"
    step: Optional[int] = None
    tool: Optional[str] = None
    detail: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "contract": self.contract,
            "kind": self.kind,
            "message": self.message,
            "severity": self.severity,
            "step": self.step,
            "tool": self.tool,
            "detail": self.detail,
        }


@dataclass
class ResumeReport:
    """Result of grading a resume, a split run, or a chain."""

    findings: list = field(default_factory=list)
    steps_checked: int = 0
    run_id: Optional[str] = None
    checkpoint_next_step: Optional[int] = None
    segment_tokens: int = 0
    segment_cost_usd: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_steps: int = 0

    def by_kind(self, kind: str) -> list:
        return [f for f in self.findings if f.kind == kind]

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def ok(self) -> bool:
        """True when no error-severity resume finding stands."""
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "run_id": self.run_id,
            "checkpoint_next_step": self.checkpoint_next_step,
            "steps_checked": self.steps_checked,
            "segment_tokens": self.segment_tokens,
            "segment_cost_usd": self.segment_cost_usd,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "total_steps": self.total_steps,
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        lines = [
            "run: %s (checkpoint next step %s)"
            % (self.run_id, self.checkpoint_next_step),
            "resumed steps checked: %d" % self.steps_checked,
            "tokens: %d segment, %d total"
            % (self.segment_tokens, self.total_tokens),
            "cost_usd: %r segment, %r total"
            % (self.segment_cost_usd, self.total_cost_usd),
            "findings: %d" % len(self.findings),
            "ok: %s" % self.ok,
        ]
        for finding in self.findings:
            lines.append(
                "  [%s/%s] %s: %s"
                % (
                    finding.severity,
                    finding.kind,
                    finding.contract,
                    finding.message,
                )
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class ResumeContract(TrajectoryContract):
    """A resume rule that is also a trajectory contract.

    Build these with ``resume_contract`` rather than directly. The
    predicate is wired in ``__post_init__`` so the contract the
    runner grades and the spec ``check_resume`` grades are the same
    object and cannot drift apart. The runner records local indexes
    starting at zero, so the default index mode is ``local``; grade
    recorded traces with global indexes through ``check_resume``
    with ``index_mode="global"``.
    """

    checkpoint: Optional[Checkpoint] = None
    max_total_tokens: Optional[int] = None
    max_total_cost_usd: Optional[float] = None
    max_total_steps: Optional[int] = None
    volatile_keys: tuple = ()
    allow_replay_of: tuple = ()
    effect_key_field: str = DEFAULT_KEY_FIELD
    run_id_field: str = "run_id"
    index_mode: str = "local"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.checkpoint, Checkpoint):
            raise ValueError("resume contract needs a Checkpoint")
        for name, integer in (
            ("max_total_tokens", True),
            ("max_total_cost_usd", False),
            ("max_total_steps", True),
        ):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, integer=integer)
                if integer:
                    object.__setattr__(self, name, int(value))
        object.__setattr__(
            self, "volatile_keys", _key_set(self.volatile_keys, "volatile keys")
        )
        object.__setattr__(
            self,
            "allow_replay_of",
            _key_set(self.allow_replay_of, "replayable keys"),
        )
        if not self.effect_key_field:
            raise ValueError("effect_key_field must not be empty")
        if not self.run_id_field:
            raise ValueError("run_id_field must not be empty")
        if self.index_mode not in INDEX_MODES:
            raise ValueError(
                "index_mode must be one of %r, got %r"
                % (INDEX_MODES, self.index_mode)
            )
        spec = self

        def predicate(records: list) -> Any:
            report = check_resume(records, [spec])
            for finding in report.errors:
                return finding.message
            return True

        object.__setattr__(self, "predicate", predicate)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "checkpoint": self.checkpoint.to_dict(),
            "max_total_tokens": self.max_total_tokens,
            "max_total_cost_usd": self.max_total_cost_usd,
            "max_total_steps": self.max_total_steps,
            "volatile_keys": list(self.volatile_keys),
            "allow_replay_of": list(self.allow_replay_of),
            "effect_key_field": self.effect_key_field,
            "run_id_field": self.run_id_field,
            "index_mode": self.index_mode,
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ResumeContract":
        return resume_contract(
            Checkpoint.from_dict(data["checkpoint"]),
            max_total_tokens=data.get("max_total_tokens"),
            max_total_cost_usd=data.get("max_total_cost_usd"),
            max_total_steps=data.get("max_total_steps"),
            volatile_keys=data.get("volatile_keys") or (),
            allow_replay_of=data.get("allow_replay_of") or (),
            effect_key_field=data.get("effect_key_field", DEFAULT_KEY_FIELD),
            run_id_field=data.get("run_id_field", "run_id"),
            index_mode=data.get("index_mode", "local"),
            severity=data.get("severity", "error"),
            name=data.get("name"),
        )


def resume_contract(
    checkpoint: Checkpoint,
    max_total_tokens: Optional[int] = None,
    max_total_cost_usd: Optional[float] = None,
    max_total_steps: Optional[int] = None,
    volatile_keys: Iterable[str] = (),
    allow_replay_of: Iterable[str] = (),
    effect_key_field: str = DEFAULT_KEY_FIELD,
    run_id_field: str = "run_id",
    index_mode: str = "local",
    severity: str = "error",
    name: Optional[str] = None,
) -> ResumeContract:
    """Hold a resumed segment to ``checkpoint``.

    Caps are totals across the whole run, checkpoint spend included,
    not a fresh envelope for the resumed segment. ``volatile_keys``
    are state keys allowed to differ at the seam, such as a clock.
    ``allow_replay_of`` names idempotency keys the server dedupes,
    so re-issuing them is a safe retry rather than a second effect.
    """
    if name is None:
        name = "resume(%s@%d)" % (checkpoint.run_id, checkpoint.next_step)
    return ResumeContract(
        name=name,
        predicate=lambda records: True,
        severity=severity,
        checkpoint=checkpoint,
        max_total_tokens=max_total_tokens,
        max_total_cost_usd=max_total_cost_usd,
        max_total_steps=max_total_steps,
        volatile_keys=tuple(volatile_keys),
        allow_replay_of=tuple(allow_replay_of),
        effect_key_field=effect_key_field,
        run_id_field=run_id_field,
        index_mode=index_mode,
    )


def _number(value: Any, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return value


def _standing(source: Any, include_statuses: Optional[Iterable[str]]) -> list:
    allowed = (
        tuple(include_statuses)
        if include_statuses is not None
        else DEFAULT_STATUSES
    )
    records = []
    for record in _records_of(source):
        status = _field(record, "status")
        if status is not None and status not in allowed:
            continue
        records.append(record)
    return records


def _initial_state(source: Any) -> dict:
    if isinstance(source, dict):
        state = source.get("initial_state")
    else:
        state = getattr(source, "initial_state", None)
    return copy.deepcopy(state) if isinstance(state, dict) else {}


def _effect_key(record: Any, field_name: str) -> Optional[str]:
    args = _field(record, "args")
    if not isinstance(args, dict):
        return None
    key = args.get(field_name)
    return key if isinstance(key, str) and key else None


def _drift_keys(expected: dict, actual: Any, volatile: tuple) -> list:
    """Top level keys where two states differ, type sensitively."""
    if not isinstance(actual, dict):
        return ["<state>"]
    skip = set(volatile)
    keys = (set(expected) | set(actual)) - skip
    drift = []
    for key in sorted(keys, key=str):
        if key not in expected or key not in actual:
            drift.append(str(key))
        elif _canonical(expected[key]) != _canonical(actual[key]):
            drift.append(str(key))
    return drift


def _specs(contracts: Any) -> list:
    if isinstance(contracts, ResumeContract):
        return [contracts]
    if isinstance(contracts, Checkpoint):
        return [resume_contract(contracts, index_mode="global")]
    specs = list(contracts)
    for spec in specs:
        if not isinstance(spec, ResumeContract):
            raise TypeError(
                "contracts must be ResumeContract instances, got %r"
                % type(spec).__name__
            )
    if not specs:
        raise ValueError("at least one resume contract is required")
    return specs


def _checkpoint_findings(spec: ResumeContract, report: ResumeReport) -> None:
    checkpoint = spec.checkpoint
    if checkpoint.schema_version != SCHEMA_VERSION:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="unsupported_schema",
                message=(
                    "checkpoint schema_version %d is not supported "
                    "(this library reads %d)"
                    % (checkpoint.schema_version, SCHEMA_VERSION)
                ),
                detail="schema_version=%d" % checkpoint.schema_version,
            )
        )
    if not checkpoint.verify():
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_tampered",
                message=(
                    "checkpoint fingerprint does not match its state, "
                    "counters, and effect keys; the stored checkpoint "
                    "was edited after capture or captured by other code"
                ),
                detail="fingerprint=%s" % checkpoint.fingerprint,
            )
        )


def _grade_segment(
    spec: ResumeContract, records: list, report: ResumeReport
) -> None:
    checkpoint = spec.checkpoint
    volatile = spec.volatile_keys
    segment_tokens = 0
    segment_cost = 0.0
    capped = set()
    cumulative_flagged = set()
    run_id_flagged = False
    previous_after = None
    first_recorded_index = None

    if not records:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="empty_resume",
                severity="info",
                message="no standing resumed steps to grade yet",
            )
        )

    for position, record in enumerate(records):
        tool = _field(record, "tool")
        recorded_index = _field(record, "index")
        if not (
            isinstance(recorded_index, int)
            and not isinstance(recorded_index, bool)
        ):
            recorded_index = None
        if spec.index_mode == "global":
            step = (
                recorded_index
                if recorded_index is not None
                else checkpoint.next_step + position
            )
        else:
            step = checkpoint.next_step + position

        # Step continuity.
        if position == 0:
            first_recorded_index = recorded_index
            if spec.index_mode == "global" and recorded_index is not None:
                if recorded_index < checkpoint.next_step:
                    report.findings.append(
                        ResumeFinding(
                            contract=spec.name,
                            kind="step_replay",
                            step=recorded_index,
                            tool=tool,
                            message=(
                                "resumed at step %d but the checkpoint "
                                "next step is %d; steps %d to %d run twice"
                                % (
                                    recorded_index,
                                    checkpoint.next_step,
                                    recorded_index,
                                    checkpoint.next_step - 1,
                                )
                            ),
                        )
                    )
                elif recorded_index > checkpoint.next_step:
                    report.findings.append(
                        ResumeFinding(
                            contract=spec.name,
                            kind="step_skip",
                            step=recorded_index,
                            tool=tool,
                            message=(
                                "resumed at step %d but the checkpoint "
                                "next step is %d; steps %d to %d never ran"
                                % (
                                    recorded_index,
                                    checkpoint.next_step,
                                    checkpoint.next_step,
                                    recorded_index - 1,
                                )
                            ),
                        )
                    )
        elif recorded_index is not None and first_recorded_index is not None:
            expected_index = first_recorded_index + position
            if recorded_index > expected_index:
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="index_gap",
                        step=recorded_index,
                        tool=tool,
                        message=(
                            "step index jumps from %d to %d inside the "
                            "resumed segment"
                            % (expected_index - 1, recorded_index)
                        ),
                    )
                )
            elif recorded_index < expected_index:
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="index_repeat",
                        step=recorded_index,
                        tool=tool,
                        message=(
                            "step index %d repeats or goes backwards "
                            "inside the resumed segment (expected %d)"
                            % (recorded_index, expected_index)
                        ),
                    )
                )

        # State continuity.
        before = _field(record, "state_before")
        if position == 0:
            drift = _drift_keys(checkpoint.state, before, volatile)
            if drift:
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="state_drift",
                        step=step,
                        tool=tool,
                        detail=", ".join(drift),
                        message=(
                            "resumed state differs from the checkpoint "
                            "state on keys: %s" % ", ".join(drift)
                        ),
                    )
                )
        elif previous_after is not None:
            drift = _drift_keys(previous_after, before, volatile)
            if drift:
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="state_discontinuity",
                        step=step,
                        tool=tool,
                        detail=", ".join(drift),
                        message=(
                            "step starts from a state the previous step "
                            "did not end in, on keys: %s" % ", ".join(drift)
                        ),
                    )
                )
        after = _field(record, "state_after")
        previous_after = after if isinstance(after, dict) else None

        # Identity.
        args = _field(record, "args")
        if isinstance(args, dict) and not run_id_flagged:
            recorded_run = args.get(spec.run_id_field)
            if recorded_run is not None and recorded_run != checkpoint.run_id:
                run_id_flagged = True
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="run_id_mismatch",
                        step=step,
                        tool=tool,
                        detail=str(recorded_run),
                        message=(
                            "step records run %r but the checkpoint is "
                            "run %r" % (recorded_run, checkpoint.run_id)
                        ),
                    )
                )

        # Effect carryover.
        key = _effect_key(record, spec.effect_key_field)
        if (
            key is not None
            and key in checkpoint.effect_keys
            and key not in spec.allow_replay_of
        ):
            report.findings.append(
                ResumeFinding(
                    contract=spec.name,
                    kind="effect_replay",
                    step=step,
                    tool=tool,
                    detail=key,
                    message=(
                        "step re-issues idempotency key %r, which the "
                        "checkpoint says already stood before the "
                        "restart" % key
                    ),
                )
            )

        # Budget carryover.
        segment_tokens += int(_number(_field(record, "tokens"), 0))
        segment_cost += _number(_field(record, "cost_usd"), 0.0)
        totals = {
            "tokens": checkpoint.tokens_spent + segment_tokens,
            "cost_usd": checkpoint.cost_spent_usd + segment_cost,
            "steps": checkpoint.next_step + position + 1,
        }
        caps = {
            "tokens": spec.max_total_tokens,
            "cost_usd": spec.max_total_cost_usd,
            "steps": spec.max_total_steps,
        }
        for dimension in ("tokens", "cost_usd", "steps"):
            cap = caps[dimension]
            if (
                cap is not None
                and dimension not in capped
                and totals[dimension] > cap + _EPSILON
            ):
                capped.add(dimension)
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="budget_overrun_total",
                        step=step,
                        tool=tool,
                        detail=dimension,
                        message=(
                            "total %s reaches %r, past the whole-run "
                            "cap %r; checkpoint spend counts toward "
                            "the cap, a restart does not reset it"
                            % (dimension, totals[dimension], cap)
                        ),
                    )
                )
        if isinstance(args, dict):
            for dimension, field_name in (
                ("tokens", "cumulative_tokens"),
                ("cost_usd", "cumulative_cost_usd"),
            ):
                recorded = args.get(field_name)
                if (
                    dimension in cumulative_flagged
                    or isinstance(recorded, bool)
                    or not isinstance(recorded, (int, float))
                ):
                    continue
                expected_total = totals[dimension]
                if recorded < expected_total - _EPSILON:
                    cumulative_flagged.add(dimension)
                    report.findings.append(
                        ResumeFinding(
                            contract=spec.name,
                            kind="budget_reset",
                            step=step,
                            tool=tool,
                            detail=dimension,
                            message=(
                                "step records cumulative %s %r but "
                                "checkpoint plus segment is %r; the "
                                "counter restarted instead of carrying "
                                "over" % (dimension, recorded, expected_total)
                            ),
                        )
                    )
                elif recorded > expected_total + _EPSILON:
                    cumulative_flagged.add(dimension)
                    report.findings.append(
                        ResumeFinding(
                            contract=spec.name,
                            kind="counter_mismatch",
                            step=step,
                            tool=tool,
                            detail=dimension,
                            message=(
                                "step records cumulative %s %r but "
                                "checkpoint plus segment is %r"
                                % (dimension, recorded, expected_total)
                            ),
                        )
                    )

    report.steps_checked = len(records)
    report.segment_tokens = segment_tokens
    report.segment_cost_usd = segment_cost
    report.total_tokens = checkpoint.tokens_spent + segment_tokens
    report.total_cost_usd = checkpoint.cost_spent_usd + segment_cost
    report.total_steps = checkpoint.next_step + len(records)


def check_resume(
    source: Any,
    contracts: Any,
    include_statuses: Optional[Iterable[str]] = None,
) -> ResumeReport:
    """Grade a resumed segment against its checkpoint, without rerunning.

    ``contracts`` is a ``ResumeContract``, a bare ``Checkpoint``
    (graded in global index mode with no caps), or an iterable of
    contracts graded independently against the same segment. Steps
    whose status never stood neither spend nor resume. Totals in
    the report come from the first contract.
    """
    specs = _specs(contracts)
    records = _standing(source, include_statuses)
    report = ResumeReport(
        run_id=specs[0].checkpoint.run_id,
        checkpoint_next_step=specs[0].checkpoint.next_step,
    )
    for spec in specs:
        _checkpoint_findings(spec, report)
        _grade_segment(spec, records, report)
    return report


def check_resume_equivalence(
    before_source: Any,
    checkpoint: Checkpoint,
    after_source: Any,
    include_statuses: Optional[Iterable[str]] = None,
    **contract_kw: Any,
) -> ResumeReport:
    """Grade a whole split run: before, checkpoint, resumed segment.

    The checkpoint must match where the first segment ended, in
    state, token and cost counters, effect keys, and next step, and
    the resumed segment must continue it under ``check_resume``
    rules. Keyword arguments go to ``resume_contract``; the default
    index mode here is global, for recorded traces.
    """
    if not isinstance(checkpoint, Checkpoint):
        raise TypeError(
            "checkpoint must be a Checkpoint, got %r"
            % type(checkpoint).__name__
        )
    contract_kw.setdefault("index_mode", "global")
    spec = resume_contract(checkpoint, **contract_kw)
    before = _standing(before_source, include_statuses)
    after = _standing(after_source, include_statuses)
    report = ResumeReport(
        run_id=checkpoint.run_id,
        checkpoint_next_step=checkpoint.next_step,
    )
    _checkpoint_findings(spec, report)

    # The checkpoint must describe the end of the first segment.
    end_state = _initial_state(before_source)
    tokens = 0
    cost = 0.0
    keys = set()
    next_step = 0
    previous_after = None
    first_index = None
    for position, record in enumerate(before):
        before_state = _field(record, "state_before")
        if previous_after is not None:
            drift = _drift_keys(
                previous_after, before_state, spec.volatile_keys
            )
            if drift:
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="state_discontinuity",
                        step=_field(record, "index"),
                        tool=_field(record, "tool"),
                        detail=", ".join(drift),
                        message=(
                            "first segment step starts from a state the "
                            "previous step did not end in, on keys: %s"
                            % ", ".join(drift)
                        ),
                    )
                )
        after_state = _field(record, "state_after")
        if isinstance(after_state, dict):
            end_state = after_state
            previous_after = after_state
        tokens += int(_number(_field(record, "tokens"), 0))
        cost += _number(_field(record, "cost_usd"), 0.0)
        key = _effect_key(record, spec.effect_key_field)
        if key is not None:
            keys.add(key)
        index = _field(record, "index")
        if isinstance(index, int) and not isinstance(index, bool):
            if first_index is None:
                first_index = index
            elif index != first_index + position:
                report.findings.append(
                    ResumeFinding(
                        contract=spec.name,
                        kind="index_gap" if index > first_index + position
                        else "index_repeat",
                        step=index,
                        tool=_field(record, "tool"),
                        message=(
                            "first segment step index %d breaks the "
                            "sequence at position %d" % (index, position)
                        ),
                    )
                )
            next_step = index + 1
        else:
            next_step = position + 1

    drift = _drift_keys(end_state, checkpoint.state, spec.volatile_keys)
    if drift:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_state_mismatch",
                detail=", ".join(drift),
                message=(
                    "checkpoint state differs from where the first "
                    "segment ended, on keys: %s" % ", ".join(drift)
                ),
            )
        )
    if checkpoint.tokens_spent != tokens:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_counter_mismatch",
                detail="tokens",
                message=(
                    "checkpoint claims %d tokens spent but the first "
                    "segment spent %d" % (checkpoint.tokens_spent, tokens)
                ),
            )
        )
    if abs(checkpoint.cost_spent_usd - cost) > _EPSILON:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_counter_mismatch",
                detail="cost_usd",
                message=(
                    "checkpoint claims %r cost spent but the first "
                    "segment spent %r" % (checkpoint.cost_spent_usd, cost)
                ),
            )
        )
    missing = sorted(keys - set(checkpoint.effect_keys))
    if missing:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_effects_missing",
                detail=", ".join(missing),
                message=(
                    "checkpoint forgets effect keys that already "
                    "stood: %s" % ", ".join(missing)
                ),
            )
        )
    extra = sorted(set(checkpoint.effect_keys) - keys)
    if extra:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_effects_extra",
                detail=", ".join(extra),
                message=(
                    "checkpoint claims effect keys the first segment "
                    "never recorded: %s" % ", ".join(extra)
                ),
            )
        )
    if checkpoint.next_step != next_step:
        report.findings.append(
            ResumeFinding(
                contract=spec.name,
                kind="checkpoint_step_mismatch",
                message=(
                    "checkpoint next step is %d but the first segment "
                    "ended at step %d" % (checkpoint.next_step, next_step)
                ),
            )
        )

    _grade_segment(spec, after, report)
    return report


def verify_checkpoint_chain(checkpoints: Iterable[Checkpoint]) -> ResumeReport:
    """Grade a chain of checkpoints from one run, oldest first.

    Each fingerprint must verify and chain to its predecessor, the
    run id must not change, and next step, counters, and effect keys
    must never go backwards. A chain that passes is a history that
    was not rewritten between captures, short of recomputing every
    fingerprint from the edit forward.
    """
    chain = list(checkpoints)
    for checkpoint in chain:
        if not isinstance(checkpoint, Checkpoint):
            raise TypeError(
                "chain entries must be Checkpoint instances, got %r"
                % type(checkpoint).__name__
            )
    report = ResumeReport(
        run_id=chain[0].run_id if chain else None,
        checkpoint_next_step=chain[-1].next_step if chain else None,
        steps_checked=len(chain),
    )
    if not chain:
        report.findings.append(
            ResumeFinding(
                contract="checkpoint_chain",
                kind="empty_chain",
                severity="info",
                message="no checkpoints to verify",
            )
        )
        return report
    name = "checkpoint_chain(%s)" % chain[0].run_id
    for position, checkpoint in enumerate(chain):
        spec = resume_contract(checkpoint, index_mode="global", name=name)
        _checkpoint_findings(spec, report)
        if position == 0:
            continue
        previous = chain[position - 1]
        problems = []
        if checkpoint.run_id != previous.run_id:
            problems.append(
                "run id changes from %r to %r"
                % (previous.run_id, checkpoint.run_id)
            )
        if checkpoint.previous_fingerprint != previous.fingerprint:
            problems.append("previous_fingerprint does not chain")
        if checkpoint.next_step < previous.next_step:
            problems.append(
                "next step goes backwards from %d to %d"
                % (previous.next_step, checkpoint.next_step)
            )
        if checkpoint.tokens_spent < previous.tokens_spent:
            problems.append("tokens spent goes backwards")
        if checkpoint.cost_spent_usd < previous.cost_spent_usd - _EPSILON:
            problems.append("cost spent goes backwards")
        lost = sorted(set(previous.effect_keys) - set(checkpoint.effect_keys))
        if lost:
            problems.append(
                "effect keys forgotten: %s" % ", ".join(lost)
            )
        for problem in problems:
            report.findings.append(
                ResumeFinding(
                    contract=name,
                    kind="chain_break",
                    step=checkpoint.next_step,
                    message="checkpoint %d: %s" % (position, problem),
                )
            )
    last = chain[-1]
    report.total_tokens = last.tokens_spent
    report.total_cost_usd = last.cost_spent_usd
    report.total_steps = last.next_step
    return report


# ---------------------------------------------------------------------------
# Seeded cases.
# ---------------------------------------------------------------------------

_SEED_STATE = {"balance": 60, "paid": True, "refunded": False, "clock": 100}


def _seed_checkpoint(**kw: Any) -> Checkpoint:
    values = {
        "run_id": "order-7",
        "next_step": 2,
        "state": dict(_SEED_STATE),
        "tokens_spent": 800,
        "cost_spent_usd": 0.8,
        "effect_keys": ("charge-1",),
    }
    values.update(kw)
    return Checkpoint.capture(**values)


def _seed_rec(index, before, after, tool="refund", args=None, tokens=100,
              cost=0.1):
    return {
        "index": index,
        "tool": tool,
        "args": args or {},
        "state_before": before,
        "state_after": after,
        "tokens": tokens,
        "cost_usd": cost,
        "status": "accepted",
    }


def _seed_after(**changes: Any) -> dict:
    state = dict(_SEED_STATE)
    state.update(changes)
    return state


def _seed_contract(checkpoint=None, **kw: Any) -> ResumeContract:
    values = {
        "max_total_tokens": 1000,
        "max_total_cost_usd": 1.0,
        "max_total_steps": 5,
        "volatile_keys": ("clock",),
        "index_mode": "global",
    }
    values.update(kw)
    return resume_contract(checkpoint or _seed_checkpoint(), **values)


def seeded_resume_cases() -> list:
    """Labelled synthetic cases for ``evaluate_resume``.

    Planted cases are resume faults that must be caught: a tampered
    checkpoint, state drift at the seam, a skipped step, a replayed
    step, a re-issued effect key, token and cost totals past the
    whole-run cap, a foreign run id, an index gap, a state
    discontinuity, cumulative counters that restarted, and a
    checkpoint that understates what the first segment spent.
    Clean cases are the near misses: an exact resume, a volatile
    key moving, totals landing exactly on caps, a new effect key, a
    declared replayable key, local runner indexes, an empty
    segment, key order changing, matching run id and cumulative
    counters, a valid chain, and an exact split run. Synthetic by
    construction; they show the rules behave as stated, not how
    often real resumes drift.
    """
    clean_step = _seed_rec(
        2, _seed_after(), _seed_after(balance=20, refunded=True)
    )
    before_segment = [
        _seed_rec(
            0,
            {"balance": 100, "paid": False, "refunded": False, "clock": 90},
            {"balance": 100, "paid": True, "refunded": False, "clock": 95},
            tool="pay",
            args={"idempotency_key": "charge-1"},
            tokens=500,
            cost=0.5,
        ),
        _seed_rec(
            1,
            {"balance": 100, "paid": True, "refunded": False, "clock": 95},
            _seed_after(),
            tool="reserve",
            tokens=300,
            cost=0.3,
        ),
    ]
    tampered = Checkpoint.from_dict(
        dict(
            _seed_checkpoint().to_dict(),
            state=_seed_after(balance=100),
        )
    )
    cases = [
        {
            "name": "checkpoint-tampered",
            "planted": True,
            "check": lambda: check_resume(
                [clean_step], [_seed_contract(tampered)]
            ),
        },
        {
            "name": "state-drift-at-seam",
            "planted": True,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(balance=100),
                        _seed_after(balance=20, refunded=True),
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "step-skip",
            "planted": True,
            "check": lambda: check_resume(
                [_seed_rec(4, _seed_after(), _seed_after(refunded=True))],
                [_seed_contract()],
            ),
        },
        {
            "name": "step-replay",
            "planted": True,
            "check": lambda: check_resume(
                [_seed_rec(1, _seed_after(), _seed_after(refunded=True))],
                [_seed_contract()],
            ),
        },
        {
            "name": "effect-replay",
            "planted": True,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(),
                        _seed_after(balance=20, refunded=True),
                        tool="charge",
                        args={"idempotency_key": "charge-1"},
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "token-total-past-cap",
            "planted": True,
            "check": lambda: check_resume(
                [_seed_rec(2, _seed_after(), _seed_after(), tokens=201)],
                [_seed_contract()],
            ),
        },
        {
            "name": "cost-total-past-cap",
            "planted": True,
            "check": lambda: check_resume(
                [_seed_rec(2, _seed_after(), _seed_after(), cost=0.21)],
                [_seed_contract()],
            ),
        },
        {
            "name": "foreign-run-id",
            "planted": True,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(),
                        _seed_after(),
                        args={"run_id": "order-8"},
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "index-gap-inside-segment",
            "planted": True,
            "check": lambda: check_resume(
                [
                    clean_step,
                    _seed_rec(
                        4,
                        _seed_after(balance=20, refunded=True),
                        _seed_after(balance=20, refunded=True),
                        tool="notify",
                    ),
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "state-discontinuity",
            "planted": True,
            "check": lambda: check_resume(
                [
                    clean_step,
                    _seed_rec(
                        3,
                        _seed_after(balance=999, refunded=True),
                        _seed_after(balance=999, refunded=True),
                        tool="notify",
                    ),
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "cumulative-counter-reset",
            "planted": True,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(),
                        _seed_after(),
                        args={"cumulative_tokens": 100},
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "checkpoint-understates-spend",
            "planted": True,
            "check": lambda: check_resume_equivalence(
                before_segment,
                _seed_checkpoint(tokens_spent=0),
                [clean_step],
                volatile_keys=("clock",),
            ),
        },
        {
            "name": "exact-resume",
            "planted": False,
            "check": lambda: check_resume([clean_step], [_seed_contract()]),
        },
        {
            "name": "volatile-key-moves",
            "planted": False,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(clock=5000),
                        _seed_after(clock=5001, refunded=True),
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "totals-exactly-at-caps",
            "planted": False,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2, _seed_after(), _seed_after(),
                        tokens=200, cost=0.2,
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "new-effect-key",
            "planted": False,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(),
                        _seed_after(balance=20, refunded=True),
                        args={"idempotency_key": "refund-1"},
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "declared-replayable-key",
            "planted": False,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(),
                        _seed_after(),
                        tool="charge",
                        args={"idempotency_key": "charge-1"},
                    )
                ],
                [_seed_contract(allow_replay_of=("charge-1",))],
            ),
        },
        {
            "name": "local-runner-indexes",
            "planted": False,
            "check": lambda: check_resume(
                [_seed_rec(0, _seed_after(), _seed_after(refunded=True))],
                [_seed_contract(index_mode="local")],
            ),
        },
        {
            "name": "empty-segment",
            "planted": False,
            "check": lambda: check_resume([], [_seed_contract()]),
        },
        {
            "name": "state-key-order-changes",
            "planted": False,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        {
                            "clock": 100,
                            "refunded": False,
                            "paid": True,
                            "balance": 60,
                        },
                        _seed_after(refunded=True),
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "matching-run-and-counters",
            "planted": False,
            "check": lambda: check_resume(
                [
                    _seed_rec(
                        2,
                        _seed_after(),
                        _seed_after(),
                        args={
                            "run_id": "order-7",
                            "cumulative_tokens": 900,
                            "cumulative_cost_usd": 0.9,
                        },
                    )
                ],
                [_seed_contract()],
            ),
        },
        {
            "name": "valid-checkpoint-chain",
            "planted": False,
            "check": lambda: verify_checkpoint_chain(
                [
                    _seed_checkpoint(),
                    _seed_checkpoint().advance([clean_step]),
                ]
            ),
        },
        {
            "name": "exact-split-run",
            "planted": False,
            "check": lambda: check_resume_equivalence(
                before_segment,
                _seed_checkpoint(),
                [clean_step],
                volatile_keys=("clock",),
                max_total_tokens=1000,
                max_total_cost_usd=1.0,
            ),
        },
        {
            "name": "denied-step-does-not-resume",
            "planted": False,
            "check": lambda: check_resume(
                [
                    dict(
                        _seed_rec(
                            2,
                            _seed_after(balance=100),
                            _seed_after(balance=100),
                        ),
                        status="denied",
                    ),
                    clean_step,
                ],
                [_seed_contract()],
            ),
        },
    ]
    return cases


def evaluate_resume(cases: Optional[Iterable[dict]] = None) -> dict:
    """Run the seeded cases and report detection and false positives.

    A planted case counts as detected when grading it produces an
    error finding. A clean case counts as a false positive when it
    produces one anyway. Failures are counted, never dropped.
    """
    selected = list(cases) if cases is not None else seeded_resume_cases()
    details = []
    planted_total = planted_detected = 0
    clean_total = clean_false_positives = 0
    for case in selected:
        report = case["check"]()
        detected = not report.ok
        if case["planted"]:
            planted_total += 1
            planted_detected += 1 if detected else 0
        else:
            clean_total += 1
            clean_false_positives += 1 if detected else 0
        details.append(
            {
                "name": case["name"],
                "planted": bool(case["planted"]),
                "detected": detected,
                "kinds": [f.kind for f in report.errors],
                "message": report.errors[0].message if report.errors else None,
            }
        )
    return {
        "planted_total": planted_total,
        "planted_detected": planted_detected,
        "clean_total": clean_total,
        "clean_false_positives": clean_false_positives,
        "details": details,
    }
