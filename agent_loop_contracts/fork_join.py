"""Fork-join branch contracts: parallel branches merge, or they do not.

A loop forks from a checkpoint, two or more branches work in
parallel, and then somebody joins the results. Each branch state
can be legal on its own and the join can still be wrong. Both
branches rewrote the balance from the same starting value, so
whichever write lands last silently discards the other. One branch
decided from a value the other branch was busy replacing, so its
result rests on a state that no longer stands. Both branches
issued the same charge under one idempotency key. Or the join
added up branch budget counters that each already included the
shared pre-fork spend, counting that spend once per branch. No
invariant on one state can see any of that, because the harm is
between branches, at the seam.

A ``Branch`` records what one branch did: its final writes against
the fork point, the state keys it read and the values it observed,
its side effects, and its spend. Build branches explicitly, or
hand over recorded steps and let the writes, reads, effects, and
spend be derived from the records. ``join_branches`` then grades
the join against the base state, or against a ``Checkpoint`` when
the fork point is one, and returns a deterministic verdict:

- ``clean``: the branches merge. The verdict carries the merged
  state and the whole-run spend, base spend counted once.
- ``conflict``: the branches cannot all stand. The findings name
  the branches, the key, and the values each side holds, so the
  conflict can be resolved by a person or a policy instead of by
  whichever write happened to land last.
- ``reject``: the join itself is not well formed. A branch did not
  fork from the claimed base, a checkpoint fingerprint does not
  verify, a claimed total double counts the base spend, or a
  claimed merged state is not the merge of these branches.

Checks, in the order a reader meets them:

- Write-write. Two branches writing one key to different final
  values conflict. Writing the same value converges and merges
  once. Deleting a key another branch rewrites conflicts.
  A key declared commutative merges by delta instead: base 100,
  one branch ends at 80 and the other at 90, the merge is 70.
  A ``prefer`` map names the branch whose write wins a key, and
  the resolution is recorded, not silent.
- Read-write. A branch that read a key at its base value, while
  another branch rewrote that key, decided from a state the join
  replaces. That is a conflict by default, a warning or ignored
  under policy, and exempt for keys named as shared reads. A
  branch that observed a value that never stood in the base or
  in its own writes read across the fork, or read a state nobody
  recorded; both are findings.
- Effects. One idempotency key issued by two branches is a
  duplicate effect, the same key naming two different operations
  is a key conflict, and a key the checkpoint says already stood
  before the fork must not be re-issued by any branch. Keys
  declared deduped, because the server dedupes them, merge as a
  recorded safe retry. Identical unkeyed declared effects across
  branches are duplicates with no key to tell a retry from a
  second intended effect.
- Budget. Branch spend is branch-local. The total is base spend
  plus the sum of branch spend, with the base counted once, and
  caps are checked against that total. Branch counters that
  report whole-run cumulative spend are converted by subtracting
  the base once; a cumulative counter below the base spend is a
  budget reset, and a claimed join total that adds the cumulative
  counters together is named as double counting, with the claimed
  and correct totals both in the finding. A step id recorded by
  two branches is the same step counted twice.

``fork_join_contract`` packages the check as a trajectory
contract over an interleaved trace, where each step names its
branch in its arguments and declares its writes and reads there.
Irreversible findings, a duplicate effect, a stale read, spend
past the cap, fail as soon as they are provable. A write-write
conflict is only final at the join step, because a branch may
still overwrite its value to converge, so that verdict lands when
a join tool runs. The join step may declare the merged state and
claimed totals it stands behind, and both are graded.

Honest limits. This grades recorded writes, reads, effects, and
spend. A read a branch does not declare is invisible, so a branch
that silently depended on a key another branch rewrote merges
clean on paper. Semantic conflicts are not detected: two branches
writing different keys whose values only make sense together, a
discount flag in one and a full price total in the other, merge
clean here and wrong in the world. Only final writes merge, so a
branch that wrote a key and later restored the base value leaves
no write to conflict, though its effects and spend still count.
Commutative delta merging and preferred-branch resolution are
policies the caller declares; the library applies them exactly
and records that it did, but whether a delta merge is correct for
a balance, or a preferred write is the right one, is the caller's
claim to defend. Spend numbers are trusted as reported, as
everywhere else in this library.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import (
    DEFAULT_KEY_FIELD,
    _canonical,
    _field,
    _records_of,
    effect_fingerprint,
)
from .resume import Checkpoint

# Same convention as the other trajectory graders: denied, violated,
# and errored steps never stood, so they neither write nor spend.
# A raw record with no status is counted.
DEFAULT_STATUSES = ("accepted", "repaired")

READ_WRITE_MODES = ("error", "warn", "ignore")
VERDICTS = ("clean", "conflict", "reject")

# Findings that mean the join is not well formed, as opposed to
# branches that merely disagree. Any error finding of one of these
# kinds makes the verdict reject instead of conflict.
REJECT_KINDS = (
    "empty_join",
    "checkpoint_tampered",
    "unsupported_schema",
    "duplicate_branch",
    "fork_state_drift",
    "state_discontinuity",
    "branch_state_mismatch",
    "branch_write_mismatch",
    "spend_mismatch",
    "budget_reset",
    "budget_double_count",
    "claimed_total_mismatch",
    "claimed_merge_mismatch",
    "duplicate_step_id",
    "invalid_preference",
)

# Findings that cannot be undone by a later step, so the trajectory
# contract fails on them before the join step arrives.
IRREVERSIBLE_KINDS = (
    "read_write",
    "cross_branch_read",
    "unexplained_read",
    "duplicate_effect",
    "effect_key_conflict",
    "budget_overrun",
) + REJECT_KINDS

# Findings sort by severity, then by this kind order, then key and
# branch names, so the first error a runner reports is the conflict
# itself rather than a downstream claim about it.
_KIND_ORDER = (
    "empty_join",
    "checkpoint_tampered",
    "unsupported_schema",
    "duplicate_branch",
    "fork_state_drift",
    "state_discontinuity",
    "branch_state_mismatch",
    "branch_write_mismatch",
    "write_write",
    "read_write",
    "cross_branch_read",
    "unexplained_read",
    "duplicate_effect",
    "effect_key_conflict",
    "duplicate_step_id",
    "budget_reset",
    "budget_double_count",
    "budget_overrun",
    "spend_mismatch",
    "claimed_total_mismatch",
    "claimed_merge_mismatch",
    "invalid_preference",
    "convergent_write",
    "commutative_merge",
    "resolved_write",
    "deduped_effect",
    "single_branch",
)
_SEVERITY_ORDER = {"error": 0, "warn": 1, "info": 2}


def _finding_sort_key(finding):
    return (
        _SEVERITY_ORDER.get(finding.severity, 3),
        _KIND_ORDER.index(finding.kind)
        if finding.kind in _KIND_ORDER
        else len(_KIND_ORDER),
        finding.key or "",
        finding.branches,
        finding.detail or "",
    )


_EPSILON = 1e-9
_DELETED_MARKER = {"__deleted__": True}
# Argument fields that are bookkeeping for the graders in this
# library, not part of the operation an effect fingerprint names.
_BOOKKEEPING_FIELDS = (
    "branch",
    "writes",
    "reads",
    "effects",
    "step_id",
    "actor",
    "merged_state",
    "claimed_total_tokens",
    "claimed_total_cost_usd",
    "claimed_total_steps",
    "cumulative_tokens",
    "cumulative_cost_usd",
)


class _Deleted:
    """Sentinel for a key a branch deleted, or read as absent."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "DELETED"

    def __bool__(self) -> bool:
        return False


DELETED = _Deleted()


def _is_deleted_marker(value: Any) -> bool:
    return value is DELETED or value == _DELETED_MARKER


def _normalise_value(value: Any) -> Any:
    if _is_deleted_marker(value):
        return DELETED
    return copy.deepcopy(value)


def _jsonable(value: Any) -> Any:
    if value is DELETED:
        return "<deleted>"
    return copy.deepcopy(value)


def _same(left: Any, right: Any) -> bool:
    """Type-sensitive equality, with DELETED only equal to itself."""
    if left is DELETED or right is DELETED:
        return left is right
    return _canonical(left) == _canonical(right)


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


def _normalise_reads(reads: Any) -> tuple:
    """Reads as (key, observed value) pairs, order preserved."""
    if reads is None:
        return ()
    if isinstance(reads, dict):
        pairs = list(reads.items())
    else:
        pairs = []
        for item in reads:
            if isinstance(item, str):
                raise ValueError(
                    "explicit reads need observed values; pass a dict "
                    "or (key, value) pairs, got key %r alone" % item
                )
            key, value = item
            pairs.append((key, value))
    out = []
    for key, value in pairs:
        if not key or not isinstance(key, str):
            raise ValueError("read keys must be non-empty strings")
        out.append((key, _normalise_value(value)))
    return tuple(out)


def _normalise_effect(effect: Any) -> dict:
    if isinstance(effect, str):
        if not effect:
            raise ValueError("effect keys must be non-empty strings")
        return {"tool": None, "args": {}, "idempotency_key": effect}
    if not isinstance(effect, dict):
        raise ValueError(
            "effects must be key strings or dicts, got %r"
            % type(effect).__name__
        )
    key = effect.get(DEFAULT_KEY_FIELD) or effect.get("key")
    if key is not None and (not isinstance(key, str) or not key):
        raise ValueError("effect idempotency keys must be non-empty strings")
    args = effect.get("args") or {}
    if not isinstance(args, dict):
        raise ValueError("effect args must be a dict")
    return {
        "tool": effect.get("tool"),
        "args": copy.deepcopy(args),
        "idempotency_key": key,
    }


@dataclass(frozen=True)
class Branch:
    """What one parallel branch did, against the fork point.

    ``writes`` maps state keys to the branch final value, or
    ``DELETED`` for a key the branch removed. ``reads`` maps keys
    to the value the branch observed, or is a sequence of
    ``(key, value)`` pairs when one key was read more than once;
    ``DELETED`` as an observed value means the key was absent.
    ``effects`` are idempotency key strings, or dicts with
    ``tool``, ``args``, and ``idempotency_key``. ``tokens``,
    ``cost_usd``, and ``steps`` are branch-local spend, after the
    fork. ``cumulative_tokens`` and ``cumulative_cost_usd`` are
    whole-run counters that already include the shared pre-fork
    spend; the join converts them instead of adding them raw.

    Or hand over ``records``, recorded steps in the usual trace
    shape, and the join derives writes from state diffs or from
    ``writes`` declared in step arguments, reads from ``reads``
    declared in step arguments, effects from recorded idempotency
    keys, and spend from the records. Explicit fields supplied
    alongside records must agree with what the records show;
    disagreement is a finding, not a silent override. Explicit
    ``effects`` replace derived effects. ``final_state`` alone is
    enough: writes are the diff against the base.
    """

    name: str
    writes: dict = field(default_factory=dict)
    reads: Any = ()
    effects: tuple = ()
    records: tuple = ()
    final_state: Optional[dict] = None
    tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    steps: Optional[int] = None
    cumulative_tokens: Optional[int] = None
    cumulative_cost_usd: Optional[float] = None
    step_ids: tuple = ()

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError("branch name must be a non-empty string")
        if not isinstance(self.writes, dict):
            raise ValueError("branch writes must be a dict")
        object.__setattr__(
            self,
            "writes",
            {k: _normalise_value(v) for k, v in self.writes.items()},
        )
        object.__setattr__(self, "reads", _normalise_reads(self.reads))
        object.__setattr__(
            self,
            "effects",
            tuple(_normalise_effect(e) for e in self.effects),
        )
        object.__setattr__(self, "records", tuple(self.records))
        if self.final_state is not None:
            if not isinstance(self.final_state, dict):
                raise ValueError("branch final_state must be a dict")
            object.__setattr__(
                self, "final_state", copy.deepcopy(self.final_state)
            )
        for name, integer in (
            ("tokens", True),
            ("cost_usd", False),
            ("steps", True),
            ("cumulative_tokens", True),
            ("cumulative_cost_usd", False),
        ):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, integer=integer)
                if integer:
                    object.__setattr__(self, name, int(value))
        object.__setattr__(
            self, "step_ids", tuple(str(s) for s in self.step_ids)
        )

    @classmethod
    def from_records(cls, name: str, records: Any, **kw: Any) -> "Branch":
        """A branch from recorded steps, a run, or a trace dict."""
        return cls(name=name, records=tuple(_records_of(records)), **kw)

    @classmethod
    def from_final_state(
        cls, name: str, final_state: dict, **kw: Any
    ) -> "Branch":
        """A branch known only by where it ended."""
        return cls(name=name, final_state=final_state, **kw)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "writes": {
                k: (
                    dict(_DELETED_MARKER)
                    if v is DELETED
                    else copy.deepcopy(v)
                )
                for k, v in self.writes.items()
            },
            "reads": [
                [
                    k,
                    dict(_DELETED_MARKER)
                    if v is DELETED
                    else copy.deepcopy(v),
                ]
                for k, v in self.reads
            ],
            "effects": copy.deepcopy(list(self.effects)),
            "records": [
                copy.deepcopy(r) if isinstance(r, dict) else r.to_dict()
                for r in self.records
            ],
            "final_state": copy.deepcopy(self.final_state),
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "steps": self.steps,
            "cumulative_tokens": self.cumulative_tokens,
            "cumulative_cost_usd": self.cumulative_cost_usd,
            "step_ids": list(self.step_ids),
        }

    @classmethod
    def from_dict(cls, data: Any, name: Optional[str] = None) -> "Branch":
        if not isinstance(data, dict):
            raise ValueError(
                "branch must be a dict, got %r" % type(data).__name__
            )
        known = {
            "name", "writes", "reads", "effects", "records",
            "final_state", "tokens", "cost_usd", "steps",
            "cumulative_tokens", "cumulative_cost_usd", "step_ids",
        }
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                "branch has unknown fields: %s" % ", ".join(unknown)
            )
        branch_name = name or data.get("name")
        if not branch_name:
            raise ValueError("branch is missing 'name'")
        return cls(
            name=branch_name,
            writes=data.get("writes") or {},
            reads=data.get("reads") or (),
            effects=tuple(data.get("effects") or ()),
            records=tuple(data.get("records") or ()),
            final_state=data.get("final_state"),
            tokens=data.get("tokens"),
            cost_usd=data.get("cost_usd"),
            steps=data.get("steps"),
            cumulative_tokens=data.get("cumulative_tokens"),
            cumulative_cost_usd=data.get("cumulative_cost_usd"),
            step_ids=tuple(data.get("step_ids") or ()),
        )


@dataclass(frozen=True)
class MergeFinding:
    """One join problem, naming the branches, key, and values."""

    kind: str
    message: str
    severity: str = "error"  # error, warn, or info
    branches: tuple = ()
    key: Optional[str] = None
    values: tuple = ()  # (branch, value) pairs; DELETED for a deletion
    detail: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "message": self.message,
            "severity": self.severity,
            "branches": list(self.branches),
            "key": self.key,
            "values": {
                branch: _jsonable(value) for branch, value in self.values
            },
            "detail": self.detail,
        }


@dataclass
class MergeVerdict:
    """The deterministic outcome of grading one fork-join."""

    status: str  # clean, conflict, or reject
    findings: list = field(default_factory=list)
    merged_state: Optional[dict] = None
    base_state: dict = field(default_factory=dict)
    branch_names: tuple = ()
    branch_writes: dict = field(default_factory=dict)
    branch_spend: dict = field(default_factory=dict)
    base_tokens: int = 0
    base_cost_usd: float = 0.0
    base_steps: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_steps: int = 0

    @property
    def ok(self) -> bool:
        """True when the branches merge clean."""
        return self.status == "clean"

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def conflicts(self) -> list:
        """Error findings: the conflict list, when there is one."""
        return self.errors

    def by_kind(self, kind: str) -> list:
        return [f for f in self.findings if f.kind == kind]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "ok": self.ok,
            "branch_names": list(self.branch_names),
            "merged_state": copy.deepcopy(self.merged_state),
            "base_state": copy.deepcopy(self.base_state),
            "branch_writes": {
                name: {k: _jsonable(v) for k, v in writes.items()}
                for name, writes in self.branch_writes.items()
            },
            "branch_spend": copy.deepcopy(self.branch_spend),
            "base_tokens": self.base_tokens,
            "base_cost_usd": self.base_cost_usd,
            "base_steps": self.base_steps,
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "total_steps": self.total_steps,
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        lines = [
            "branches: %s" % (", ".join(self.branch_names) or "none"),
            "verdict: %s" % self.status,
            "tokens: %d total (%d base, counted once)"
            % (self.total_tokens, self.base_tokens),
            "cost_usd: %r total (%r base, counted once)"
            % (self.total_cost_usd, self.base_cost_usd),
            "steps: %d total (%d base)" % (self.total_steps, self.base_steps),
            "findings: %d" % len(self.findings),
        ]
        if self.merged_state is not None:
            lines.append("merged state: %r" % (self.merged_state,))
        for finding in self.findings:
            lines.append(
                "  [%s/%s] %s"
                % (finding.severity, finding.kind, finding.message)
            )
        return "\n".join(lines)


@dataclass
class _BranchView:
    """One branch normalised against the base, ready to grade."""

    name: str
    writes: dict = field(default_factory=dict)
    # reads entries: (key, observed value, own value or None)
    reads: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    tokens: int = 0
    cost_usd: float = 0.0
    steps: int = 0
    cumulative_tokens: Optional[int] = None
    cumulative_cost_usd: Optional[float] = None
    step_ids: list = field(default_factory=list)


def _number(value: Any, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return value


def _standing(records: Iterable[Any], include_statuses: Any) -> list:
    allowed = (
        tuple(include_statuses)
        if include_statuses is not None
        else DEFAULT_STATUSES
    )
    out = []
    for record in records:
        status = _field(record, "status")
        if status is not None and status not in allowed:
            continue
        out.append(record)
    return out


def _drift_keys(expected: dict, actual: Any, volatile: tuple) -> list:
    if not isinstance(actual, dict):
        return ["<state>"]
    skip = set(volatile)
    drift = []
    for key in sorted((set(expected) | set(actual)) - skip, key=str):
        if key not in expected or key not in actual:
            drift.append(str(key))
        elif not _same(expected[key], actual[key]):
            drift.append(str(key))
    return drift


def _effect_from_record(record: Any, effect_tools: tuple) -> list:
    """Effects one recorded step declares, explicitly or by its key."""
    args = _field(record, "args")
    args = args if isinstance(args, dict) else {}
    tool = _field(record, "tool")
    effects = []
    declared = args.get("effects")
    if isinstance(declared, (list, tuple)):
        effects.extend(_normalise_effect(e) for e in declared)
    key = args.get(DEFAULT_KEY_FIELD)
    if isinstance(key, str) and key:
        clean = {
            k: v for k, v in args.items() if k not in _BOOKKEEPING_FIELDS
        }
        effects.append(
            {"tool": tool, "args": clean, "idempotency_key": key}
        )
    elif tool in effect_tools:
        clean = {
            k: v for k, v in args.items() if k not in _BOOKKEEPING_FIELDS
        }
        effects.append(
            {"tool": tool, "args": clean, "idempotency_key": None}
        )
    # A step that both declares an effect and records its key is
    # one effect, not two. Dedupe within the step only.
    seen = set()
    unique = []
    for effect in effects:
        identity = (
            effect["idempotency_key"],
            effect["tool"],
            effect_fingerprint(
                effect["tool"] or "", effect["args"]
            ),
        )
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(effect)
    return unique


def _view_branch(
    branch: Branch,
    base_state: dict,
    volatile: tuple,
    effect_tools: tuple,
    include_statuses: Any,
    findings: list,
) -> _BranchView:
    """Normalise one branch against the base, recording integrity
    findings (fork drift, disagreement between explicit fields and
    records) as it goes."""
    view = _BranchView(name=branch.name)
    records = _standing(branch.records, include_statuses)
    derived_writes: dict = {}
    derived_reads: list = []
    derived_effects: list = []
    record_tokens = 0
    record_cost = 0.0
    cumulative_tokens = branch.cumulative_tokens
    cumulative_cost = branch.cumulative_cost_usd
    running = copy.deepcopy(base_state)
    previous_after = None

    for position, record in enumerate(records):
        args = _field(record, "args")
        args = args if isinstance(args, dict) else {}
        before = _field(record, "state_before")
        after = _field(record, "state_after")

        if position == 0 and isinstance(before, dict):
            drift = _drift_keys(base_state, before, volatile)
            if drift:
                findings.append(
                    MergeFinding(
                        kind="fork_state_drift",
                        branches=(branch.name,),
                        detail=", ".join(drift),
                        message=(
                            "branch %r did not fork from the base "
                            "state; its first step starts from a "
                            "state differing on keys: %s"
                            % (branch.name, ", ".join(drift))
                        ),
                    )
                )
        elif previous_after is not None and isinstance(before, dict):
            drift = _drift_keys(previous_after, before, volatile)
            if drift:
                findings.append(
                    MergeFinding(
                        kind="state_discontinuity",
                        branches=(branch.name,),
                        detail=", ".join(drift),
                        message=(
                            "branch %r step %d starts from a state "
                            "its previous step did not end in, on "
                            "keys: %s"
                            % (branch.name, position, ", ".join(drift))
                        ),
                    )
                )

        # Reads declared on the step, observed before its writes.
        declared_reads = args.get("reads")
        if isinstance(declared_reads, dict):
            read_pairs = list(declared_reads.items())
        elif isinstance(declared_reads, (list, tuple)):
            read_pairs = []
            for item in declared_reads:
                if isinstance(item, str):
                    source = before if isinstance(before, dict) else running
                    read_pairs.append(
                        (item, source.get(item, DELETED))
                    )
                else:
                    read_pairs.append(tuple(item))
        else:
            read_pairs = []
        for key, observed in read_pairs:
            derived_reads.append(
                (
                    str(key),
                    _normalise_value(observed),
                    copy.deepcopy(running.get(key, DELETED)),
                )
            )

        # Writes: declared in args, else the state diff.
        declared_writes = args.get("writes")
        if isinstance(declared_writes, dict):
            step_writes = {
                str(k): _normalise_value(v)
                for k, v in declared_writes.items()
            }
        elif isinstance(before, dict) and isinstance(after, dict):
            step_writes = {}
            for key in set(before) | set(after):
                if key not in after:
                    step_writes[str(key)] = DELETED
                elif key not in before or not _same(before[key], after[key]):
                    step_writes[str(key)] = copy.deepcopy(after[key])
        elif isinstance(after, dict):
            step_writes = {}
            for key in set(running) | set(after):
                if key not in after:
                    step_writes[str(key)] = DELETED
                elif key not in running or not _same(
                    running[key], after[key]
                ):
                    step_writes[str(key)] = copy.deepcopy(after[key])
        else:
            step_writes = {}
        for key, value in step_writes.items():
            derived_writes[key] = value
            if value is DELETED:
                running.pop(key, None)
            else:
                running[key] = copy.deepcopy(value)
        if isinstance(after, dict) and not isinstance(declared_writes, dict):
            running = copy.deepcopy(after)
        previous_after = after if isinstance(after, dict) else None

        derived_effects.extend(_effect_from_record(record, effect_tools))
        record_tokens += int(_number(_field(record, "tokens"), 0))
        record_cost += _number(_field(record, "cost_usd"), 0.0)
        cumulative = args.get("cumulative_tokens")
        if isinstance(cumulative, (int, float)) and not isinstance(
            cumulative, bool
        ):
            cumulative_tokens = int(args["cumulative_tokens"])
        cumulative = args.get("cumulative_cost_usd")
        if isinstance(cumulative, (int, float)) and not isinstance(
            cumulative, bool
        ):
            cumulative_cost = float(args["cumulative_cost_usd"])
        step_id = args.get("step_id")
        if step_id is not None:
            view.step_ids.append(str(step_id))

    view.step_ids.extend(branch.step_ids)
    view.cumulative_tokens = cumulative_tokens
    view.cumulative_cost_usd = cumulative_cost

    # Writes: explicit, derived, and final state must agree.
    writes = dict(derived_writes)
    for key, value in branch.writes.items():
        if key in writes and not _same(writes[key], value):
            findings.append(
                MergeFinding(
                    kind="branch_write_mismatch",
                    branches=(branch.name,),
                    key=key,
                    values=((branch.name, value),),
                    message=(
                        "branch %r declares write %r as %r but its "
                        "records end with %r"
                        % (branch.name, key, _jsonable(value),
                           _jsonable(writes[key]))
                    ),
                )
            )
        writes[key] = value
    if branch.final_state is not None:
        if not records and not branch.writes:
            for key in set(base_state) | set(branch.final_state):
                if key not in branch.final_state:
                    writes[str(key)] = DELETED
                elif key not in base_state or not _same(
                    base_state[key], branch.final_state[key]
                ):
                    writes[str(key)] = copy.deepcopy(
                        branch.final_state[key]
                    )
        else:
            expected = copy.deepcopy(base_state)
            for key, value in writes.items():
                if value is DELETED:
                    expected.pop(key, None)
                else:
                    expected[key] = copy.deepcopy(value)
            drift = _drift_keys(expected, branch.final_state, volatile)
            if drift:
                findings.append(
                    MergeFinding(
                        kind="branch_state_mismatch",
                        branches=(branch.name,),
                        detail=", ".join(drift),
                        message=(
                            "branch %r final state differs from the "
                            "base plus its writes on keys: %s"
                            % (branch.name, ", ".join(drift))
                        ),
                    )
                )
    # Volatile keys never conflict and never merge; a write back to
    # the base value is not a write the join has to place.
    view.writes = {
        key: value
        for key, value in writes.items()
        if key not in volatile
        and not (
            key in base_state and _same(base_state[key], value)
        )
        and not (key not in base_state and value is DELETED)
    }

    view.reads = derived_reads + [
        (key, value, None) for key, value in branch.reads
    ]
    view.effects = (
        list(branch.effects) if branch.effects else derived_effects
    )

    # Spend: explicit branch-local, else the records, else derived
    # from a cumulative counter at join time. Explicit spend that
    # disagrees with the records is a finding.
    if branch.tokens is not None:
        view.tokens = branch.tokens
        if records and branch.tokens != record_tokens:
            findings.append(
                MergeFinding(
                    kind="spend_mismatch",
                    branches=(branch.name,),
                    detail="tokens",
                    message=(
                        "branch %r declares %d tokens but its "
                        "records spend %d"
                        % (branch.name, branch.tokens, record_tokens)
                    ),
                )
            )
    else:
        view.tokens = record_tokens
    if branch.cost_usd is not None:
        view.cost_usd = branch.cost_usd
        if records and abs(branch.cost_usd - record_cost) > _EPSILON:
            findings.append(
                MergeFinding(
                    kind="spend_mismatch",
                    branches=(branch.name,),
                    detail="cost_usd",
                    message=(
                        "branch %r declares cost %r but its records "
                        "spend %r"
                        % (branch.name, branch.cost_usd, record_cost)
                    ),
                )
            )
    else:
        view.cost_usd = record_cost
    view.steps = branch.steps if branch.steps is not None else len(records)
    return view


def join_branches(
    base: Any,
    branches: Iterable[Branch],
    max_total_tokens: Optional[int] = None,
    max_total_cost_usd: Optional[float] = None,
    max_total_steps: Optional[int] = None,
    volatile_keys: Iterable[str] = (),
    commutative_keys: Iterable[str] = (),
    prefer: Optional[dict] = None,
    read_write: str = "error",
    shared_read_keys: Iterable[str] = (),
    deduped_effect_keys: Iterable[str] = (),
    effect_tools: Iterable[str] = (),
    claimed_total_tokens: Optional[int] = None,
    claimed_total_cost_usd: Optional[float] = None,
    claimed_total_steps: Optional[int] = None,
    claimed_merged_state: Optional[dict] = None,
    base_tokens: Optional[int] = None,
    base_cost_usd: Optional[float] = None,
    base_steps: Optional[int] = None,
    include_statuses: Optional[Iterable[str]] = None,
) -> MergeVerdict:
    """Grade a fork-join and return the deterministic merge verdict.

    ``base`` is the fork point: a state dict, or a ``Checkpoint``
    whose state, spend, and already-standing effect keys carry
    into the join. ``branches`` are ``Branch`` records. Caps are
    whole-run totals with base spend included once. Claimed totals
    and a claimed merged state, when supplied, are graded against
    the computed join, which is where budget double counting and
    a hand-merged state that is not this merge get caught.

    The verdict is deterministic: branch order does not change the
    status, the merged state, or the findings, which are sorted by
    severity, kind, key, and branch names.
    """
    if read_write not in READ_WRITE_MODES:
        raise ValueError(
            "read_write must be one of %r, got %r"
            % (READ_WRITE_MODES, read_write)
        )
    branch_list = list(branches)
    for branch in branch_list:
        if not isinstance(branch, Branch):
            raise TypeError(
                "branches must be Branch instances, got %r"
                % type(branch).__name__
            )
    if not branch_list:
        raise ValueError("at least one branch is required")
    volatile = _key_set(volatile_keys, "volatile keys")
    commutative = set(_key_set(commutative_keys, "commutative keys"))
    shared_reads = set(_key_set(shared_read_keys, "shared read keys"))
    deduped = set(_key_set(deduped_effect_keys, "deduped effect keys"))
    effect_tool_set = _key_set(effect_tools, "effect tools")
    prefer = dict(prefer or {})

    findings: list = []
    checkpoint = base if isinstance(base, Checkpoint) else None
    if checkpoint is not None:
        base_state = copy.deepcopy(checkpoint.state)
        if checkpoint.schema_version != 1:
            findings.append(
                MergeFinding(
                    kind="unsupported_schema",
                    message=(
                        "checkpoint schema_version %d is not "
                        "supported (this library reads 1)"
                        % checkpoint.schema_version
                    ),
                    detail="schema_version=%d" % checkpoint.schema_version,
                )
            )
        if not checkpoint.verify():
            findings.append(
                MergeFinding(
                    kind="checkpoint_tampered",
                    message=(
                        "checkpoint fingerprint does not match its "
                        "state, counters, and effect keys; branches "
                        "forked from a claim that was edited after "
                        "capture"
                    ),
                    detail="fingerprint=%s" % checkpoint.fingerprint,
                )
            )
        base_effect_keys = set(checkpoint.effect_keys)
        resolved_base_tokens = (
            checkpoint.tokens_spent if base_tokens is None else base_tokens
        )
        resolved_base_cost = (
            checkpoint.cost_spent_usd
            if base_cost_usd is None
            else base_cost_usd
        )
        resolved_base_steps = (
            checkpoint.next_step if base_steps is None else base_steps
        )
    elif isinstance(base, dict):
        base_state = copy.deepcopy(base)
        base_effect_keys = set()
        resolved_base_tokens = 0 if base_tokens is None else base_tokens
        resolved_base_cost = 0.0 if base_cost_usd is None else base_cost_usd
        resolved_base_steps = 0 if base_steps is None else base_steps
    else:
        raise TypeError(
            "base must be a state dict or a Checkpoint, got %r"
            % type(base).__name__
        )
    for name, value, integer in (
        ("base_tokens", resolved_base_tokens, True),
        ("base_cost_usd", resolved_base_cost, False),
        ("base_steps", resolved_base_steps, True),
        ("max_total_tokens", max_total_tokens, True),
        ("max_total_cost_usd", max_total_cost_usd, False),
        ("max_total_steps", max_total_steps, True),
        ("claimed_total_tokens", claimed_total_tokens, True),
        ("claimed_total_cost_usd", claimed_total_cost_usd, False),
        ("claimed_total_steps", claimed_total_steps, True),
    ):
        if value is not None:
            _check_number(name, value, integer=integer)

    names = [b.name for b in branch_list]
    for name in sorted(set(names)):
        if names.count(name) > 1:
            findings.append(
                MergeFinding(
                    kind="duplicate_branch",
                    branches=(name,),
                    message=(
                        "branch name %r appears %d times; a join "
                        "cannot tell its writes apart"
                        % (name, names.count(name))
                    ),
                )
            )

    views = [
        _view_branch(
            branch, base_state, volatile, effect_tool_set,
            include_statuses, findings,
        )
        for branch in branch_list
    ]
    views.sort(key=lambda v: v.name)
    by_name = {}
    for view in views:
        by_name.setdefault(view.name, view)

    # Budget: convert cumulative counters, check spend integrity,
    # then total with the base counted once.
    for view in views:
        for dimension, cumulative, base_spend, local in (
            ("tokens", view.cumulative_tokens, resolved_base_tokens,
             view.tokens),
            ("cost_usd", view.cumulative_cost_usd, resolved_base_cost,
             view.cost_usd),
        ):
            if cumulative is None:
                continue
            if cumulative < base_spend - _EPSILON:
                findings.append(
                    MergeFinding(
                        kind="budget_reset",
                        branches=(view.name,),
                        detail=dimension,
                        message=(
                            "branch %r reports cumulative %s %r, "
                            "below the base spend %r it forked "
                            "from; its counter restarted at the fork"
                            % (view.name, dimension, cumulative,
                               base_spend)
                        ),
                    )
                )
            elif abs(cumulative - (base_spend + local)) > _EPSILON:
                if local == 0 and not any(
                    b.name == view.name and b.records
                    for b in branch_list
                ) and not any(
                    b.name == view.name
                    and getattr(b, "tokens" if dimension == "tokens"
                                else "cost_usd") is not None
                    for b in branch_list
                ):
                    # No local spend recorded; the cumulative
                    # counter is the only spend evidence.
                    if dimension == "tokens":
                        view.tokens = int(cumulative - base_spend)
                    else:
                        view.cost_usd = cumulative - base_spend
                else:
                    findings.append(
                        MergeFinding(
                            kind="spend_mismatch",
                            branches=(view.name,),
                            detail=dimension,
                            message=(
                                "branch %r reports cumulative %s %r "
                                "but base %r plus branch spend %r "
                                "is %r"
                                % (view.name, dimension, cumulative,
                                   base_spend, local,
                                   base_spend + local)
                            ),
                        )
                    )
    total_tokens = resolved_base_tokens + sum(v.tokens for v in views)
    total_cost = resolved_base_cost + sum(v.cost_usd for v in views)
    total_steps = resolved_base_steps + sum(v.steps for v in views)
    for dimension, total, cap in (
        ("tokens", total_tokens, max_total_tokens),
        ("cost_usd", total_cost, max_total_cost_usd),
        ("steps", total_steps, max_total_steps),
    ):
        if cap is not None and total > cap + _EPSILON:
            findings.append(
                MergeFinding(
                    kind="budget_overrun",
                    branches=tuple(v.name for v in views),
                    detail=dimension,
                    message=(
                        "joined total %s is %r, past the whole-run "
                        "cap %r; base spend counts once and every "
                        "branch spend counts"
                        % (dimension, total, cap)
                    ),
                )
            )
    # Claimed totals: the double-counting shapes are named as such.
    cumulative_tokens = [
        v.cumulative_tokens for v in views
        if v.cumulative_tokens is not None
    ]
    cumulative_costs = [
        v.cumulative_cost_usd for v in views
        if v.cumulative_cost_usd is not None
    ]
    for dimension, claimed, correct, base_spend, cumulatives in (
        ("tokens", claimed_total_tokens, total_tokens,
         resolved_base_tokens, cumulative_tokens),
        ("cost_usd", claimed_total_cost_usd, total_cost,
         resolved_base_cost, cumulative_costs),
        ("steps", claimed_total_steps, total_steps,
         resolved_base_steps, []),
    ):
        if claimed is None or abs(claimed - correct) <= _EPSILON:
            continue
        naive_shapes = []
        if len(views) > 1 and base_spend:
            naive_shapes.append(base_spend * len(views)
                                + (correct - base_spend))
        if cumulatives:
            naive_shapes.append(sum(cumulatives))
            naive_shapes.append(base_spend + sum(cumulatives))
        double_counted = any(
            abs(claimed - shape) <= _EPSILON for shape in naive_shapes
        )
        findings.append(
            MergeFinding(
                kind=(
                    "budget_double_count"
                    if double_counted
                    else "claimed_total_mismatch"
                ),
                branches=tuple(v.name for v in views),
                detail=dimension,
                message=(
                    "claimed joined %s total %r double counts the "
                    "shared base spend %r across %d branches; the "
                    "correct total, base counted once, is %r"
                    % (dimension, claimed, base_spend, len(views),
                       correct)
                    if double_counted
                    else "claimed joined %s total %r does not match "
                    "the computed total %r (base %r counted once, "
                    "plus every branch)"
                    % (dimension, claimed, correct, base_spend)
                ),
            )
        )

    # The same recorded step in two branches is spend and writes
    # counted twice, usually a pre-fork step copied into both.
    step_owners: dict = {}
    for view in views:
        for step_id in view.step_ids:
            step_owners.setdefault(step_id, []).append(view.name)
    for step_id in sorted(step_owners):
        owners = step_owners[step_id]
        if len(owners) > 1:
            findings.append(
                MergeFinding(
                    kind="duplicate_step_id",
                    branches=tuple(sorted(set(owners))),
                    detail=step_id,
                    message=(
                        "step %r is recorded by branches %s; one "
                        "step cannot stand in two branches, and "
                        "its spend and writes would count twice"
                        % (step_id, ", ".join(sorted(set(owners))))
                    ),
                )
            )

    # Write-write, convergent, commutative, and preferred merges.
    merged = copy.deepcopy(base_state)
    written_keys = sorted(
        {key for view in views for key in view.writes}, key=str
    )
    for key in written_keys:
        writers = [v for v in views if key in v.writes]
        values = tuple((v.name, v.writes[key]) for v in writers)
        if len(writers) == 1:
            value = writers[0].writes[key]
            if value is DELETED:
                merged.pop(key, None)
            else:
                merged[key] = copy.deepcopy(value)
            continue
        distinct = []
        for _, value in values:
            if not any(_same(value, seen) for seen in distinct):
                distinct.append(value)
        if key in commutative:
            base_value = base_state.get(key, DELETED)
            numeric = (
                isinstance(base_value, (int, float))
                and not isinstance(base_value, bool)
                and all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    for _, v in values
                )
            )
            if numeric:
                merged[key] = base_value + sum(
                    v - base_value for _, v in values
                )
                findings.append(
                    MergeFinding(
                        kind="commutative_merge",
                        severity="info",
                        branches=tuple(v.name for v in writers),
                        key=key,
                        values=values,
                        message=(
                            "key %r merged by declared commutative "
                            "deltas from base %r to %r"
                            % (key, base_value, merged[key])
                        ),
                    )
                )
                continue
        if len(distinct) == 1:
            value = distinct[0]
            if value is DELETED:
                merged.pop(key, None)
            else:
                merged[key] = copy.deepcopy(value)
            findings.append(
                MergeFinding(
                    kind="convergent_write",
                    severity="info",
                    branches=tuple(v.name for v in writers),
                    key=key,
                    values=values,
                    message=(
                        "branches %s all write key %r to %r; the "
                        "write converges and merges once"
                        % (", ".join(v.name for v in writers), key,
                           _jsonable(value))
                    ),
                )
            )
            continue
        preferred = prefer.get(key)
        if preferred is not None:
            if preferred in by_name and key in by_name[preferred].writes:
                value = by_name[preferred].writes[key]
                if value is DELETED:
                    merged.pop(key, None)
                else:
                    merged[key] = copy.deepcopy(value)
                findings.append(
                    MergeFinding(
                        kind="resolved_write",
                        severity="info",
                        branches=tuple(v.name for v in writers),
                        key=key,
                        values=values,
                        detail=preferred,
                        message=(
                            "key %r written by branches %s to "
                            "different values; declared preference "
                            "for branch %r resolves it to %r"
                            % (key,
                               ", ".join(v.name for v in writers),
                               preferred, _jsonable(value))
                        ),
                    )
                )
                continue
            findings.append(
                MergeFinding(
                    kind="invalid_preference",
                    branches=tuple(v.name for v in writers),
                    key=key,
                    values=values,
                    detail=str(preferred),
                    message=(
                        "preference for key %r names branch %r, "
                        "which did not write that key"
                        % (key, preferred)
                    ),
                )
            )
            continue
        findings.append(
            MergeFinding(
                kind="write_write",
                branches=tuple(v.name for v in writers),
                key=key,
                values=values,
                message=(
                    "branches %s write key %r from base %r to "
                    "different values: %s; joining would silently "
                    "discard all but one write"
                    % (
                        ", ".join(v.name for v in writers),
                        key,
                        _jsonable(base_state.get(key, DELETED)),
                        ", ".join(
                            "%s=%r" % (name, _jsonable(value))
                            for name, value in values
                        ),
                    )
                ),
            )
        )

    # Read-write and reads that never stood locally.
    if read_write != "ignore":
        reported = set()
        for view in views:
            for key, observed, own in view.reads:
                if key in volatile or key in shared_reads:
                    continue
                expected = (
                    own if own is not None
                    else base_state.get(key, DELETED)
                )
                if not _same(observed, expected):
                    if key in view.writes and _same(
                        observed, view.writes[key]
                    ):
                        continue  # read its own write
                    cross = [
                        other for other in views
                        if other.name != view.name
                        and key in other.writes
                        and _same(observed, other.writes[key])
                    ]
                    if cross:
                        for other in cross:
                            marker = ("cross", view.name, other.name, key)
                            if marker in reported:
                                continue
                            reported.add(marker)
                            findings.append(
                                MergeFinding(
                                    kind="cross_branch_read",
                                    branches=(view.name, other.name),
                                    key=key,
                                    values=(
                                        (view.name, observed),
                                        (other.name,
                                         other.writes[key]),
                                    ),
                                    message=(
                                        "branch %r read key %r as %r, "
                                        "which never stood in the "
                                        "base (%r) or its own writes; "
                                        "it is the value branch %r "
                                        "wrote, so the branches were "
                                        "not isolated"
                                        % (view.name, key,
                                           _jsonable(observed),
                                           _jsonable(expected),
                                           other.name)
                                    ),
                                )
                            )
                    else:
                        marker = ("unexplained", view.name, key,
                                  repr(_canonical(observed))
                                  if observed is not DELETED else "deleted")
                        if marker in reported:
                            continue
                        reported.add(marker)
                        findings.append(
                            MergeFinding(
                                kind="unexplained_read",
                                branches=(view.name,),
                                key=key,
                                values=((view.name, observed),),
                                message=(
                                    "branch %r read key %r as %r, "
                                    "which matches neither the base "
                                    "value %r nor its own writes; "
                                    "the state it decided from is "
                                    "not the state that forked"
                                    % (view.name, key,
                                       _jsonable(observed),
                                       _jsonable(expected))
                                ),
                            )
                        )
                    continue
                if key in view.writes:
                    continue  # write-write or delta merge covers it
                for other in views:
                    if other.name == view.name or key not in other.writes:
                        continue
                    if _same(other.writes[key], observed):
                        continue
                    marker = ("rw", view.name, other.name, key)
                    if marker in reported:
                        continue
                    reported.add(marker)
                    findings.append(
                        MergeFinding(
                            kind="read_write",
                            severity=read_write,
                            branches=(view.name, other.name),
                            key=key,
                            values=(
                                (view.name, observed),
                                (other.name, other.writes[key]),
                            ),
                            message=(
                                "branch %r read key %r as %r and "
                                "decided from it, while branch %r "
                                "rewrote it to %r; the joined state "
                                "replaces the value the decision "
                                "rested on"
                                % (view.name, key, _jsonable(observed),
                                   other.name,
                                   _jsonable(other.writes[key]))
                            ),
                        )
                    )

    # Effects across branches, and against the checkpoint.
    keyed: dict = {}
    unkeyed: dict = {}
    for view in views:
        for effect in view.effects:
            identity = (
                effect["tool"],
                effect_fingerprint(effect["tool"] or "", effect["args"]),
            )
            if effect["idempotency_key"]:
                keyed.setdefault(effect["idempotency_key"], []).append(
                    (view.name, identity, effect)
                )
            elif effect["tool"]:
                unkeyed.setdefault(identity, []).append(view.name)
    for key in sorted(keyed):
        entries = keyed[key]
        owners = sorted({name for name, _, _ in entries})
        identities = {identity for _, identity, _ in entries}
        known_identities = {
            identity for _, identity, effect in entries
            if effect["tool"] is not None
        }
        if key in base_effect_keys and key not in deduped:
            findings.append(
                MergeFinding(
                    kind="duplicate_effect",
                    branches=tuple(owners),
                    detail=key,
                    message=(
                        "branches %s issue idempotency key %r, "
                        "which the checkpoint says already stood "
                        "before the fork"
                        % (", ".join(owners), key)
                    ),
                )
            )
            continue
        if len(entries) < 2:
            continue
        if len(known_identities) > 1:
            findings.append(
                MergeFinding(
                    kind="effect_key_conflict",
                    branches=tuple(owners),
                    detail=key,
                    message=(
                        "idempotency key %r names different "
                        "operations in branches %s; one key is one "
                        "logical operation, and dedupe cannot "
                        "save the second"
                        % (key, ", ".join(owners))
                    ),
                )
            )
        elif key in deduped:
            findings.append(
                MergeFinding(
                    kind="deduped_effect",
                    severity="info",
                    branches=tuple(owners),
                    detail=key,
                    message=(
                        "idempotency key %r issued by branches %s "
                        "is declared deduped; the join records a "
                        "safe retry, not a second effect"
                        % (key, ", ".join(owners))
                    ),
                )
            )
        else:
            findings.append(
                MergeFinding(
                    kind="duplicate_effect",
                    branches=tuple(owners),
                    detail=key,
                    message=(
                        "idempotency key %r is issued %d times "
                        "across branches %s; the effect stands "
                        "more than once at the join"
                        % (key, len(entries), ", ".join(owners))
                    ),
                )
            )
    for identity in sorted(unkeyed, key=repr):
        owners = sorted(set(unkeyed[identity]))
        if len(owners) > 1:
            findings.append(
                MergeFinding(
                    kind="duplicate_effect",
                    branches=tuple(owners),
                    detail=identity[0],
                    message=(
                        "branches %s issue the identical unkeyed "
                        "%r effect; with no idempotency key there "
                        "is nothing to tell a retry from a second "
                        "intended effect"
                        % (", ".join(owners), identity[0])
                    ),
                )
            )

    if len(views) == 1:
        findings.append(
            MergeFinding(
                kind="single_branch",
                severity="info",
                branches=(views[0].name,),
                message=(
                    "one branch joined; the merge is the base plus "
                    "that branch, with nothing to conflict against"
                ),
            )
        )

    findings.sort(key=_finding_sort_key)
    errors = [f for f in findings if f.severity == "error"]
    if any(f.kind in REJECT_KINDS for f in errors):
        status = "reject"
    elif errors:
        status = "conflict"
    else:
        status = "clean"

    if claimed_merged_state is not None:
        if status != "clean":
            findings.append(
                MergeFinding(
                    kind="claimed_merge_mismatch",
                    branches=tuple(v.name for v in views),
                    message=(
                        "a merged state is claimed but the verdict "
                        "is %s; these branches do not merge into "
                        "any state until the findings are resolved"
                        % status
                    ),
                )
            )
            status = "reject"
        else:
            drift = _drift_keys(merged, claimed_merged_state, volatile)
            if drift:
                findings.append(
                    MergeFinding(
                        kind="claimed_merge_mismatch",
                        branches=tuple(v.name for v in views),
                        detail=", ".join(drift),
                        message=(
                            "claimed merged state differs from the "
                            "computed merge on keys: %s"
                            % ", ".join(drift)
                        ),
                    )
                )
                status = "reject"
        findings.sort(key=_finding_sort_key)

    return MergeVerdict(
        status=status,
        findings=findings,
        merged_state=merged if status == "clean" else None,
        base_state=base_state,
        branch_names=tuple(sorted(set(names))),
        branch_writes={
            view.name: dict(view.writes) for view in views
        },
        branch_spend={
            view.name: {
                "tokens": view.tokens,
                "cost_usd": view.cost_usd,
                "steps": view.steps,
            }
            for view in views
        },
        base_tokens=int(resolved_base_tokens),
        base_cost_usd=float(resolved_base_cost),
        base_steps=int(resolved_base_steps),
        total_tokens=int(total_tokens),
        total_cost_usd=float(total_cost),
        total_steps=int(total_steps),
    )


def check_fork_join(
    base: Any, branches: Iterable[Branch], **kw: Any
) -> MergeVerdict:
    """Grade a fork-join; same verdict as ``join_branches``."""
    return join_branches(base, branches, **kw)


@dataclass(frozen=True)
class ForkJoinContract(TrajectoryContract):
    """A fork-join rule that is also a trajectory contract.

    Build these with ``fork_join_contract`` rather than directly.
    Steps name their branch in ``args[branch_field]`` and declare
    ``writes`` and ``reads`` in their arguments, because an
    interleaved trace has one sequential state and branch-local
    state cannot be diffed out of it reliably. A step with a tool
    in ``join_tools`` is the join; it may declare ``merged_state``
    and claimed totals in its arguments.
    """

    base: Any = None
    max_total_tokens: Optional[int] = None
    max_total_cost_usd: Optional[float] = None
    max_total_steps: Optional[int] = None
    volatile_keys: tuple = ()
    commutative_keys: tuple = ()
    prefer: tuple = ()  # (key, branch) pairs, frozen friendly
    read_write: str = "error"
    shared_read_keys: tuple = ()
    deduped_effect_keys: tuple = ()
    effect_tools: tuple = ()
    branch_field: str = "branch"
    join_tools: tuple = ("join",)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.base, (dict, Checkpoint)):
            raise ValueError(
                "fork-join contract needs a base state dict or a "
                "Checkpoint"
            )
        if self.read_write not in READ_WRITE_MODES:
            raise ValueError(
                "read_write must be one of %r, got %r"
                % (READ_WRITE_MODES, self.read_write)
            )
        if not self.branch_field:
            raise ValueError("branch_field must not be empty")
        for name in (
            "volatile_keys", "commutative_keys", "shared_read_keys",
            "deduped_effect_keys", "effect_tools", "join_tools",
        ):
            object.__setattr__(
                self, name, _key_set(getattr(self, name), name)
            )
        object.__setattr__(
            self, "prefer", tuple(sorted(dict(self.prefer).items()))
        )
        if isinstance(self.base, dict):
            object.__setattr__(self, "base", copy.deepcopy(self.base))
        spec = self

        def predicate(records: list) -> Any:
            verdict = spec.grade(records)
            if verdict is None:
                return True
            for finding in verdict.errors:
                return finding.message
            return True

        object.__setattr__(self, "predicate", predicate)

    def _policy(self) -> dict:
        return {
            "max_total_tokens": self.max_total_tokens,
            "max_total_cost_usd": self.max_total_cost_usd,
            "max_total_steps": self.max_total_steps,
            "volatile_keys": self.volatile_keys,
            "commutative_keys": self.commutative_keys,
            "prefer": dict(self.prefer),
            "read_write": self.read_write,
            "shared_read_keys": self.shared_read_keys,
            "deduped_effect_keys": self.deduped_effect_keys,
            "effect_tools": self.effect_tools,
        }

    def grade(self, records: list) -> Optional[MergeVerdict]:
        """Grade an interleaved trace prefix.

        Returns None while fewer than two branches have appeared
        and no join step stands, because there is nothing to join
        yet. Before the join, only irreversible findings are
        reported as errors; a write-write conflict can still
        converge, so it is graded at the join step.
        """
        grouped: dict = {}
        order: list = []
        join_args = None
        for record in _standing(records, None):
            tool = _field(record, "tool")
            args = _field(record, "args")
            args = args if isinstance(args, dict) else {}
            if tool in self.join_tools:
                join_args = args
                # One contract grades one fork. Steps after the
                # join are the parent continuing, or a new fork
                # for a new contract, not more of this join.
                break
            name = args.get(self.branch_field)
            if not isinstance(name, str) or not name:
                continue
            if name not in grouped:
                grouped[name] = []
                order.append(name)
            grouped[name].append(record)
        if len(grouped) < 2 and join_args is None:
            return None
        branches = []
        for name in order:
            writes: dict = {}
            reads: list = []
            effects: list = []
            tokens = 0
            cost = 0.0
            cumulative_tokens = None
            cumulative_cost = None
            step_ids = []
            for record in grouped[name]:
                args = _field(record, "args")
                args = args if isinstance(args, dict) else {}
                declared_writes = args.get("writes")
                if isinstance(declared_writes, dict):
                    for key, value in declared_writes.items():
                        writes[str(key)] = _normalise_value(value)
                else:
                    before = _field(record, "state_before")
                    after = _field(record, "state_after")
                    if isinstance(before, dict) and isinstance(after, dict):
                        for key in set(before) | set(after):
                            if key not in after:
                                writes[str(key)] = DELETED
                            elif key not in before or not _same(
                                before[key], after[key]
                            ):
                                writes[str(key)] = copy.deepcopy(
                                    after[key]
                                )
                declared_reads = args.get("reads")
                if isinstance(declared_reads, dict):
                    reads.extend(
                        (str(k), _normalise_value(v))
                        for k, v in declared_reads.items()
                    )
                elif isinstance(declared_reads, (list, tuple)):
                    before = _field(record, "state_before")
                    for item in declared_reads:
                        if isinstance(item, str):
                            source = before if isinstance(before, dict) else {}
                            reads.append(
                                (item, source.get(item, DELETED))
                            )
                        else:
                            key, value = item
                            reads.append(
                                (str(key), _normalise_value(value))
                            )
                effects.extend(
                    _effect_from_record(record, self.effect_tools)
                )
                tokens += int(_number(_field(record, "tokens"), 0))
                cost += _number(_field(record, "cost_usd"), 0.0)
                if isinstance(args.get("cumulative_tokens"), (int, float)):
                    cumulative_tokens = int(args["cumulative_tokens"])
                if isinstance(args.get("cumulative_cost_usd"), (int, float)):
                    cumulative_cost = float(args["cumulative_cost_usd"])
                if args.get("step_id") is not None:
                    step_ids.append(str(args["step_id"]))
            branches.append(
                Branch(
                    name=name,
                    writes=writes,
                    reads=tuple(reads),
                    effects=tuple(effects),
                    tokens=tokens,
                    cost_usd=cost,
                    steps=len(grouped[name]),
                    cumulative_tokens=cumulative_tokens,
                    cumulative_cost_usd=cumulative_cost,
                    step_ids=tuple(step_ids),
                )
            )
        if not branches:
            return MergeVerdict(
                status="reject",
                findings=[
                    MergeFinding(
                        kind="empty_join",
                        message=(
                            "a join step stands but no branch steps "
                            "precede it; there is nothing to merge"
                        ),
                    )
                ],
                base_state=(
                    copy.deepcopy(self.base.state)
                    if isinstance(self.base, Checkpoint)
                    else copy.deepcopy(self.base)
                ),
            )
        kw = self._policy()
        if join_args is not None:
            if isinstance(join_args.get("merged_state"), dict):
                kw["claimed_merged_state"] = join_args["merged_state"]
            for field_name in (
                "claimed_total_tokens",
                "claimed_total_cost_usd",
                "claimed_total_steps",
            ):
                if isinstance(join_args.get(field_name), (int, float)):
                    kw[field_name] = join_args[field_name]
        verdict = join_branches(self.base, branches, **kw)
        if join_args is None:
            # Not final yet: a write-write conflict may still
            # converge, and a claimed merge does not exist. Only
            # irreversible findings fail the prefix.
            verdict.findings = [
                f for f in verdict.findings
                if f.severity != "error" or f.kind in IRREVERSIBLE_KINDS
            ]
            errors = verdict.errors
            if any(f.kind in REJECT_KINDS for f in errors):
                verdict.status = "reject"
            elif errors:
                verdict.status = "conflict"
            else:
                verdict.status = "clean"
            if verdict.status != "clean":
                verdict.merged_state = None
        return verdict

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "base": (
                {"checkpoint": self.base.to_dict()}
                if isinstance(self.base, Checkpoint)
                else {"state": copy.deepcopy(self.base)}
            ),
            "max_total_tokens": self.max_total_tokens,
            "max_total_cost_usd": self.max_total_cost_usd,
            "max_total_steps": self.max_total_steps,
            "volatile_keys": list(self.volatile_keys),
            "commutative_keys": list(self.commutative_keys),
            "prefer": dict(self.prefer),
            "read_write": self.read_write,
            "shared_read_keys": list(self.shared_read_keys),
            "deduped_effect_keys": list(self.deduped_effect_keys),
            "effect_tools": list(self.effect_tools),
            "branch_field": self.branch_field,
            "join_tools": list(self.join_tools),
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ForkJoinContract":
        base_data = data.get("base") or {}
        if "checkpoint" in base_data:
            base = Checkpoint.from_dict(base_data["checkpoint"])
        else:
            base = base_data.get("state") or {}
        return fork_join_contract(
            base,
            max_total_tokens=data.get("max_total_tokens"),
            max_total_cost_usd=data.get("max_total_cost_usd"),
            max_total_steps=data.get("max_total_steps"),
            volatile_keys=data.get("volatile_keys") or (),
            commutative_keys=data.get("commutative_keys") or (),
            prefer=data.get("prefer") or {},
            read_write=data.get("read_write", "error"),
            shared_read_keys=data.get("shared_read_keys") or (),
            deduped_effect_keys=data.get("deduped_effect_keys") or (),
            effect_tools=data.get("effect_tools") or (),
            branch_field=data.get("branch_field", "branch"),
            join_tools=data.get("join_tools") or ("join",),
            severity=data.get("severity", "error"),
            name=data.get("name"),
        )


def fork_join_contract(
    base: Any,
    max_total_tokens: Optional[int] = None,
    max_total_cost_usd: Optional[float] = None,
    max_total_steps: Optional[int] = None,
    volatile_keys: Iterable[str] = (),
    commutative_keys: Iterable[str] = (),
    prefer: Optional[dict] = None,
    read_write: str = "error",
    shared_read_keys: Iterable[str] = (),
    deduped_effect_keys: Iterable[str] = (),
    effect_tools: Iterable[str] = (),
    branch_field: str = "branch",
    join_tools: Iterable[str] = ("join",),
    severity: str = "error",
    name: Optional[str] = None,
) -> ForkJoinContract:
    """Hold parallel branches to a clean join at ``base``.

    Steps declare their branch, writes, and reads in their
    arguments. Caps are whole-run totals with base spend counted
    once. See the module docstring for the checks and the limits.
    """
    if name is None:
        if isinstance(base, Checkpoint):
            name = "fork_join(%s@%d)" % (base.run_id, base.next_step)
        else:
            name = "fork_join"
    return ForkJoinContract(
        name=name,
        predicate=lambda records: True,
        severity=severity,
        base=base,
        max_total_tokens=max_total_tokens,
        max_total_cost_usd=max_total_cost_usd,
        max_total_steps=max_total_steps,
        volatile_keys=tuple(volatile_keys),
        commutative_keys=tuple(commutative_keys),
        prefer=tuple((prefer or {}).items()),
        read_write=read_write,
        shared_read_keys=tuple(shared_read_keys),
        deduped_effect_keys=tuple(deduped_effect_keys),
        effect_tools=tuple(effect_tools),
        branch_field=branch_field,
        join_tools=tuple(join_tools),
    )


# ---------------------------------------------------------------------------
# Seeded cases.
# ---------------------------------------------------------------------------

_SEED_BASE = {"balance": 100, "paid": True, "note": "open", "clock": 100}


def _seed_checkpoint(**kw: Any) -> Checkpoint:
    values = {
        "run_id": "order-7",
        "next_step": 2,
        "state": dict(_SEED_BASE),
        "tokens_spent": 800,
        "cost_spent_usd": 0.8,
        "effect_keys": ("charge-1",),
    }
    values.update(kw)
    return Checkpoint.capture(**values)


def seeded_fork_join_cases() -> list:
    """Labelled synthetic cases for ``evaluate_fork_join``.

    Planted cases are join faults that must be caught: a
    write-write conflict, a delete against a rewrite, a stale
    read, a read across the fork, a duplicate effect key, one key
    naming two operations, a checkpoint effect re-issued, spend
    past the whole-run cap, a claimed total that double counts
    the base, a cumulative counter that reset, a branch that did
    not fork from the base, and a claimed merge that is not this
    merge. Clean cases are the near misses: disjoint writes, a
    convergent write, a commutative delta merge, a preferred
    branch resolving a key, a shared read, a deduped effect,
    totals landing exactly on the cap, cumulative counters
    converted correctly, volatile keys moving, a write back to
    the base value, a single branch, and branches built from
    records. Synthetic by construction; they show the rules
    behave as stated, not how often real joins conflict.
    """
    base = dict(_SEED_BASE)
    cases = [
        {
            "name": "write-write-conflict",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"balance": 70}),
            ]),
        },
        {
            "name": "delete-against-rewrite",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch("left", writes={"note": DELETED}),
                Branch("right", writes={"note": "closed"}),
            ]),
        },
        {
            "name": "stale-read",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch("left", reads={"balance": 100},
                       writes={"note": "checked"}),
                Branch("right", writes={"balance": 70}),
            ]),
        },
        {
            "name": "read-across-fork",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch("left", reads={"balance": 70}),
                Branch("right", writes={"balance": 70}),
            ]),
        },
        {
            "name": "duplicate-effect-key",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch("left", effects=("refund-1",)),
                Branch("right", effects=("refund-1",)),
            ]),
        },
        {
            "name": "effect-key-two-operations",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch("left", effects=(
                    {"tool": "refund", "args": {"amount": 20},
                     "idempotency_key": "refund-1"},)),
                Branch("right", effects=(
                    {"tool": "refund", "args": {"amount": 30},
                     "idempotency_key": "refund-1"},)),
            ]),
        },
        {
            "name": "checkpoint-effect-reissued",
            "planted": True,
            "check": lambda: join_branches(_seed_checkpoint(), [
                Branch("left", effects=("charge-1",)),
                Branch("right", writes={"note": "done"}),
            ]),
        },
        {
            "name": "spend-past-cap",
            "planted": True,
            "check": lambda: join_branches(
                _seed_checkpoint(),
                [
                    Branch("left", tokens=150),
                    Branch("right", tokens=100),
                ],
                max_total_tokens=1000,
            ),
        },
        {
            "name": "claimed-total-double-counts",
            "planted": True,
            "check": lambda: join_branches(
                _seed_checkpoint(),
                [
                    Branch("left", tokens=100,
                           cumulative_tokens=900),
                    Branch("right", tokens=150,
                           cumulative_tokens=950),
                ],
                claimed_total_tokens=1850,
            ),
        },
        {
            "name": "cumulative-counter-reset",
            "planted": True,
            "check": lambda: join_branches(
                _seed_checkpoint(),
                [
                    Branch("left", tokens=100,
                           cumulative_tokens=100),
                    Branch("right", tokens=50),
                ],
            ),
        },
        {
            "name": "branch-forked-elsewhere",
            "planted": True,
            "check": lambda: join_branches(base, [
                Branch.from_records("left", [{
                    "index": 2, "tool": "refund", "args": {},
                    "state_before": dict(base, balance=60),
                    "state_after": dict(base, balance=20),
                    "tokens": 100, "status": "accepted",
                }]),
                Branch("right", writes={"note": "done"}),
            ]),
        },
        {
            "name": "claimed-merge-is-not-the-merge",
            "planted": True,
            "check": lambda: join_branches(
                base,
                [
                    Branch("left", writes={"balance": 80}),
                    Branch("right", writes={"note": "done"}),
                ],
                claimed_merged_state=dict(base, balance=80),
            ),
        },
        {
            "name": "disjoint-writes",
            "planted": False,
            "check": lambda: join_branches(base, [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"note": "done"}),
            ]),
        },
        {
            "name": "convergent-write",
            "planted": False,
            "check": lambda: join_branches(base, [
                Branch("left", writes={"note": "done"}),
                Branch("right", writes={"note": "done"}),
            ]),
        },
        {
            "name": "commutative-delta-merge",
            "planted": False,
            "check": lambda: join_branches(
                base,
                [
                    Branch("left", writes={"balance": 80}),
                    Branch("right", writes={"balance": 90}),
                ],
                commutative_keys=("balance",),
            ),
        },
        {
            "name": "preferred-branch-resolves",
            "planted": False,
            "check": lambda: join_branches(
                base,
                [
                    Branch("left", writes={"balance": 80}),
                    Branch("right", writes={"balance": 70}),
                ],
                prefer={"balance": "left"},
            ),
        },
        {
            "name": "shared-read-exempt",
            "planted": False,
            "check": lambda: join_branches(
                base,
                [
                    Branch("left", reads={"balance": 100},
                           writes={"note": "checked"}),
                    Branch("right", writes={"balance": 70}),
                ],
                shared_read_keys=("balance",),
            ),
        },
        {
            "name": "deduped-effect",
            "planted": False,
            "check": lambda: join_branches(
                base,
                [
                    Branch("left", effects=("refund-1",)),
                    Branch("right", effects=("refund-1",)),
                ],
                deduped_effect_keys=("refund-1",),
            ),
        },
        {
            "name": "totals-exactly-on-cap",
            "planted": False,
            "check": lambda: join_branches(
                _seed_checkpoint(),
                [
                    Branch("left", tokens=100),
                    Branch("right", tokens=100),
                ],
                max_total_tokens=1000,
            ),
        },
        {
            "name": "cumulative-counters-converted",
            "planted": False,
            "check": lambda: join_branches(
                _seed_checkpoint(),
                [
                    Branch("left", cumulative_tokens=900),
                    Branch("right", cumulative_tokens=950),
                ],
                claimed_total_tokens=1050,
            ),
        },
        {
            "name": "volatile-keys-move",
            "planted": False,
            "check": lambda: join_branches(
                base,
                [
                    Branch("left", writes={"clock": 110}),
                    Branch("right", writes={"clock": 120}),
                ],
                volatile_keys=("clock",),
            ),
        },
        {
            "name": "write-back-to-base",
            "planted": False,
            "check": lambda: join_branches(base, [
                Branch("left", writes={"balance": 100}),
                Branch("right", writes={"balance": 70}),
            ]),
        },
        {
            "name": "single-branch",
            "planted": False,
            "check": lambda: join_branches(base, [
                Branch("left", writes={"balance": 80}),
            ]),
        },
        {
            "name": "branches-from-records",
            "planted": False,
            "check": lambda: join_branches(base, [
                Branch.from_records("left", [{
                    "index": 2, "tool": "refund",
                    "args": {"idempotency_key": "refund-1",
                             "reads": ["paid"]},
                    "state_before": dict(base),
                    "state_after": dict(base, balance=80),
                    "tokens": 100, "status": "accepted",
                }]),
                Branch.from_records("right", [{
                    "index": 2, "tool": "note", "args": {},
                    "state_before": dict(base),
                    "state_after": dict(base, note="done"),
                    "tokens": 50, "status": "accepted",
                }]),
            ]),
        },
    ]
    return cases


def evaluate_fork_join(cases: Optional[Iterable[dict]] = None) -> dict:
    """Run the seeded cases and report detection and false positives.

    A planted case counts as detected when grading it produces a
    conflict or reject verdict. A clean case counts as a false
    positive when it produces one anyway. Failures are counted,
    never dropped.
    """
    selected = list(cases) if cases is not None else seeded_fork_join_cases()
    details = []
    planted_total = planted_detected = 0
    clean_total = clean_false_positives = 0
    for case in selected:
        verdict = case["check"]()
        detected = not verdict.ok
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
                "status": verdict.status,
                "kinds": [f.kind for f in verdict.errors],
                "message": (
                    verdict.errors[0].message if verdict.errors else None
                ),
            }
        )
    return {
        "planted_total": planted_total,
        "planted_detected": planted_detected,
        "clean_total": clean_total,
        "clean_false_positives": clean_false_positives,
        "details": details,
    }
