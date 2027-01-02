"""Tensor parallel sequence parallel contracts.

In a tensor parallel transformer block with sequence
parallelism, the row parallel projection ends in a
reduce-scatter instead of an all-reduce: each rank
keeps the sum over ranks of one sequence shard, runs
the norm and dropout on that shard alone, and an
all-gather then rebuilds the full sequence in rank
order before the next column parallel projection.
Almost every way to get that wrong is silent. Running
an all-reduce where the reduce-scatter belongs leaves
every rank holding the full sequence, so the norm runs
four times on the same tokens and the memory saving
the design exists for quietly disappears. Keeping only
the local partial, dropping one rank from the sum, or
counting one rank twice changes every token value
without changing any shape. Taking the neighbouring
rank's shard, or gathering the shards in reversed or
rotated rank order, permutes the sequence, so each
position attends and is scored as a different token.
Averaging instead of summing rescales the residual
stream by the tensor parallel degree. None of these
raise; the model still runs and the loss just gets
worse for reasons nobody can see in a shape log.

The mechanism here is a reduce-scatter, all-gather,
and finish record stream checked against a declared
policy. Each reduce-scatter records the run, training
step, layer, and block it belongs to, the per rank
partial matrices before the collective, the ranks
that contributed, and whatever the loop claims it
produced: the per rank shards, their sums, the shard
token count, and the bytes sent per rank. The gate
recomputes each shard as the sum over ranks of that
rank's sequence slice, so a claimed shard matching
the full all-reduce result, the local partial alone,
a sum missing one rank, a sum counting one rank
twice, the mean instead of the sum, another rank's
slice, or the previous block's shard is named as
that specific mistake instead of a generic mismatch.
Each all-gather records the shards it gathered from
and the claimed full sequence; the gate recomputes
the concatenation in rank order and names a reversed
or rotated rank order, a duplicated shard standing
in for a missing one, or one shard replicated across
the whole sequence. A block must reduce-scatter
before it all-gathers, each collective runs exactly
once per block, and finishing checks the claimed
block, collective, and byte totals against the
record, with no block left open. Claimed bytes
recompute from the ring formula, so claiming
all-reduce traffic for a reduce-scatter, or the full
unsharded tensor, is named as well.

``TensorParallelPolicy`` declares the gate. Policies
serialise with ``to_dict`` and ``from_dict``, unknown
fields rejected, fingerprint verified against
contents.

``TensorParallelLedger`` is the live gate.
``verify_reduce_scatter``, ``verify_all_gather``, and
``verify_finish`` check one record and either accept
it, advancing the run, or refuse it naming every
break found. The ``audit_`` variants run the same
checks without mutating anything.

``check_tensor_parallel`` grades a recorded run,
trace, or record list after the fact. Records name
``tp_reduce_scatter``, ``tp_all_gather``, or
``tp_finish``, or carry an ``action`` of
reduce_scatter, all_gather, or finish in ``args``,
nested under ``args["tensor_parallel"]`` or flat.
Findings name the failure, and
``tensor_parallel_contract`` packages the grading as
a trajectory contract.

Honest limits. These contracts grade recorded
matrices and claims, not tensors inside a model or
traffic on a real interconnect. A consistent record
can still come from partials that were wrong before
the collective, from the wrong layer, or from ranks
that never actually communicated and instead copied
one another's buffers. Between the reduce-scatter
and the all-gather a real block transforms its shard
with a norm and dropout, so shard continuity across
that region is only checked when the policy declares
it, for an identity region or a separately recorded
transform; without it, a shard swapped inside the
region is visible only if the gathered claim exposes
it. The byte counts are the declared ring formula
for one collective, not measured wire traffic, and
the sequence must divide evenly across ranks, so a
stack padding uneven sequences will be refused even
when its own padding arithmetic is consistent.
Nothing here runs a model, a collective library, or
a GPU: the matrices are taken as recorded, and
whether the next projection then used them is
outside the record.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

COLLECTIVES = ("reduce_scatter", "all_gather",
               "all_reduce")


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) \
        and not isinstance(value, bool)


def _fingerprint(contents: dict) -> str:
    return hashlib.sha256(
        repr(_canonical(contents)).encode("utf-8")
    ).hexdigest()[:16]


def shard_tokens(sequence_length: int,
                 tp_degree: int) -> int:
    """Tokens each rank owns under sequence sharding."""
    if not _is_int(sequence_length) \
            or sequence_length < 1:
        raise ValueError(
            "sequence_length must be an integer >= 1")
    if not _is_int(tp_degree) or tp_degree < 1:
        raise ValueError(
            "tp_degree must be an integer >= 1")
    if sequence_length % tp_degree:
        raise ValueError(
            "sequence_length must divide evenly "
            "across tp_degree ranks")
    return sequence_length // tp_degree


def shard_bounds(sequence_length: int, tp_degree: int,
                 rank: int) -> tuple:
    """The [start, end) token range one rank owns."""
    tokens = shard_tokens(sequence_length, tp_degree)
    if not _is_int(rank) or not 0 <= rank < tp_degree:
        raise ValueError(
            "rank must be an integer in "
            "[0, tp_degree)")
    return (rank * tokens, (rank + 1) * tokens)


def _matrix_rows(matrix: Any) -> Optional[list]:
    if not isinstance(matrix, (list, tuple)):
        return None
    rows = []
    for row in matrix:
        if not isinstance(row, (list, tuple)):
            return None
        rows.append(list(row))
    return rows


def reduce_scatter_shards(partials: Any) -> list:
    """The shard each rank keeps after reduce-scatter.

    ``partials`` holds one sequence by hidden matrix
    per rank. Rank r keeps the sum over ranks of rows
    ``[r * shard, (r + 1) * shard)``.
    """
    if not isinstance(partials, (list, tuple)) \
            or not partials:
        raise ValueError(
            "partials must be a non-empty list of "
            "per rank matrices")
    matrices = []
    for partial in partials:
        rows = _matrix_rows(partial)
        if rows is None or not rows:
            raise ValueError(
                "each partial must be a non-empty "
                "matrix of rows")
        matrices.append(rows)
    sequence_length = len(matrices[0])
    hidden_dim = len(matrices[0][0])
    for rows in matrices:
        if len(rows) != sequence_length or any(
                len(row) != hidden_dim for row in rows):
            raise ValueError(
                "all partials must share one shape")
        if any(not _is_number(value)
               for row in rows for value in row):
            raise ValueError(
                "partial values must be finite numbers")
    tokens = shard_tokens(sequence_length,
                          len(matrices))
    shards = []
    for rank in range(len(matrices)):
        start = rank * tokens
        shard = []
        for offset in range(tokens):
            row = []
            for dim in range(hidden_dim):
                row.append(sum(
                    matrices[source][start + offset][dim]
                    for source in range(len(matrices))))
            shard.append(row)
        shards.append(shard)
    return shards


def all_gather_sequence(shards: Any) -> list:
    """The full sequence from per rank shards, in
    rank order."""
    if not isinstance(shards, (list, tuple)) \
            or not shards:
        raise ValueError(
            "shards must be a non-empty list of "
            "per rank matrices")
    gathered = []
    hidden_dim = None
    for shard in shards:
        rows = _matrix_rows(shard)
        if rows is None or not rows:
            raise ValueError(
                "each shard must be a non-empty "
                "matrix of rows")
        if hidden_dim is None:
            hidden_dim = len(rows[0])
        if any(len(row) != hidden_dim for row in rows):
            raise ValueError(
                "all shards must share one hidden "
                "dimension")
        if any(not _is_number(value)
               for row in rows for value in row):
            raise ValueError(
                "shard values must be finite numbers")
        gathered.extend(rows)
    return gathered


def collective_bytes_per_rank(
        collective: str, sequence_length: int,
        hidden_dim: int, tp_degree: int,
        bytes_per_element: int = 2) -> int:
    """Bytes one rank sends in a ring collective.

    Reduce-scatter and all-gather each move
    ``(tp_degree - 1) / tp_degree`` of the tensor per
    rank; all-reduce moves twice that. The sequence
    must divide evenly across ranks.
    """
    if collective not in COLLECTIVES:
        raise ValueError(
            "collective must be one of %s"
            % (", ".join(COLLECTIVES)))
    if not _is_int(hidden_dim) or hidden_dim < 1:
        raise ValueError(
            "hidden_dim must be an integer >= 1")
    if not _is_int(bytes_per_element) \
            or bytes_per_element < 1:
        raise ValueError(
            "bytes_per_element must be an integer "
            ">= 1")
    tokens = shard_tokens(sequence_length, tp_degree)
    one_way = (tp_degree - 1) * tokens * hidden_dim \
        * bytes_per_element
    if collective == "all_reduce":
        return 2 * one_way
    return one_way


@dataclass(frozen=True)
class TensorParallelPolicy:
    """The declared sequence parallel gate.

    ``tp_degree`` is the tensor parallel rank count,
    ``sequence_length`` the declared full sequence,
    ``hidden_dim`` the recorded row width, and
    ``bytes_per_element`` the element size behind the
    byte claims. ``max_sequence_length`` caps a
    sequence, and ``allow_sequence_length_override``
    permits a record to carry its own sequence length
    (still divisible across ranks, still pinned
    between a block's two collectives).
    ``require_contributors`` requires every
    reduce-scatter to name the ranks that contributed.
    The ``require_claimed_`` switches require those
    claims on every collective.
    ``require_shard_continuity`` holds the all-gather
    shards to the reduce-scatter output exactly, for
    an identity region between the collectives; leave
    it off when a norm and dropout transform the
    shard in between. ``allow_standalone_all_gather``
    permits an all-gather with no reduce-scatter on
    record for its block, and
    ``allow_open_block_at_finish`` permits finishing
    with a block still awaiting its all-gather.
    ``claim_tolerance`` is the absolute tolerance for
    recomputed claims.
    """

    tp_degree: int = 4
    sequence_length: int = 8
    hidden_dim: int = 2
    bytes_per_element: int = 2
    max_sequence_length: Optional[int] = None
    allow_sequence_length_override: bool = False
    require_contributors: bool = True
    require_claimed_shards: bool = False
    require_claimed_gathered: bool = False
    require_shard_continuity: bool = False
    allow_standalone_all_gather: bool = False
    allow_open_block_at_finish: bool = False
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.tp_degree) \
                or self.tp_degree < 1:
            raise ValueError(
                "tp_degree must be an integer >= 1")
        shard_tokens(self.sequence_length,
                     self.tp_degree)
        if not _is_int(self.hidden_dim) \
                or self.hidden_dim < 1:
            raise ValueError(
                "hidden_dim must be an integer >= 1")
        if not _is_int(self.bytes_per_element) \
                or self.bytes_per_element < 1:
            raise ValueError(
                "bytes_per_element must be an integer "
                ">= 1")
        if self.max_sequence_length is not None and (
                not _is_int(self.max_sequence_length)
                or self.max_sequence_length
                < self.sequence_length):
            raise ValueError(
                "max_sequence_length must be an "
                "integer >= sequence_length or None")
        for name in (
                "allow_sequence_length_override",
                "require_contributors",
                "require_claimed_shards",
                "require_claimed_gathered",
                "require_shard_continuity",
                "allow_standalone_all_gather",
                "allow_open_block_at_finish"):
            if not isinstance(getattr(self, name),
                              bool):
                raise ValueError(
                    "%s must be a bool" % name)
        if not _is_number(self.claim_tolerance) or \
                self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number "
                ">= 0")

    def _contents(self) -> dict:
        return {
            "tp_degree": self.tp_degree,
            "sequence_length": self.sequence_length,
            "hidden_dim": self.hidden_dim,
            "bytes_per_element":
                self.bytes_per_element,
            "max_sequence_length":
                self.max_sequence_length,
            "allow_sequence_length_override":
                self.allow_sequence_length_override,
            "require_contributors":
                self.require_contributors,
            "require_claimed_shards":
                self.require_claimed_shards,
            "require_claimed_gathered":
                self.require_claimed_gathered,
            "require_shard_continuity":
                self.require_shard_continuity,
            "allow_standalone_all_gather":
                self.allow_standalone_all_gather,
            "allow_open_block_at_finish":
                self.allow_open_block_at_finish,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) \
            -> "TensorParallelPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls()._contents()
        unknown = set(data) - set(defaults) - \
            {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        contents = {name: data.get(name,
                                   defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint(contents):
            raise ValueError(
                "policy fingerprint does not match "
                "its contents")
        return cls(**contents)


@dataclass(frozen=True)
class TensorParallelFinding:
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
class TensorParallelDecision:
    """The verdict for one collective record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    run_id: Optional[str] = None
    step: Optional[int] = None
    layer: Optional[int] = None
    block: Optional[str] = None
    collective: Optional[str] = None
    sequence_length: Optional[int] = None
    shard_tokens: Optional[int] = None
    bytes_per_rank: int = 0
    open_blocks: int = 0
    completed_blocks: int = 0
    collectives: int = 0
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
                "layer": self.layer,
                "block": self.block,
                "collective": self.collective,
                "sequence_length":
                    self.sequence_length,
                "shard_tokens": self.shard_tokens,
                "bytes_per_rank": self.bytes_per_rank,
                "open_blocks": self.open_blocks,
                "completed_blocks":
                    self.completed_blocks,
                "collectives": self.collectives,
                "finished": self.finished,
                "records_checked":
                    self.records_checked,
                "records_accepted":
                    self.records_accepted,
                "records_rejected":
                    self.records_rejected}


@dataclass
class TensorParallelReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    reduce_scatters: int = 0
    all_gathers: int = 0
    finishes: int = 0
    runs: int = 0
    live_runs: int = 0
    finished_runs: int = 0
    completed_blocks: int = 0
    open_blocks: int = 0

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error"
            for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings
                if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict,
                "ok": self.ok,
                "findings": [f.to_dict()
                             for f in self.findings],
                "records_checked":
                    self.records_checked,
                "records_accepted":
                    self.records_accepted,
                "records_rejected":
                    self.records_rejected,
                "reduce_scatters":
                    self.reduce_scatters,
                "all_gathers": self.all_gathers,
                "finishes": self.finishes,
                "runs": self.runs,
                "live_runs": self.live_runs,
                "finished_runs": self.finished_runs,
                "completed_blocks":
                    self.completed_blocks,
                "open_blocks": self.open_blocks}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "reduce-scatters: %d, all-gathers: %d, "
            "finishes: %d, runs: %d, live runs: %d, "
            "finished runs: %d, completed blocks: "
            "%d, open blocks: %d"
            % (self.reduce_scatters, self.all_gathers,
               self.finishes, self.runs,
               self.live_runs, self.finished_runs,
               self.completed_blocks,
               self.open_blocks),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _empty_run() -> dict:
    return {"finished": False,
            "open": {},
            "completed": set(),
            "seen_reduce_scatter": set(),
            "seen_all_gather": set(),
            "collectives": 0,
            "bytes_per_rank_total": 0,
            "last_shards": None}


class TensorParallelLedger:
    """The live gate for sequence parallel records.

    Every method takes the current step index as
    ``at``; the clock only moves forward. The ledger
    holds each run's open blocks (reduced, awaiting
    their all-gather), completed blocks, collective
    and byte totals, and the last reduce-scatter
    shards, so a stale shard can be named.
    """

    def __init__(self, policy: TensorParallelPolicy):
        if not isinstance(policy,
                          TensorParallelPolicy):
            raise ValueError(
                "policy must be a "
                "TensorParallelPolicy")
        self.policy = policy
        self._runs: dict = {}
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.reduce_scatters = 0
        self.all_gathers = 0
        self.finishes = 0

    def _decision(self, allowed, kind, message,
                  run_id=None, **kw):
        run = self._runs.get(run_id) if run_id else None
        defaults = {
            "run_id": run_id,
            "open_blocks":
                len(run["open"]) if run else 0,
            "completed_blocks":
                len(run["completed"]) if run else 0,
            "collectives":
                run["collectives"] if run else 0,
            "finished":
                bool(run and run["finished"]),
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return TensorParallelDecision(
            allowed=allowed, kind=kind,
            message=message, **defaults)

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance
                * abs(actual))

    def _matrix_close(self, claimed, actual) -> bool:
        rows = _matrix_rows(claimed)
        return rows is not None \
            and len(rows) == len(actual) \
            and all(len(row) == len(expected)
                    and all(self._close(value, want)
                            for value, want
                            in zip(row, expected))
                    for row, expected
                    in zip(rows, actual))

    def _run_gate(self, at, evaluate, counter,
                  run_id=None, audit=False):
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        if audit:
            runs = copy.deepcopy(self._runs)
            findings, info = evaluate(runs)
            info.pop("message", None)
            allowed = not findings
            saved = self._runs
            self._runs = runs
            try:
                return self._decision(
                    allowed,
                    "ok" if allowed
                    else findings[0].kind,
                    "audit: record would be %s"
                    % ("accepted" if allowed
                       else "refused"),
                    run_id=run_id, at=at,
                    findings=tuple(findings), **info)
            finally:
                self._runs = saved
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            finding = TensorParallelFinding(
                "step_regression",
                "step %d follows step %d; the clock "
                "only moves forward"
                % (at, self._last_step),
                step_index=at, run_id=run_id)
            return self._decision(
                False, finding.kind, finding.message,
                run_id=run_id, at=at,
                findings=(finding,))
        self._last_step = at
        runs = copy.deepcopy(self._runs)
        findings, info = evaluate(runs)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, run_id=run_id,
                at=at, findings=tuple(findings), **info)
        self._runs = runs
        self.accepted += 1
        setattr(self, counter,
                getattr(self, counter) + 1)
        return self._decision(
            True, "ok",
            info.pop("message", "accepted"),
            run_id=run_id, at=at, **info)

    def _identity(self, add, run_id, step, layer,
                  block):
        ok = True
        if not isinstance(run_id, str) or not run_id:
            add("invalid_run_id",
                "run_id must be a non-empty string")
            ok = False
        if not _is_int(step) or step < 0:
            add("invalid_step",
                "step must be an integer >= 0")
            ok = False
        if not _is_int(layer) or layer < 0:
            add("invalid_layer",
                "layer must be an integer >= 0")
            ok = False
        if not isinstance(block, str) or not block:
            add("invalid_block",
                "block must be a non-empty string")
            ok = False
        return ok

    def _sequence_length(self, add, declared, rows):
        """Resolve and check the sequence length."""
        policy = self.policy
        length = rows
        if declared is not None:
            if not _is_int(declared) or declared < 1:
                add("invalid_sequence_length",
                    "sequence_length must be an "
                    "integer >= 1")
                return None
            if declared != rows:
                add("sequence_length_mismatch",
                    "declared sequence_length %d does "
                    "not match the recorded %d rows"
                    % (declared, rows))
                return None
            length = declared
        if length % policy.tp_degree:
            add("sequence_not_divisible",
                "sequence length %d does not divide "
                "evenly across %d ranks, so shards "
                "would be uneven"
                % (length, policy.tp_degree))
            return None
        if length != policy.sequence_length \
                and not policy \
                .allow_sequence_length_override:
            add("sequence_length_mismatch",
                "sequence length %d is not the "
                "declared %d and overrides are not "
                "permitted"
                % (length, policy.sequence_length))
            return None
        if policy.max_sequence_length is not None \
                and length > policy.max_sequence_length:
            add("sequence_too_long",
                "sequence length %d exceeds the "
                "declared cap %d"
                % (length,
                   policy.max_sequence_length))
            return None
        return length

    def _check_bytes(self, add, claimed, collective,
                     length):
        policy = self.policy
        expected = collective_bytes_per_rank(
            collective, length, policy.hidden_dim,
            policy.tp_degree,
            policy.bytes_per_element)
        if claimed is None:
            return expected
        if not _is_int(claimed) or claimed < 0:
            add("invalid_claimed_bytes",
                "claimed_bytes must be an integer "
                ">= 0")
            return expected
        if claimed == expected:
            return expected
        all_reduce = collective_bytes_per_rank(
            "all_reduce", length, policy.hidden_dim,
            policy.tp_degree,
            policy.bytes_per_element)
        unsharded = length * policy.hidden_dim \
            * policy.bytes_per_element
        if claimed == all_reduce:
            add("all_reduce_bytes_claimed",
                "claimed_bytes %d is the all-reduce "
                "traffic for this tensor; a %s moves "
                "%d bytes per rank, so the claim "
                "prices the wrong collective"
                % (claimed, collective.replace(
                    "_", "-"), expected))
        elif claimed == unsharded:
            add("unsharded_bytes_claimed",
                "claimed_bytes %d is the full "
                "unsharded tensor; a %s moves %d "
                "bytes per rank"
                % (claimed, collective.replace(
                    "_", "-"), expected))
        else:
            add("claimed_bytes_mismatch",
                "claimed_bytes %d does not match "
                "the recomputed %d bytes per rank "
                "for a %s"
                % (claimed, expected,
                   collective.replace("_", "-")))
        return expected

    def _diagnose_shard(self, add, rank, claimed,
                        partials, shards, last_shards):
        """Name why one claimed shard is wrong."""
        policy = self.policy
        tokens = len(shards[rank])
        start = rank * tokens
        full = all_gather_sequence(shards)
        if self._matrix_close(claimed, full):
            add("all_reduce_instead_of_reduce_scatter",
                "rank %d claims the full summed "
                "sequence, which is an all-reduce "
                "result replicated on every rank, "
                "not the %d token shard a "
                "reduce-scatter leaves it"
                % (rank, tokens))
            return
        own = partials[rank][start:start + tokens]
        if self._matrix_close(claimed, own):
            add("own_partial_only",
                "rank %d claims only its own "
                "partial slice; the other %d ranks "
                "never entered its shard"
                % (rank, policy.tp_degree - 1))
            return
        mean = [[value / policy.tp_degree
                 for value in row]
                for row in shards[rank]]
        if policy.tp_degree > 1 and \
                self._matrix_close(claimed, mean):
            add("mean_instead_of_sum",
                "rank %d claims the mean over ranks "
                "instead of the sum, rescaling its "
                "shard by 1/%d"
                % (rank, policy.tp_degree))
            return
        for other in range(policy.tp_degree):
            if other != rank and self._matrix_close(
                    claimed, shards[other]):
                add("wrong_shard_slice",
                    "rank %d claims the shard "
                    "belonging to rank %d, tokens "
                    "%d to %d, instead of its own"
                    % (rank, other,
                       other * tokens,
                       (other + 1) * tokens - 1))
                return
        for source in range(policy.tp_degree):
            missing = [
                [shards[rank][offset][dim]
                 - partials[source][start + offset]
                 [dim]
                 for dim in range(policy.hidden_dim)]
                for offset in range(tokens)]
            if self._matrix_close(claimed, missing):
                add("missing_rank_contribution",
                    "rank %d claims a shard with "
                    "rank %d left out of the sum"
                    % (rank, source))
                return
            doubled = [
                [shards[rank][offset][dim]
                 + partials[source][start + offset]
                 [dim]
                 for dim in range(policy.hidden_dim)]
                for offset in range(tokens)]
            if self._matrix_close(claimed, doubled):
                add("double_counted_rank",
                    "rank %d claims a shard counting "
                    "rank %d twice in the sum"
                    % (rank, source))
                return
        if last_shards is not None and \
                len(last_shards) == len(shards) \
                and self._matrix_close(
                    claimed, last_shards[rank]):
            add("stale_shard",
                "rank %d claims the previous "
                "block's shard instead of this "
                "block's reduce-scatter output"
                % rank)
            return
        add("claimed_shard_mismatch",
            "rank %d claimed shard does not match "
            "the recomputed sum of its sequence "
            "slice" % rank)

    def _evaluate_reduce_scatter(
            self, runs, at, run_id, step, layer,
            block, partials, extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(TensorParallelFinding(
                kind, message, step_index=at,
                run_id=run_id
                if isinstance(run_id, str) else None))

        info = {"step": step if _is_int(step) else None,
                "layer": layer
                if _is_int(layer) else None,
                "block": block
                if isinstance(block, str) else None,
                "collective": "reduce_scatter"}
        if not self._identity(add, run_id, step,
                              layer, block):
            return findings, info
        run = runs.setdefault(run_id, _empty_run())
        if run["finished"]:
            add("run_finished",
                "run %s already finished; a "
                "reduce-scatter after the finish "
                "record is outside the run" % run_id)
            return findings, info
        key = (step, layer, block)
        if key in run["seen_reduce_scatter"]:
            add("block_already_reduced",
                "block %s at step %d layer %d "
                "already ran its reduce-scatter; "
                "running it again double counts "
                "the partials" % (block, step, layer))
            return findings, info
        if not isinstance(partials, (list, tuple)) \
                or len(partials) != policy.tp_degree:
            add("partial_rank_count",
                "partials must hold one matrix per "
                "rank, %d expected"
                % policy.tp_degree)
            return findings, info
        matrices = []
        shape_ok = True
        for rank, partial in enumerate(partials):
            rows = _matrix_rows(partial)
            if rows is None or not rows or any(
                    len(row) != policy.hidden_dim
                    for row in rows):
                add("partial_shape",
                    "rank %d partial must be a "
                    "sequence by %d matrix"
                    % (rank, policy.hidden_dim))
                shape_ok = False
                rows = rows or []
            elif any(not _is_number(value)
                     for row in rows
                     for value in row):
                add("non_finite_partial",
                    "rank %d partial holds a "
                    "non-finite or non-numeric value"
                    % rank)
                shape_ok = False
            matrices.append(rows)
        if not shape_ok:
            return findings, info
        lengths = {len(rows) for rows in matrices}
        if len(lengths) != 1:
            add("partial_shape",
                "partials disagree on the sequence "
                "length: %s"
                % ", ".join(str(n)
                            for n in sorted(lengths)))
            return findings, info
        length = self._sequence_length(
            add, extra.get("sequence_length"),
            len(matrices[0]))
        if length is None:
            return findings, info
        info["sequence_length"] = length
        info["shard_tokens"] = length // policy.tp_degree

        contributors = extra.get("contributors")
        if contributors is None:
            if policy.require_contributors:
                add("missing_contributors",
                    "the record does not name the "
                    "ranks that contributed to the "
                    "reduce-scatter")
        elif not isinstance(contributors,
                            (list, tuple)) or any(
                not _is_int(rank)
                for rank in contributors):
            add("invalid_contributors",
                "contributors must be a list of "
                "rank integers")
        else:
            seen = set()
            for rank in contributors:
                if not 0 <= rank < policy.tp_degree:
                    add("unknown_contributor",
                        "contributor rank %d is "
                        "outside the declared %d "
                        "ranks" % (rank,
                                   policy.tp_degree))
                elif rank in seen:
                    add("duplicate_contributor",
                        "rank %d is named twice as "
                        "a contributor, so its "
                        "partial would count twice"
                        % rank)
                seen.add(rank)
            for rank in range(policy.tp_degree):
                if rank not in seen:
                    add("missing_contributor",
                        "rank %d never contributed "
                        "to the reduce-scatter, so "
                        "its partial is missing from "
                        "every shard" % rank)

        shards = reduce_scatter_shards(matrices)
        claimed_shards = extra.get("claimed_shards")
        if claimed_shards is None:
            if policy.require_claimed_shards:
                add("missing_claimed_shards",
                    "the policy requires the claimed "
                    "per rank shards on every "
                    "reduce-scatter")
        elif not isinstance(claimed_shards,
                            (list, tuple)) or \
                len(claimed_shards) != policy.tp_degree:
            add("claimed_shards_shape",
                "claimed_shards must hold one shard "
                "per rank, %d expected"
                % policy.tp_degree)
        else:
            for rank in range(policy.tp_degree):
                claimed = claimed_shards[rank]
                if self._matrix_close(
                        claimed, shards[rank]):
                    continue
                rows = _matrix_rows(claimed)
                if rows is None or any(
                        len(row) != policy.hidden_dim
                        for row in rows) or len(rows) \
                        not in (len(shards[rank]),
                                length):
                    add("claimed_shards_shape",
                        "rank %d claimed shard must "
                        "be %d by %d, or the full "
                        "%d rows of an all-reduce "
                        "result"
                        % (rank, len(shards[rank]),
                           policy.hidden_dim, length))
                    continue
                self._diagnose_shard(
                    add, rank, claimed, matrices,
                    shards, run["last_shards"])
        claimed_sums = extra.get("claimed_shard_sums")
        if claimed_sums is not None:
            if not isinstance(claimed_sums,
                              (list, tuple)) or \
                    len(claimed_sums) \
                    != policy.tp_degree:
                add("claimed_shard_sum_mismatch",
                    "claimed_shard_sums must hold "
                    "one sum per rank, %d expected"
                    % policy.tp_degree)
            else:
                for rank in range(policy.tp_degree):
                    actual = sum(
                        value for row in shards[rank]
                        for value in row)
                    if not self._close(
                            claimed_sums[rank], actual):
                        add("claimed_shard_sum_mismatch",
                            "rank %d claimed shard "
                            "sum %r does not match "
                            "the recomputed %r"
                            % (rank,
                               claimed_sums[rank],
                               actual))
        claimed_tokens = extra.get(
            "claimed_shard_tokens")
        if claimed_tokens is not None and \
                claimed_tokens != info["shard_tokens"]:
            add("claimed_shard_tokens_mismatch",
                "claimed_shard_tokens %r does not "
                "match the %d tokens each rank owns"
                % (claimed_tokens,
                   info["shard_tokens"]))
        info["bytes_per_rank"] = self._check_bytes(
            add, extra.get("claimed_bytes"),
            "reduce_scatter", length)
        if findings:
            return findings, info
        run["seen_reduce_scatter"].add(key)
        run["open"][key] = {
            "sequence_length": length,
            "shards": shards}
        run["last_shards"] = shards
        run["collectives"] += 1
        run["bytes_per_rank_total"] += \
            info["bytes_per_rank"]
        info["message"] = (
            "reduce-scatter accepted for block %s "
            "at step %d layer %d: %d ranks, %d "
            "tokens per shard, %d bytes per rank"
            % (block, step, layer, policy.tp_degree,
               info["shard_tokens"],
               info["bytes_per_rank"]))
        return findings, info

    def verify_reduce_scatter(self, at, run_id, step,
                              layer, block, partials,
                              **extra):
        return self._run_gate(
            at,
            lambda runs: self
            ._evaluate_reduce_scatter(
                runs, at, run_id, step, layer,
                block, partials, extra),
            "reduce_scatters", run_id=run_id)

    def audit_reduce_scatter(self, at, run_id, step,
                             layer, block, partials,
                             **extra):
        return self._run_gate(
            at,
            lambda runs: self
            ._evaluate_reduce_scatter(
                runs, at, run_id, step, layer,
                block, partials, extra),
            "reduce_scatters", run_id=run_id,
            audit=True)

    def _diagnose_gathered(self, add, claimed, shards,
                           length):
        """Name why one claimed gathered sequence is
        wrong."""
        policy = self.policy
        tokens = len(shards[0])
        chunks = [claimed[rank * tokens:
                           (rank + 1) * tokens]
                  for rank in range(policy.tp_degree)]
        order = []
        for chunk in chunks:
            match = None
            for rank in range(policy.tp_degree):
                if self._matrix_close(chunk,
                                      shards[rank]):
                    match = rank
                    break
            order.append(match)
        if all(rank is not None for rank in order):
            if len(set(order)) == 1 \
                    and policy.tp_degree > 1:
                add("replicated_shard_gather",
                    "the claimed sequence repeats "
                    "rank %d's shard across every "
                    "position instead of gathering "
                    "one shard per rank" % order[0])
                return
            if order == list(reversed(
                    range(policy.tp_degree))):
                add("reversed_rank_order",
                    "the claimed sequence gathers "
                    "the shards in reversed rank "
                    "order %s, permuting every "
                    "token position" % (order,))
                return
            for shift in range(1, policy.tp_degree):
                rotated = [(rank + shift)
                           % policy.tp_degree
                           for rank in
                           range(policy.tp_degree)]
                if order == rotated:
                    add("rotated_rank_order",
                        "the claimed sequence "
                        "gathers the shards rotated "
                        "by %d ranks, order %s, so "
                        "each shard sits at the "
                        "wrong token positions"
                        % (shift, order))
                    return
            if sorted(order) != list(
                    range(policy.tp_degree)):
                duplicated = [rank for rank in
                              set(order)
                              if order.count(rank) > 1]
                missing = [rank for rank in
                           range(policy.tp_degree)
                           if rank not in order]
                add("duplicated_shard_in_gather",
                    "the claimed sequence repeats "
                    "shard(s) %s and never gathers "
                    "shard(s) %s"
                    % (duplicated, missing))
                return
        add("claimed_gathered_mismatch",
            "the claimed gathered sequence does not "
            "match the shards concatenated in rank "
            "order")

    def _evaluate_all_gather(
            self, runs, at, run_id, step, layer,
            block, shards_in, extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(TensorParallelFinding(
                kind, message, step_index=at,
                run_id=run_id
                if isinstance(run_id, str) else None))

        info = {"step": step if _is_int(step) else None,
                "layer": layer
                if _is_int(layer) else None,
                "block": block
                if isinstance(block, str) else None,
                "collective": "all_gather"}
        if not self._identity(add, run_id, step,
                              layer, block):
            return findings, info
        run = runs.setdefault(run_id, _empty_run())
        if run["finished"]:
            add("run_finished",
                "run %s already finished; an "
                "all-gather after the finish record "
                "is outside the run" % run_id)
            return findings, info
        key = (step, layer, block)
        if key in run["seen_all_gather"]:
            add("block_already_gathered",
                "block %s at step %d layer %d "
                "already ran its all-gather; "
                "gathering again rebuilds a "
                "sequence the block already moved "
                "past" % (block, step, layer))
            return findings, info
        open_block = run["open"].get(key)
        if open_block is None:
            same_block = [open_key for open_key
                          in run["open"]
                          if open_key[2] == block]
            if same_block:
                other = same_block[0]
                add("block_identity_mismatch",
                    "block %s is open at step %d "
                    "layer %d, not step %d layer "
                    "%d, so this all-gather does "
                    "not close the block that "
                    "reduce-scattered"
                    % (block, other[0], other[1],
                       step, layer))
                return findings, info
            if not policy.allow_standalone_all_gather:
                add("all_gather_without_reduce_scatter",
                    "block %s at step %d layer %d "
                    "all-gathers with no "
                    "reduce-scatter on record, so "
                    "the shards it rebuilds from "
                    "were never produced by the "
                    "declared block"
                    % (block, step, layer))
                return findings, info
        if not isinstance(shards_in, (list, tuple)) \
                or len(shards_in) != policy.tp_degree:
            add("shard_rank_count",
                "shards must hold one matrix per "
                "rank, %d expected" % policy.tp_degree)
            return findings, info
        shards = []
        shape_ok = True
        for rank, shard in enumerate(shards_in):
            rows = _matrix_rows(shard)
            if rows is None or not rows or any(
                    len(row) != policy.hidden_dim
                    for row in rows):
                add("shard_shape",
                    "rank %d shard must be a token "
                    "by %d matrix"
                    % (rank, policy.hidden_dim))
                shape_ok = False
                rows = rows or []
            elif any(not _is_number(value)
                     for row in rows
                     for value in row):
                add("non_finite_shard",
                    "rank %d shard holds a "
                    "non-finite or non-numeric "
                    "value" % rank)
                shape_ok = False
            shards.append(rows)
        if not shape_ok:
            return findings, info
        token_counts = {len(rows) for rows in shards}
        if len(token_counts) != 1:
            add("shard_shape",
                "shards disagree on the token "
                "count: %s"
                % ", ".join(
                    str(n)
                    for n in sorted(token_counts)))
            return findings, info
        tokens = token_counts.pop()
        length = tokens * policy.tp_degree
        declared = extra.get("sequence_length")
        if declared is not None and declared != length:
            add("sequence_length_mismatch",
                "declared sequence_length %r does "
                "not match the %d tokens the "
                "shards rebuild" % (declared, length))
            return findings, info
        resolved = self._sequence_length(
            add, None, length)
        if resolved is None:
            return findings, info
        if open_block is not None and \
                open_block["sequence_length"] != length:
            add("sequence_length_mismatch",
                "the shards rebuild %d tokens but "
                "the block reduce-scattered a %d "
                "token sequence, so the sequence "
                "changed length inside the block"
                % (length,
                   open_block["sequence_length"]))
            return findings, info
        info["sequence_length"] = length
        info["shard_tokens"] = tokens

        if policy.require_shard_continuity \
                and open_block is not None:
            expected_shards = open_block["shards"]
            for rank in range(policy.tp_degree):
                if self._matrix_close(
                        shards[rank],
                        expected_shards[rank]):
                    continue
                swapped = None
                for other in range(policy.tp_degree):
                    if other != rank and \
                            self._matrix_close(
                                shards[rank],
                                expected_shards[other]):
                        swapped = other
                        break
                if swapped is not None:
                    add("shard_rank_swapped",
                        "rank %d gathers the shard "
                        "the reduce-scatter left on "
                        "rank %d; the declared "
                        "identity region cannot move "
                        "a shard between ranks"
                        % (rank, swapped))
                else:
                    add("shard_changed_since_reduce_scatter",
                        "rank %d shard no longer "
                        "matches its reduce-scatter "
                        "output, but the policy "
                        "declares an identity region "
                        "between the collectives"
                        % rank)

        gathered = all_gather_sequence(shards)
        claimed = extra.get("claimed_gathered")
        if claimed is None:
            if policy.require_claimed_gathered:
                add("missing_claimed_gathered",
                    "the policy requires the claimed "
                    "gathered sequence on every "
                    "all-gather")
        else:
            rows = _matrix_rows(claimed)
            if rows is None or len(rows) != length \
                    or any(len(row)
                           != policy.hidden_dim
                           for row in rows):
                add("claimed_gathered_shape",
                    "claimed_gathered must be the "
                    "full %d by %d sequence"
                    % (length, policy.hidden_dim))
            elif not self._matrix_close(claimed,
                                        gathered):
                self._diagnose_gathered(
                    add, rows, shards, length)
        claimed_sum = extra.get("claimed_gathered_sum")
        if claimed_sum is not None:
            actual = sum(value for row in gathered
                         for value in row)
            if not self._close(claimed_sum, actual):
                add("claimed_gathered_sum_mismatch",
                    "claimed_gathered_sum %r does "
                    "not match the recomputed %r"
                    % (claimed_sum, actual))
        claimed_tokens = extra.get("claimed_tokens")
        if claimed_tokens is not None and \
                claimed_tokens != length:
            add("claimed_tokens_mismatch",
                "claimed_tokens %r does not match "
                "the %d tokens the all-gather "
                "rebuilds" % (claimed_tokens, length))
        info["bytes_per_rank"] = self._check_bytes(
            add, extra.get("claimed_bytes"),
            "all_gather", length)
        if findings:
            return findings, info
        run["seen_all_gather"].add(key)
        run["open"].pop(key, None)
        run["completed"].add(key)
        run["collectives"] += 1
        run["bytes_per_rank_total"] += \
            info["bytes_per_rank"]
        info["message"] = (
            "all-gather accepted for block %s at "
            "step %d layer %d: %d tokens rebuilt "
            "from %d shards, %d bytes per rank"
            % (block, step, layer, length,
               policy.tp_degree,
               info["bytes_per_rank"]))
        return findings, info

    def verify_all_gather(self, at, run_id, step,
                          layer, block, shards,
                          **extra):
        return self._run_gate(
            at,
            lambda runs: self._evaluate_all_gather(
                runs, at, run_id, step, layer,
                block, shards, extra),
            "all_gathers", run_id=run_id)

    def audit_all_gather(self, at, run_id, step,
                         layer, block, shards,
                         **extra):
        return self._run_gate(
            at,
            lambda runs: self._evaluate_all_gather(
                runs, at, run_id, step, layer,
                block, shards, extra),
            "all_gathers", run_id=run_id,
            audit=True)

    def _evaluate_finish(self, runs, at, run_id,
                         extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(TensorParallelFinding(
                kind, message, step_index=at,
                run_id=run_id
                if isinstance(run_id, str) else None))

        info = {"collective": "finish"}
        if not isinstance(run_id, str) or not run_id:
            add("invalid_run_id",
                "run_id must be a non-empty string")
            return findings, info
        run = runs.get(run_id)
        if run is None:
            add("unknown_run",
                "finish names run %s, which has no "
                "collectives on record" % run_id)
            return findings, info
        if run["finished"]:
            add("run_already_finished",
                "run %s already finished; a second "
                "finish record double counts its "
                "totals" % run_id)
            return findings, info
        if run["open"] \
                and not policy.allow_open_block_at_finish:
            names = ", ".join(
                "%s at step %d layer %d"
                % (key[2], key[0], key[1])
                for key in sorted(run["open"]))
            add("finish_with_open_block",
                "run %s finishes with block(s) %s "
                "still awaiting their all-gather, "
                "so those sequences were never "
                "rebuilt" % (run_id, names))
        claimed_blocks = extra.get("claimed_blocks")
        if claimed_blocks is not None and \
                claimed_blocks != len(run["completed"]):
            add("claimed_blocks_mismatch",
                "claimed_blocks %r does not match "
                "the %d completed blocks on record"
                % (claimed_blocks,
                   len(run["completed"])))
        claimed_collectives = extra.get(
            "claimed_collectives")
        if claimed_collectives is not None and \
                claimed_collectives \
                != run["collectives"]:
            add("claimed_collectives_mismatch",
                "claimed_collectives %r does not "
                "match the %d collectives on record"
                % (claimed_collectives,
                   run["collectives"]))
        claimed_bytes = extra.get(
            "claimed_bytes_total")
        if claimed_bytes is not None and \
                claimed_bytes \
                != run["bytes_per_rank_total"]:
            add("claimed_bytes_total_mismatch",
                "claimed_bytes_total %r does not "
                "match the recomputed %d bytes per "
                "rank across the run"
                % (claimed_bytes,
                   run["bytes_per_rank_total"]))
        if findings:
            return findings, info
        run["finished"] = True
        info["message"] = (
            "run %s finished: %d blocks, %d "
            "collectives, %d bytes per rank"
            % (run_id, len(run["completed"]),
               run["collectives"],
               run["bytes_per_rank_total"]))
        return findings, info

    def verify_finish(self, at, run_id, **extra):
        return self._run_gate(
            at,
            lambda runs: self._evaluate_finish(
                runs, at, run_id, extra),
            "finishes", run_id=run_id)

    def audit_finish(self, at, run_id, **extra):
        return self._run_gate(
            at,
            lambda runs: self._evaluate_finish(
                runs, at, run_id, extra),
            "finishes", run_id=run_id, audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("tensor_parallel")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_REDUCE_SCATTER_KEYS = (
    "sequence_length", "contributors",
    "claimed_shards", "claimed_shard_sums",
    "claimed_shard_tokens", "claimed_bytes",
)

_ALL_GATHER_KEYS = (
    "sequence_length", "claimed_gathered",
    "claimed_gathered_sum", "claimed_tokens",
    "claimed_bytes",
)

_FINISH_KEYS = (
    "claimed_blocks", "claimed_collectives",
    "claimed_bytes_total",
)


def check_tensor_parallel(
        source: Any,
        policy: TensorParallelPolicy) \
        -> TensorParallelReport:
    """Grade a recorded run against sequence parallel
    rules."""
    ledger = TensorParallelLedger(policy)
    findings: list = []
    tools = {"tp_reduce_scatter": "reduce_scatter",
             "tp_all_gather": "all_gather",
             "tp_finish": "finish"}
    for index, record in enumerate(
            _records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("reduce_scatter",
                          "all_gather", "finish"):
            continue
        at = args.get("at",
                      args.get("step_index", index))
        try:
            if action == "reduce_scatter":
                meta = {key: args[key] for key in
                        _REDUCE_SCATTER_KEYS
                        if key in args}
                decision = ledger \
                    .verify_reduce_scatter(
                        at, args.get("run_id"),
                        args.get("step"),
                        args.get("layer"),
                        args.get("block"),
                        args.get("partials"), **meta)
            elif action == "all_gather":
                meta = {key: args[key] for key in
                        _ALL_GATHER_KEYS
                        if key in args}
                decision = ledger.verify_all_gather(
                    at, args.get("run_id"),
                    args.get("step"),
                    args.get("layer"),
                    args.get("block"),
                    args.get("shards"), **meta)
            else:
                meta = {key: args[key] for key in
                        _FINISH_KEYS if key in args}
                decision = ledger.verify_finish(
                    at, args.get("run_id"), **meta)
        except (ValueError, TypeError) as exc:
            findings.append(TensorParallelFinding(
                "invalid_tensor_parallel_record",
                "record %d is not a valid tensor "
                "parallel record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(TensorParallelFinding(
                finding.kind, finding.message,
                step_index=index,
                run_id=finding.run_id, tool=tool,
                severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    runs = ledger._runs
    finished = sum(1 for run in runs.values()
                   if run["finished"])
    return TensorParallelReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        reduce_scatters=ledger.reduce_scatters,
        all_gathers=ledger.all_gathers,
        finishes=ledger.finishes,
        runs=len(runs),
        live_runs=len(runs) - finished,
        finished_runs=finished,
        completed_blocks=sum(
            len(run["completed"])
            for run in runs.values()),
        open_blocks=sum(len(run["open"])
                        for run in runs.values()))


def tensor_parallel_contract(
        policy: TensorParallelPolicy,
        name: str = "tensor-parallel-contracts",
        severity: str = "error") -> TrajectoryContract:
    """Package sequence parallel grading as a
    contract."""
    def predicate(records):
        report = check_tensor_parallel(records,
                                       policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("tensor parallel contract broken "
                "at step %s [%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    return TensorParallelPolicy(**overrides)


def _partials(scale=1.0, sequence_length=8,
              tp_degree=4, hidden_dim=2):
    return [
        [[scale * ((rank + 1) * 100 + token * 10
                   + dim) + 0.5
          for dim in range(hidden_dim)]
         for token in range(sequence_length)]
        for rank in range(tp_degree)]


def _record(tool, at, **args):
    args.setdefault("at", at)
    return {"tool": tool, "args": args}


def _rs(at, partials=None, run_id="run", step=0,
        layer=0, block="attn", **extra):
    if partials is None:
        partials = _partials()
    args = {"run_id": run_id, "step": step,
            "layer": layer, "block": block,
            "partials": partials,
            "contributors": list(range(
                len(partials)))}
    args.update(extra)
    return _record("tp_reduce_scatter", at, **args)


def _ag(at, shards=None, run_id="run", step=0,
        layer=0, block="attn", **extra):
    if shards is None:
        shards = reduce_scatter_shards(_partials())
    args = {"run_id": run_id, "step": step,
            "layer": layer, "block": block,
            "shards": shards}
    args.update(extra)
    return _record("tp_all_gather", at, **args)


def _finish(at, run_id="run", **extra):
    return _record("tp_finish", at, run_id=run_id,
                   **extra)


def seeded_tensor_parallel_cases() -> list:
    """Planted sequence parallel breaks and clean
    near misses."""
    policy = _seed_policy()
    partials = _partials()
    shards = reduce_scatter_shards(partials)
    gathered = all_gather_sequence(shards)
    cases = []

    def planted(name, kind, records, pol=policy):
        cases.append({"name": name, "planted": True,
                      "kind": kind,
                      "records": records,
                      "policy": pol})

    def clean(name, records, pol=policy):
        cases.append({"name": name, "planted": False,
                      "kind": None,
                      "records": records,
                      "policy": pol})

    def full_block(at=0, **rs_extra):
        return [_rs(at, **rs_extra),
                _ag(at + 1,
                    claimed_gathered=gathered),
                _finish(at + 2, claimed_blocks=1,
                        claimed_collectives=2,
                        claimed_bytes_total=48)]

    # Clean near misses first.
    clean("one-block-exact-claims", full_block(
        claimed_shards=shards,
        claimed_shard_sums=[sum(
            value for row in shard for value in row)
            for shard in shards],
        claimed_shard_tokens=2, claimed_bytes=24))
    clean("transformed-shards-no-continuity", [
        _rs(0),
        _ag(1, shards=[[[value * 2 for value in row]
                        for row in shard]
                       for shard in shards],
            claimed_gathered=[[value * 2
                               for value in row]
                              for row in gathered]),
        _finish(2)])
    clean("continuity-exact", full_block(),
          pol=_seed_policy(
              require_shard_continuity=True))
    clean("standalone-all-gather-allowed", [
        _ag(0, claimed_gathered=gathered),
        _finish(1)],
        pol=_seed_policy(
            allow_standalone_all_gather=True))
    clean("sequence-override-allowed", [
        _rs(0, partials=_partials(
            sequence_length=12),
            sequence_length=12),
        _ag(1, shards=reduce_scatter_shards(
            _partials(sequence_length=12))),
        _finish(2)],
        pol=_seed_policy(
            allow_sequence_length_override=True,
            max_sequence_length=16))
    clean("two-ranks", [
        _rs(0, partials=_partials(tp_degree=2)),
        _ag(1, shards=reduce_scatter_shards(
            _partials(tp_degree=2))),
        _finish(2)],
        pol=_seed_policy(tp_degree=2))
    clean("zero-partials", [
        _rs(0, partials=[[[0.0, 0.0]] * 8
                         for _ in range(4)],
            claimed_shards=[[[0.0, 0.0]] * 2
                            for _ in range(4)]),
        _ag(1, shards=[[[0.0, 0.0]] * 2
                       for _ in range(4)],
            claimed_gathered=[[0.0, 0.0]] * 8),
        _finish(2)])
    clean("negative-partials", [
        _rs(0, partials=_partials(scale=-1.0)),
        _ag(1, shards=reduce_scatter_shards(
            _partials(scale=-1.0))),
        _finish(2)])
    clean("two-blocks-two-layers", [
        _rs(0), _ag(1),
        _rs(2, layer=1, block="mlp"),
        _ag(3, layer=1, block="mlp"),
        _finish(4, claimed_blocks=2,
                claimed_collectives=4,
                claimed_bytes_total=96)])
    clean("two-runs-interleaved", [
        _rs(0), _rs(1, run_id="other"),
        _ag(2), _ag(3, run_id="other"),
        _finish(4), _finish(5, run_id="other")])
    clean("claim-within-tolerance", full_block(
        claimed_shards=[
            [[value + 5e-7 for value in row]
             for row in shard] for shard in shards]))
    clean("finish-without-claims",
          [_rs(0), _ag(1), _finish(2)])

    # Planted reduce-scatter breaks.
    planted("all-reduce-instead-of-reduce-scatter",
            "all_reduce_instead_of_reduce_scatter",
            [_rs(0, claimed_shards=[gathered] * 4)])
    planted("own-partial-only", "own_partial_only",
            [_rs(0, claimed_shards=[
                partials[rank][rank * 2:
                               rank * 2 + 2]
                for rank in range(4)])])
    planted("mean-instead-of-sum",
            "mean_instead_of_sum",
            [_rs(0, claimed_shards=[
                [[value / 4 for value in row]
                 for row in shard]
                for shard in shards])])
    planted("wrong-shard-slice", "wrong_shard_slice",
            [_rs(0, claimed_shards=[
                shards[(rank + 1) % 4]
                for rank in range(4)])])
    planted("missing-rank-contribution",
            "missing_rank_contribution",
            [_rs(0, claimed_shards=[
                [[shards[rank][offset][dim]
                  - partials[3][rank * 2 + offset]
                  [dim] for dim in range(2)]
                 for offset in range(2)]
                for rank in range(4)])])
    planted("double-counted-rank",
            "double_counted_rank",
            [_rs(0, claimed_shards=[
                [[shards[rank][offset][dim]
                  + partials[1][rank * 2 + offset]
                  [dim] for dim in range(2)]
                 for offset in range(2)]
                for rank in range(4)])])
    planted("stale-shard", "stale_shard", [
        _rs(0), _ag(1),
        _rs(2, partials=_partials(scale=2.0),
            layer=1, block="mlp",
            claimed_shards=shards)])
    planted("claimed-shard-mismatch",
            "claimed_shard_mismatch",
            [_rs(0, claimed_shards=[
                [[value + 7 for value in row]
                 for row in shard]
                for shard in shards])])
    planted("partial-rank-count",
            "partial_rank_count",
            [_rs(0, partials=partials[:3],
                 contributors=[0, 1, 2])])
    planted("partial-shape", "partial_shape",
            [_rs(0, partials=[
                [[1.0, 2.0, 3.0]] * 8
                for _ in range(4)])])
    planted("non-finite-partial",
            "non_finite_partial",
            [_rs(0, partials=[
                [[float("inf"), 1.0]] * 8
                for _ in range(4)])])
    planted("missing-contributors",
            "missing_contributors",
            [_record("tp_reduce_scatter", 0,
                     run_id="run", step=0, layer=0,
                     block="attn",
                     partials=partials)])
    planted("missing-contributor",
            "missing_contributor",
            [_rs(0, contributors=[0, 1, 2])])
    planted("duplicate-contributor",
            "duplicate_contributor",
            [_rs(0, contributors=[0, 1, 2, 2])])
    planted("unknown-contributor",
            "unknown_contributor",
            [_rs(0, contributors=[0, 1, 2, 4])])
    planted("sequence-length-mismatch",
            "sequence_length_mismatch",
            [_rs(0, partials=_partials(
                sequence_length=12))])
    planted("sequence-not-divisible",
            "sequence_not_divisible",
            [_rs(0, partials=_partials(
                sequence_length=10))],
            pol=_seed_policy(
                allow_sequence_length_override=True))
    planted("sequence-too-long", "sequence_too_long",
            [_rs(0, partials=_partials(
                sequence_length=12))],
            pol=_seed_policy(
                allow_sequence_length_override=True,
                max_sequence_length=8))
    planted("claimed-shard-sum-mismatch",
            "claimed_shard_sum_mismatch",
            [_rs(0, claimed_shard_sums=[0, 0, 0, 0])])
    planted("claimed-shard-tokens-mismatch",
            "claimed_shard_tokens_mismatch",
            [_rs(0, claimed_shard_tokens=8)])
    planted("all-reduce-bytes-claimed",
            "all_reduce_bytes_claimed",
            [_rs(0, claimed_bytes=48)])
    planted("unsharded-bytes-claimed",
            "unsharded_bytes_claimed",
            [_rs(0, claimed_bytes=32)])
    planted("claimed-bytes-mismatch",
            "claimed_bytes_mismatch",
            [_rs(0, claimed_bytes=20)])
    planted("missing-claimed-shards",
            "missing_claimed_shards", [_rs(0)],
            pol=_seed_policy(
                require_claimed_shards=True))
    planted("block-already-reduced",
            "block_already_reduced",
            [_rs(0), _rs(1)])

    # Planted all-gather breaks.
    planted("all-gather-without-reduce-scatter",
            "all_gather_without_reduce_scatter",
            [_ag(0)])
    planted("block-identity-mismatch",
            "block_identity_mismatch",
            [_rs(0), _ag(1, step=1)])
    planted("block-already-gathered",
            "block_already_gathered",
            [_rs(0), _ag(1), _ag(2)])
    planted("reversed-rank-order",
            "reversed_rank_order",
            [_rs(0), _ag(1, claimed_gathered=
                         all_gather_sequence(
                             list(reversed(
                                 shards))))])
    planted("rotated-rank-order",
            "rotated_rank_order",
            [_rs(0), _ag(1, claimed_gathered=
                         all_gather_sequence(
                             shards[1:] + shards[:1]))])
    planted("duplicated-shard-in-gather",
            "duplicated_shard_in_gather",
            [_rs(0), _ag(1, claimed_gathered=
                         all_gather_sequence(
                             [shards[0], shards[0],
                              shards[2], shards[3]]))])
    planted("replicated-shard-gather",
            "replicated_shard_gather",
            [_rs(0), _ag(1, claimed_gathered=
                         all_gather_sequence(
                             [shards[0]] * 4))])
    planted("claimed-gathered-mismatch",
            "claimed_gathered_mismatch",
            [_rs(0), _ag(1, claimed_gathered=[
                [value + 3 for value in row]
                for row in gathered])])
    planted("claimed-gathered-shape",
            "claimed_gathered_shape",
            [_rs(0), _ag(1, claimed_gathered=
                         gathered[:4])])
    planted("missing-claimed-gathered",
            "missing_claimed_gathered",
            [_rs(0), _ag(1)],
            pol=_seed_policy(
                require_claimed_gathered=True))
    planted("claimed-gathered-sum-mismatch",
            "claimed_gathered_sum_mismatch",
            [_rs(0), _ag(1,
                         claimed_gathered_sum=0)])
    planted("claimed-tokens-mismatch",
            "claimed_tokens_mismatch",
            [_rs(0), _ag(1, claimed_tokens=2)])
    planted("shard-rank-swapped",
            "shard_rank_swapped",
            [_rs(0), _ag(1, shards=[
                shards[1], shards[0], shards[2],
                shards[3]])],
            pol=_seed_policy(
                require_shard_continuity=True))
    planted("shard-changed-since-reduce-scatter",
            "shard_changed_since_reduce_scatter",
            [_rs(0), _ag(1, shards=[
                [[value + 1 for value in row]
                 for row in shard]
                for shard in shards])],
            pol=_seed_policy(
                require_shard_continuity=True))
    planted("shard-rank-count", "shard_rank_count",
            [_rs(0), _ag(1, shards=shards[:3])])
    planted("non-finite-shard", "non_finite_shard",
            [_rs(0), _ag(1, shards=[
                [[float("nan"), 1.0]] * 2
                for _ in range(4)])])

    # Planted finish breaks.
    planted("finish-with-open-block",
            "finish_with_open_block",
            [_rs(0), _finish(1)])
    planted("unknown-run", "unknown_run",
            [_finish(0)])
    planted("run-already-finished",
            "run_already_finished",
            [_rs(0), _ag(1), _finish(2),
             _finish(3)])
    planted("record-after-finish", "run_finished",
            [_rs(0), _ag(1), _finish(2),
             _rs(3, layer=1, block="mlp")])
    planted("claimed-blocks-mismatch",
            "claimed_blocks_mismatch",
            [_rs(0), _ag(1),
             _finish(2, claimed_blocks=2)])
    planted("claimed-collectives-mismatch",
            "claimed_collectives_mismatch",
            [_rs(0), _ag(1),
             _finish(2, claimed_collectives=1)])
    planted("claimed-bytes-total-mismatch",
            "claimed_bytes_total_mismatch",
            [_rs(0), _ag(1),
             _finish(2, claimed_bytes_total=96)])
    return cases


def evaluate_tensor_parallel(
        cases: Optional[list] = None) -> dict:
    """Run the seeded cases and count exact
    outcomes."""
    cases = seeded_tensor_parallel_cases() \
        if cases is None else cases
    caught = missed = false_positives = clean = 0
    kind_matched = 0
    for entry in cases:
        report = check_tensor_parallel(
            entry["records"], entry["policy"])
        if entry["planted"]:
            if report.ok:
                missed += 1
            else:
                caught += 1
                if entry["kind"] in report.kinds():
                    kind_matched += 1
        else:
            clean += 1
            if not report.ok:
                false_positives += 1
    return {"caught": caught, "missed": missed,
            "kind_matched": kind_matched,
            "false_positives": false_positives,
            "clean": clean}
