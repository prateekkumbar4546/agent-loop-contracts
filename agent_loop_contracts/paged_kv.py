"""Paged KV cache contracts.

Paged attention stores each sequence's key and value
state in fixed size physical blocks named by a per
sequence block table, so sequences can share a prefix
by pointing at the same blocks and a fork costs a
table copy instead of a memory copy. The failures are
accounting failures. A block handed to two sequences
that did not fork from each other aliases two unrelated
contexts into one piece of memory. A forked sequence
that appends into a shared, partly filled last block
without a copy-on-write split rewrites the other
sequence's prefix in place. A reference count that
drifts from the number of tables naming a block frees
memory still in use, or leaks it until the pool runs
dry mid batch. A block table one block short for the
recorded token count writes past the allocation, and
one block long strands capacity the scheduler thinks
is free. A new sequence admitted into the reserve the
pool keeps for running sequences can starve every
sequence already decoding. And a finished sequence
whose blocks are never released looks, to every later
admission decision, exactly like a sequence still
running.

The mechanism here is an open, append, fork, truncate,
finish, snapshot, and close record stream checked
against a declared policy. The policy requires the
block size in tokens and the number of physical
blocks, because a paging gate is meaningless without
the page size and the pool it pages into. Opening a
sequence must name exactly the blocks its token count
needs, each inside the pool, each currently free, and
admission must leave the declared reserve of free
blocks untouched. Appending must name exactly the new
blocks the grown token count needs, no more and no
fewer. When the last block is shared and partly
filled, appending writes into it, so the record must
name a copy-on-write replacement block, the old block
loses one reference, and the replacement starts with
the shared fill; appending past a shared full block
needs no copy, because the write lands in a fresh
block. Forking shares the whole table and raises
every reference count by one, so a claimed table or
claimed reference counts recompute. Truncating frees
exactly the suffix blocks the shorter token count no
longer needs. Finishing releases the table, a block
returns to the free pool only when its last reference
goes, and a finished sequence id cannot be reused, so
a stale table cannot be confused with a new sequence.
A snapshot record's claimed free blocks, allocated
blocks, utilisation, fragmentation, and reference
counts recompute from the tables, and closing the pool
refuses while any sequence is live or any block is
still referenced, so a leak is named instead of
inherited by the next run.

``PagedKvPolicy`` declares the gate. Policies
serialise with ``to_dict`` and ``from_dict``, unknown
fields rejected, fingerprint verified against
contents.

``PagedKvLedger`` is the live gate. ``verify_open``,
``verify_append``, ``verify_fork``, ``verify_truncate``,
``verify_finish``, ``verify_snapshot``, and
``verify_close`` check one record and either accept
it, advancing the pool, or refuse it naming every
break found. The ``audit_`` variants run the same
checks without mutating anything.

``check_paged_kv`` grades a recorded run, trace, or
record list after the fact. Records name ``kv_open``,
``kv_append``, ``kv_fork``, ``kv_truncate``,
``kv_finish``, ``kv_snapshot``, or ``kv_close``, or
carry an ``action`` of open, append, fork, truncate,
finish, snapshot, or close in ``args``, nested under
``args["paged_kv"]`` or flat. Findings name the
failure, and ``paged_kv_contract`` packages the
grading as a trajectory contract.

Honest limits. These contracts grade recorded block
ids, token counts, and tables, not the tensors behind
them. A table can be internally consistent while the
bytes in a block belong to another sequence, and
nothing here sees eviction, swapping, prefix hashing,
or the attention kernel. Reference counts are derived
from the tables the ledger has seen, so a sequence
that never records its table is invisible. The reserve
is a declared admission rule, not a claim about what
reserve a real pool needs, and fragmentation counts
the fullest recorded fill of each physical block, so
a shared block truncated by one owner still counts at
the other owner's fill. Close means the recorded pool
drained, not that the device memory was returned.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

ALLOCATION_MODES = ("any", "lowest_first")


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


def blocks_for_tokens(tokens: int, block_size: int) -> int:
    """Physical blocks a token count occupies.

    Zero tokens need no block. Any positive count rounds
    up, so the last block may be partly filled and the
    spare slots in it are the internal fragmentation.
    """
    if tokens <= 0:
        return 0
    return -(-tokens // block_size)


def internal_fragmentation(tokens: int, block_size: int) -> int:
    """Spare token slots in the last block of a sequence."""
    blocks = blocks_for_tokens(tokens, block_size)
    return blocks * block_size - tokens


@dataclass(frozen=True)
class PagedKvPolicy:
    """The declared paged KV gate.

    ``block_size_tokens`` and ``num_blocks`` are
    required. ``reserve_blocks`` is the free pool a new
    sequence admission must leave untouched, and
    ``allow_append_into_reserve`` lets a sequence that
    is already running append into that reserve, which
    is what the reserve is for. ``max_sequences`` caps
    live tables, ``max_blocks_per_sequence`` and
    ``max_sequence_tokens`` cap one table.
    ``allocation_mode`` is ``any`` or ``lowest_first``;
    under ``lowest_first`` every newly allocated block
    must be the lowest numbered free blocks, so the
    allocator's choice is deterministic and checkable.
    ``require_copy_on_write`` refuses an append into a
    shared partly filled block with no replacement
    block named. ``claim_tolerance`` is the relative
    tolerance for recomputed share claims.
    """

    block_size_tokens: int
    num_blocks: int
    reserve_blocks: int = 0
    allow_append_into_reserve: bool = True
    max_sequences: Optional[int] = None
    max_blocks_per_sequence: Optional[int] = None
    max_sequence_tokens: Optional[int] = None
    allocation_mode: str = "any"
    require_copy_on_write: bool = True
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.block_size_tokens) \
                or self.block_size_tokens < 1:
            raise ValueError(
                "block_size_tokens must be an integer >= 1")
        if not _is_int(self.num_blocks) or self.num_blocks < 1:
            raise ValueError(
                "num_blocks must be an integer >= 1")
        if not _is_int(self.reserve_blocks) \
                or self.reserve_blocks < 0:
            raise ValueError(
                "reserve_blocks must be an integer >= 0")
        if self.reserve_blocks >= self.num_blocks:
            raise ValueError(
                "reserve_blocks must leave at least one "
                "block admissible")
        for name in ("allow_append_into_reserve",
                     "require_copy_on_write"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError("%s must be a bool" % name)
        for name in ("max_sequences",
                     "max_blocks_per_sequence",
                     "max_sequence_tokens"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None" % name)
        if self.allocation_mode not in ALLOCATION_MODES:
            raise ValueError(
                "allocation_mode must be one of %r"
                % (ALLOCATION_MODES,))
        if not _is_number(self.claim_tolerance) \
                or self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "block_size_tokens": self.block_size_tokens,
            "num_blocks": self.num_blocks,
            "reserve_blocks": self.reserve_blocks,
            "allow_append_into_reserve":
                self.allow_append_into_reserve,
            "max_sequences": self.max_sequences,
            "max_blocks_per_sequence":
                self.max_blocks_per_sequence,
            "max_sequence_tokens": self.max_sequence_tokens,
            "allocation_mode": self.allocation_mode,
            "require_copy_on_write":
                self.require_copy_on_write,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "PagedKvPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(block_size_tokens=16,
                       num_blocks=8)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        for name in ("block_size_tokens", "num_blocks"):
            if name not in data:
                raise ValueError("policy needs %s" % name)
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint(contents):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class PagedKvFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    sequence_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "sequence_id": self.sequence_id,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class PagedKvDecision:
    """The verdict for one paged KV record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    sequence_id: Optional[str] = None
    tokens: Optional[int] = None
    block_table: tuple = ()
    allocated_blocks: int = 0
    free_blocks: int = 0
    live_sequences: int = 0
    utilisation: float = 0.0
    fragmentation_tokens: int = 0
    shared_blocks: int = 0
    copied_block: Optional[int] = None
    closed: bool = False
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
                "sequence_id": self.sequence_id,
                "tokens": self.tokens,
                "block_table": list(self.block_table),
                "allocated_blocks": self.allocated_blocks,
                "free_blocks": self.free_blocks,
                "live_sequences": self.live_sequences,
                "utilisation": self.utilisation,
                "fragmentation_tokens":
                    self.fragmentation_tokens,
                "shared_blocks": self.shared_blocks,
                "copied_block": self.copied_block,
                "closed": self.closed,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class PagedKvReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    openings: int = 0
    appends: int = 0
    forks: int = 0
    truncations: int = 0
    finishes: int = 0
    snapshots: int = 0
    closes: int = 0
    live_sequences: int = 0
    allocated_blocks: int = 0
    free_blocks: int = 0
    closed: bool = False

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
                "openings": self.openings,
                "appends": self.appends,
                "forks": self.forks,
                "truncations": self.truncations,
                "finishes": self.finishes,
                "snapshots": self.snapshots,
                "closes": self.closes,
                "live_sequences": self.live_sequences,
                "allocated_blocks": self.allocated_blocks,
                "free_blocks": self.free_blocks,
                "closed": self.closed}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "openings: %d, appends: %d, forks: %d, "
            "truncations: %d, finishes: %d, snapshots: "
            "%d, closes: %d, live sequences: %d, "
            "allocated blocks: %d, free blocks: %d, "
            "closed: %s"
            % (self.openings, self.appends, self.forks,
               self.truncations, self.finishes,
               self.snapshots, self.closes,
               self.live_sequences, self.allocated_blocks,
               self.free_blocks, self.closed),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _empty_state() -> dict:
    return {"sequences": {}, "finished": set(),
            "closed": False}


class PagedKvLedger:
    """The live gate for paged KV records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds each
    live sequence's token count and block table, the
    finished sequence ids, and the close state.
    Reference counts are derived from the tables, so
    they cannot drift from them inside the ledger; a
    record claiming different counts is refused.
    """

    def __init__(self, policy: PagedKvPolicy):
        if not isinstance(policy, PagedKvPolicy):
            raise ValueError(
                "policy must be a PagedKvPolicy")
        self.policy = policy
        self._state = _empty_state()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.openings = 0
        self.appends = 0
        self.forks = 0
        self.truncations = 0
        self.finishes = 0
        self.snapshots = 0
        self.closes = 0

    # Derived pool arithmetic.

    def _refcounts(self, state) -> dict:
        counts = {}
        for seq in state["sequences"].values():
            for block in seq["blocks"]:
                counts[block] = counts.get(block, 0) + 1
        return counts

    def _fragmentation(self, state) -> int:
        """Spare slots at the fullest fill of each block."""
        size = self.policy.block_size_tokens
        fullest = {}
        for seq in state["sequences"].values():
            for index, block in enumerate(seq["blocks"]):
                fill = min(size, seq["tokens"] - index * size)
                if fill > fullest.get(block, 0):
                    fullest[block] = fill
        return sum(size - fill for fill in fullest.values())

    def _pool(self, state) -> dict:
        counts = self._refcounts(state)
        allocated = len(counts)
        return {
            "refcounts": counts,
            "allocated": allocated,
            "free": self.policy.num_blocks - allocated,
            "shared": sum(1 for c in counts.values()
                          if c > 1),
            "fragmentation": self._fragmentation(state),
        }

    def _decision(self, allowed, kind, message, state,
                  sequence_id=None, **kw):
        seq = state["sequences"].get(sequence_id) \
            if sequence_id else None
        pool = self._pool(state)
        defaults = {
            "sequence_id": sequence_id,
            "tokens": seq["tokens"] if seq else None,
            "block_table": tuple(seq["blocks"]) if seq
                           else (),
            "allocated_blocks": pool["allocated"],
            "free_blocks": pool["free"],
            "live_sequences": len(state["sequences"]),
            "utilisation": pool["allocated"]
                           / self.policy.num_blocks,
            "fragmentation_tokens": pool["fragmentation"],
            "shared_blocks": pool["shared"],
            "closed": state["closed"],
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return PagedKvDecision(
            allowed=allowed, kind=kind, message=message,
            **defaults)

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    def _run(self, at, evaluate, counter, sequence_id=None,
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
                state, sequence_id=sequence_id, at=at,
                findings=tuple(findings), **info)
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            finding = PagedKvFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, sequence_id=sequence_id)
            return self._decision(
                False, finding.kind, finding.message,
                self._state, sequence_id=sequence_id, at=at,
                findings=(finding,))
        self._last_step = at
        state = copy.deepcopy(self._state)
        findings, info = evaluate(state)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._state,
                sequence_id=sequence_id, at=at,
                findings=tuple(findings), **info)
        self._state = state
        self.accepted += 1
        setattr(self, counter, getattr(self, counter) + 1)
        return self._decision(
            True, "ok", info.pop("message", "accepted"),
            self._state, sequence_id=sequence_id, at=at,
            **info)

    # Shared checks.

    def _gate_open(self, add, state):
        if state["closed"]:
            add("pool_closed",
                "record arrives after the pool closed; a "
                "closed pool does not allocate")
            return False
        return True

    def _live_sequence(self, add, state, sequence_id):
        if not isinstance(sequence_id, str) \
                or not sequence_id:
            add("invalid_sequence_id",
                "sequence id %r is not a non-empty name"
                % (sequence_id,))
            return None
        seq = state["sequences"].get(sequence_id)
        if seq is None:
            if sequence_id in state["finished"]:
                add("sequence_finished",
                    "sequence %r already finished and "
                    "released its blocks; a stale table "
                    "cannot be written to" % sequence_id)
            else:
                add("unknown_sequence",
                    "sequence %r has no block table in "
                    "the pool" % (sequence_id,))
        return seq

    def _check_new_blocks(self, add, state, blocks,
                          expected, what,
                          check_lowest=True):
        """Validate freshly allocated physical blocks."""
        policy = self.policy
        if blocks is None:
            blocks = []
        if not isinstance(blocks, (list, tuple)):
            add("invalid_block_ids",
                "%s names block ids %r, not a list"
                % (what, blocks))
            return None
        blocks = list(blocks)
        if len(blocks) != expected:
            add("block_count_mismatch",
                "%s names %d new block(s) %r against the "
                "%d the token count needs; a short table "
                "writes past the allocation and a long "
                "one strands capacity"
                % (what, len(blocks), blocks, expected))
        seen = set()
        counts = self._refcounts(state)
        for block in blocks:
            if not _is_int(block):
                add("invalid_block_id",
                    "block id %r is not an integer"
                    % (block,))
                continue
            if block < 0 or block >= policy.num_blocks:
                add("block_out_of_pool",
                    "block %d sits outside the pool of %d "
                    "blocks" % (block, policy.num_blocks))
            if block in seen:
                add("duplicate_block_in_table",
                    "block %d is named twice in one "
                    "allocation; one physical block holds "
                    "one logical position"
                    % block)
            seen.add(block)
            if counts.get(block, 0) > 0:
                add("block_already_allocated",
                    "block %d is already referenced by a "
                    "live table; handing it to a sequence "
                    "that did not fork it aliases two "
                    "contexts into one block" % block)
        if check_lowest \
                and policy.allocation_mode == "lowest_first" \
                and len(blocks) == expected and all(
                    _is_int(b) for b in blocks):
            free = [b for b in range(policy.num_blocks)
                    if counts.get(b, 0) == 0]
            if sorted(blocks) != free[:expected]:
                add("allocation_not_lowest_first",
                    "%s takes blocks %r while the lowest "
                    "free blocks are %r under the declared "
                    "allocation mode"
                    % (what, blocks, free[:expected]))
        return blocks

    def _check_table_caps(self, add, sequence_id, tokens,
                          blocks):
        policy = self.policy
        if policy.max_sequence_tokens is not None \
                and tokens > policy.max_sequence_tokens:
            add("sequence_tokens_exceeded",
                "sequence %r would hold %d tokens past "
                "the declared maximum %d"
                % (sequence_id, tokens,
                   policy.max_sequence_tokens))
        if policy.max_blocks_per_sequence is not None \
                and blocks > policy.max_blocks_per_sequence:
            add("sequence_blocks_exceeded",
                "sequence %r would hold %d blocks past "
                "the declared maximum %d"
                % (sequence_id, blocks,
                   policy.max_blocks_per_sequence))

    def _check_claims(self, add, state, meta, sequence_id):
        """Recompute pool claims against a candidate state."""
        pool = self._pool(state)
        exact = (
            ("claimed_allocated_blocks",
             "claimed_allocated_mismatch", pool["allocated"]),
            ("claimed_free_blocks",
             "claimed_free_mismatch", pool["free"]),
            ("claimed_live_sequences",
             "claimed_live_sequences_mismatch",
             len(state["sequences"])),
            ("claimed_fragmentation_tokens",
             "claimed_fragmentation_mismatch",
             pool["fragmentation"]),
            ("claimed_shared_blocks",
             "claimed_shared_mismatch", pool["shared"]),
        )
        for key, kind, actual in exact:
            claimed = meta.get(key)
            if claimed is not None and claimed != actual:
                add(kind,
                    "%s claims %r against the recomputed "
                    "%d from the block tables"
                    % (key, claimed, actual))
        claimed = meta.get("claimed_utilisation")
        if claimed is None:
            claimed = meta.get("claimed_utilization")
        if claimed is not None and not self._close(
                claimed,
                pool["allocated"] / self.policy.num_blocks):
            add("claimed_utilisation_mismatch",
                "claimed utilisation %r against the "
                "recomputed %r"
                % (claimed,
                   pool["allocated"]
                   / self.policy.num_blocks))
        claimed_refs = meta.get("claimed_refcounts")
        if claimed_refs is not None:
            if not isinstance(claimed_refs, dict):
                add("invalid_claimed_refcounts",
                    "claimed refcounts %r are not a "
                    "mapping of block to count"
                    % (claimed_refs,))
            else:
                for raw, claimed in claimed_refs.items():
                    try:
                        block = int(raw)
                    except (TypeError, ValueError):
                        add("claimed_refcount_unknown_block",
                            "claimed refcounts name %r, "
                            "not a block id" % (raw,))
                        continue
                    actual = pool["refcounts"].get(block, 0)
                    if claimed != actual:
                        add("claimed_refcount_mismatch",
                            "block %d claims refcount %r "
                            "against the %d table(s) "
                            "naming it; a count below the "
                            "tables frees memory in use "
                            "and a count above leaks it"
                            % (block, claimed, actual))
        if sequence_id is not None:
            seq = state["sequences"].get(sequence_id)
            if seq is not None:
                claimed = meta.get("claimed_tokens")
                if claimed is not None \
                        and claimed != seq["tokens"]:
                    add("claimed_tokens_mismatch",
                        "sequence %r claims %r tokens "
                        "against the recorded %d"
                        % (sequence_id, claimed,
                           seq["tokens"]))
                claimed = meta.get("claimed_block_table")
                if claimed is not None and list(claimed) \
                        != list(seq["blocks"]):
                    add("claimed_block_table_mismatch",
                        "sequence %r claims table %r "
                        "against the recorded %r"
                        % (sequence_id, claimed,
                           seq["blocks"]))

    # Opening records.

    def _evaluate_open(self, at, sequence_id, tokens,
                       block_ids, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            if not isinstance(sequence_id, str) \
                    or not sequence_id:
                add("invalid_sequence_id",
                    "sequence id %r is not a non-empty "
                    "name" % (sequence_id,))
            elif sequence_id in state["sequences"]:
                add("duplicate_sequence",
                    "sequence %r already has a block "
                    "table; opening it again would orphan "
                    "the first table" % sequence_id)
            elif sequence_id in state["finished"]:
                add("sequence_id_reused",
                    "sequence id %r finished earlier; "
                    "reusing it confuses a stale table "
                    "with a new sequence" % sequence_id)
            if not _is_int(tokens) or tokens < 0:
                add("invalid_tokens",
                    "token count %r is not an integer "
                    ">= 0" % (tokens,))
                return findings, {}
            expected = blocks_for_tokens(
                tokens, policy.block_size_tokens)
            blocks = self._check_new_blocks(
                add, state, block_ids, expected,
                "opening %r" % (sequence_id,))
            if policy.max_sequences is not None and \
                    len(state["sequences"]) + 1 \
                    > policy.max_sequences:
                add("sequence_capacity_exceeded",
                    "opening %r would take live sequences "
                    "to %d past the declared maximum %d"
                    % (sequence_id,
                       len(state["sequences"]) + 1,
                       policy.max_sequences))
            self._check_table_caps(
                add, sequence_id, tokens, expected)
            pool = self._pool(state)
            if pool["free"] - expected \
                    < policy.reserve_blocks:
                add("reserve_breached",
                    "admitting %r with %d block(s) leaves "
                    "%d free, inside the reserve of %d "
                    "kept for sequences already running"
                    % (sequence_id, expected,
                       pool["free"] - expected,
                       policy.reserve_blocks))
            if findings:
                return findings, {}
            state["sequences"][sequence_id] = {
                "tokens": tokens, "blocks": blocks}
            self._check_claims(add, state, meta, sequence_id)
            if findings:
                return findings, {}
            return findings, {
                "message": "opened %r with %d tokens in "
                           "%d block(s) %r"
                           % (sequence_id, tokens,
                              expected, blocks)}

        return evaluate

    def verify_open(self, at, sequence_id, tokens,
                    block_ids=None, **meta):
        return self._run(
            at, self._evaluate_open(at, sequence_id, tokens,
                                    block_ids, meta),
            "openings", sequence_id=sequence_id)

    def audit_open(self, at, sequence_id, tokens,
                   block_ids=None, **meta):
        return self._run(
            at, self._evaluate_open(at, sequence_id, tokens,
                                    block_ids, meta),
            "openings", sequence_id=sequence_id, audit=True)

    # Append records.

    def _evaluate_append(self, at, sequence_id, added_tokens,
                         block_ids, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            seq = self._live_sequence(add, state, sequence_id)
            if not _is_int(added_tokens) or added_tokens < 1:
                add("invalid_append",
                    "append of %r tokens is not a positive "
                    "integer; a decode step that adds "
                    "nothing is not an append"
                    % (added_tokens,))
                return findings, {}
            if seq is None:
                return findings, {}
            size = policy.block_size_tokens
            old_tokens = seq["tokens"]
            new_tokens = old_tokens + added_tokens
            old_blocks = blocks_for_tokens(old_tokens, size)
            new_blocks = blocks_for_tokens(new_tokens, size)
            expected_new = new_blocks - old_blocks
            blocks = self._check_new_blocks(
                add, state, block_ids, expected_new,
                "appending to %r" % (sequence_id,),
                check_lowest=meta.get("copy_block_id")
                is None)
            self._check_table_caps(
                add, sequence_id, new_tokens, new_blocks)
            # Copy-on-write: writing into a shared partly
            # filled last block needs a replacement. A
            # shared full block is never written again.
            counts = self._refcounts(state)
            copy_block = meta.get("copy_block_id")
            needs_copy = False
            if old_blocks > 0:
                last = seq["blocks"][-1]
                last_fill = old_tokens \
                    - (old_blocks - 1) * size
                needs_copy = counts.get(last, 0) > 1 \
                    and last_fill < size
            copied = None
            if needs_copy and policy.require_copy_on_write \
                    and copy_block is None:
                add("shared_block_written",
                    "appending to %r writes into shared "
                    "block %d, which another table also "
                    "names; without a copy-on-write split "
                    "the append rewrites that sequence's "
                    "prefix in place"
                    % (sequence_id, seq["blocks"][-1]))
            if copy_block is not None:
                if not needs_copy:
                    add("copy_without_sharing",
                        "append to %r names copy block %r "
                        "but its last block is not shared "
                        "and partly filled; the copy would "
                        "strand the original block"
                        % (sequence_id, copy_block))
                else:
                    checked = self._check_new_blocks(
                        add, state, [copy_block], 1,
                        "copy-on-write for %r"
                        % (sequence_id,),
                        check_lowest=False)
                    if policy.allocation_mode \
                            == "lowest_first" and blocks \
                            is not None and checked:
                        counts_now = self._refcounts(state)
                        free = [b for b in range(
                            policy.num_blocks)
                            if counts_now.get(b, 0) == 0]
                        taken = sorted(blocks + checked)
                        if taken != free[:len(taken)]:
                            add("allocation_not_lowest_first",
                                "append to %r takes blocks "
                                "%r while the lowest free "
                                "blocks are %r under the "
                                "declared allocation mode"
                                % (sequence_id, taken,
                                   free[:len(taken)]))
                    if checked:
                        copied = checked[0]
                        if blocks and copied in blocks:
                            add("duplicate_block_in_table",
                                "copy block %d is also "
                                "named as a new block in "
                                "the same append" % copied)
            pool = self._pool(state)
            spent = expected_new + (1 if copied is not None
                                    else 0)
            if pool["free"] - spent < 0:
                add("pool_exhausted",
                    "appending to %r needs %d new block(s) "
                    "with %d free"
                    % (sequence_id, spent, pool["free"]))
            elif not policy.allow_append_into_reserve and \
                    pool["free"] - spent \
                    < policy.reserve_blocks:
                add("reserve_breached",
                    "appending to %r leaves %d free, "
                    "inside the reserve of %d, and the "
                    "policy does not let appends spend it"
                    % (sequence_id, pool["free"] - spent,
                       policy.reserve_blocks))
            if findings:
                return findings, {}
            if copied is not None:
                seq["blocks"][-1] = copied
            seq["blocks"].extend(blocks)
            seq["tokens"] = new_tokens
            self._check_claims(add, state, meta, sequence_id)
            if findings:
                return findings, {}
            return findings, {
                "copied_block": copied,
                "message": "appended %d token(s) to %r, "
                           "now %d tokens in %d block(s)"
                           % (added_tokens, sequence_id,
                              new_tokens, new_blocks)}

        return evaluate

    def verify_append(self, at, sequence_id, added_tokens,
                      block_ids=None, **meta):
        return self._run(
            at, self._evaluate_append(at, sequence_id,
                                      added_tokens,
                                      block_ids, meta),
            "appends", sequence_id=sequence_id)

    def audit_append(self, at, sequence_id, added_tokens,
                     block_ids=None, **meta):
        return self._run(
            at, self._evaluate_append(at, sequence_id,
                                      added_tokens,
                                      block_ids, meta),
            "appends", sequence_id=sequence_id, audit=True)

    # Fork records.

    def _evaluate_fork(self, at, parent_id, child_id, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at,
                sequence_id=child_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            parent = self._live_sequence(
                add, state, parent_id)
            if not isinstance(child_id, str) or not child_id:
                add("invalid_sequence_id",
                    "child id %r is not a non-empty name"
                    % (child_id,))
            elif child_id in state["sequences"]:
                add("duplicate_sequence",
                    "fork child %r already has a block "
                    "table" % child_id)
            elif child_id in state["finished"]:
                add("sequence_id_reused",
                    "fork child id %r finished earlier; "
                    "reusing it confuses a stale table "
                    "with a new sequence" % child_id)
            if policy.max_sequences is not None and \
                    len(state["sequences"]) + 1 \
                    > policy.max_sequences:
                add("sequence_capacity_exceeded",
                    "forking %r would take live sequences "
                    "to %d past the declared maximum %d"
                    % (child_id,
                       len(state["sequences"]) + 1,
                       policy.max_sequences))
            if parent is None or findings:
                return findings, {}
            state["sequences"][child_id] = {
                "tokens": parent["tokens"],
                "blocks": list(parent["blocks"])}
            self._check_claims(add, state, meta, child_id)
            if findings:
                return findings, {}
            return findings, {
                "message": "forked %r from %r sharing %d "
                           "block(s)"
                           % (child_id, parent_id,
                              len(parent["blocks"]))}

        return evaluate

    def verify_fork(self, at, parent_id, child_id, **meta):
        return self._run(
            at, self._evaluate_fork(at, parent_id, child_id,
                                    meta),
            "forks", sequence_id=child_id)

    def audit_fork(self, at, parent_id, child_id, **meta):
        return self._run(
            at, self._evaluate_fork(at, parent_id, child_id,
                                    meta),
            "forks", sequence_id=child_id, audit=True)

    # Truncate records.

    def _evaluate_truncate(self, at, sequence_id, tokens,
                           meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            seq = self._live_sequence(add, state, sequence_id)
            if not _is_int(tokens) or tokens < 0:
                add("invalid_tokens",
                    "truncate target %r is not an integer "
                    ">= 0" % (tokens,))
                return findings, {}
            if seq is None:
                return findings, {}
            if tokens >= seq["tokens"]:
                add("truncate_not_shorter",
                    "truncate of %r to %d tokens does not "
                    "shorten its %d tokens; growth is an "
                    "append and must name its blocks"
                    % (sequence_id, tokens, seq["tokens"]))
                return findings, {}
            keep = blocks_for_tokens(
                tokens, policy.block_size_tokens)
            freed = seq["blocks"][keep:]
            claimed_freed = meta.get("claimed_freed_blocks")
            if claimed_freed is not None and \
                    list(claimed_freed) != list(freed):
                add("claimed_freed_mismatch",
                    "truncate of %r claims freed blocks "
                    "%r against the suffix %r the shorter "
                    "table drops"
                    % (sequence_id, claimed_freed, freed))
            if findings:
                return findings, {}
            seq["blocks"] = seq["blocks"][:keep]
            seq["tokens"] = tokens
            self._check_claims(add, state, meta, sequence_id)
            if findings:
                return findings, {}
            return findings, {
                "message": "truncated %r to %d tokens, "
                           "dropping %d block(s) %r"
                           % (sequence_id, tokens,
                              len(freed), freed)}

        return evaluate

    def verify_truncate(self, at, sequence_id, tokens,
                        **meta):
        return self._run(
            at, self._evaluate_truncate(at, sequence_id,
                                        tokens, meta),
            "truncations", sequence_id=sequence_id)

    def audit_truncate(self, at, sequence_id, tokens,
                       **meta):
        return self._run(
            at, self._evaluate_truncate(at, sequence_id,
                                        tokens, meta),
            "truncations", sequence_id=sequence_id,
            audit=True)

    # Finish records.

    def _evaluate_finish(self, at, sequence_id, meta):
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            seq = self._live_sequence(add, state, sequence_id)
            if seq is None:
                return findings, {}
            claimed_released = meta.get(
                "claimed_released_blocks")
            if claimed_released is not None and \
                    list(claimed_released) \
                    != list(seq["blocks"]):
                add("claimed_released_mismatch",
                    "finish of %r claims released blocks "
                    "%r against its table %r; a block "
                    "left out of the release leaks and a "
                    "block added frees another sequence's "
                    "memory"
                    % (sequence_id, claimed_released,
                       seq["blocks"]))
            if findings:
                return findings, {}
            released = list(seq["blocks"])
            del state["sequences"][sequence_id]
            state["finished"].add(sequence_id)
            self._check_claims(add, state, meta, None)
            if findings:
                return findings, {}
            pool = self._pool(state)
            return findings, {
                "tokens": None, "block_table": (),
                "message": "finished %r, releasing %d "
                           "block(s); %d free"
                           % (sequence_id, len(released),
                              pool["free"])}

        return evaluate

    def verify_finish(self, at, sequence_id, **meta):
        return self._run(
            at, self._evaluate_finish(at, sequence_id, meta),
            "finishes", sequence_id=sequence_id)

    def audit_finish(self, at, sequence_id, **meta):
        return self._run(
            at, self._evaluate_finish(at, sequence_id, meta),
            "finishes", sequence_id=sequence_id, audit=True)

    # Snapshot and close records.

    def _evaluate_snapshot(self, at, meta):
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            self._check_claims(add, state, meta, None)
            if findings:
                return findings, {}
            pool = self._pool(state)
            return findings, {
                "message": "snapshot matches: %d "
                           "allocated, %d free, %d shared, "
                           "%d fragmentation token(s)"
                           % (pool["allocated"], pool["free"],
                              pool["shared"],
                              pool["fragmentation"])}

        return evaluate

    def verify_snapshot(self, at, **meta):
        return self._run(
            at, self._evaluate_snapshot(at, meta),
            "snapshots")

    def audit_snapshot(self, at, **meta):
        return self._run(
            at, self._evaluate_snapshot(at, meta),
            "snapshots", audit=True)

    def _evaluate_close(self, at, meta):
        findings = []

        def add(kind, message):
            findings.append(PagedKvFinding(
                kind, message, step_index=at))

        def evaluate(state):
            if state["closed"]:
                add("pool_closed",
                    "pool already closed; closing again "
                    "hides which run drained it")
                return findings, {}
            if state["sequences"]:
                add("close_with_live_sequences",
                    "close arrives with live sequence(s) "
                    "%r still holding blocks; their "
                    "memory leaks into whatever runs next"
                    % (sorted(state["sequences"]),))
            pool = self._pool(state)
            if pool["allocated"] > 0:
                add("close_with_allocated_blocks",
                    "close arrives with %d block(s) still "
                    "referenced" % pool["allocated"])
            self._check_claims(add, state, meta, None)
            if findings:
                return findings, {}
            state["closed"] = True
            return findings, {
                "message": "closed the pool with all %d "
                           "blocks free"
                           % self.policy.num_blocks}

        return evaluate

    def verify_close(self, at, **meta):
        return self._run(
            at, self._evaluate_close(at, meta), "closes")

    def audit_close(self, at, **meta):
        return self._run(
            at, self._evaluate_close(at, meta), "closes",
            audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("paged_kv")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_META_KEYS = (
    "copy_block_id", "claimed_tokens",
    "claimed_block_table", "claimed_allocated_blocks",
    "claimed_free_blocks", "claimed_live_sequences",
    "claimed_fragmentation_tokens", "claimed_shared_blocks",
    "claimed_utilisation", "claimed_utilization",
    "claimed_refcounts", "claimed_freed_blocks",
    "claimed_released_blocks")


def check_paged_kv(source: Any,
                   policy: PagedKvPolicy) -> PagedKvReport:
    """Grade a recorded run against paged KV rules."""
    ledger = PagedKvLedger(policy)
    findings: list = []
    tools = {
        "kv_open": "open",
        "kv_append": "append",
        "kv_fork": "fork",
        "kv_truncate": "truncate",
        "kv_finish": "finish",
        "kv_snapshot": "snapshot",
        "kv_close": "close",
    }
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("open", "append", "fork",
                          "truncate", "finish", "snapshot",
                          "close"):
            continue
        at = args.get("at", args.get("step_index", index))
        meta = {key: args[key] for key in _META_KEYS
                if key in args}
        try:
            if action == "open":
                decision = ledger.verify_open(
                    at, args.get("sequence_id"),
                    args.get("tokens"),
                    args.get("block_ids"), **meta)
            elif action == "append":
                decision = ledger.verify_append(
                    at, args.get("sequence_id"),
                    args.get("added_tokens"),
                    args.get("block_ids"), **meta)
            elif action == "fork":
                decision = ledger.verify_fork(
                    at, args.get("parent_id"),
                    args.get("child_id"), **meta)
            elif action == "truncate":
                decision = ledger.verify_truncate(
                    at, args.get("sequence_id"),
                    args.get("tokens"), **meta)
            elif action == "finish":
                decision = ledger.verify_finish(
                    at, args.get("sequence_id"), **meta)
            elif action == "snapshot":
                decision = ledger.verify_snapshot(at, **meta)
            else:
                decision = ledger.verify_close(at, **meta)
        except (ValueError, TypeError) as exc:
            findings.append(PagedKvFinding(
                "invalid_paged_kv_record",
                "record %d is not a valid paged KV "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(PagedKvFinding(
                finding.kind, finding.message,
                step_index=index,
                sequence_id=finding.sequence_id,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    pool = ledger._pool(ledger._state)
    return PagedKvReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        openings=ledger.openings,
        appends=ledger.appends,
        forks=ledger.forks,
        truncations=ledger.truncations,
        finishes=ledger.finishes,
        snapshots=ledger.snapshots,
        closes=ledger.closes,
        live_sequences=len(ledger._state["sequences"]),
        allocated_blocks=pool["allocated"],
        free_blocks=pool["free"],
        closed=ledger._state["closed"])


def paged_kv_contract(policy: PagedKvPolicy,
                      name: str = "paged-kv-contracts",
                      severity: str = "error"
                      ) -> TrajectoryContract:
    """Package paged KV grading as a contract."""
    def predicate(records):
        report = check_paged_kv(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("paged KV contract broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {"block_size_tokens": 16, "num_blocks": 8}
    kwargs.update(overrides)
    return PagedKvPolicy(**kwargs)


def _record(tool, at, **args):
    args["at"] = at
    return {"tool": tool, "args": args}


def _open(at, seq="a", tokens=20, blocks=(0, 1), **extra):
    return _record("kv_open", at, sequence_id=seq,
                   tokens=tokens, block_ids=list(blocks),
                   **extra)


def _base():
    """A clean run: fork, copy on write, drain, close."""
    return [
        _open(0),
        _record("kv_fork", 1, parent_id="a", child_id="b"),
        _record("kv_append", 2, sequence_id="b",
                added_tokens=1, block_ids=[],
                copy_block_id=2),
        _record("kv_finish", 3, sequence_id="a"),
        _record("kv_finish", 4, sequence_id="b"),
        _record("kv_close", 5),
    ]


def seeded_paged_kv_cases() -> list:
    """Planted paged KV breaks and clean near misses.

    Each entry carries records, the policy to grade them
    under, whether a break was planted, and the finding
    kind expected for planted breaks.
    """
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

    planted("table-one-block-short", "block_count_mismatch",
            [_open(0, tokens=20, blocks=(0,))])
    planted("table-one-block-long", "block_count_mismatch",
            [_open(0, tokens=20, blocks=(0, 1, 2))])
    planted("block-outside-pool", "block_out_of_pool",
            [_open(0, tokens=20, blocks=(0, 8))])
    planted("same-block-twice-in-table",
            "duplicate_block_in_table",
            [_open(0, tokens=20, blocks=(0, 0))])
    planted("live-block-handed-out-again",
            "block_already_allocated",
            [_open(0),
             _open(1, seq="b", tokens=16, blocks=(1,))])
    planted("sequence-opened-twice", "duplicate_sequence",
            [_open(0), _open(1, tokens=16, blocks=(2,))])
    planted("finished-id-reused", "sequence_id_reused",
            [_open(0),
             _record("kv_finish", 1, sequence_id="a"),
             _open(2, tokens=16, blocks=(0,))])
    planted("admission-spends-the-reserve",
            "reserve_breached",
            [_open(0, tokens=112,
                   blocks=(0, 1, 2, 3, 4, 5, 6))],
            _seed_policy(reserve_blocks=2))
    planted("too-many-live-sequences",
            "sequence_capacity_exceeded",
            [_open(0),
             _open(1, seq="b", tokens=16, blocks=(2,))],
            _seed_policy(max_sequences=1))
    planted("table-past-block-cap",
            "sequence_blocks_exceeded",
            [_open(0)],
            _seed_policy(max_blocks_per_sequence=1))
    planted("sequence-past-token-cap",
            "sequence_tokens_exceeded",
            [_open(0)],
            _seed_policy(max_sequence_tokens=16))
    planted("allocation-skips-lowest-free",
            "allocation_not_lowest_first",
            [_open(0, tokens=16, blocks=(3,))],
            _seed_policy(allocation_mode="lowest_first"))
    planted("append-to-unknown-sequence",
            "unknown_sequence",
            [_record("kv_append", 0, sequence_id="ghost",
                     added_tokens=1, block_ids=[])])
    planted("append-after-finish", "sequence_finished",
            [_open(0),
             _record("kv_finish", 1, sequence_id="a"),
             _record("kv_append", 2, sequence_id="a",
                     added_tokens=1, block_ids=[])])
    planted("append-adds-nothing", "invalid_append",
            [_open(0),
             _record("kv_append", 1, sequence_id="a",
                     added_tokens=0, block_ids=[])])
    planted("append-misses-new-block",
            "block_count_mismatch",
            [_open(0, tokens=32, blocks=(0, 1)),
             _record("kv_append", 1, sequence_id="a",
                     added_tokens=1, block_ids=[])])
    planted("append-names-spare-block",
            "block_count_mismatch",
            [_open(0),
             _record("kv_append", 1, sequence_id="a",
                     added_tokens=1, block_ids=[2])])
    planted("shared-block-written-in-place",
            "shared_block_written",
            [_open(0),
             _record("kv_fork", 1, parent_id="a",
                     child_id="b"),
             _record("kv_append", 2, sequence_id="b",
                     added_tokens=1, block_ids=[])])
    planted("copy-without-sharing", "copy_without_sharing",
            [_open(0),
             _record("kv_append", 1, sequence_id="a",
                     added_tokens=1, block_ids=[],
                     copy_block_id=2)])
    planted("copy-block-already-live",
            "block_already_allocated",
            [_open(0),
             _record("kv_fork", 1, parent_id="a",
                     child_id="b"),
             _record("kv_append", 2, sequence_id="b",
                     added_tokens=1, block_ids=[],
                     copy_block_id=0)])
    planted("fork-of-unknown-parent", "unknown_sequence",
            [_record("kv_fork", 0, parent_id="ghost",
                     child_id="b")])
    planted("fork-claims-wrong-table",
            "claimed_block_table_mismatch",
            [_open(0),
             _record("kv_fork", 1, parent_id="a",
                     child_id="b",
                     claimed_block_table=[0, 2])])
    planted("fork-claims-refcount-one",
            "claimed_refcount_mismatch",
            [_open(0),
             _record("kv_fork", 1, parent_id="a",
                     child_id="b",
                     claimed_refcounts={"0": 1, "1": 2})])
    planted("truncate-that-grows", "truncate_not_shorter",
            [_open(0),
             _record("kv_truncate", 1, sequence_id="a",
                     tokens=24)])
    planted("truncate-claims-wrong-freed",
            "claimed_freed_mismatch",
            [_open(0, tokens=40, blocks=(0, 1, 2)),
             _record("kv_truncate", 1, sequence_id="a",
                     tokens=16, claimed_freed_blocks=[2])])
    planted("finish-claims-short-release",
            "claimed_released_mismatch",
            [_open(0),
             _record("kv_finish", 1, sequence_id="a",
                     claimed_released_blocks=[0])])
    planted("finish-twice", "sequence_finished",
            [_open(0),
             _record("kv_finish", 1, sequence_id="a"),
             _record("kv_finish", 2, sequence_id="a")])
    planted("snapshot-free-count-inflated",
            "claimed_free_mismatch",
            [_open(0),
             _record("kv_snapshot", 1,
                     claimed_free_blocks=8)])
    planted("snapshot-utilisation-inflated",
            "claimed_utilisation_mismatch",
            [_open(0),
             _record("kv_snapshot", 1,
                     claimed_utilisation=0.9)])
    planted("snapshot-fragmentation-hidden",
            "claimed_fragmentation_mismatch",
            [_open(0),
             _record("kv_snapshot", 1,
                     claimed_fragmentation_tokens=0)])
    planted("close-with-live-sequence",
            "close_with_live_sequences",
            [_open(0), _record("kv_close", 1)])
    planted("record-after-close", "pool_closed",
            _base() + [_open(6, seq="c", tokens=16,
                             blocks=(0,))])
    planted("claimed-tokens-inflated",
            "claimed_tokens_mismatch",
            [_open(0),
             _record("kv_append", 1, sequence_id="a",
                     added_tokens=1, block_ids=[],
                     claimed_tokens=99)])

    clean("fork-copy-on-write-drains", _base())
    clean("append-inside-partly-filled-block",
          [_open(0),
           _record("kv_append", 1, sequence_id="a",
                   added_tokens=12, block_ids=[],
                   claimed_tokens=32,
                   claimed_block_table=[0, 1]),
           _record("kv_finish", 2, sequence_id="a"),
           _record("kv_close", 3)])
    clean("append-past-shared-full-block-needs-no-copy",
          [_open(0, tokens=32, blocks=(0, 1)),
           _record("kv_fork", 1, parent_id="a",
                   child_id="b"),
           _record("kv_append", 2, sequence_id="b",
                   added_tokens=1, block_ids=[2]),
           _record("kv_finish", 3, sequence_id="a"),
           _record("kv_finish", 4, sequence_id="b"),
           _record("kv_close", 5)])
    clean("admission-exactly-at-reserve",
          [_open(0, tokens=96,
                 blocks=(0, 1, 2, 3, 4, 5),
                 claimed_free_blocks=2)],
          _seed_policy(reserve_blocks=2))
    clean("append-spends-reserve-when-allowed",
          [_open(0, tokens=96,
                 blocks=(0, 1, 2, 3, 4, 5)),
           _record("kv_append", 1, sequence_id="a",
                   added_tokens=17, block_ids=[6, 7],
                   claimed_free_blocks=0)],
          _seed_policy(reserve_blocks=2))
    clean("lowest-first-allocation",
          [_open(0, tokens=32, blocks=(0, 1)),
           _record("kv_finish", 1, sequence_id="a"),
           _open(2, seq="b", tokens=16, blocks=(0,)),
           _record("kv_finish", 3, sequence_id="b"),
           _record("kv_close", 4)],
          _seed_policy(allocation_mode="lowest_first"))
    clean("truncate-frees-suffix-for-reuse",
          [_open(0, tokens=40, blocks=(0, 1, 2)),
           _record("kv_truncate", 1, sequence_id="a",
                   tokens=16, claimed_freed_blocks=[1, 2]),
           _open(2, seq="b", tokens=16, blocks=(1,)),
           _record("kv_finish", 3, sequence_id="a"),
           _record("kv_finish", 4, sequence_id="b"),
           _record("kv_close", 5)])
    clean("shared-block-survives-one-finish",
          [_open(0),
           _record("kv_fork", 1, parent_id="a",
                   child_id="b"),
           _record("kv_finish", 2, sequence_id="a",
                   claimed_free_blocks=6),
           _record("kv_snapshot", 3,
                   claimed_refcounts={"0": 1, "1": 1},
                   claimed_shared_blocks=0),
           _record("kv_finish", 4, sequence_id="b"),
           _record("kv_close", 5)])
    clean("empty-sequence-opens-and-finishes",
          [_open(0, tokens=0, blocks=()),
           _record("kv_append", 1, sequence_id="a",
                   added_tokens=1, block_ids=[0]),
           _record("kv_finish", 2, sequence_id="a"),
           _record("kv_close", 3)])
    clean("snapshot-claims-recompute",
          [_open(0),
           _record("kv_snapshot", 1,
                   claimed_allocated_blocks=2,
                   claimed_free_blocks=6,
                   claimed_utilisation=0.25,
                   claimed_fragmentation_tokens=12,
                   claimed_live_sequences=1),
           _record("kv_finish", 2, sequence_id="a"),
           _record("kv_close", 3)])
    return cases


def evaluate_paged_kv(cases: Optional[list] = None) -> dict:
    cases = seeded_paged_kv_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_paged_kv(entry["records"],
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
