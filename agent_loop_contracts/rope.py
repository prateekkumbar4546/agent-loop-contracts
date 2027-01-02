"""Rotary position embedding contracts.

Rotary position embeddings (RoPE) rotate each query and
key pair by an angle set by the token position, and
almost every way to get that wrong is silent. The
classic serving bug is a decode step that rotates by
the local index inside the new chunk instead of the
absolute position, so the first decoded token after a
prefill is rotated as if it were position zero and
attends to the cached keys at the wrong relative
angles. Rotating by the previous token's position,
reversing the rotation direction, pairing dimensions
interleaved when the checkpoint was trained half split
(or the other way round), forgetting the position
scaling a long context configuration declares, or
rotating the pass through dimensions of a partial
rotary model all produce plausible looking vectors
with the right norm and the wrong geometry. The model
still runs, the output just quietly degrades, and a
norm check alone cannot see any of it because every
one of those mistakes is still a rotation.

The mechanism here is a token and finish record stream
checked against a declared policy. Each token records
its sequence, its local index inside the recorded
chunk, its absolute position, the cache offset the
chunk starts at, the vector before rotation, and
whatever the loop claims it produced: the rotated
vector, the per pair cosines, sines, and angles, the
vector norm, and the effective position after scaling.
The gate recomputes the frequencies
``theta ** (-2i / rotary_dim)`` for each pair, the
angles as effective position times frequency, and the
rotated vector under the declared layout, and every
claim must match that arithmetic. A claimed rotation
that matches the local index, the previous or next
position, the reversed direction, the other layout, or
the unscaled position is named as that specific
mistake instead of a generic mismatch. Positions must
run consecutively from the declared cache offset, so a
gap, a repeat, or a position that ignores the offset
is refused, settings pin per sequence, and finishing
checks the claimed token count and the last and next
positions, which is the cache length the next chunk
must start from.

``RopePolicy`` declares the gate. Policies serialise
with ``to_dict`` and ``from_dict``, unknown fields
rejected, fingerprint verified against contents.

``RopeLedger`` is the live gate. ``verify_token`` and
``verify_finish`` check one record and either accept
it, advancing the sequence, or refuse it naming every
break found. The ``audit_`` variants run the same
checks without mutating anything.

``check_rope`` grades a recorded run, trace, or record
list after the fact. Records name ``rope_token`` or
``rope_finish``, or carry an ``action`` of token or
finish in ``args``, nested under ``args["rope"]`` or
flat. Findings name the failure, and ``rope_contract``
packages the grading as a trajectory contract.

Honest limits. These contracts grade recorded vectors
and claims, not tensors inside a model. A consistent
record can still come from a query or key projection
that was wrong before rotation, from the wrong layer
or head, or from a cache whose stored keys were
rotated under different settings than the ones
declared here, and a token missing from the record is
invisible unless the finish claims expose it. The
rotation convention is the declared one: pairs rotate
as ``(x cos - y sin, x sin + y cos)`` under the
declared layout and scaling mode, so a stack using a
different sign convention or a scaling rule this
policy does not declare, such as a per pair ramp,
will be refused even when its own arithmetic is
internally consistent. Nothing here runs a model, an
attention kernel, or a KV cache: the vectors are
taken as recorded, and whether attention then used
them is outside the record.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

LAYOUTS = ("interleaved", "half_split")
SCALING_MODES = ("none", "linear", "ntk")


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


def _check_geometry(rotary_dim: Any, theta: Any,
                    layout: Any, scaling_mode: Any,
                    scaling_factor: Any) -> None:
    if not _is_int(rotary_dim) or rotary_dim < 2 \
            or rotary_dim % 2:
        raise ValueError(
            "rotary_dim must be an even integer >= 2")
    if not _is_number(theta) or theta <= 1:
        raise ValueError("theta must be a number > 1")
    if layout not in LAYOUTS:
        raise ValueError(
            "layout must be interleaved or half_split")
    if scaling_mode not in SCALING_MODES:
        raise ValueError(
            "scaling_mode must be none, linear, or ntk")
    if not _is_number(scaling_factor) \
            or scaling_factor <= 0:
        raise ValueError(
            "scaling_factor must be a number > 0")
    if scaling_mode == "ntk" and scaling_factor < 1:
        raise ValueError(
            "ntk scaling_factor must be >= 1")


def effective_position(position: float,
                       scaling_mode: str = "none",
                       scaling_factor: float = 1.0) -> float:
    """The position the angles are computed from.

    Linear position interpolation divides the absolute
    position by the scaling factor. NTK aware scaling
    leaves the position alone and moves the base
    instead, so the effective position is the position.
    """
    if not _is_number(position) or position < 0:
        raise ValueError(
            "position must be a finite number >= 0")
    if scaling_mode not in SCALING_MODES:
        raise ValueError(
            "scaling_mode must be none, linear, or ntk")
    if not _is_number(scaling_factor) \
            or scaling_factor <= 0:
        raise ValueError(
            "scaling_factor must be a number > 0")
    if scaling_mode == "linear":
        return float(position) / float(scaling_factor)
    return float(position)


def rope_frequencies(rotary_dim: int, theta: float = 10000.0,
                     scaling_mode: str = "none",
                     scaling_factor: float = 1.0) -> list:
    """The per pair frequencies, slowest pair last.

    Pair ``i`` turns at ``theta ** (-2i / rotary_dim)``.
    Under NTK aware scaling the base grows to
    ``theta * factor ** (rotary_dim / (rotary_dim - 2))``
    so the slowest pair stretches by the full factor
    while the fastest pair barely moves.
    """
    _check_geometry(rotary_dim, theta, "interleaved",
                    scaling_mode, scaling_factor)
    base = float(theta)
    if scaling_mode == "ntk" and rotary_dim > 2:
        base = base * float(scaling_factor) ** (
            rotary_dim / (rotary_dim - 2))
    return [base ** (-2.0 * i / rotary_dim)
            for i in range(rotary_dim // 2)]


def rope_angles(position: float, rotary_dim: int,
                theta: float = 10000.0,
                scaling_mode: str = "none",
                scaling_factor: float = 1.0) -> list:
    """The rotation angle of every pair at a position."""
    eff = effective_position(position, scaling_mode,
                             scaling_factor)
    return [eff * freq for freq in rope_frequencies(
        rotary_dim, theta, scaling_mode, scaling_factor)]


def rope_cos_sin(position: float, rotary_dim: int,
                 theta: float = 10000.0,
                 scaling_mode: str = "none",
                 scaling_factor: float = 1.0) -> tuple:
    """The per pair cosines and sines at a position."""
    angles = rope_angles(position, rotary_dim, theta,
                         scaling_mode, scaling_factor)
    return ([math.cos(a) for a in angles],
            [math.sin(a) for a in angles])


def _pairs(rotary_dim: int, layout: str) -> list:
    if layout == "interleaved":
        return [(2 * i, 2 * i + 1)
                for i in range(rotary_dim // 2)]
    half = rotary_dim // 2
    return [(i, i + half) for i in range(half)]


def _rotate(vector: list, angles: list, layout: str,
            rotary_dim: int, sign: float = 1.0) -> list:
    out = list(vector)
    for pair, (a, b) in enumerate(
            _pairs(rotary_dim, layout)):
        cos = math.cos(sign * angles[pair])
        sin = math.sin(sign * angles[pair])
        x, y = vector[a], vector[b]
        out[a] = x * cos - y * sin
        out[b] = x * sin + y * cos
    return out


def apply_rope(vector: Any, position: float,
               theta: float = 10000.0,
               layout: str = "interleaved",
               scaling_mode: str = "none",
               scaling_factor: float = 1.0,
               rotary_dim: Optional[int] = None) -> list:
    """Rotate one vector at an absolute position.

    Dimensions past ``rotary_dim`` pass through
    unchanged, which is the partial rotary case. Pairs
    rotate as ``(x cos - y sin, x sin + y cos)``.
    """
    values = list(vector)
    for value in values:
        if not _is_number(value):
            raise ValueError(
                "vector entries must be finite numbers")
    if rotary_dim is None:
        rotary_dim = len(values)
    _check_geometry(rotary_dim, theta, layout,
                    scaling_mode, scaling_factor)
    if rotary_dim > len(values):
        raise ValueError(
            "rotary_dim cannot exceed the vector length")
    angles = rope_angles(position, rotary_dim, theta,
                         scaling_mode, scaling_factor)
    return _rotate([float(v) for v in values], angles,
                   layout, rotary_dim)


def relative_angles(query_position: float,
                    key_position: float,
                    rotary_dim: int,
                    theta: float = 10000.0,
                    scaling_mode: str = "none",
                    scaling_factor: float = 1.0) -> list:
    """The angle a query sees a key at, per pair.

    This is the property the whole scheme exists for:
    the score between a rotated query and a rotated
    key depends on the positions only through this
    difference, so shifting both positions by the same
    offset changes nothing, and rotating one of them
    by a local index instead of its absolute position
    changes every relative angle it takes part in.
    """
    query = rope_angles(query_position, rotary_dim,
                        theta, scaling_mode,
                        scaling_factor)
    key = rope_angles(key_position, rotary_dim, theta,
                      scaling_mode, scaling_factor)
    return [q - k for q, k in zip(query, key)]


@dataclass(frozen=True)
class RopePolicy:
    """The declared rotary embedding gate.

    ``head_dim`` is the recorded vector length and
    ``rotary_dim`` how many leading dimensions rotate,
    the rest passing through; it defaults to the full
    head. ``theta`` is the frequency base, ``layout``
    how dimensions pair up, and ``scaling_mode`` with
    ``scaling_factor`` the declared long context rule:
    none, linear position interpolation, or NTK aware
    base growth. ``max_position`` caps the absolute
    position and ``max_tokens_per_sequence`` caps one
    sequence. ``require_cache_offset`` requires the
    first token of a sequence to declare the cache
    offset its chunk starts at, so a decode chunk
    cannot silently present itself as a fresh prompt.
    The ``require_claimed_`` switches require those
    claims on every token. ``allow_theta_override``,
    ``allow_layout_override``, and
    ``allow_scaling_override`` permit a record to carry
    its own settings, and ``pin_settings`` then holds
    the first token's values for the whole sequence.
    ``claim_tolerance`` is the absolute tolerance for
    recomputed claims.
    """

    head_dim: int = 8
    rotary_dim: Optional[int] = None
    theta: float = 10000.0
    layout: str = "interleaved"
    scaling_mode: str = "none"
    scaling_factor: float = 1.0
    max_position: Optional[int] = None
    max_tokens_per_sequence: Optional[int] = None
    require_cache_offset: bool = False
    require_claimed_rotated: bool = False
    require_claimed_cos_sin: bool = False
    require_claimed_angles: bool = False
    allow_theta_override: bool = False
    allow_layout_override: bool = False
    allow_scaling_override: bool = False
    pin_settings: bool = True
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.head_dim) or self.head_dim < 2 \
                or self.head_dim % 2:
            raise ValueError(
                "head_dim must be an even integer >= 2")
        rotary = self.head_dim if self.rotary_dim is None \
            else self.rotary_dim
        if not _is_int(rotary) or rotary < 2 \
                or rotary % 2 or rotary > self.head_dim:
            raise ValueError(
                "rotary_dim must be even, >= 2, and no "
                "more than head_dim")
        object.__setattr__(self, "rotary_dim", rotary)
        _check_geometry(rotary, self.theta, self.layout,
                        self.scaling_mode,
                        self.scaling_factor)
        if self.max_position is not None and (
                not _is_int(self.max_position)
                or self.max_position < 0):
            raise ValueError(
                "max_position must be an integer >= 0 "
                "or None")
        if self.max_tokens_per_sequence is not None and (
                not _is_int(self.max_tokens_per_sequence)
                or self.max_tokens_per_sequence < 1):
            raise ValueError(
                "max_tokens_per_sequence must be an "
                "integer >= 1 or None")
        for name in ("require_cache_offset",
                     "require_claimed_rotated",
                     "require_claimed_cos_sin",
                     "require_claimed_angles",
                     "allow_theta_override",
                     "allow_layout_override",
                     "allow_scaling_override",
                     "pin_settings"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError("%s must be a bool" % name)
        if not _is_number(self.claim_tolerance) or \
                self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "head_dim": self.head_dim,
            "rotary_dim": self.rotary_dim,
            "theta": self.theta,
            "layout": self.layout,
            "scaling_mode": self.scaling_mode,
            "scaling_factor": self.scaling_factor,
            "max_position": self.max_position,
            "max_tokens_per_sequence":
                self.max_tokens_per_sequence,
            "require_cache_offset":
                self.require_cache_offset,
            "require_claimed_rotated":
                self.require_claimed_rotated,
            "require_claimed_cos_sin":
                self.require_claimed_cos_sin,
            "require_claimed_angles":
                self.require_claimed_angles,
            "allow_theta_override":
                self.allow_theta_override,
            "allow_layout_override":
                self.allow_layout_override,
            "allow_scaling_override":
                self.allow_scaling_override,
            "pin_settings": self.pin_settings,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "RopePolicy":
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
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint(contents):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class RopeFinding:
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
class RopeDecision:
    """The verdict for one rotary embedding record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    sequence_id: Optional[str] = None
    index: Optional[int] = None
    position: Optional[int] = None
    effective_position: float = 0.0
    angles: tuple = ()
    vector_norm: float = 0.0
    rotated_norm: float = 0.0
    tokens: int = 0
    last_position: Optional[int] = None
    next_position: Optional[int] = None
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
                "sequence_id": self.sequence_id,
                "index": self.index,
                "position": self.position,
                "effective_position":
                    self.effective_position,
                "angles": list(self.angles),
                "vector_norm": self.vector_norm,
                "rotated_norm": self.rotated_norm,
                "tokens": self.tokens,
                "last_position": self.last_position,
                "next_position": self.next_position,
                "finished": self.finished,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class RopeReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    tokens: int = 0
    finishes: int = 0
    sequences: int = 0
    live_sequences: int = 0
    finished_sequences: int = 0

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
                "tokens": self.tokens,
                "finishes": self.finishes,
                "sequences": self.sequences,
                "live_sequences": self.live_sequences,
                "finished_sequences":
                    self.finished_sequences}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "tokens: %d, finishes: %d, sequences: %d, "
            "live sequences: %d, finished sequences: %d"
            % (self.tokens, self.finishes,
               self.sequences, self.live_sequences,
               self.finished_sequences),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _empty_state() -> dict:
    return {"sequences": {}}


class RopeLedger:
    """The live gate for rotary embedding records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds each
    sequence's next local index, cache offset, token
    count, last position, pinned settings, and whether
    it finished.
    """

    def __init__(self, policy: RopePolicy):
        if not isinstance(policy, RopePolicy):
            raise ValueError("policy must be a RopePolicy")
        self.policy = policy
        self._state = _empty_state()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.tokens = 0
        self.finishes = 0

    def _decision(self, allowed, kind, message, state,
                  sequence_id=None, **kw):
        seq = state["sequences"].get(sequence_id) \
            if sequence_id else None
        defaults = {
            "sequence_id": sequence_id,
            "tokens": seq["tokens"] if seq else 0,
            "last_position":
                seq["last_position"] if seq else None,
            "next_position": (
                seq["last_position"] + 1
                if seq and seq["last_position"] is not None
                else None),
            "finished": bool(seq and seq["finished"]),
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return RopeDecision(
            allowed=allowed, kind=kind, message=message,
            **defaults)

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    def _vector_close(self, claimed, actual) -> bool:
        return isinstance(claimed, (list, tuple)) \
            and len(claimed) == len(actual) \
            and all(self._close(c, a)
                    for c, a in zip(claimed, actual))

    def _run(self, at, evaluate, counter,
             sequence_id=None, audit=False):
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
            finding = RopeFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, sequence_id=sequence_id)
            return self._decision(
                False, finding.kind, finding.message,
                self._state, sequence_id=sequence_id,
                at=at, findings=(finding,))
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

    def _evaluate_token(self, state, at, sequence_id,
                        index, position, vector, extra):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(RopeFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id
                if isinstance(sequence_id, str) else None))

        info = {"index": index if _is_int(index) else None,
                "position": position
                if _is_int(position) else None}
        if not isinstance(sequence_id, str) \
                or not sequence_id:
            add("invalid_sequence_id",
                "sequence_id must be a non empty string")
            return findings, info
        if not _is_int(index) or index < 0:
            add("invalid_index",
                "index must be an integer >= 0")
            return findings, info
        if not _is_int(position) or position < 0:
            add("invalid_position",
                "position must be an integer >= 0")
            return findings, info
        seq = state["sequences"].get(sequence_id)
        if seq is None:
            seq = {"next_index": 0, "tokens": 0,
                   "cache_offset": None,
                   "last_position": None,
                   "finished": False, "pinned": None}
            state["sequences"][sequence_id] = seq
        if seq["finished"]:
            add("sequence_finished",
                "sequence %s already finished; token %d "
                "cannot follow" % (sequence_id, index))
        elif index != seq["next_index"]:
            add("index_gap",
                "sequence %s expects index %d, got %d; "
                "indices run consecutively from zero"
                % (sequence_id, seq["next_index"], index))
        if policy.max_tokens_per_sequence is not None and \
                seq["tokens"] >= \
                policy.max_tokens_per_sequence:
            add("token_capacity_exceeded",
                "sequence %s already recorded %d tokens, "
                "the declared cap"
                % (sequence_id, seq["tokens"]))

        # The cache offset pins where this chunk sits in
        # the sequence, so position is offset plus index.
        offset = extra.get("cache_offset")
        if offset is not None and (
                not _is_int(offset) or offset < 0):
            add("invalid_cache_offset",
                "cache_offset must be an integer >= 0")
            offset = None
        if seq["cache_offset"] is None:
            if offset is None:
                if policy.require_cache_offset:
                    add("missing_cache_offset",
                        "policy requires the first token "
                        "to declare its cache offset, so "
                        "a decode chunk cannot present "
                        "itself as a fresh prompt")
                offset = position - index
                if offset < 0:
                    add("invalid_cache_offset",
                        "position %d is below index %d; "
                        "the implied cache offset is "
                        "negative" % (position, index))
                    offset = 0
            seq["cache_offset"] = offset
        elif offset is not None \
                and offset != seq["cache_offset"]:
            add("cache_offset_changed",
                "sequence %s started at cache offset %d; "
                "this token declares %d"
                % (sequence_id, seq["cache_offset"],
                   offset))
        expected_position = seq["cache_offset"] + index
        if position != expected_position:
            if seq["cache_offset"] > 0 \
                    and position == index:
                add("position_offset_ignored",
                    "position %d is the local index, not "
                    "cache offset %d plus index %d; the "
                    "token was rotated as if the cache "
                    "were empty"
                    % (position, seq["cache_offset"],
                       index))
            elif position > expected_position:
                add("position_gap",
                    "position %d skips ahead of cache "
                    "offset %d plus index %d; a position "
                    "with no token leaves a hole every "
                    "later relative angle is measured "
                    "across"
                    % (position, seq["cache_offset"],
                       index))
            else:
                add("position_regression",
                    "position %d repeats or goes behind "
                    "cache offset %d plus index %d; two "
                    "tokens at one position are "
                    "indistinguishable to attention"
                    % (position, seq["cache_offset"],
                       index))
        if policy.max_position is not None \
                and position > policy.max_position:
            add("position_beyond_context",
                "position %d is past the declared "
                "maximum position %d; angles there were "
                "never trained or declared"
                % (position, policy.max_position))

        # Settings: policy values, with declared
        # overrides. Recomputation uses the settings the
        # record carries, so an override is named on its
        # own instead of hiding inside a mismatch.
        theta = policy.theta
        if extra.get("theta") is not None:
            claimed = extra["theta"]
            if not _is_number(claimed) or claimed <= 1:
                add("invalid_theta",
                    "theta must be a number > 1")
            elif not policy.allow_theta_override and \
                    not self._close(claimed, theta):
                add("theta_mismatch",
                    "record carries theta %s but the "
                    "policy declares %s and overrides "
                    "are not allowed" % (claimed, theta))
                theta = float(claimed)
            else:
                theta = float(claimed)
        layout = policy.layout
        if extra.get("layout") is not None:
            claimed = extra["layout"]
            if claimed not in LAYOUTS:
                add("invalid_layout",
                    "layout must be interleaved or "
                    "half_split")
            elif not policy.allow_layout_override \
                    and claimed != layout:
                add("layout_mismatch",
                    "record carries layout %s but the "
                    "policy declares %s and overrides "
                    "are not allowed" % (claimed, layout))
                layout = claimed
            else:
                layout = claimed
        scaling_mode = policy.scaling_mode
        scaling_factor = policy.scaling_factor
        scaling_claimed = (
            extra.get("scaling_mode") is not None
            or extra.get("scaling_factor") is not None)
        if scaling_claimed:
            mode = extra.get("scaling_mode", scaling_mode)
            factor = extra.get("scaling_factor",
                               scaling_factor)
            if mode not in SCALING_MODES:
                add("invalid_scaling_mode",
                    "scaling_mode must be none, linear, "
                    "or ntk")
                mode = scaling_mode
            if not _is_number(factor) or factor <= 0 \
                    or (mode == "ntk" and factor < 1):
                add("invalid_scaling_factor",
                    "scaling_factor must be a number "
                    "> 0, and >= 1 under ntk scaling")
                factor = scaling_factor
            if not policy.allow_scaling_override and (
                    mode != scaling_mode
                    or not self._close(factor,
                                       scaling_factor)):
                add("scaling_mismatch",
                    "record carries scaling %s by %s "
                    "but the policy declares %s by %s "
                    "and overrides are not allowed"
                    % (mode, factor, scaling_mode,
                       scaling_factor))
            scaling_mode = mode
            scaling_factor = float(factor)
        settings = (theta, layout, scaling_mode,
                    scaling_factor)
        if policy.pin_settings:
            if seq["pinned"] is None:
                seq["pinned"] = settings
            elif seq["pinned"] != settings:
                add("settings_changed",
                    "sequence %s pinned theta %s, layout "
                    "%s, and scaling %s by %s on its "
                    "first token; this token carries "
                    "%s, %s, and %s by %s, so its "
                    "relative angles against the cached "
                    "tokens are measured in a different "
                    "geometry"
                    % ((sequence_id,) + seq["pinned"]
                       + settings))

        # The vector as recorded, before rotation.
        values = None
        if not isinstance(vector, (list, tuple)):
            add("invalid_rope_record",
                "vector must be a list of numbers")
        elif len(vector) != policy.head_dim:
            add("vector_length_mismatch",
                "vector has %d entries but the policy "
                "declares head_dim %d"
                % (len(vector), policy.head_dim))
        elif not all(_is_number(v) for v in vector):
            add("invalid_rope_record",
                "vector entries must be finite numbers")
        else:
            values = [float(v) for v in vector]
        if values is None:
            return findings, info

        rotary = policy.rotary_dim
        angles = rope_angles(position, rotary, theta,
                             scaling_mode, scaling_factor)
        eff = effective_position(position, scaling_mode,
                                 scaling_factor)
        rotated = _rotate(values, angles, layout, rotary)
        vector_norm = math.sqrt(
            sum(v * v for v in values))
        info.update({
            "effective_position": eff,
            "angles": tuple(angles),
            "vector_norm": vector_norm,
            "rotated_norm": math.sqrt(
                sum(v * v for v in rotated)),
        })

        claimed_eff = extra.get(
            "claimed_effective_position")
        if claimed_eff is not None and not self._close(
                claimed_eff, eff):
            if scaling_mode == "linear" and self._close(
                    claimed_eff, float(position)):
                add("scaling_ignored_effective_position",
                    "claimed effective position %s is "
                    "the raw position; linear scaling "
                    "by %s makes it %s"
                    % (claimed_eff, scaling_factor, eff))
            else:
                add("claimed_effective_position_mismatch",
                    "claimed effective position %s does "
                    "not recompute; position %d under "
                    "%s scaling by %s is %s"
                    % (claimed_eff, position,
                       scaling_mode, scaling_factor, eff))

        claimed_norm = extra.get("claimed_norm")
        if claimed_norm is not None and not self._close(
                claimed_norm, vector_norm):
            add("claimed_norm_mismatch",
                "claimed norm %s does not recompute "
                "from the vector; rotation preserves "
                "the norm, so it is %s before and "
                "after" % (claimed_norm, vector_norm))

        claimed_angles = extra.get("claimed_angles")
        if claimed_angles is None:
            if policy.require_claimed_angles:
                add("missing_claimed_angles",
                    "policy requires claimed angles on "
                    "every token")
        elif not self._vector_close(claimed_angles,
                                    angles):
            local = rope_angles(index, rotary, theta,
                                scaling_mode,
                                scaling_factor)
            if position != index and self._vector_close(
                    claimed_angles, local):
                add("local_index_angles",
                    "claimed angles are the angles at "
                    "local index %d, not absolute "
                    "position %d; the cache offset was "
                    "ignored" % (index, position))
            else:
                add("claimed_angles_mismatch",
                    "claimed angles do not recompute; "
                    "effective position %s times the "
                    "pair frequencies is %s"
                    % (eff, angles))

        claimed_cos = extra.get("claimed_cos")
        claimed_sin = extra.get("claimed_sin")
        if claimed_cos is None and claimed_sin is None:
            if policy.require_claimed_cos_sin:
                add("missing_claimed_cos_sin",
                    "policy requires claimed cosines "
                    "and sines on every token")
        else:
            cosines = [math.cos(a) for a in angles]
            sines = [math.sin(a) for a in angles]
            if claimed_cos is not None \
                    and claimed_sin is not None \
                    and self._vector_close(claimed_cos,
                                           sines) \
                    and self._vector_close(claimed_sin,
                                           cosines) \
                    and not self._vector_close(
                        claimed_cos, cosines):
                add("cos_sin_swapped",
                    "claimed cosines are the sines and "
                    "claimed sines are the cosines; "
                    "the pair rotation built from them "
                    "turns by the complementary angle")
            else:
                if claimed_cos is not None and not \
                        self._vector_close(claimed_cos,
                                           cosines):
                    add("claimed_cos_mismatch",
                        "claimed cosines do not "
                        "recompute from the angles at "
                        "position %d" % position)
                if claimed_sin is not None and not \
                        self._vector_close(claimed_sin,
                                           sines):
                    add("claimed_sin_mismatch",
                        "claimed sines do not recompute "
                        "from the angles at position %d"
                        % position)

        claimed_rotated = extra.get("claimed_rotated")
        if claimed_rotated is None:
            if policy.require_claimed_rotated:
                add("missing_claimed_rotated",
                    "policy requires a claimed rotated "
                    "vector on every token")
        elif not isinstance(claimed_rotated,
                            (list, tuple)) \
                or len(claimed_rotated) != policy.head_dim \
                or not all(_is_number(v)
                           for v in claimed_rotated):
            add("invalid_rope_record",
                "claimed_rotated must be %d finite "
                "numbers" % policy.head_dim)
        elif not self._vector_close(claimed_rotated,
                                    rotated):
            self._diagnose_rotation(
                add, values, claimed_rotated, rotated,
                position, index, theta, layout,
                scaling_mode, scaling_factor, rotary,
                vector_norm)

        if not findings:
            seq["next_index"] = index + 1
            seq["tokens"] += 1
            seq["last_position"] = position
            info["message"] = (
                "token %d accepted at position %d, "
                "effective position %.6g"
                % (index, position, eff))
        return findings, info

    def _diagnose_rotation(self, add, values, claimed,
                           rotated, position, index,
                           theta, layout, scaling_mode,
                           scaling_factor, rotary,
                           vector_norm):
        """Name the specific rotation mistake, if known."""
        def at(pos, lay=layout, mode=scaling_mode,
               factor=scaling_factor, sign=1.0):
            angles = rope_angles(pos, rotary, theta,
                                 mode, factor)
            return _rotate(values, angles, lay, rotary,
                           sign=sign)

        if position != index and self._vector_close(
                claimed, at(index)):
            add("local_index_rotation",
                "claimed rotated vector is the rotation "
                "at local index %d, not absolute "
                "position %d; the cache offset was "
                "ignored, so this token attends at "
                "relative angles shifted by the whole "
                "cached prefix" % (index, position))
        elif position > 0 and self._vector_close(
                claimed, at(position - 1)):
            add("stale_position_rotation",
                "claimed rotated vector is the rotation "
                "at position %d, the previous token's "
                "position, not %d"
                % (position - 1, position))
        elif self._vector_close(claimed,
                                at(position + 1)):
            add("next_position_rotation",
                "claimed rotated vector is the rotation "
                "at position %d, one past this "
                "token's position %d"
                % (position + 1, position))
        elif self._vector_close(claimed,
                                at(position, sign=-1.0)):
            add("rotation_direction_reversed",
                "claimed rotated vector turns by the "
                "negated angles; the rotation "
                "direction is reversed, which mirrors "
                "every relative angle")
        elif self._vector_close(
                claimed,
                at(position,
                   lay=("half_split"
                        if layout == "interleaved"
                        else "interleaved"))):
            add("layout_mismatch_rotation",
                "claimed rotated vector pairs the "
                "dimensions %s while the policy "
                "declares %s; the norm is preserved "
                "and the geometry is not"
                % (("half split"
                    if layout == "interleaved"
                    else "interleaved"), layout))
        elif scaling_mode != "none" \
                and scaling_factor != 1.0 \
                and self._vector_close(
                    claimed, at(position, mode="none",
                                factor=1.0)):
            add("scaling_ignored_rotation",
                "claimed rotated vector is the "
                "unscaled rotation; the declared %s "
                "scaling by %s was not applied"
                % (scaling_mode, scaling_factor))
        elif rotary < len(values) and self._vector_close(
                list(claimed[:rotary]),
                rotated[:rotary]) and not \
                self._vector_close(
                    list(claimed[rotary:]),
                    values[rotary:]):
            add("pass_through_dims_changed",
                "dimensions past rotary_dim %d changed "
                "under rotation; partial rotary leaves "
                "them exactly as recorded" % rotary)
        else:
            claimed_norm = math.sqrt(
                sum(float(v) * float(v) for v in claimed))
            if not self._close(claimed_norm, vector_norm):
                add("norm_not_preserved",
                    "claimed rotated vector has norm "
                    "%s against the recorded %s; a "
                    "rotation cannot change the norm, "
                    "so something scaled the vector"
                    % (claimed_norm, vector_norm))
            else:
                add("claimed_rotated_mismatch",
                    "claimed rotated vector does not "
                    "recompute from the recorded vector "
                    "at position %d under the declared "
                    "settings" % position)

    def verify_token(self, at, sequence_id, index,
                     position, vector, **extra):
        """Check one token and advance the sequence."""
        return self._run(
            at,
            lambda state: self._evaluate_token(
                state, at, sequence_id, index, position,
                vector, extra),
            "tokens", sequence_id=sequence_id)

    def audit_token(self, at, sequence_id, index,
                    position, vector, **extra):
        """Check one token without mutating anything."""
        return self._run(
            at,
            lambda state: self._evaluate_token(
                state, at, sequence_id, index, position,
                vector, extra),
            "tokens", sequence_id=sequence_id,
            audit=True)

    def _evaluate_finish(self, state, at, sequence_id,
                         extra):
        findings = []

        def add(kind, message):
            findings.append(RopeFinding(
                kind, message, step_index=at,
                sequence_id=sequence_id
                if isinstance(sequence_id, str) else None))

        info = {}
        if not isinstance(sequence_id, str) \
                or not sequence_id:
            add("invalid_sequence_id",
                "sequence_id must be a non empty string")
            return findings, info
        seq = state["sequences"].get(sequence_id)
        if seq is None:
            add("unknown_sequence",
                "sequence %s has no recorded tokens"
                % sequence_id)
            return findings, info
        if seq["finished"]:
            add("sequence_finished",
                "sequence %s already finished"
                % sequence_id)
        last = seq["last_position"]
        claims = (("claimed_tokens", seq["tokens"],
                   "claimed_tokens_mismatch"),
                  ("claimed_last_position", last,
                   "claimed_last_position_mismatch"),
                  ("claimed_next_position",
                   None if last is None else last + 1,
                   "claimed_next_position_mismatch"))
        for name, actual, kind in claims:
            claimed = extra.get(name)
            if claimed is None:
                continue
            if not _is_int(claimed) or claimed < 0:
                add("invalid_rope_record",
                    "%s must be an integer >= 0" % name)
            elif claimed != actual:
                add(kind,
                    "%s is %d but the sequence recorded "
                    "%s; the next chunk starts from the "
                    "recorded cache length, not the "
                    "claimed one"
                    % (name, claimed, actual))
        if not findings:
            seq["finished"] = True
            info["message"] = (
                "sequence %s finished: %d tokens, next "
                "position %s"
                % (sequence_id, seq["tokens"],
                   None if last is None else last + 1))
        return findings, info

    def verify_finish(self, at, sequence_id, **extra):
        """Check a finish record and close the sequence."""
        return self._run(
            at,
            lambda state: self._evaluate_finish(
                state, at, sequence_id, extra),
            "finishes", sequence_id=sequence_id)

    def audit_finish(self, at, sequence_id, **extra):
        """Check a finish record without mutating."""
        return self._run(
            at,
            lambda state: self._evaluate_finish(
                state, at, sequence_id, extra),
            "finishes", sequence_id=sequence_id,
            audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("rope")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_TOKEN_KEYS = (
    "cache_offset", "theta", "layout", "scaling_mode",
    "scaling_factor", "claimed_rotated", "claimed_cos",
    "claimed_sin", "claimed_angles", "claimed_norm",
    "claimed_effective_position",
)

_FINISH_KEYS = (
    "claimed_tokens", "claimed_last_position",
    "claimed_next_position",
)


def check_rope(source: Any,
               policy: RopePolicy) -> RopeReport:
    """Grade a recorded run against rotary rules."""
    ledger = RopeLedger(policy)
    findings: list = []
    tools = {"rope_token": "token",
             "rope_finish": "finish"}
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("token", "finish"):
            continue
        at = args.get("at", args.get("step_index", index))
        try:
            if action == "token":
                meta = {key: args[key]
                        for key in _TOKEN_KEYS
                        if key in args}
                decision = ledger.verify_token(
                    at, args.get("sequence_id"),
                    args.get("index"),
                    args.get("position"),
                    args.get("vector"), **meta)
            else:
                meta = {key: args[key]
                        for key in _FINISH_KEYS
                        if key in args}
                decision = ledger.verify_finish(
                    at, args.get("sequence_id"), **meta)
        except (ValueError, TypeError) as exc:
            findings.append(RopeFinding(
                "invalid_rope_record",
                "record %d is not a valid rotary "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(RopeFinding(
                finding.kind, finding.message,
                step_index=index,
                sequence_id=finding.sequence_id,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    sequences = ledger._state["sequences"]
    finished = sum(1 for s in sequences.values()
                   if s["finished"])
    return RopeReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        tokens=ledger.tokens, finishes=ledger.finishes,
        sequences=len(sequences),
        live_sequences=len(sequences) - finished,
        finished_sequences=finished)


def rope_contract(policy: RopePolicy,
                  name: str = "rope-contracts",
                  severity: str = "error"
                  ) -> TrajectoryContract:
    """Package rotary grading as a contract."""
    def predicate(records):
        report = check_rope(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("rope contract broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


_BASE_VECTOR = [1.0, 0.5, -0.25, 2.0,
                0.75, -1.5, 0.125, 3.0]


def _seed_policy(**overrides):
    return RopePolicy(**overrides)


def _record(tool, at, **args):
    args["at"] = at
    return {"tool": tool, "args": args}


def _token(at, index=0, position=0, sequence_id="seq",
           vector=None, claims=True, policy=None,
           **extra):
    """A token record with claims recomputed to match.

    Planted cases override one claim or setting after
    the fact, so the planted break is the only break.
    """
    policy = policy or _seed_policy()
    values = list(_BASE_VECTOR if vector is None
                  else vector)
    args = {"sequence_id": sequence_id, "index": index,
            "position": position, "vector": values}
    args.update(extra)
    if claims:
        theta = extra.get("theta", policy.theta)
        layout = extra.get("layout", policy.layout)
        mode = extra.get("scaling_mode",
                         policy.scaling_mode)
        factor = extra.get("scaling_factor",
                           policy.scaling_factor)
        rotary = policy.rotary_dim
        angles = rope_angles(position, rotary, theta,
                             mode, factor)
        args.setdefault(
            "claimed_rotated",
            _rotate(values, angles, layout, rotary))
        args.setdefault("claimed_angles", angles)
        args.setdefault(
            "claimed_cos",
            [math.cos(a) for a in angles])
        args.setdefault(
            "claimed_sin",
            [math.sin(a) for a in angles])
        args.setdefault(
            "claimed_norm",
            math.sqrt(sum(v * v for v in values)))
        args.setdefault(
            "claimed_effective_position",
            effective_position(position, mode, factor))
    return _record("rope_token", at, **args)


def _finish(at, sequence_id="seq", **extra):
    return _record("rope_finish", at,
                   sequence_id=sequence_id, **extra)


def seeded_rope_cases() -> list:
    """Planted rotary breaks and clean near misses."""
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

    def rotated_at(position, pol=policy, **kw):
        return apply_rope(
            _BASE_VECTOR, position, theta=pol.theta,
            layout=kw.get("layout", pol.layout),
            scaling_mode=kw.get("scaling_mode",
                                pol.scaling_mode),
            scaling_factor=kw.get("scaling_factor",
                                  pol.scaling_factor),
            rotary_dim=pol.rotary_dim)

    # Clean near misses first.
    clean("position-zero-identity", [
        _token(0), _finish(1, claimed_tokens=1,
                           claimed_last_position=0,
                           claimed_next_position=1)])
    clean("consecutive-positions", [
        _token(0), _token(1, index=1, position=1),
        _token(2, index=2, position=2),
        _finish(3, claimed_tokens=3,
                claimed_next_position=3)])
    clean("decode-after-prefill", [
        _token(0, index=0, position=5, cache_offset=5),
        _token(1, index=1, position=6, cache_offset=5),
        _finish(2, claimed_tokens=2,
                claimed_last_position=6,
                claimed_next_position=7)])
    half = _seed_policy(layout="half_split")
    clean("half-split-layout", [
        _token(0, index=0, position=3, policy=half),
        _finish(1, claimed_tokens=1)], pol=half)
    partial = _seed_policy(rotary_dim=4)
    clean("partial-rotary", [
        _token(0, index=0, position=3, policy=partial),
        _finish(1, claimed_tokens=1)], pol=partial)
    linear = _seed_policy(scaling_mode="linear",
                          scaling_factor=2.0)
    clean("linear-scaling", [
        _token(0, index=0, position=6, policy=linear),
        _finish(1, claimed_tokens=1)], pol=linear)
    ntk = _seed_policy(scaling_mode="ntk",
                       scaling_factor=2.0)
    clean("ntk-scaling", [
        _token(0, index=0, position=6, policy=ntk),
        _finish(1, claimed_tokens=1)], pol=ntk)
    capped = _seed_policy(max_position=4)
    clean("position-at-context-cap", [
        _token(0, index=0, position=4, policy=capped),
        _finish(1, claimed_tokens=1)], pol=capped)
    clean("zero-vector", [
        _token(0, index=0, position=3,
               vector=[0.0] * 8),
        _finish(1, claimed_tokens=1)])
    theta_ok = _seed_policy(allow_theta_override=True)
    clean("theta-override-allowed", [
        _token(0, index=0, position=2, theta=500.0,
               policy=theta_ok),
        _finish(1, claimed_tokens=1)], pol=theta_ok)
    required = _seed_policy(
        require_cache_offset=True,
        require_claimed_rotated=True,
        require_claimed_cos_sin=True,
        require_claimed_angles=True)
    clean("all-claims-present", [
        _token(0, index=0, position=5, cache_offset=5,
               policy=required),
        _finish(1, claimed_tokens=1)], pol=required)
    clean("two-sequences-interleaved", [
        _token(0, sequence_id="a"),
        _token(1, sequence_id="b", position=9,
               cache_offset=9),
        _token(2, sequence_id="a", index=1,
               position=1),
        _finish(3, sequence_id="a", claimed_tokens=2),
        _finish(4, sequence_id="b", claimed_tokens=1)])

    # Planted breaks, one fault family each.
    planted("local-index-rotation",
            "local_index_rotation",
            [override(_token(0, index=0, position=5,
                             cache_offset=5),
                      claimed_rotated=rotated_at(0))])
    planted("position-offset-ignored",
            "position_offset_ignored",
            [_token(0, index=0, position=0,
                    cache_offset=5)])
    planted("stale-position-rotation",
            "stale_position_rotation",
            [_token(0),
             override(_token(1, index=1, position=1),
                      claimed_rotated=rotated_at(0))])
    planted("next-position-rotation",
            "next_position_rotation",
            [override(_token(0, index=0, position=2),
                      claimed_rotated=rotated_at(3))])
    reversed_angles = rope_angles(2, policy.rotary_dim)
    planted("rotation-direction-reversed",
            "rotation_direction_reversed",
            [override(_token(0, index=0, position=2),
                      claimed_rotated=_rotate(
                          _BASE_VECTOR,
                          reversed_angles,
                          policy.layout,
                          policy.rotary_dim, sign=-1.0))])
    planted("layout-mismatch-rotation",
            "layout_mismatch_rotation",
            [override(_token(0, index=0, position=2),
                      claimed_rotated=rotated_at(
                          2, layout="half_split"))])
    planted("scaling-ignored-rotation",
            "scaling_ignored_rotation",
            [override(_token(0, index=0, position=6,
                             policy=linear),
                      claimed_rotated=rotated_at(6))],
            pol=linear)
    planted("ntk-scaling-ignored-rotation",
            "scaling_ignored_rotation",
            [override(_token(0, index=0, position=6,
                             policy=ntk),
                      claimed_rotated=rotated_at(6))],
            pol=ntk)
    pass_through = rotated_at(3, pol=partial)
    pass_through[7] += 1.0
    planted("pass-through-dims-changed",
            "pass_through_dims_changed",
            [override(_token(0, index=0, position=3,
                             policy=partial),
                      claimed_rotated=pass_through)],
            pol=partial)
    planted("norm-not-preserved", "norm_not_preserved",
            [override(_token(0, index=0, position=2),
                      claimed_rotated=[
                          2.0 * v
                          for v in rotated_at(2)])])
    swapped = list(rotated_at(2))
    swapped[0], swapped[1] = swapped[1], swapped[0]
    planted("claimed-rotated-mismatch",
            "claimed_rotated_mismatch",
            [override(_token(0, index=0, position=2),
                      claimed_rotated=swapped)])
    planted("position-gap", "position_gap",
            [_token(0),
             _token(1, index=1, position=3)])
    planted("position-regression", "position_regression",
            [_token(0),
             _token(1, index=1, position=0)])
    planted("index-gap", "index_gap",
            [_token(0),
             _token(1, index=2, position=2)])
    planted("position-beyond-context",
            "position_beyond_context",
            [_token(0, index=0, position=5,
                    policy=capped)], pol=capped)
    planted("cache-offset-changed",
            "cache_offset_changed",
            [_token(0, index=0, position=5,
                    cache_offset=5),
             _token(1, index=1, position=6,
                    cache_offset=0)])
    planted("missing-cache-offset",
            "missing_cache_offset",
            [_token(0, index=0, position=5,
                    policy=required)], pol=required)
    planted("theta-override", "theta_mismatch",
            [_token(0, index=0, position=2,
                    theta=500.0)])
    planted("layout-override", "layout_mismatch",
            [_token(0, index=0, position=2,
                    layout="half_split")])
    planted("scaling-override", "scaling_mismatch",
            [_token(0, index=0, position=6,
                    scaling_mode="linear",
                    scaling_factor=2.0)])
    planted("settings-changed-mid-sequence",
            "settings_changed",
            [_token(0, index=0, position=0,
                    theta=500.0, policy=theta_ok),
             _token(1, index=1, position=1,
                    theta=10000.0, policy=theta_ok)],
            pol=theta_ok)
    planted("local-index-angles", "local_index_angles",
            [override(_token(0, index=0, position=5,
                             cache_offset=5),
                      claimed_angles=rope_angles(
                          0, policy.rotary_dim))])
    planted("claimed-angles-mismatch",
            "claimed_angles_mismatch",
            [override(_token(0, index=0, position=2),
                      claimed_angles=[9.0, 0.0, 0.0,
                                      0.0])])
    cosines, sines = rope_cos_sin(2, policy.rotary_dim)
    planted("cos-sin-swapped", "cos_sin_swapped",
            [override(_token(0, index=0, position=2),
                      claimed_cos=sines,
                      claimed_sin=cosines)])
    planted("claimed-cos-mismatch",
            "claimed_cos_mismatch",
            [override(_token(0, index=0, position=2),
                      claimed_cos=[1.0, 1.0, 1.0, 1.0])])
    planted("claimed-sin-mismatch",
            "claimed_sin_mismatch",
            [override(_token(0, index=0, position=2),
                      claimed_sin=[0.0, 0.0, 0.0, 0.0])])
    planted("claimed-norm-mismatch",
            "claimed_norm_mismatch",
            [override(_token(0, index=0, position=2),
                      claimed_norm=1.0)])
    planted("scaling-ignored-effective-position",
            "scaling_ignored_effective_position",
            [override(_token(0, index=0, position=6,
                             policy=linear),
                      claimed_effective_position=6.0)],
            pol=linear)
    planted("claimed-effective-position-mismatch",
            "claimed_effective_position_mismatch",
            [override(_token(0, index=0, position=2),
                      claimed_effective_position=9.0)])
    planted("vector-length-mismatch",
            "vector_length_mismatch",
            [_token(0, vector=[1.0, 2.0], claims=False)])
    planted("nonfinite-vector", "invalid_rope_record",
            [_token(0, vector=[float("nan")] + [0.0] * 7,
                    claims=False)])
    planted("claimed-rotated-wrong-length",
            "invalid_rope_record",
            [override(_token(0, index=0, position=2),
                      claimed_rotated=[0.0, 0.0])])
    planted("invalid-theta", "invalid_theta",
            [_token(0, theta=0.5, claims=False)])
    planted("invalid-layout", "invalid_layout",
            [_token(0, layout="diagonal",
                    claims=False)])
    planted("invalid-scaling-mode",
            "invalid_scaling_mode",
            [_token(0, scaling_mode="yarn",
                    claims=False)])
    planted("invalid-cache-offset",
            "invalid_cache_offset",
            [_token(0, cache_offset=-1)])
    planted("token-after-finish", "sequence_finished",
            [_token(0), _finish(1),
             _token(2, index=1, position=1)])
    planted("finish-tokens-mismatch",
            "claimed_tokens_mismatch",
            [_token(0), _finish(1, claimed_tokens=2)])
    planted("finish-last-position-mismatch",
            "claimed_last_position_mismatch",
            [_token(0, index=0, position=5,
                    cache_offset=5),
             _finish(1, claimed_last_position=0)])
    planted("finish-next-position-mismatch",
            "claimed_next_position_mismatch",
            [_token(0, index=0, position=5,
                    cache_offset=5),
             _finish(1, claimed_next_position=1)])
    planted("unknown-sequence-finish",
            "unknown_sequence",
            [_finish(0, sequence_id="ghost")])
    planted("missing-required-rotated",
            "missing_claimed_rotated",
            [_token(0, index=0, position=5,
                    cache_offset=5, claims=False,
                    policy=required)], pol=required)
    planted("missing-required-angles",
            "missing_claimed_angles",
            [override(_token(0, index=0, position=5,
                             cache_offset=5,
                             policy=required),
                      claimed_angles=None)],
            pol=required)
    planted("missing-required-cos-sin",
            "missing_claimed_cos_sin",
            [override(_token(0, index=0, position=5,
                             cache_offset=5,
                             policy=required),
                      claimed_cos=None,
                      claimed_sin=None)],
            pol=required)
    token_cap = _seed_policy(max_tokens_per_sequence=1)
    planted("token-capacity", "token_capacity_exceeded",
            [_token(0, policy=token_cap),
             _token(1, index=1, position=1,
                    policy=token_cap)], pol=token_cap)
    return cases


def evaluate_rope(cases: Optional[list] = None) -> dict:
    cases = seeded_rope_cases() if cases is None \
        else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_rope(entry["records"],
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
