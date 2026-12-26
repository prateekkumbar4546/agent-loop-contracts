"""Termination certificates for agent loops.

A budget cap says a loop will stop when the money runs out. It does
not say the loop is getting anywhere. Stall detection says a loop
has already repeated itself. Neither proves a loop must finish.

This module borrows the ranking-function idea from program
termination proofs. Name a measure: an ordered tuple of numeric
state keys, each with a floor it may not cross. A certificate is
issued against the initial state. Every accepted step must then
make the measure strictly smaller in lexicographic order, the way
``(2, 9)`` is smaller than ``(3, 0)`` even though the second entry
grew. A measure that strictly decreases over integers with a floor
cannot decrease forever, so a run that keeps the certificate must
reach the floor in a bounded number of steps. When every key is an
integer, the certificate carries that bound explicitly.

Findings name the exact step that breaks the proof: a measure that
stays equal, a measure that grows, a key below its floor, a key
missing or non-numeric (booleans count as non-numeric, since
``True`` is not a progress count), a first state that does not
match the certificate, and a certificate whose fingerprint does
not match its contents. A bounded number of grace steps may hold
the measure equal, for polling or retry steps that legitimately
make no progress, but grace never permits growth.

Honest limits. The certificate proves termination only for the
measure named. A loop can decrease ``items_left`` while doing
useless work, and a measure key the loop can reset from outside
the contracted state voids the proof in practice while passing
every check here. Float measures get no step bound, because a
strictly decreasing float sequence above a floor can still be
endless; they are graded for decrease and floor only, and the
report says so. This is a contract over recorded states, not a
static proof about code that has not run.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and not (isinstance(value, float) and (math.isnan(value) or math.isinf(value)))


@dataclass(frozen=True)
class TerminationFinding:
    kind: str
    message: str
    step_index: Optional[int] = None

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index}


@dataclass(frozen=True)
class TerminationCertificate:
    """A ranking measure issued against one initial state."""

    keys: tuple
    floors: tuple
    initial: tuple
    grace_steps: int = 0

    def __post_init__(self):
        if not self.keys:
            raise ValueError("certificate needs at least one measure key")
        if len(self.keys) != len(self.floors) or len(self.keys) != len(self.initial):
            raise ValueError("keys, floors, and initial must have equal length")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("measure keys must be distinct")
        for key, floor, start in zip(self.keys, self.floors, self.initial):
            if not _is_number(floor) or not _is_number(start):
                raise ValueError("floor and initial for %r must be finite numbers" % key)
            if start < floor:
                raise ValueError("initial %r is below its floor" % key)
        if self.grace_steps < 0:
            raise ValueError("grace_steps must not be negative")

    @property
    def bound_steps(self) -> Optional[int]:
        """Worst-case accepted steps to the floor, integers only.

        Lexicographic integer measures: the first key can fall at
        most ``initial - floor`` times, and between falls the rest
        of the tuple is unbounded from the certificate alone, so a
        finite bound exists only for a single key, or when later
        keys also carry known maxima. Rather than invent a bound,
        return one only where it is exact: single integer key.
        """
        if len(self.keys) == 1 and all(
                isinstance(v, int) and not isinstance(v, bool)
                for v in (self.initial[0], self.floors[0])):
            return int(self.initial[0] - self.floors[0]) + self.grace_steps
        return None

    @property
    def fingerprint(self) -> str:
        material = repr(_canonical({
            "keys": list(self.keys), "floors": list(self.floors),
            "initial": list(self.initial), "grace": self.grace_steps}))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {"keys": list(self.keys), "floors": list(self.floors),
                "initial": list(self.initial),
                "grace_steps": self.grace_steps,
                "bound_steps": self.bound_steps,
                "fingerprint": self.fingerprint}

    @classmethod
    def from_dict(cls, data: dict) -> "TerminationCertificate":
        allowed = {"keys", "floors", "initial", "grace_steps",
                   "bound_steps", "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError("unknown certificate fields: %r" % sorted(unknown))
        cert = cls(keys=tuple(data["keys"]), floors=tuple(data["floors"]),
                   initial=tuple(data["initial"]),
                   grace_steps=int(data.get("grace_steps", 0)))
        if "fingerprint" in data and data["fingerprint"] != cert.fingerprint:
            raise ValueError("certificate fingerprint does not match contents")
        if "bound_steps" in data and data["bound_steps"] != cert.bound_steps:
            raise ValueError("certificate bound does not match contents")
        return cert


def issue_certificate(initial_state: dict, keys: Iterable[str],
                      floors: Optional[Iterable[float]] = None,
                      grace_steps: int = 0) -> TerminationCertificate:
    keys = tuple(keys)
    floors = tuple(floors) if floors is not None else tuple(0 for _ in keys)
    initial = []
    for key in keys:
        if key not in initial_state:
            raise ValueError("initial state has no measure key %r" % key)
        initial.append(initial_state[key])
    return TerminationCertificate(keys=keys, floors=floors,
                                  initial=tuple(initial),
                                  grace_steps=grace_steps)


@dataclass(frozen=True)
class TerminationReport:
    verdict: str  # terminated, progressing, violated
    findings: tuple
    measures: tuple
    grace_used: int
    bound_steps: Optional[int]
    steps_checked: int

    @property
    def ok(self) -> bool:
        return self.verdict != "violated"

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "measures": [list(m) for m in self.measures],
                "grace_used": self.grace_used,
                "bound_steps": self.bound_steps,
                "steps_checked": self.steps_checked}


def _states_of(source: Any) -> list:
    """States from a state list, records, a run, or a trace dict."""
    items = _records_of(source)
    states = []
    for item in items:
        if isinstance(item, dict) and not any(
                k in item for k in ("state_after", "state", "status", "tool")):
            states.append(item)
            continue
        status = _field(item, "status")
        if status is not None and status not in DEFAULT_STATUSES:
            continue
        state = _field(item, "state_after")
        if state is None:
            state = _field(item, "state")
        if isinstance(state, dict):
            states.append(state)
    return states


def check_termination(source: Any,
                      certificate: TerminationCertificate) -> TerminationReport:
    """Grade recorded states against a termination certificate.

    The first state must match the certificate initial measure.
    Each later state must strictly decrease it lexicographically,
    apart from ``grace_steps`` equal steps. Reaching every floor
    is ``terminated``; decreasing but not there yet is
    ``progressing``; any broken step is ``violated``.
    """
    states = _states_of(source)
    findings = []
    measures = []
    grace_used = 0
    if not states:
        findings.append(TerminationFinding(
            "empty", "no accepted states to grade against the certificate"))
        return TerminationReport("violated", tuple(findings), (), 0,
                                 certificate.bound_steps, 0)
    for index, state in enumerate(states):
        measure = []
        for key, floor in zip(certificate.keys, certificate.floors):
            if key not in state:
                findings.append(TerminationFinding(
                    "missing_key",
                    "step %d state has no measure key %r" % (index, key), index))
                measure.append(None)
                continue
            value = state[key]
            if not _is_number(value):
                findings.append(TerminationFinding(
                    "non_numeric",
                    "step %d measure key %r is %r, not a finite number"
                    % (index, key, value), index))
                measure.append(None)
                continue
            if value < floor:
                findings.append(TerminationFinding(
                    "below_floor",
                    "step %d measure key %r is %r, below its floor %r"
                    % (index, key, value, floor), index))
            measure.append(value)
        measures.append(tuple(measure))
    if all(v is not None for v in measures[0]) and \
            tuple(measures[0]) != tuple(certificate.initial):
        findings.append(TerminationFinding(
            "initial_mismatch",
            "first measure %r does not match certificate initial %r"
            % (measures[0], certificate.initial), 0))
    for index in range(1, len(measures)):
        prev, cur = measures[index - 1], measures[index]
        if any(v is None for v in prev + cur):
            continue
        if cur < prev:
            continue
        if cur == prev:
            grace_used += 1
            if grace_used > certificate.grace_steps:
                findings.append(TerminationFinding(
                    "no_progress",
                    "step %d measure %r did not decrease and grace is "
                    "exhausted (%d used)" % (index, cur, grace_used), index))
            continue
        findings.append(TerminationFinding(
            "measure_grew",
            "step %d measure grew from %r to %r" % (index, prev, cur), index))
    bound = certificate.bound_steps
    if bound is not None and len(states) - 1 > bound and not findings:
        findings.append(TerminationFinding(
            "bound_exceeded",
            "%d steps exceed the certificate bound of %d"
            % (len(states) - 1, bound), len(states) - 1))
    if findings:
        verdict = "violated"
    elif measures and all(
            v == f for v, f in zip(measures[-1], certificate.floors)):
        verdict = "terminated"
    else:
        verdict = "progressing"
    return TerminationReport(verdict, tuple(findings), tuple(measures),
                             grace_used, bound, len(states))


def termination_contract(certificate: TerminationCertificate,
                         name: str = "termination") -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Records carry ``state_after``; the certificate initial state is
    prepended, since the runner records steps, not the start state.
    """
    def predicate(records):
        states = [dict(zip(certificate.keys, certificate.initial))]
        states.extend(_states_of(records))
        report = check_termination(states, certificate)
        if report.ok:
            return True
        return report.findings[0].message
    return TrajectoryContract(name=name, predicate=predicate,
                              message="termination certificate broken")


def seeded_termination_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean near misses."""
    def case(name, planted, values, keys=("left",), grace=0):
        states = [dict(zip(keys, v if isinstance(v, tuple) else (v,)))
                  for v in values]
        cert = issue_certificate(states[0], keys, grace_steps=grace)
        return {"name": name, "planted": planted, "states": states,
                "certificate": cert}
    return [
        case("equal-step", True, [3, 3, 2]),
        case("growth", True, [3, 2, 4]),
        case("below-floor", True, [2, 1, -1]),
        case("grace-exhausted", True, [3, 3, 3, 2], grace=1),
        case("lexicographic-growth", True, [(2, 0), (2, 1)],
             keys=("phase", "left")),
        case("clean-countdown", False, [3, 2, 1, 0]),
        case("clean-lexicographic", False, [(2, 0), (1, 9), (1, 3), (0, 0)],
             keys=("phase", "left")),
        case("clean-grace-poll", False, [2, 2, 1, 0], grace=1),
        case("clean-progressing", False, [5, 4, 3]),
    ]


def evaluate_termination(cases: Optional[list] = None) -> dict:
    cases = seeded_termination_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_termination(entry["states"], entry["certificate"])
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
