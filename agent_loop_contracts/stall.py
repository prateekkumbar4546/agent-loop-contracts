"""Stall and cycle detection for agent loops.

The expensive loop failure is often not a bad state. Every state is
legal, every tool call is allowed, and the loop still goes nowhere:
search, summarise, search, summarise, until the budget governor ends
the run. The existing contracts each miss a piece of that shape.
``no_repeated_tool`` only sees one tool in a row, so alternating tools
evade it. ``monotonic`` watches one key, so a cycle that never touches
that key evades it. The budget governor caps the damage, but only
after the spend it was meant to prevent.

This module grades the shape of the trajectory itself. Each accepted
state is fingerprinted, with dict order ignored and types kept
distinct, so ``1``, ``1.0``, ``True``, and ``"1"`` are different
states. Two finding kinds:

- ``state_cycle``: the same state fingerprint stands more times than
  ``max_state_repeats`` allows. A self-loop, an A-B oscillation, and
  a longer cycle all surface this way, whatever tools produced them.
- ``tool_cycle``: a tool sequence of period ``p`` repeats
  consecutively at least ``tool_cycle_repeats`` times, even when the
  state keeps changing, for example a scratchpad that grows while
  draft and critique alternate. A tool cycle alone is a warning,
  because iterative refinement is a legitimate pattern. It becomes an
  error when a ``progress_key`` is named and its value does not move
  across the cycle, and it is reported as info when progress does
  move, so a working refinement loop is visible but not condemned.

``no_state_cycle`` and ``no_tool_cycle`` package the checks as
trajectory contracts, so the runner stops a stalled loop at the step
that confirms the cycle instead of at the budget limit.
``detect_stalls`` grades a recorded run, trace, or raw record list
without re-running anything, and reports how much spend landed on
steps that returned to a state the run had already stood in.

Honest limits. A repeated state is evidence of a stall, not proof.
Polling a job until it finishes, retrying after a timeout, and
backtracking in a search all revisit states on purpose. That is why
the repeat allowance, ``ignore_keys`` for volatile fields such as
timestamps, and ``progress_key`` exist: name what progress means for
your loop, or accept the defaults and read warnings as findings to
review. A cycle hidden inside a value the fingerprint cannot see,
such as state kept outside the contracted dict, is invisible here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

# Same convention as the effect ledger: denied, violated, and errored
# steps never stood, so their states do not count toward a cycle. A
# raw record with no status is counted.
DEFAULT_STATUSES = ("accepted", "repaired")


def state_fingerprint(state: Any, ignore_keys: Iterable[str] = ()) -> str:
    """Short stable fingerprint of one state.

    Top-level ``ignore_keys`` are excluded, for volatile fields such
    as timestamps or attempt counters that change every step and
    would otherwise hide a cycle. Nested keys are not ignored.
    """
    if isinstance(state, dict) and ignore_keys:
        drop = set(ignore_keys)
        state = {k: v for k, v in state.items() if k not in drop}
    material = repr(_canonical({"state": state}))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class StallFinding:
    """One cycle finding, with where it stood and what it cost."""

    kind: str  # state_cycle or tool_cycle
    message: str
    severity: str = "error"  # error, warn, or info
    step_indexes: tuple = ()
    period: Optional[int] = None
    tools: tuple = ()
    fingerprint: str = ""

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "message": self.message,
            "step_indexes": list(self.step_indexes),
            "period": self.period,
            "tools": list(self.tools),
            "fingerprint": self.fingerprint,
        }


@dataclass
class StallReport:
    """Result of grading one trajectory for stalls and cycles."""

    findings: list = field(default_factory=list)
    steps_checked: int = 0
    distinct_states: int = 0
    repeat_steps: int = 0
    repeat_tokens: int = 0
    repeat_cost_usd: float = 0.0
    longest_no_new_state: int = 0

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list:
        return [f for f in self.findings if f.severity == "warn"]

    @property
    def stalled(self) -> bool:
        """True when at least one error finding stands."""
        return bool(self.errors)

    @property
    def novelty_rate(self) -> float:
        """Share of checked steps that reached a state not seen before."""
        if not self.steps_checked:
            return 0.0
        return self.distinct_states / self.steps_checked

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {
            "stalled": self.stalled,
            "steps_checked": self.steps_checked,
            "distinct_states": self.distinct_states,
            "novelty_rate": self.novelty_rate,
            "repeat_steps": self.repeat_steps,
            "repeat_tokens": self.repeat_tokens,
            "repeat_cost_usd": self.repeat_cost_usd,
            "longest_no_new_state": self.longest_no_new_state,
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        lines = [
            "steps checked: %d, distinct states: %d (novelty %.0f%%)"
            % (self.steps_checked, self.distinct_states, 100 * self.novelty_rate),
            "repeat steps: %d, spend on repeats: %d tokens, $%.4f"
            % (self.repeat_steps, self.repeat_tokens, self.repeat_cost_usd),
            "longest run with no new state: %d step(s)"
            % self.longest_no_new_state,
            "findings: %d (%d error, %d warn)"
            % (len(self.findings), len(self.errors), len(self.warnings)),
            "stalled: %s" % self.stalled,
        ]
        for finding in self.findings:
            lines.append(
                "  steps %s [%s/%s] %s"
                % (
                    list(finding.step_indexes),
                    finding.severity,
                    finding.kind,
                    finding.message,
                )
            )
        return "\n".join(lines)


def _graded_records(source: Any, include_statuses: Optional[Iterable[str]]) -> list:
    statuses = None if include_statuses is None else set(include_statuses)
    graded = []
    for record in _records_of(source):
        status = _field(record, "status")
        if status is None:
            graded.append(record)
        elif statuses is not None:
            if status in statuses:
                graded.append(record)
        elif status in DEFAULT_STATUSES:
            graded.append(record)
    return graded


def _progress_moved(before: Any, after: Any) -> bool:
    """True when a progress value plainly improved or changed."""
    if before is None or after is None:
        return False
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        if isinstance(before, bool) or isinstance(after, bool):
            return before != after
        return after > before
    return before != after


def _is_minimal_period(pattern: list) -> bool:
    """False when the pattern is itself a repetition of a shorter one,
    so step, step is period 1 wearing a period 2 costume."""
    size = len(pattern)
    for divisor in range(1, size):
        if size % divisor == 0 and pattern == pattern[:divisor] * (size // divisor):
            return False
    return True


def _validate(max_state_repeats: int, tool_cycle_repeats: int, max_period: int) -> None:
    if max_state_repeats < 1:
        raise ValueError("max_state_repeats must be >= 1")
    if tool_cycle_repeats < 2:
        raise ValueError("tool_cycle_repeats must be >= 2")
    if max_period < 1:
        raise ValueError("max_period must be >= 1")


def detect_stalls(
    source: Any,
    ignore_keys: Iterable[str] = (),
    progress_key: Optional[str] = None,
    max_state_repeats: int = 2,
    tool_cycle_repeats: int = 3,
    min_period: int = 2,
    max_period: int = 4,
    include_statuses: Optional[Iterable[str]] = None,
) -> StallReport:
    """Grade a run, trace, or record list for stalls and cycles.

    ``max_state_repeats`` is how many times one state may stand
    before it counts as a cycle, so the default tolerates one revisit
    (a retry, a backtrack) and condemns the third standing.
    ``tool_cycle_repeats`` is how many consecutive repetitions of a
    tool sequence count as a cycle. ``progress_key`` names the state
    key that means progress: a tool cycle with no movement in it is
    an error, with movement it is info, and without a named key it
    is a warning. Period 1 is one tool in a row, which
    ``no_repeated_tool`` already covers and which polling and batch
    work do legitimately, so ``min_period`` defaults to 2. Nothing
    is re-run; recorded states are graded.
    """
    _validate(max_state_repeats, tool_cycle_repeats, max_period)
    if min_period < 1 or max_period < min_period:
        raise ValueError("require 1 <= min_period <= max_period")
    records = _graded_records(source, include_statuses)
    report = StallReport(steps_checked=len(records))
    if not records:
        return report

    ignore = tuple(ignore_keys)
    fingerprints = []
    occurrences = {}
    seen = set()
    no_new_run = 0
    for position, record in enumerate(records):
        state = _field(record, "state_after") or {}
        fingerprint = state_fingerprint(state, ignore)
        fingerprints.append(fingerprint)
        occurrences.setdefault(fingerprint, []).append(position)
        if fingerprint in seen:
            report.repeat_steps += 1
            report.repeat_tokens += _field(record, "tokens", 0) or 0
            report.repeat_cost_usd += _field(record, "cost_usd", 0.0) or 0.0
            no_new_run += 1
        else:
            seen.add(fingerprint)
            no_new_run = 0
        report.longest_no_new_state = max(report.longest_no_new_state, no_new_run)
    report.distinct_states = len(seen)

    def step_index(position: int) -> int:
        index = _field(records[position], "index")
        return index if isinstance(index, int) else position

    def progress_at(position: int) -> Any:
        if progress_key is None:
            return None
        state = _field(records[position], "state_after") or {}
        return state.get(progress_key)

    # State cycles: one finding per over-repeated fingerprint.
    for fingerprint, positions in occurrences.items():
        if len(positions) <= max_state_repeats:
            continue
        gaps = [b - a for a, b in zip(positions, positions[1:])]
        period = min(gaps) if gaps else None
        moved = _progress_moved(progress_at(positions[0]), progress_at(positions[-1]))
        severity = "info" if moved else "error"
        tools = tuple(_field(records[p], "tool") for p in positions)
        message = (
            "state stood %d times (allowance %d), period %s, tools %s"
            % (len(positions), max_state_repeats, period, list(tools))
        )
        if moved:
            message += "; progress key %r moved, revisit not condemned" % progress_key
        report.findings.append(
            StallFinding(
                kind="state_cycle",
                message=message,
                severity=severity,
                step_indexes=tuple(step_index(p) for p in positions),
                period=period,
                tools=tools,
                fingerprint=fingerprint,
            )
        )

    # Tool cycles: maximal consecutive repetitions of a short tool
    # sequence. Smallest period wins, runs do not overlap.
    tools = [_field(record, "tool") for record in records]
    position = 0
    while position < len(tools):
        match = None
        for period in range(min_period, max_period + 1):
            pattern = tools[position:position + period]
            if len(pattern) < period:
                break
            if not _is_minimal_period(pattern):
                continue
            repeats = 1
            cursor = position + period
            while tools[cursor:cursor + period] == pattern:
                repeats += 1
                cursor += period
            if repeats >= tool_cycle_repeats:
                match = (period, pattern, repeats, cursor)
                break
        if match is None:
            position += 1
            continue
        period, pattern, repeats, cursor = match
        if progress_key is None:
            severity = "warn"
            note = "no progress key named, review whether this loop is intended"
        elif _progress_moved(progress_at(position), progress_at(cursor - 1)):
            severity = "info"
            note = "progress key %r moved across the cycle" % progress_key
        else:
            severity = "error"
            note = "progress key %r did not move across the cycle" % progress_key
        report.findings.append(
            StallFinding(
                kind="tool_cycle",
                message="tool sequence %s repeated %d times in a row; %s"
                % (list(pattern), repeats, note),
                severity=severity,
                step_indexes=tuple(step_index(p) for p in range(position, cursor)),
                period=period,
                tools=tuple(pattern),
            )
        )
        position = cursor

    report.findings.sort(key=lambda f: (f.step_indexes[0] if f.step_indexes else 0, f.kind))
    return report


def no_state_cycle(
    max_repeats: int = 2,
    ignore_keys: Iterable[str] = (),
    progress_key: Optional[str] = None,
    severity: str = "error",
) -> TrajectoryContract:
    """Fail when one state stands more than ``max_repeats`` times.

    Catches self-loops and oscillations whatever tools produce them,
    including alternating tools that ``no_repeated_tool`` cannot see.
    Name volatile fields in ``ignore_keys`` so a timestamp does not
    hide the cycle. The runner grades after every step, so the loop
    stops at the step that confirms the cycle.
    """
    if max_repeats < 1:
        raise ValueError("max_repeats must be >= 1")
    ignore = tuple(ignore_keys)

    def predicate(records: list) -> Any:
        report = detect_stalls(
            records,
            ignore_keys=ignore,
            progress_key=progress_key,
            max_state_repeats=max_repeats,
            tool_cycle_repeats=10 ** 9,
        )
        for finding in report.findings:
            if finding.kind == "state_cycle" and finding.severity == "error":
                return finding.message
        return True

    return TrajectoryContract(
        name="no_state_cycle(%d)" % max_repeats,
        predicate=predicate,
        severity=severity,
    )


def no_tool_cycle(
    repeats: int = 3,
    max_period: int = 4,
    min_period: int = 2,
    progress_key: Optional[str] = None,
    severity: str = "error",
) -> TrajectoryContract:
    """Fail when a tool sequence repeats consecutively ``repeats`` times.

    Period 1 is one tool in a row, which ``no_repeated_tool`` already
    covers, so the default ``min_period`` is 2: alternating and
    longer cycles. With a ``progress_key``, only cycles where that
    key does not move fail, so a refinement loop that is improving
    passes. Without one, every confirmed cycle fails; use
    ``severity="warn"`` when intended iteration is common.
    """
    if repeats < 2:
        raise ValueError("repeats must be >= 2")
    if min_period < 1 or max_period < min_period:
        raise ValueError("require 1 <= min_period <= max_period")

    def predicate(records: list) -> Any:
        tools = [_field(record, "tool") for record in records]
        states = [_field(record, "state_after") or {} for record in records]
        position = 0
        while position < len(tools):
            found = None
            for period in range(min_period, max_period + 1):
                pattern = tools[position:position + period]
                if len(pattern) < period:
                    break
                if not _is_minimal_period(pattern):
                    continue
                count = 1
                cursor = position + period
                while tools[cursor:cursor + period] == pattern:
                    count += 1
                    cursor += period
                if count >= repeats:
                    found = (pattern, count, position, cursor)
                    break
            if found is None:
                position += 1
                continue
            pattern, count, start, cursor = found
            if progress_key is not None and _progress_moved(
                states[start].get(progress_key), states[cursor - 1].get(progress_key)
            ):
                position = cursor
                continue
            return "tool sequence %s repeated %d times in a row" % (
                list(pattern),
                count,
            )
        return True

    return TrajectoryContract(
        name="no_tool_cycle(%d)" % repeats,
        predicate=predicate,
        severity=severity,
    )


# ---------------------------------------------------------------------------
# Seeded cases: planted stalls and clean trajectories that look similar.
# ---------------------------------------------------------------------------


def _record(index: int, tool: str, state: dict, tokens: int = 100) -> dict:
    return {
        "index": index,
        "tool": tool,
        "args": {},
        "state_before": {},
        "state_after": state,
        "tokens": tokens,
        "cost_usd": 0.01,
        "status": "accepted",
    }


def _records(spec: list) -> list:
    return [_record(i, tool, state) for i, (tool, state) in enumerate(spec)]


def seeded_stall_cases() -> list:
    """Labelled synthetic cases for ``evaluate_stall_detector``.

    Planted cases plant one stall shape each. Clean cases are the
    trajectories a naive cycle check would condemn: polling with an
    attempt counter, a single backtrack, a retry that then succeeds,
    and a refinement loop whose progress key moves. Synthetic by
    construction; they show the detector catches the classes it was
    built for, not how often real loops stall.
    """
    a = {"phase": "search", "found": False}
    b = {"phase": "summarise", "found": False}
    c = {"phase": "plan", "found": False}
    cases = [
        {
            "name": "self-loop",
            "planted": True,
            "records": _records([("search", dict(a))] * 5),
        },
        {
            "name": "oscillation",
            "planted": True,
            "records": _records(
                [("search", dict(a)), ("summarise", dict(b))] * 3
            ),
        },
        {
            "name": "three-cycle",
            "planted": True,
            "records": _records(
                [("plan", dict(c)), ("search", dict(a)), ("summarise", dict(b))] * 3
            ),
        },
        {
            "name": "tool-cycle-stagnant-progress",
            "planted": True,
            "progress_key": "score",
            "records": _records(
                [
                    (tool, {"notes": n, "score": 0.6})
                    for n, tool in enumerate(["draft", "critique"] * 3)
                ]
            ),
        },
        {
            "name": "progress-then-stall",
            "planted": True,
            "records": _records(
                [("plan", {"step": 1}), ("plan", {"step": 2})]
                + [("search", dict(a)), ("summarise", dict(b))] * 3
            ),
        },
        {
            "name": "cycle-hidden-by-timestamp",
            "planted": True,
            "ignore_keys": ("ts",),
            "records": _records(
                [
                    (tool, dict(state, ts=index))
                    for index, (tool, state) in enumerate(
                        [("search", a), ("summarise", b)] * 3
                    )
                ]
            ),
        },
        {
            "name": "tool-cycle-no-progress-key-named",
            "planted": False,
            "records": _records(
                [
                    (tool, {"notes": n})
                    for n, tool in enumerate(["draft", "critique"] * 3)
                ]
            ),
        },
        {
            "name": "long-stall",
            "planted": True,
            "records": _records([("poll", {"status": "pending"})] * 10),
        },
        {
            "name": "distinct-progress",
            "planted": False,
            "records": _records(
                [("step", {"progress": n}) for n in range(6)]
            ),
        },
        {
            "name": "polling-with-attempt-counter",
            "planted": False,
            "records": _records(
                [("poll", {"status": "pending", "attempt": n}) for n in range(5)]
                + [("poll", {"status": "done", "attempt": 5})]
            ),
        },
        {
            "name": "single-backtrack",
            "planted": False,
            "records": _records(
                [
                    ("plan", {"node": "a"}),
                    ("search", {"node": "b"}),
                    ("search", {"node": "c"}),
                    ("plan", {"node": "b"}),
                    ("write", {"node": "d"}),
                    ("write", {"node": "e"}),
                ]
            ),
        },
        {
            "name": "retry-then-success",
            "planted": False,
            "records": _records(
                [
                    ("fetch", {"ok": False}),
                    ("fetch", {"ok": False}),
                    ("fetch", {"ok": True}),
                    ("write", {"done": True}),
                ]
            ),
        },
        {
            "name": "refinement-with-progress",
            "planted": False,
            "progress_key": "score",
            "records": _records(
                [
                    (tool, {"notes": n, "score": 0.5 + 0.1 * n})
                    for n, tool in enumerate(["draft", "critique"] * 3)
                ]
            ),
        },
        {
            "name": "two-repetitions-below-threshold",
            "planted": False,
            "progress_key": "score",
            "records": _records(
                [
                    (tool, {"notes": n, "score": 0.6})
                    for n, tool in enumerate(["draft", "critique"] * 2)
                ]
            ),
        },
        {
            "name": "empty-run",
            "planted": False,
            "records": [],
        },
    ]
    return cases


def evaluate_stall_detector(cases: Optional[Iterable[dict]] = None) -> dict:
    """Run the seeded cases and report detection and false positives.

    A planted case counts as detected when the report is stalled. A
    clean case counts as a false positive when it is stalled anyway.
    Warnings on clean cases are reported in the details, not counted
    as false positives, because a warning asks for review rather
    than condemning the run. Failures are counted, never dropped.
    """
    selected = list(cases) if cases is not None else seeded_stall_cases()
    details = []
    planted_total = planted_detected = 0
    clean_total = clean_false_positives = 0
    for case in selected:
        report = detect_stalls(
            case["records"],
            ignore_keys=case.get("ignore_keys", ()),
            progress_key=case.get("progress_key"),
            max_state_repeats=case.get("max_state_repeats", 2),
            tool_cycle_repeats=case.get("tool_cycle_repeats", 3),
        )
        if case["planted"]:
            planted_total += 1
            planted_detected += 1 if report.stalled else 0
        else:
            clean_total += 1
            clean_false_positives += 1 if report.stalled else 0
        details.append(
            {
                "name": case["name"],
                "planted": bool(case["planted"]),
                "stalled": report.stalled,
                "findings": report.kinds(),
                "warnings": len(report.warnings),
                "repeat_tokens": report.repeat_tokens,
            }
        )
    return {
        "planted_total": planted_total,
        "planted_detected": planted_detected,
        "clean_total": clean_total,
        "clean_false_positives": clean_false_positives,
        "details": details,
    }
