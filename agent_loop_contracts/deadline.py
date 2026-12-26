"""Temporal deadline contracts for agent loops.

Most contracts in this library are safety rules: a bad state must
never stand, a tool must never run out of order, an effect must
never apply twice. Deadlines are the other half. They are liveness
rules with a bound: something good must happen, and it must happen
soon. A receipt must follow a charge. Approval must arrive before
the loop spends its way past the point where approval matters. A
plan must exist within the first few steps, not after ten searches.

A deadline has three states, and keeping them apart is the point:

- ``pending``: the bound has not passed yet. A pending deadline is
  not a violation. The runner grades after every step, so a rule
  that failed while merely pending would stop every loop at step
  zero.
- ``satisfied``: the required tool ran, or the required state
  stood, inside the bound.
- ``violated``: the bound passed with the obligation still open.
  Only then does the contract fail, at the first step that proves
  the deadline was missed.

Four shapes:

- ``tool_within(tool, within_steps)``: the tool must run within
  the first ``within_steps`` graded steps.
- ``state_within(key, value, within_steps)``: some graded state
  inside the bound must carry ``key`` equal to ``value``, with
  types kept distinct, so ``1`` does not satisfy a deadline for
  ``True``.
- ``responds_within(trigger, response, within_steps)``: every
  trigger step opens an obligation, and a response step must land
  within the next ``within_steps`` steps. One response may satisfy
  several open obligations, the way one batch receipt can cover
  two charges. A response before the trigger counts for nothing.
  A run with no trigger satisfies the rule vacuously, and the
  report says so instead of pretending it was exercised.
- ``tool_by_tokens(tool, max_tokens)``: the tool must run before
  cumulative token spend passes ``max_tokens``, counting the
  satisfying step itself. Landing exactly on the bound passes.

Each factory returns a ``Deadline``, which is a trajectory
contract, so it drops into ``LoopConfig.trajectory_contracts``
and the runner stops the loop at the step that confirms the miss
instead of at the budget limit. ``check_deadlines`` grades a
recorded run, trace, or record list without re-running anything,
and reports pending obligations as pending.

Honest limits. Deadlines count graded steps, meaning accepted and
repaired steps by default, not wall time. A loop that ends before
its deadline with the obligation still open has not violated
anything the runner can see mid-run, because pending is not
violated. Grade a finished trace with ``finished=True`` and open
obligations count as missed, which is the right reading once
nothing more can arrive. Token deadlines trust the token counts
your step function reports, like the rest of the budget machinery.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

# Same convention as the effect ledger and stall detection: denied,
# violated, and errored steps never stood, so they neither satisfy
# nor age a deadline. A raw record with no status is counted.
DEFAULT_STATUSES = ("accepted", "repaired")

KINDS = ("tool_within", "state_within", "responds_within", "tool_by_tokens")


@dataclass(frozen=True)
class DeadlineFinding:
    """One obligation, and where it stands."""

    deadline: str
    kind: str
    status: str  # satisfied, violated, or pending
    message: str
    severity: str = "error"
    trigger_step: Optional[int] = None
    due_step: Optional[int] = None
    resolved_step: Optional[int] = None
    overdue_by: int = 0
    unit: str = "steps"  # steps or tokens

    def to_dict(self) -> dict:
        return {
            "deadline": self.deadline,
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
            "severity": self.severity,
            "trigger_step": self.trigger_step,
            "due_step": self.due_step,
            "resolved_step": self.resolved_step,
            "overdue_by": self.overdue_by,
            "unit": self.unit,
        }


@dataclass
class DeadlineReport:
    """Result of grading one trajectory against its deadlines."""

    findings: list = field(default_factory=list)
    steps_checked: int = 0
    finished: bool = False

    def by_status(self, status: str) -> list:
        return [f for f in self.findings if f.status == status]

    @property
    def satisfied(self) -> list:
        return self.by_status("satisfied")

    @property
    def pending(self) -> list:
        return self.by_status("pending")

    @property
    def violated(self) -> list:
        return self.by_status("violated")

    @property
    def errors(self) -> list:
        return [
            f for f in self.violated if f.severity == "error"
        ]

    @property
    def ok(self) -> bool:
        """True when no error-severity deadline stands violated.

        Pending is not a failure. Grade with ``finished=True``
        when the run is over and pending should count as missed.
        """
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "finished": self.finished,
            "steps_checked": self.steps_checked,
            "satisfied": len(self.satisfied),
            "pending": len(self.pending),
            "violated": len(self.violated),
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        lines = [
            "steps checked: %d, finished: %s"
            % (self.steps_checked, self.finished),
            "deadlines: %d satisfied, %d pending, %d violated"
            % (len(self.satisfied), len(self.pending), len(self.violated)),
            "ok: %s" % self.ok,
        ]
        for finding in self.findings:
            lines.append(
                "  [%s/%s] %s: %s"
                % (
                    finding.severity,
                    finding.status,
                    finding.deadline,
                    finding.message,
                )
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class Deadline(TrajectoryContract):
    """A deadline obligation that is also a trajectory contract.

    Build these with the factories below rather than directly.
    The predicate is wired in ``__post_init__`` so the contract
    the runner grades and the spec ``check_deadlines`` grades are
    the same object and cannot drift apart.
    """

    kind: str = ""
    tool: Optional[str] = None
    trigger: Optional[str] = None
    response: Optional[str] = None
    key: Optional[str] = None
    value: Any = None
    within_steps: Optional[int] = None
    max_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.kind not in KINDS:
            raise ValueError("kind must be one of %r, got %r" % (KINDS, self.kind))
        spec = self

        def predicate(records: list) -> Any:
            report = check_deadlines(records, [spec])
            for finding in report.violated:
                return finding.message
            return True

        object.__setattr__(self, "predicate", predicate)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "tool": self.tool,
            "trigger": self.trigger,
            "response": self.response,
            "key": self.key,
            "value": copy.deepcopy(self.value),
            "within_steps": self.within_steps,
            "max_tokens": self.max_tokens,
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Deadline":
        kind = data.get("kind")
        severity = data.get("severity", "error")
        if kind == "tool_within":
            return tool_within(
                data["tool"], data["within_steps"], severity=severity
            )
        if kind == "state_within":
            return state_within(
                data["key"],
                data.get("value"),
                data["within_steps"],
                severity=severity,
            )
        if kind == "responds_within":
            return responds_within(
                data["trigger"],
                data["response"],
                data["within_steps"],
                severity=severity,
            )
        if kind == "tool_by_tokens":
            return tool_by_tokens(
                data["tool"], data["max_tokens"], severity=severity
            )
        raise ValueError("unknown deadline kind: %r" % (kind,))


def _require_steps(within_steps: int) -> None:
    if not isinstance(within_steps, int) or isinstance(within_steps, bool):
        raise ValueError("within_steps must be an int, got %r" % (within_steps,))
    if within_steps < 1:
        raise ValueError("within_steps must be >= 1, got %d" % within_steps)


def _require_tool(tool: str, role: str = "tool") -> None:
    if not tool or not isinstance(tool, str):
        raise ValueError("%s must be a non-empty string, got %r" % (role, tool))


def tool_within(
    tool: str, within_steps: int, severity: str = "error"
) -> Deadline:
    """Fail once ``within_steps`` graded steps pass without ``tool``.

    ``tool_within("plan", 3)`` means plan must run in the first
    three graded steps. Before that bound the deadline is pending
    and the contract passes.
    """
    _require_tool(tool)
    _require_steps(within_steps)
    return Deadline(
        name="tool_within(%s,%d)" % (tool, within_steps),
        predicate=None,
        severity=severity,
        kind="tool_within",
        tool=tool,
        within_steps=within_steps,
    )


def state_within(
    key: str, value: Any, within_steps: int, severity: str = "error"
) -> Deadline:
    """Fail once the bound passes with no state carrying the value.

    Comparison keeps types distinct, so ``1``, ``1.0``, ``True``,
    and ``"1"`` are four different values, matching the rest of
    the library.
    """
    if not key or not isinstance(key, str):
        raise ValueError("key must be a non-empty string, got %r" % (key,))
    _require_steps(within_steps)
    return Deadline(
        name="state_within(%s=%r,%d)" % (key, value, within_steps),
        predicate=None,
        severity=severity,
        kind="state_within",
        key=key,
        value=copy.deepcopy(value),
        within_steps=within_steps,
    )


def responds_within(
    trigger: str,
    response: str,
    within_steps: int,
    severity: str = "error",
) -> Deadline:
    """Every ``trigger`` step needs a ``response`` step soon after.

    The response must land in the ``within_steps`` steps after the
    trigger, so a response exactly ``within_steps`` steps later is
    on time and one step later is a miss confirmed at that step.
    One response may satisfy several open obligations. A response
    before the trigger does not count.
    """
    _require_tool(trigger, "trigger")
    _require_tool(response, "response")
    _require_steps(within_steps)
    return Deadline(
        name="responds_within(%s,%s,%d)" % (trigger, response, within_steps),
        predicate=None,
        severity=severity,
        kind="responds_within",
        trigger=trigger,
        response=response,
        within_steps=within_steps,
    )


def tool_by_tokens(
    tool: str, max_tokens: int, severity: str = "error"
) -> Deadline:
    """Fail once spend passes ``max_tokens`` with ``tool`` not yet run.

    Cumulative tokens count the satisfying step itself, and
    landing exactly on the bound passes. Use this when the real
    deadline is money, not steps: approval before the research
    budget is gone, a plan before the context fills.
    """
    _require_tool(tool)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        raise ValueError("max_tokens must be an int, got %r" % (max_tokens,))
    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0, got %d" % max_tokens)
    return Deadline(
        name="tool_by_tokens(%s,%d)" % (tool, max_tokens),
        predicate=None,
        severity=severity,
        kind="tool_by_tokens",
        tool=tool,
        max_tokens=max_tokens,
    )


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


def _grade_one(deadline: Deadline, records: list, finished: bool) -> list:
    tools = [_field(record, "tool") for record in records]
    total = len(records)

    def step_index(position: int) -> int:
        if 0 <= position < total:
            index = _field(records[position], "index")
            if isinstance(index, int) and not isinstance(index, bool):
                return index
        return position

    def finding(status, message, **kw):
        return DeadlineFinding(
            deadline=deadline.name,
            kind=deadline.kind,
            status=status,
            message=message,
            severity=deadline.severity,
            **kw,
        )

    if deadline.kind in ("tool_within", "state_within"):
        within = deadline.within_steps
        due_position = within - 1
        if deadline.kind == "tool_within":
            what = "tool %r" % deadline.tool
        else:
            what = "%s=%r" % (deadline.key, deadline.value)
        resolved = None
        for position, record in enumerate(records):
            if deadline.kind == "tool_within":
                hit = tools[position] == deadline.tool
            else:
                state = _field(record, "state_after") or {}
                hit = deadline.key in state and _canonical(
                    state[deadline.key]
                ) == _canonical(deadline.value)
            if hit:
                resolved = position
                break
        if resolved is not None and resolved <= due_position:
            return [
                finding(
                    "satisfied",
                    "%s arrived at step %d, due by step %d"
                    % (what, step_index(resolved), step_index(due_position)),
                    due_step=step_index(due_position),
                    resolved_step=step_index(resolved),
                )
            ]
        if total >= within or finished:
            if resolved is not None:
                message = (
                    "%s arrived late at step %d, due by step %d"
                    % (what, step_index(resolved), step_index(due_position))
                )
                overdue = resolved - due_position
            elif finished and total < within:
                message = (
                    "run finished after %d step(s) without %s, "
                    "due within %d steps" % (total, what, within)
                )
                overdue = 0
            else:
                message = "%s never arrived within %d steps" % (what, within)
                overdue = total - within
            return [
                finding(
                    "violated",
                    message,
                    due_step=step_index(due_position),
                    resolved_step=(
                        step_index(resolved) if resolved is not None else None
                    ),
                    overdue_by=overdue,
                )
            ]
        return [
            finding(
                "pending",
                "%s still due within %d steps, %d graded so far"
                % (what, within, total),
                due_step=step_index(due_position),
            )
        ]

    if deadline.kind == "tool_by_tokens":
        cumulative = 0
        resolved = None
        resolved_spend = None
        for position, record in enumerate(records):
            cumulative += _field(record, "tokens", 0) or 0
            if tools[position] == deadline.tool and resolved is None:
                resolved = position
                resolved_spend = cumulative
                break
        if resolved is not None and resolved_spend <= deadline.max_tokens:
            return [
                finding(
                    "satisfied",
                    "tool %r ran at step %d with %d tokens spent, "
                    "bound %d"
                    % (
                        deadline.tool,
                        step_index(resolved),
                        resolved_spend,
                        deadline.max_tokens,
                    ),
                    resolved_step=step_index(resolved),
                    unit="tokens",
                )
            ]
        total_spend = sum(_field(r, "tokens", 0) or 0 for r in records)
        if total_spend > deadline.max_tokens or finished:
            if resolved is not None:
                message = (
                    "tool %r ran at step %d after %d tokens spent, "
                    "bound %d"
                    % (
                        deadline.tool,
                        step_index(resolved),
                        resolved_spend,
                        deadline.max_tokens,
                    )
                )
                overdue = resolved_spend - deadline.max_tokens
            elif finished and total_spend <= deadline.max_tokens:
                message = (
                    "run finished with %d tokens spent and tool %r "
                    "never ran, bound %d"
                    % (total_spend, deadline.tool, deadline.max_tokens)
                )
                overdue = 0
            else:
                message = (
                    "spend passed %d tokens (%d spent) before tool "
                    "%r ran" % (deadline.max_tokens, total_spend, deadline.tool)
                )
                overdue = total_spend - deadline.max_tokens
            return [
                finding(
                    "violated",
                    message,
                    resolved_step=(
                        step_index(resolved) if resolved is not None else None
                    ),
                    overdue_by=overdue,
                    unit="tokens",
                )
            ]
        return [
            finding(
                "pending",
                "tool %r still due before %d tokens, %d spent so far"
                % (deadline.tool, deadline.max_tokens, total_spend),
                unit="tokens",
            )
        ]

    # responds_within: one obligation per trigger step.
    within = deadline.within_steps
    triggers = [p for p, tool in enumerate(tools) if tool == deadline.trigger]
    if not triggers:
        return [
            finding(
                "satisfied",
                "trigger %r never ran, obligation vacuous" % deadline.trigger,
            )
        ]
    responses = [p for p, tool in enumerate(tools) if tool == deadline.response]
    findings = []
    for trigger_position in triggers:
        due_position = trigger_position + within
        on_time = [
            p for p in responses if trigger_position < p <= due_position
        ]
        if on_time:
            resolved = on_time[0]
            findings.append(
                finding(
                    "satisfied",
                    "tool %r at step %d answered by %r at step %d, "
                    "due by step %d"
                    % (
                        deadline.trigger,
                        step_index(trigger_position),
                        deadline.response,
                        step_index(resolved),
                        step_index(due_position),
                    ),
                    trigger_step=step_index(trigger_position),
                    due_step=step_index(due_position),
                    resolved_step=step_index(resolved),
                )
            )
            continue
        late = [p for p in responses if p > due_position]
        if total - 1 > due_position or finished:
            if late:
                message = (
                    "tool %r at step %d answered late by %r at step "
                    "%d, due by step %d"
                    % (
                        deadline.trigger,
                        step_index(trigger_position),
                        deadline.response,
                        step_index(late[0]),
                        step_index(due_position),
                    )
                )
                overdue = late[0] - due_position
                resolved_step = step_index(late[0])
            elif finished and total - 1 <= due_position:
                message = (
                    "run finished with tool %r at step %d still "
                    "unanswered by %r, due by step %d"
                    % (
                        deadline.trigger,
                        step_index(trigger_position),
                        deadline.response,
                        step_index(due_position),
                    )
                )
                overdue = 0
                resolved_step = None
            else:
                message = (
                    "tool %r at step %d never answered by %r within "
                    "%d steps"
                    % (
                        deadline.trigger,
                        step_index(trigger_position),
                        deadline.response,
                        within,
                    )
                )
                overdue = (total - 1) - due_position
                resolved_step = None
            findings.append(
                finding(
                    "violated",
                    message,
                    trigger_step=step_index(trigger_position),
                    due_step=step_index(due_position),
                    resolved_step=resolved_step,
                    overdue_by=overdue,
                )
            )
        else:
            findings.append(
                finding(
                    "pending",
                    "tool %r at step %d awaiting %r by step %d"
                    % (
                        deadline.trigger,
                        step_index(trigger_position),
                        deadline.response,
                        step_index(due_position),
                    ),
                    trigger_step=step_index(trigger_position),
                    due_step=step_index(due_position),
                )
            )
    return findings


def check_deadlines(
    source: Any,
    deadlines: Iterable[Deadline],
    finished: bool = False,
    include_statuses: Optional[Iterable[str]] = None,
) -> DeadlineReport:
    """Grade a run, trace, or record list against deadline contracts.

    Pending obligations are reported as pending, not violated,
    unless ``finished`` is true, which reads an open obligation
    at the end of a completed run as missed. Denied, violated,
    and errored steps are excluded by default since their state
    never stood. Nothing is re-run.
    """
    specs = list(deadlines)
    for spec in specs:
        if not isinstance(spec, Deadline):
            raise TypeError(
                "deadlines must be Deadline instances from the "
                "tool_within, state_within, responds_within, or "
                "tool_by_tokens factories, got %r" % (spec,)
            )
    records = _graded_records(source, include_statuses)
    report = DeadlineReport(steps_checked=len(records), finished=finished)
    for spec in specs:
        report.findings.extend(_grade_one(spec, records, finished))
    return report


# ---------------------------------------------------------------------------
# Seeded cases: planted misses and clean trajectories that look similar.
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
    return [
        _record(i, tool, state, tokens)
        for i, (tool, state, tokens) in enumerate(spec)
    ]


def _spec(tools: list, tokens: int = 100) -> list:
    return [(tool, {"step": i}, tokens) for i, tool in enumerate(tools)]


def seeded_deadline_cases() -> list:
    """Labelled synthetic cases for ``evaluate_deadlines``.

    Planted cases plant one missed deadline each. Clean cases are
    the trajectories a naive liveness check would condemn: a
    response landing exactly on its due step, a deadline still
    pending when grading stops, a trigger that never fires, one
    response covering two triggers, and spend landing exactly on
    the token bound. Synthetic by construction; they show the
    checker catches the classes it was built for, not how often
    real loops miss deadlines.
    """
    cases = [
        {
            "name": "plan-arrives-late",
            "planted": True,
            "records": _records(_spec(["search", "search", "search", "plan"])),
            "deadlines": [tool_within("plan", 3)],
        },
        {
            "name": "plan-never-arrives",
            "planted": True,
            "records": _records(_spec(["search"] * 5)),
            "deadlines": [tool_within("plan", 3)],
        },
        {
            "name": "receipt-late",
            "planted": True,
            "records": _records(
                _spec(["charge", "search", "search", "receipt"])
            ),
            "deadlines": [responds_within("charge", "receipt", 2)],
        },
        {
            "name": "second-charge-unanswered",
            "planted": True,
            "records": _records(
                _spec(["charge", "receipt", "charge", "search", "search", "search"])
            ),
            "deadlines": [responds_within("charge", "receipt", 2)],
        },
        {
            "name": "response-before-trigger-counts-for-nothing",
            "planted": True,
            "records": _records(
                _spec(["receipt", "charge", "search", "search", "search"])
            ),
            "deadlines": [responds_within("charge", "receipt", 2)],
        },
        {
            "name": "approval-state-late",
            "planted": True,
            "records": _records(
                [
                    ("search", {"approved": False}, 100),
                    ("search", {"approved": False}, 100),
                    ("search", {"approved": False}, 100),
                    ("search", {"approved": True}, 100),
                ]
            ),
            "deadlines": [state_within("approved", True, 3)],
        },
        {
            "name": "approval-after-token-bound",
            "planted": True,
            "records": _records(
                [
                    ("research", {"step": 0}, 600),
                    ("research", {"step": 1}, 600),
                    ("approve", {"step": 2}, 100),
                ]
            ),
            "deadlines": [tool_by_tokens("approve", 1000)],
        },
        {
            "name": "finished-with-obligation-open",
            "planted": True,
            "finished": True,
            "records": _records(_spec(["charge", "search"])),
            "deadlines": [responds_within("charge", "receipt", 5)],
        },
        {
            "name": "plan-on-due-step",
            "planted": False,
            "records": _records(_spec(["search", "search", "plan"])),
            "deadlines": [tool_within("plan", 3)],
        },
        {
            "name": "receipt-on-due-step",
            "planted": False,
            "records": _records(_spec(["charge", "search", "receipt"])),
            "deadlines": [responds_within("charge", "receipt", 2)],
        },
        {
            "name": "deadline-still-pending",
            "planted": False,
            "records": _records(_spec(["search", "search"])),
            "deadlines": [tool_within("plan", 5)],
        },
        {
            "name": "trigger-never-fires",
            "planted": False,
            "records": _records(_spec(["search", "write", "search"])),
            "deadlines": [responds_within("charge", "receipt", 2)],
        },
        {
            "name": "one-receipt-covers-two-charges",
            "planted": False,
            "records": _records(_spec(["charge", "charge", "receipt"])),
            "deadlines": [responds_within("charge", "receipt", 2)],
        },
        {
            "name": "approval-state-on-boundary",
            "planted": False,
            "records": _records(
            [
                    ("search", {"approved": False}, 100),
                    ("search", {"approved": False}, 100),
                    ("search", {"approved": True}, 100),
                ]
            ),
            "deadlines": [state_within("approved", True, 3)],
        },
        {
            "name": "spend-lands-exactly-on-bound",
            "planted": False,
            "records": _records(
                [
                    ("research", {"step": 0}, 600),
                    ("approve", {"step": 1}, 400),
                ]
            ),
            "deadlines": [tool_by_tokens("approve", 1000)],
        },
        {
            "name": "response-still-pending-at-end",
            "planted": False,
            "records": _records(_spec(["charge", "search"])),
            "deadlines": [responds_within("charge", "receipt", 5)],
        },
    ]
    return cases


def evaluate_deadlines(cases: Optional[Iterable[dict]] = None) -> dict:
    """Run the seeded cases and report detection and false positives.

    A planted case counts as detected when the report carries an
    error-severity violation. A clean case counts as a false
    positive when it does anyway. Pending obligations on clean
    cases are reported in the details, not counted as false
    positives, because pending asks for more steps rather than
    condemning the run. Failures are counted, never dropped.
    """
    selected = list(cases) if cases is not None else seeded_deadline_cases()
    details = []
    planted_total = planted_detected = 0
    clean_total = clean_false_positives = 0
    for case in selected:
        report = check_deadlines(
            case["records"],
            case["deadlines"],
            finished=case.get("finished", False),
        )
        detected = bool(report.errors)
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
                "satisfied": len(report.satisfied),
                "pending": len(report.pending),
                "violated": len(report.violated),
            }
        )
    return {
        "planted_total": planted_total,
        "planted_detected": planted_detected,
        "clean_total": clean_total,
        "clean_false_positives": clean_false_positives,
        "details": details,
    }
