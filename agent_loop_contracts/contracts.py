"""Step contracts and trajectory contracts for agent loops.

A contract is a named predicate that a step, or a whole trajectory, must
satisfy. Three step phases exist:

- ``pre``: checked on the state before a step runs.
- ``post``: checked on the transition, called as ``predicate(before, after)``.
- ``invariant``: checked on every state, before and after each step.

A predicate returns ``True`` to pass, ``False`` to fail, or a string to
fail with that string as the explanation. A predicate that raises is
treated as a failure. Failing closed is deliberate: a broken check must
never silently approve a step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

PHASES = ("pre", "post", "invariant")
SEVERITIES = ("error", "warn")


@dataclass(frozen=True)
class Violation:
    """One contract failure, with enough context to act on it."""

    contract: str
    phase: str
    message: str
    step_index: Optional[int] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {
            "contract": self.contract,
            "phase": self.phase,
            "message": self.message,
            "step_index": self.step_index,
            "tool": self.tool,
            "severity": self.severity,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Violation":
        return cls(
            contract=data["contract"],
            phase=data["phase"],
            message=data.get("message", ""),
            step_index=data.get("step_index"),
            tool=data.get("tool"),
            severity=data.get("severity", "error"),
        )


def _interpret(result: Any, default_message: str) -> Optional[str]:
    """Return None on pass, or a failure message."""
    if result is True:
        return None
    if isinstance(result, str):
        return result
    if result:
        return None
    return default_message


@dataclass(frozen=True)
class Contract:
    """A named step contract.

    ``predicate`` takes the state for ``pre`` and ``invariant`` contracts,
    and ``(before, after)`` for ``post`` contracts.
    """

    name: str
    phase: str
    predicate: Callable[..., Any]
    message: str = ""
    severity: str = "error"

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(
                "phase must be one of %r, got %r" % (PHASES, self.phase)
            )
        if self.severity not in SEVERITIES:
            raise ValueError(
                "severity must be one of %r, got %r" % (SEVERITIES, self.severity)
            )
        if not self.name:
            raise ValueError("contract name must not be empty")

    def check(
        self,
        state: dict,
        before: Optional[dict] = None,
        step_index: Optional[int] = None,
        tool: Optional[str] = None,
    ) -> Optional[Violation]:
        default = self.message or ("contract %r failed" % self.name)
        try:
            if self.phase == "post":
                result = self.predicate(before if before is not None else {}, state)
            else:
                result = self.predicate(state)
        except Exception as exc:  # fail closed
            return Violation(
                contract=self.name,
                phase=self.phase,
                message="predicate raised %s: %s" % (type(exc).__name__, exc),
                step_index=step_index,
                tool=tool,
                severity=self.severity,
            )
        failure = _interpret(result, default)
        if failure is None:
            return None
        return Violation(
            contract=self.name,
            phase=self.phase,
            message=failure,
            step_index=step_index,
            tool=tool,
            severity=self.severity,
        )


def pre(name: str, predicate: Callable[[dict], Any], **kw: Any) -> Contract:
    return Contract(name=name, phase="pre", predicate=predicate, **kw)


def post(name: str, predicate: Callable[[dict, dict], Any], **kw: Any) -> Contract:
    return Contract(name=name, phase="post", predicate=predicate, **kw)


def invariant(name: str, predicate: Callable[[dict], Any], **kw: Any) -> Contract:
    return Contract(name=name, phase="invariant", predicate=predicate, **kw)


def check_contracts(
    contracts: Iterable[Contract],
    phases: Sequence[str],
    state: dict,
    before: Optional[dict] = None,
    step_index: Optional[int] = None,
    tool: Optional[str] = None,
) -> list:
    """Run every contract in ``phases`` and return all violations found."""
    violations = []
    for contract in contracts:
        if contract.phase not in phases:
            continue
        violation = contract.check(
            state, before=before, step_index=step_index, tool=tool
        )
        if violation is not None:
            violations.append(violation)
    return violations


def errors(violations: Iterable[Violation]) -> list:
    return [v for v in violations if v.severity == "error"]


# ---------------------------------------------------------------------------
# Contract factories. Each returns a ready to use Contract.
# ---------------------------------------------------------------------------


def requires_keys(*keys: str, phase: str = "invariant") -> Contract:
    def predicate(state: dict) -> Any:
        missing = [k for k in keys if k not in state]
        if missing:
            return "missing keys: %s" % ", ".join(missing)
        return True

    return Contract(
        name="requires_keys(%s)" % ",".join(keys), phase=phase, predicate=predicate
    )


def non_negative(key: str, phase: str = "invariant") -> Contract:
    def predicate(state: dict) -> Any:
        value = state.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return "%s must be a number, got %r" % (key, value)
        if value < 0:
            return "%s must be >= 0, got %r" % (key, value)
        return True

    return Contract(name="non_negative(%s)" % key, phase=phase, predicate=predicate)


def value_in_range(key: str, low: float, high: float, phase: str = "invariant") -> Contract:
    def predicate(state: dict) -> Any:
        value = state.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return "%s must be a number, got %r" % (key, value)
        if not low <= value <= high:
            return "%s must be in [%r, %r], got %r" % (key, low, high, value)
        return True

    return Contract(
        name="value_in_range(%s,%r,%r)" % (key, low, high),
        phase=phase,
        predicate=predicate,
    )


def value_in(key: str, allowed: Sequence[Any], phase: str = "invariant") -> Contract:
    allowed_tuple = tuple(allowed)

    def predicate(state: dict) -> Any:
        if state.get(key) not in allowed_tuple:
            return "%s must be one of %r, got %r" % (key, allowed_tuple, state.get(key))
        return True

    return Contract(name="value_in(%s)" % key, phase=phase, predicate=predicate)


def matches(key: str, pattern: str, phase: str = "invariant") -> Contract:
    compiled = re.compile(pattern)

    def predicate(state: dict) -> Any:
        value = state.get(key)
        if not isinstance(value, str) or not compiled.fullmatch(value):
            return "%s must match %r, got %r" % (key, pattern, value)
        return True

    return Contract(name="matches(%s)" % key, phase=phase, predicate=predicate)


def unchanged(key: str) -> Contract:
    """Postcondition: ``key`` must not change during a step."""

    def predicate(before: dict, after: dict) -> Any:
        if before.get(key) != after.get(key):
            return "%s changed from %r to %r" % (key, before.get(key), after.get(key))
        return True

    return Contract(name="unchanged(%s)" % key, phase="post", predicate=predicate)


def only_changes(*keys: str) -> Contract:
    """Postcondition: only the named keys may change during a step."""
    allowed = set(keys)

    def predicate(before: dict, after: dict) -> Any:
        changed = {
            k
            for k in set(before) | set(after)
            if before.get(k) != after.get(k)
        }
        extra = changed - allowed
        if extra:
            return "unexpected keys changed: %s" % ", ".join(sorted(extra))
        return True

    return Contract(
        name="only_changes(%s)" % ",".join(keys), phase="post", predicate=predicate
    )


# ---------------------------------------------------------------------------
# Trajectory contracts: predicates over the list of step records so far.
# A record is any object with ``tool``, ``state_after``, ``tokens`` and
# ``cost_usd`` attributes, or a dict with those keys.
# ---------------------------------------------------------------------------


def _field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


@dataclass(frozen=True)
class TrajectoryContract:
    name: str
    predicate: Callable[[list], Any]
    message: str = ""
    severity: str = "error"

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(
                "severity must be one of %r, got %r" % (SEVERITIES, self.severity)
            )
        if not self.name:
            raise ValueError("contract name must not be empty")

    def check(self, records: list, step_index: Optional[int] = None) -> Optional[Violation]:
        default = self.message or ("trajectory contract %r failed" % self.name)
        try:
            result = self.predicate(list(records))
        except Exception as exc:  # fail closed
            return Violation(
                contract=self.name,
                phase="trajectory",
                message="predicate raised %s: %s" % (type(exc).__name__, exc),
                step_index=step_index,
                severity=self.severity,
            )
        failure = _interpret(result, default)
        if failure is None:
            return None
        return Violation(
            contract=self.name,
            phase="trajectory",
            message=failure,
            step_index=step_index,
            severity=self.severity,
        )


def check_trajectory(
    contracts: Iterable[TrajectoryContract], records: list, step_index: Optional[int] = None
) -> list:
    violations = []
    for contract in contracts:
        violation = contract.check(records, step_index=step_index)
        if violation is not None:
            violations.append(violation)
    return violations


def max_steps(limit: int) -> TrajectoryContract:
    def predicate(records: list) -> Any:
        if len(records) > limit:
            return "trajectory has %d steps, limit is %d" % (len(records), limit)
        return True

    return TrajectoryContract(name="max_steps(%d)" % limit, predicate=predicate)


def no_repeated_tool(max_consecutive: int = 1) -> TrajectoryContract:
    if max_consecutive < 1:
        raise ValueError("max_consecutive must be >= 1")

    def predicate(records: list) -> Any:
        run = 0
        previous = None
        for record in records:
            tool = _field(record, "tool")
            run = run + 1 if tool == previous else 1
            previous = tool
            if run > max_consecutive:
                return "tool %r ran %d times in a row, limit is %d" % (
                    tool,
                    run,
                    max_consecutive,
                )
        return True

    return TrajectoryContract(
        name="no_repeated_tool(%d)" % max_consecutive, predicate=predicate
    )


def tool_before(first: str, second: str) -> TrajectoryContract:
    """``second`` may only run after ``first`` has run at least once."""

    def predicate(records: list) -> Any:
        seen_first = False
        for record in records:
            tool = _field(record, "tool")
            if tool == first:
                seen_first = True
            elif tool == second and not seen_first:
                return "tool %r ran before %r" % (second, first)
        return True

    return TrajectoryContract(
        name="tool_before(%s,%s)" % (first, second), predicate=predicate
    )


def never_tool_after(tool: str, after: str) -> TrajectoryContract:
    def predicate(records: list) -> Any:
        seen_after = False
        for record in records:
            current = _field(record, "tool")
            if current == after:
                seen_after = True
            elif current == tool and seen_after:
                return "tool %r ran after %r" % (tool, after)
        return True

    return TrajectoryContract(
        name="never_tool_after(%s,%s)" % (tool, after), predicate=predicate
    )


def tool_at_most(tool: str, limit: int) -> TrajectoryContract:
    def predicate(records: list) -> Any:
        count = sum(1 for r in records if _field(r, "tool") == tool)
        if count > limit:
            return "tool %r ran %d times, limit is %d" % (tool, count, limit)
        return True

    return TrajectoryContract(
        name="tool_at_most(%s,%d)" % (tool, limit), predicate=predicate
    )


def monotonic(key: str, increasing: bool = True) -> TrajectoryContract:
    def predicate(records: list) -> Any:
        values = []
        for record in records:
            state = _field(record, "state_after") or {}
            if key in state:
                values.append(state[key])
        for earlier, later in zip(values, values[1:]):
            if increasing and later < earlier:
                return "%s decreased from %r to %r" % (key, earlier, later)
            if not increasing and later > earlier:
                return "%s increased from %r to %r" % (key, earlier, later)
        return True

    direction = "increasing" if increasing else "decreasing"
    return TrajectoryContract(
        name="monotonic_%s(%s)" % (direction, key), predicate=predicate
    )


def final_state_has(key: str) -> TrajectoryContract:
    """Only meaningful on a finished trajectory. The runner checks
    trajectory contracts after every step, so use this one when grading a
    completed trace, or accept that it fails until the key appears."""

    def predicate(records: list) -> Any:
        if not records:
            return "no steps yet, %s is missing" % key
        state = _field(records[-1], "state_after") or {}
        if key not in state:
            return "final state is missing %s" % key
        return True

    return TrajectoryContract(name="final_state_has(%s)" % key, predicate=predicate)


def total_tokens_at_most(limit: int) -> TrajectoryContract:
    def predicate(records: list) -> Any:
        total = sum(_field(r, "tokens", 0) or 0 for r in records)
        if total > limit:
            return "trajectory used %d tokens, limit is %d" % (total, limit)
        return True

    return TrajectoryContract(
        name="total_tokens_at_most(%d)" % limit, predicate=predicate
    )
