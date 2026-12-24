"""Contract-graded loop runner with verified rollback and repair.

The runner owns the state. A step function proposes the next state; the
runner decides whether that state is allowed to stand:

1. Preconditions and invariants are checked on the current state.
2. The step function runs on a copy, so it cannot mutate owned state.
3. The budget governor approves or denies the step spend before charging.
4. Postconditions, invariants, and trajectory contracts grade the result.
5. A passing step becomes the new checkpoint. A failing step is rolled
   back to the last verified checkpoint, and the restored state is
   re-checked before the result is reported. An optional repair callback
   may propose a fixed state, which is accepted only if it passes.

Rollback restores local state only. It cannot undo an external side
effect such as a sent email or a charged card. Irreversible tools need
an approval contract that runs before the call, not rollback after it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .budget import BudgetGovernor, BudgetLimits
from .contracts import (
    Contract,
    TrajectoryContract,
    Violation,
    check_contracts,
    check_trajectory,
    errors,
)

ON_VIOLATION_MODES = ("rollback_stop", "repair_or_rollback", "stop", "continue")


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return repr(value)


@dataclass
class StepOutcome:
    """What a step function returns: the proposed next state and its cost."""

    state: dict
    tool: str = "step"
    args: dict = field(default_factory=dict)
    tokens: int = 0
    cost_usd: float = 0.0
    done: bool = False
    output: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, dict):
            raise TypeError("StepOutcome.state must be a dict")
        if self.tokens < 0 or self.cost_usd < 0:
            raise ValueError("tokens and cost_usd must be >= 0")


@dataclass
class StepRecord:
    index: int
    tool: str
    args: dict
    state_before: dict
    state_after: dict
    tokens: int = 0
    cost_usd: float = 0.0
    status: str = "accepted"  # accepted, violated, denied, error, repaired
    violations: list = field(default_factory=list)
    budget_level: str = "allow"

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "tool": self.tool,
            "args": _jsonable(self.args),
            "state_before": _jsonable(self.state_before),
            "state_after": _jsonable(self.state_after),
            "tokens": self.tokens,
            "cost_usd": self.cost_usd,
            "status": self.status,
            "violations": [v.to_dict() for v in self.violations],
            "budget_level": self.budget_level,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "StepRecord":
        return cls(
            index=data["index"],
            tool=data.get("tool", "step"),
            args=data.get("args") or {},
            state_before=data.get("state_before") or {},
            state_after=data.get("state_after") or {},
            tokens=data.get("tokens", 0),
            cost_usd=data.get("cost_usd", 0.0),
            status=data.get("status", "accepted"),
            violations=[Violation.from_dict(v) for v in data.get("violations", [])],
            budget_level=data.get("budget_level", "allow"),
        )


@dataclass
class RunResult:
    status: str  # completed, violation, budget_denied, max_steps, step_error
    initial_state: dict
    final_state: dict
    records: list = field(default_factory=list)
    violations: list = field(default_factory=list)
    rollbacks: int = 0
    rollback_verified: bool = False
    repairs_attempted: int = 0
    repairs_succeeded: int = 0
    checkpoints: int = 0
    budget_usage: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    @property
    def accepted_steps(self) -> int:
        return sum(1 for r in self.records if r.status in ("accepted", "repaired"))

    def trace(self) -> dict:
        """JSON serialisable trace, suitable for the eval compiler."""
        return {
            "version": 1,
            "status": self.status,
            "initial_state": _jsonable(self.initial_state),
            "final_state": _jsonable(self.final_state),
            "records": [r.to_dict() for r in self.records],
            "violations": [v.to_dict() for v in self.violations],
            "rollbacks": self.rollbacks,
            "rollback_verified": self.rollback_verified,
            "repairs_attempted": self.repairs_attempted,
            "repairs_succeeded": self.repairs_succeeded,
            "checkpoints": self.checkpoints,
            "budget_usage": _jsonable(self.budget_usage),
        }

    def summary(self) -> str:
        lines = [
            "status: %s" % self.status,
            "accepted steps: %d of %d recorded" % (self.accepted_steps, len(self.records)),
            "violations: %d" % len(self.violations),
            "rollbacks: %d (verified: %s)" % (self.rollbacks, self.rollback_verified),
            "repairs: %d succeeded of %d attempted"
            % (self.repairs_succeeded, self.repairs_attempted),
            "budget: %s" % self.budget_usage,
            "final state: %s" % self.final_state,
        ]
        for violation in self.violations:
            lines.append(
                "  violation step %s [%s] %s: %s"
                % (
                    violation.step_index,
                    violation.phase,
                    violation.contract,
                    violation.message,
                )
            )
        return "\n".join(lines)


@dataclass
class LoopConfig:
    max_steps: int = 50
    contracts: list = field(default_factory=list)
    trajectory_contracts: list = field(default_factory=list)
    budget: Optional[BudgetLimits] = None
    on_violation: str = "rollback_stop"
    repair: Optional[Callable[[dict, list], Optional[dict]]] = None
    max_repairs: int = 3

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        if self.on_violation not in ON_VIOLATION_MODES:
            raise ValueError(
                "on_violation must be one of %r" % (ON_VIOLATION_MODES,)
            )
        if self.max_repairs < 0:
            raise ValueError("max_repairs must be >= 0")
        for contract in self.contracts:
            if not isinstance(contract, Contract):
                raise TypeError("contracts must be Contract instances")
        for contract in self.trajectory_contracts:
            if not isinstance(contract, TrajectoryContract):
                raise TypeError(
                    "trajectory_contracts must be TrajectoryContract instances"
                )


class LoopRunner:
    def __init__(self, config: Optional[LoopConfig] = None) -> None:
        self.config = config or LoopConfig()

    def _grade_state(self, state: dict, phases, before=None, step_index=None, tool=None):
        return check_contracts(
            self.config.contracts,
            phases,
            state,
            before=before,
            step_index=step_index,
            tool=tool,
        )

    def _verify_checkpoint(self, state: dict) -> bool:
        return not errors(self._grade_state(state, ("pre", "invariant")))

    def run(
        self,
        step_fn: Callable[[dict, int], StepOutcome],
        initial_state: dict,
    ) -> RunResult:
        config = self.config
        governor = BudgetGovernor(config.budget)
        initial = copy.deepcopy(initial_state)
        state = copy.deepcopy(initial_state)
        checkpoint = copy.deepcopy(initial_state)
        result = RunResult(
            status="max_steps", initial_state=initial, final_state=copy.deepcopy(state)
        )
        # The initial state is checkpoint zero only if it verifies.
        if self._verify_checkpoint(state):
            result.checkpoints = 1

        step_index = 0
        attempts = 0
        attempt_cap = config.max_steps + config.max_repairs + 5

        while step_index < config.max_steps and attempts < attempt_cap:
            attempts += 1

            # 1. Grade the state we are about to act from.
            pre_violations = self._grade_state(
                state, ("pre", "invariant"), step_index=step_index
            )
            result.violations.extend(pre_violations)
            if errors(pre_violations):
                handled = self._handle_violation(
                    result, governor, checkpoint, errors(pre_violations), step_index
                )
                if handled is None:
                    result.status = "violation"
                    state = copy.deepcopy(checkpoint)
                    break
                state, checkpoint = handled
                continue

            # 2. Run the step on a copy.
            before = copy.deepcopy(state)
            try:
                outcome = step_fn(copy.deepcopy(state), step_index)
            except Exception as exc:
                violation = Violation(
                    contract="step_execution",
                    phase="step",
                    message="step raised %s: %s" % (type(exc).__name__, exc),
                    step_index=step_index,
                )
                result.violations.append(violation)
                result.records.append(
                    StepRecord(
                        index=step_index,
                        tool="step",
                        args={},
                        state_before=before,
                        state_after=copy.deepcopy(before),
                        status="error",
                        violations=[violation],
                    )
                )
                state = copy.deepcopy(checkpoint)
                result.rollbacks += 1
                result.rollback_verified = self._verify_checkpoint(state)
                result.status = "step_error"
                break
            if not isinstance(outcome, StepOutcome):
                raise TypeError(
                    "step_fn must return StepOutcome, got %s" % type(outcome).__name__
                )

            # 3. Budget gate, before charging.
            decision = governor.check(
                tokens=outcome.tokens, cost_usd=outcome.cost_usd, tool=outcome.tool
            )
            if decision.level == "deny":
                governor.denied += 1
                violation = Violation(
                    contract="budget_governor",
                    phase="budget",
                    message=decision.reason,
                    step_index=step_index,
                    tool=outcome.tool,
                )
                result.violations.append(violation)
                result.records.append(
                    StepRecord(
                        index=step_index,
                        tool=outcome.tool,
                        args=copy.deepcopy(outcome.args),
                        state_before=before,
                        state_after=copy.deepcopy(before),
                        tokens=outcome.tokens,
                        cost_usd=outcome.cost_usd,
                        status="denied",
                        violations=[violation],
                        budget_level="deny",
                    )
                )
                state = copy.deepcopy(checkpoint)
                result.rollbacks += 1
                result.rollback_verified = self._verify_checkpoint(state)
                result.status = "budget_denied"
                break
            governor.charge(
                tokens=outcome.tokens, cost_usd=outcome.cost_usd, tool=outcome.tool
            )

            # 4. Grade the proposed transition.
            candidate = StepRecord(
                index=step_index,
                tool=outcome.tool,
                args=copy.deepcopy(outcome.args),
                state_before=before,
                state_after=copy.deepcopy(outcome.state),
                tokens=outcome.tokens,
                cost_usd=outcome.cost_usd,
                budget_level=decision.level,
            )
            violations = self._grade_state(
                outcome.state,
                ("post", "invariant"),
                before=before,
                step_index=step_index,
                tool=outcome.tool,
            )
            accepted_records = [
                r for r in result.records if r.status in ("accepted", "repaired")
            ]
            violations += check_trajectory(
                config.trajectory_contracts,
                accepted_records + [candidate],
                step_index=step_index,
            )
            candidate.violations = violations
            result.violations.extend(violations)

            if errors(violations):
                candidate.status = "violated"
                result.records.append(candidate)
                if config.on_violation == "continue":
                    # Caller explicitly opted out of protection. State stands.
                    state = copy.deepcopy(outcome.state)
                    step_index += 1
                    if outcome.done:
                        result.status = "completed"
                        break
                    continue
                handled = self._handle_violation(
                    result, governor, checkpoint, errors(violations), step_index
                )
                if handled is None:
                    result.status = "violation"
                    state = copy.deepcopy(checkpoint)
                    break
                state, checkpoint = handled
                step_index += 1
                if outcome.done:
                    result.status = "completed"
                    break
                continue

            # 5. Accept and checkpoint.
            candidate.status = "accepted"
            result.records.append(candidate)
            state = copy.deepcopy(outcome.state)
            checkpoint = copy.deepcopy(outcome.state)
            result.checkpoints += 1
            step_index += 1
            if outcome.done:
                result.status = "completed"
                break
        else:
            if step_index >= config.max_steps and result.status == "max_steps":
                result.status = "max_steps"

        result.final_state = copy.deepcopy(state)
        result.budget_usage = governor.usage()
        return result

    def _handle_violation(self, result, governor, checkpoint, violations, step_index):
        """Try repair, else roll back. Return (state, checkpoint) to continue
        from, or None when the run must stop at the checkpoint."""
        config = self.config
        if (
            config.on_violation == "repair_or_rollback"
            and config.repair is not None
            and result.repairs_attempted < config.max_repairs
        ):
            result.repairs_attempted += 1
            try:
                repaired = config.repair(copy.deepcopy(checkpoint), list(violations))
            except Exception:
                repaired = None
            if isinstance(repaired, dict) and self._verify_checkpoint(repaired):
                # A repair must also satisfy postconditions relative to the
                # checkpoint it replaces, so it cannot smuggle in a change
                # a normal step would be graded down for.
                post_errors = errors(
                    self._grade_state(
                        repaired, ("post",), before=checkpoint, step_index=step_index
                    )
                )
                if not post_errors:
                    result.repairs_succeeded += 1
                    result.records.append(
                        StepRecord(
                            index=step_index,
                            tool="repair",
                            args={},
                            state_before=copy.deepcopy(checkpoint),
                            state_after=copy.deepcopy(repaired),
                            status="repaired",
                        )
                    )
                    result.checkpoints += 1
                    return copy.deepcopy(repaired), copy.deepcopy(repaired)
        if config.on_violation == "stop":
            return None
        result.rollbacks += 1
        result.rollback_verified = self._verify_checkpoint(checkpoint)
        return None


def run_loop(step_fn, initial_state, config: Optional[LoopConfig] = None) -> RunResult:
    """Convenience wrapper around LoopRunner."""
    return LoopRunner(config).run(step_fn, initial_state)
