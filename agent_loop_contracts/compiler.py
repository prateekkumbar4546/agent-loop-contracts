"""Eval compiler: turn a failure trace into regression eval cases.

When a contracted run fails, the trace already contains everything an
eval case needs: the state before the bad step, the tool that ran, and
the contract that was violated. The compiler extracts that into a case
a fixed agent must pass. The assertion is the contract itself, so the
eval cannot drift away from the runtime rule that caught the failure.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .contracts import Contract, Violation, check_contracts, errors
from .runtime import RunResult, StepOutcome


@dataclass
class EvalCase:
    name: str
    initial_state: dict
    state_before: dict
    step_index: int
    tool: str
    args: dict = field(default_factory=dict)
    violated_contracts: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    source_status: str = "violation"
    expected: str = "must_not_violate"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "initial_state": copy.deepcopy(self.initial_state),
            "state_before": copy.deepcopy(self.state_before),
            "step_index": self.step_index,
            "tool": self.tool,
            "args": copy.deepcopy(self.args),
            "violated_contracts": list(self.violated_contracts),
            "messages": list(self.messages),
            "source_status": self.source_status,
            "expected": self.expected,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EvalCase":
        return cls(
            name=data["name"],
            initial_state=data.get("initial_state") or {},
            state_before=data.get("state_before") or {},
            step_index=data.get("step_index", 0),
            tool=data.get("tool", "step"),
            args=data.get("args") or {},
            violated_contracts=list(data.get("violated_contracts", [])),
            messages=list(data.get("messages", [])),
            source_status=data.get("source_status", "violation"),
            expected=data.get("expected", "must_not_violate"),
        )


@dataclass
class EvalResult:
    case: str
    passed: bool
    violations: list = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "case": self.case,
            "passed": self.passed,
            "violations": [v.to_dict() for v in self.violations],
            "detail": self.detail,
        }


def _as_trace(trace: Any) -> dict:
    if isinstance(trace, RunResult):
        return trace.trace()
    if isinstance(trace, dict):
        return trace
    raise TypeError("trace must be a RunResult or a trace dict")


def compile_trace(trace: Any, name_prefix: str = "regression") -> list:
    """Compile every error violation in a trace into an EvalCase.

    One case is emitted per violated step, grouping the contracts that
    failed at that step. Clean traces compile to an empty list.
    """
    data = _as_trace(trace)
    records = {r["index"]: r for r in data.get("records", [])}
    by_step: dict = {}
    for raw in data.get("violations", []):
        violation = Violation.from_dict(raw)
        if violation.severity != "error" or violation.step_index is None:
            continue
        by_step.setdefault(violation.step_index, []).append(violation)

    cases = []
    for step_index in sorted(by_step):
        violations = by_step[step_index]
        record = records.get(step_index, {})
        contracts = sorted({v.contract for v in violations})
        cases.append(
            EvalCase(
                name="%s-step-%d-%s"
                % (name_prefix, step_index, "-".join(contracts)),
                initial_state=copy.deepcopy(data.get("initial_state") or {}),
                state_before=copy.deepcopy(
                    record.get("state_before") or data.get("initial_state") or {}
                ),
                step_index=step_index,
                tool=record.get("tool", "step"),
                args=copy.deepcopy(record.get("args") or {}),
                violated_contracts=contracts,
                messages=[v.message for v in violations],
                source_status=data.get("status", "violation"),
            )
        )
    return cases


def compile_suite(trace: Any, name: str = "compiled-regressions") -> dict:
    cases = compile_trace(trace)
    return {
        "name": name,
        "version": 1,
        "cases": [case.to_dict() for case in cases],
    }


def save_suite(suite: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(suite, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_suite(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        suite = json.load(handle)
    if not isinstance(suite, dict) or "cases" not in suite:
        raise ValueError("not a compiled eval suite: %s" % path)
    return suite


def run_eval_case(
    case: EvalCase,
    step_fn: Callable[[dict, int], StepOutcome],
    contracts: list,
) -> EvalResult:
    """Replay one case against a candidate step function.

    The candidate receives the state before the original failure. The
    case passes when none of the originally violated contracts fail
    again. Contracts not named in the case are ignored, so a case tests
    exactly the failure it was compiled from.
    """
    relevant = [c for c in contracts if c.name in set(case.violated_contracts)]
    if case.violated_contracts and not relevant:
        return EvalResult(
            case=case.name,
            passed=False,
            detail="no supplied contract matches %r" % (case.violated_contracts,),
        )
    before = copy.deepcopy(case.state_before)
    try:
        outcome = step_fn(copy.deepcopy(before), case.step_index)
    except Exception as exc:
        return EvalResult(
            case=case.name,
            passed=False,
            detail="candidate raised %s: %s" % (type(exc).__name__, exc),
        )
    if not isinstance(outcome, StepOutcome):
        return EvalResult(
            case=case.name,
            passed=False,
            detail="candidate must return StepOutcome",
        )
    violations = errors(
        check_contracts(
            relevant,
            ("post", "invariant"),
            outcome.state,
            before=before,
            step_index=case.step_index,
            tool=outcome.tool,
        )
    )
    return EvalResult(
        case=case.name,
        passed=not violations,
        violations=violations,
        detail="clean" if not violations else "violated again",
    )


def run_suite(suite: Any, step_fn, contracts: list) -> dict:
    """Run every case in a suite dict, or a list of EvalCase objects."""
    if isinstance(suite, dict):
        cases = [EvalCase.from_dict(c) for c in suite.get("cases", [])]
        name = suite.get("name", "suite")
    else:
        cases = list(suite)
        name = "suite"
    results = [run_eval_case(case, step_fn, contracts) for case in cases]
    passed = sum(1 for r in results if r.passed)
    return {
        "name": name,
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": (passed / len(results)) if results else 1.0,
        "results": [r.to_dict() for r in results],
    }
