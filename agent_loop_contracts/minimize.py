"""Counterexample minimisation for failing traces.

A long failing trace is hard to debug and makes a bloated regression
eval. This module shrinks one to a small reproducer that still breaks
the same contract, in two passes:

1. Step removal. A delta debugging style chunk removal, followed by
   greedy single step removal to a fixpoint, drops every step the
   failure does not need. Order of the surviving steps is preserved.
2. State shrinking. Keys are removed from the violating step state,
   and values are simplified (numbers towards zero, strings to empty,
   containers to empty), whenever the failure still reproduces.

The result is verified 1-minimal with respect to step removal and
state key removal: removing any single surviving step, or any single
surviving key of the violating step, makes the failure stop
reproducing. That is a local minimum, not a proof that no smaller
reproducer exists anywhere. Value simplification is best effort and is
not part of the 1-minimal guarantee.

Reproduction means the same failure, not just the same contract name:
contract, phase, and message template must match an original
violation, with numbers in the message normalised so a shrunk value
still counts. Removing the balance key does not count as reproducing
a negative balance failure, because that is a different bug wearing
the same contract name.

Reproduction is graded from the recorded states, exactly as the runner
graded them: preconditions on the state before a step, postconditions
and invariants on the transition, and trajectory contracts over the
surviving records. No step function is re-run, so minimisation is
deterministic and cannot trigger side effects a second time. The
trade-off is that a shrunk state is a grading reproducer, not a claim
that the loop would reach that state from the initial state.

Only error severity violations are minimised. Warn severity findings
do not block a step, so they are not counterexamples.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import (
    Contract,
    TrajectoryContract,
    Violation,
    check_contracts,
    check_trajectory,
    errors,
)


@dataclass
class MinimizationResult:
    """A shrunk failing trace, with proof fields for the shrink."""

    contract_names: list
    original_steps: int
    records: list  # surviving record dicts, order preserved
    removed_step_indices: list
    evaluations: int
    reproduced: bool
    one_minimal: bool
    original_state_keys: int = 0
    minimized_state_keys: int = 0
    source_status: str = "violation"

    @property
    def minimized_steps(self) -> int:
        return len(self.records)

    @property
    def step_reduction(self) -> float:
        """Fraction of steps removed, 0.0 to 1.0."""
        if not self.original_steps:
            return 0.0
        return 1.0 - (len(self.records) / self.original_steps)

    @property
    def violating_record(self) -> Optional[dict]:
        return self.records[-1] if self.records else None

    def to_dict(self) -> dict:
        return {
            "contract_names": list(self.contract_names),
            "original_steps": self.original_steps,
            "minimized_steps": self.minimized_steps,
            "step_reduction": round(self.step_reduction, 6),
            "records": copy.deepcopy(self.records),
            "removed_step_indices": list(self.removed_step_indices),
            "evaluations": self.evaluations,
            "reproduced": self.reproduced,
            "one_minimal": self.one_minimal,
            "original_state_keys": self.original_state_keys,
            "minimized_state_keys": self.minimized_state_keys,
            "source_status": self.source_status,
        }

    def summary(self) -> str:
        return (
            "minimized %d steps to %d (%.0f%% removed), contracts %s, "
            "reproduced: %s, 1-minimal: %s, evaluations: %d"
            % (
                self.original_steps,
                self.minimized_steps,
                100.0 * self.step_reduction,
                ", ".join(self.contract_names),
                self.reproduced,
                self.one_minimal,
                self.evaluations,
            )
        )


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


def _signature(violation: Violation) -> tuple:
    """Failure identity: contract, phase, message with numbers masked."""
    return (
        violation.contract,
        violation.phase,
        _NUMBER.sub("<num>", violation.message),
    )


class _Reproducer:
    """Grades candidate record lists against the target failures."""

    def __init__(self, contracts, trajectory_contracts, signatures, budget):
        self.contracts = list(contracts)
        self.trajectory_contracts = list(trajectory_contracts)
        self.signatures = set(signatures)
        self.budget = budget
        self.evaluations = 0
        self.exhausted = False

    def __call__(self, records: list) -> bool:
        if self.evaluations >= self.budget:
            self.exhausted = True
            return False
        self.evaluations += 1
        if not records:
            return False
        for record in records:
            before = record.get("state_before") or {}
            after = record.get("state_after") or {}
            found = errors(
                check_contracts(self.contracts, ("pre",), before)
            ) + errors(
                check_contracts(
                    self.contracts, ("post", "invariant"), after, before=before
                )
            )
            if any(_signature(v) in self.signatures for v in found):
                return True
        if self.trajectory_contracts:
            found = errors(
                check_trajectory(self.trajectory_contracts, records)
            )
            if any(_signature(v) in self.signatures for v in found):
                return True
        return False


def _as_trace(trace: Any) -> dict:
    if hasattr(trace, "trace") and callable(trace.trace):
        return trace.trace()
    if isinstance(trace, dict):
        return trace
    raise TypeError("trace must be a RunResult or a trace dict")


def _target_names(data: dict, contract_name: Optional[str]) -> list:
    names = []
    for raw in data.get("violations", []):
        violation = Violation.from_dict(raw)
        if violation.severity != "error":
            continue
        if contract_name is not None and violation.contract != contract_name:
            continue
        if violation.contract not in names:
            names.append(violation.contract)
    return names


def _chunk_removal(records: list, reproduces: _Reproducer) -> list:
    """Delta debugging style chunk removal. Keeps order, drops chunks
    the failure does not need, doubling granularity when stuck."""
    records = list(records)
    granularity = 2
    while len(records) >= 2:
        chunk = max(1, len(records) // granularity)
        reduced = False
        start = 0
        while start < len(records):
            candidate = records[:start] + records[start + chunk:]
            if candidate and reproduces(candidate):
                records = candidate
                reduced = True
                granularity = max(2, granularity - 1)
                chunk = max(1, len(records) // granularity)
            else:
                start += chunk
        if not reduced:
            if granularity >= len(records):
                break
            granularity = min(len(records), granularity * 2)
    return records


def _single_removal(records: list, reproduces: _Reproducer) -> list:
    """Greedy single step removal to a fixpoint."""
    records = list(records)
    changed = True
    while changed and len(records) > 1:
        changed = False
        for index in range(len(records)):
            candidate = records[:index] + records[index + 1:]
            if reproduces(candidate):
                records = candidate
                changed = True
                break
    return records


def _simpler_values(value: Any) -> list:
    """Candidate simpler values, simplest first, excluding the value."""
    candidates = []
    if isinstance(value, bool):
        candidates = [False]
    elif isinstance(value, (int, float)):
        # Strictly smaller magnitude only, so shrinking cannot cycle
        # between values such as 1 and -1.
        half = value / 2 if isinstance(value, float) else int(value / 2)
        candidates = [0, half]
    elif isinstance(value, str):
        candidates = ["", value[: len(value) // 2]]
    elif isinstance(value, list):
        candidates = [[], value[: len(value) // 2]]
    elif isinstance(value, dict):
        candidates = [{}]
    out = []
    for candidate in candidates:
        if candidate != value and candidate not in out:
            out.append(candidate)
    return out


def _shrink_state(records: list, reproduces: _Reproducer) -> list:
    """Remove keys and simplify values in the last record state.

    The last surviving record is where the graded failure sits after
    step removal in the common case. When the failure is a trajectory
    rule, state shrinking simply finds nothing it can remove, because
    every candidate is re-graded before it is accepted.
    """
    records = copy.deepcopy(records)
    if not records:
        return records
    changed = True
    while changed:
        changed = False
        for field_name in ("state_before", "state_after"):
            state = records[-1].get(field_name) or {}
            for key in sorted(state, key=str):
                candidate = copy.deepcopy(records)
                del candidate[-1][field_name][key]
                if reproduces(candidate):
                    records = candidate
                    changed = True
                    break
            if changed:
                break
            for key in sorted(state, key=str):
                for simpler in _simpler_values(state[key]):
                    candidate = copy.deepcopy(records)
                    candidate[-1][field_name][key] = copy.deepcopy(simpler)
                    if reproduces(candidate):
                        records = candidate
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    return records


def _verify_one_minimal(records: list, reproduces: _Reproducer) -> bool:
    """Check that no single step or state key removal still reproduces."""
    for index in range(len(records)):
        if reproduces(records[:index] + records[index + 1:]):
            return False
    if records:
        for field_name in ("state_before", "state_after"):
            state = records[-1].get(field_name) or {}
            for key in list(state):
                candidate = copy.deepcopy(records)
                del candidate[-1][field_name][key]
                if reproduces(candidate):
                    return False
    return not reproduces.exhausted


def minimize_counterexample(
    trace: Any,
    contracts: Iterable[Contract],
    trajectory_contracts: Iterable[TrajectoryContract] = (),
    *,
    contract_name: Optional[str] = None,
    shrink_state: bool = True,
    max_evaluations: int = 10000,
) -> MinimizationResult:
    """Shrink a failing trace to a 1-minimal reproducer.

    ``contracts`` and ``trajectory_contracts`` are the contracts the
    trace was graded with. By default every error contract named in
    the trace is a target and reproducing any one of them counts.
    Pass ``contract_name`` to minimise for one contract only, which is
    the right choice when a trace broke several rules at once and you
    want one small case per rule.

    Raises ValueError when the trace has no error violation to
    minimise, or when the recorded states do not reproduce the named
    contract under the supplied contracts. The second case usually
    means the contracts passed here are not the ones that graded the
    trace, and failing loudly beats returning a fake reproducer.
    """
    if max_evaluations < 1:
        raise ValueError("max_evaluations must be >= 1")
    data = _as_trace(trace)
    records = copy.deepcopy(data.get("records", []))
    if not records:
        raise ValueError("trace has no records to minimise")
    targets = _target_names(data, contract_name)
    if not targets:
        if contract_name is not None:
            raise ValueError(
                "trace has no error violation for contract %r" % contract_name
            )
        raise ValueError("trace has no error violation to minimise")

    signatures = {
        _signature(Violation.from_dict(raw))
        for raw in data.get("violations", [])
        if Violation.from_dict(raw).contract in targets
        and Violation.from_dict(raw).severity == "error"
    }
    reproduces = _Reproducer(
        contracts, trajectory_contracts, signatures, max_evaluations
    )
    if not reproduces(records):
        raise ValueError(
            "recorded states do not reproduce %s under the supplied "
            "contracts" % ", ".join(targets)
        )

    original_indices = [r.get("index", i) for i, r in enumerate(records)]
    violating_step = None
    for raw in data.get("violations", []):
        violation = Violation.from_dict(raw)
        if violation.contract in targets and violation.step_index is not None:
            violating_step = violation.step_index
            break
    original_record = next(
        (r for r in records if r.get("index") == violating_step), records[-1]
    )
    original_keys = len(original_record.get("state_before") or {}) + len(
        original_record.get("state_after") or {}
    )

    minimized = _chunk_removal(records, reproduces)
    minimized = _single_removal(minimized, reproduces)
    if shrink_state:
        # State shrinking can make further steps removable, and step
        # removal can expose new state keys, so alternate to a fixpoint.
        while True:
            shrunk = _shrink_state(minimized, reproduces)
            reduced = _single_removal(shrunk, reproduces)
            if reduced == minimized:
                minimized = reduced
                break
            minimized = reduced

    # Every accepted shrink step was graded as reproducing, and the
    # original trace was verified above, so the result reproduces by
    # construction even when the evaluation budget ran out mid shrink.
    reproduced = True
    one_minimal = _verify_one_minimal(minimized, reproduces)
    # Records are dicts copied during shrinking, so match kept steps by
    # their original index instead of object identity.
    kept_indices = [r.get("index") for r in minimized]
    removed = [i for i in original_indices if i not in kept_indices]
    minimized_keys = 0
    if minimized:
        minimized_keys = len(minimized[-1].get("state_before") or {}) + len(
            minimized[-1].get("state_after") or {}
        )
    return MinimizationResult(
        contract_names=targets,
        original_steps=len(records),
        records=minimized,
        removed_step_indices=removed,
        evaluations=reproduces.evaluations,
        reproduced=reproduced,
        one_minimal=one_minimal,
        original_state_keys=original_keys,
        minimized_state_keys=minimized_keys,
        source_status=data.get("status", "violation"),
    )


def compile_minimized(result: MinimizationResult, name_prefix: str = "minimized"):
    """Compile a minimized counterexample into one regression eval case.

    The case starts from the minimized state before the violating
    step, so the eval a fixed step function must pass is as small as
    the reproducer. Returns an EvalCase from the compiler module.
    """
    from .compiler import EvalCase

    if not result.records:
        raise ValueError("minimized result has no records")
    record = result.records[-1]
    return EvalCase(
        name="%s-%s" % (name_prefix, "-".join(result.contract_names)),
        initial_state=copy.deepcopy(record.get("state_before") or {}),
        state_before=copy.deepcopy(record.get("state_before") or {}),
        step_index=record.get("index", 0),
        tool=record.get("tool", "step"),
        args=copy.deepcopy(record.get("args") or {}),
        violated_contracts=list(result.contract_names),
        messages=[
            v.get("message", "")
            for v in record.get("violations", [])
            if v.get("contract") in result.contract_names
        ],
        source_status=result.source_status,
    )


def evaluate_minimizer(cases: Iterable[dict]) -> dict:
    """Run the minimiser over labelled cases and report honest totals.

    Each case is a dict with ``trace`` and ``contracts`` keys, plus
    optional ``trajectory_contracts`` and ``contract_name``. A case
    that raises is counted as a failure with its error recorded, never
    silently dropped, so the totals cannot flatter the minimiser.
    """
    results = []
    failures = []
    for position, case in enumerate(cases):
        try:
            result = minimize_counterexample(
                case["trace"],
                case.get("contracts", []),
                case.get("trajectory_contracts", ()),
                contract_name=case.get("contract_name"),
            )
        except Exception as exc:
            failures.append(
                {"case": position, "error": "%s: %s" % (type(exc).__name__, exc)}
            )
            continue
        results.append(result)
    total_original = sum(r.original_steps for r in results)
    total_minimized = sum(r.minimized_steps for r in results)
    return {
        "cases": len(results) + len(failures),
        "minimized": len(results),
        "failed": len(failures),
        "failures": failures,
        "reproduced": sum(1 for r in results if r.reproduced),
        "one_minimal": sum(1 for r in results if r.one_minimal),
        "original_steps": total_original,
        "minimized_steps": total_minimized,
        "step_reduction": (
            round(1.0 - total_minimized / total_original, 6)
            if total_original
            else 0.0
        ),
        "evaluations": sum(r.evaluations for r in results),
    }
