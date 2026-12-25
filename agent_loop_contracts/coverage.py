"""Contract coverage reporting for runs and eval suites.

A contract that never fires is not evidence of safety. It may be guarding
a path the suite never reaches, it may be a tautology, or the run may
never have checked it at all. This module grades recorded traces against
a contract set and reports, per contract, which of those happened:

- ``violated``: checked, and failed at least once. The contract fired.
- ``exercised``: checked, never failed, but a one-step perturbation of
  a checked input makes it fail. The suite reached states where the
  contract could bite, and it held.
- ``vacuous``: checked, never failed, and no one-step perturbation of
  any checked input makes it fail. Either the predicate cannot fail
  (a tautology), or the suite never came near the states it guards:
  a ship-before-pay rule in a suite where nothing ever ships, a step
  limit of 50 on three step runs, a receipt rule keyed on a flag the
  state never carries.
- ``passed``: checked and never failed, but sensitivity is unknown
  because probing was disabled or the probe budget ran out first.
- ``never_checked``: the predicate was never invoked, for example a
  postcondition in runs where every step was denied by the budget
  governor before grading, or any contract over zero traces.

Perturbation probing is the vacuity test. For a step contract, each
checked state is varied one key at a time: a key removed, a boolean
flipped, a number pushed negative, to zero, or very large, a string
emptied, a container emptied or grown, an unexpected key added. For a
trajectory contract, each checked prefix is varied one record at a
time: a record dropped, duplicated, renamed to another tool the run
used, charged a huge token count, or given a perturbed state. If any
variant fails, the contract is sensitive to inputs near the ones the
suite actually produced.

Read the result honestly. Probing shows a contract can fail near the
checked inputs; it does not prove a guarded rule engaged. A receipt
rule guarded by a ``charged`` flag that is present but always false
will probe as exercised, because flipping the flag is a one-key
perturbation, even though no run ever charged anything. A guard key
that is absent from every checked state cannot be flipped, so that
case does report vacuous. Coverage here is a floor for suite quality,
not a proof of it: vacuous and never_checked contracts are findings,
exercised is not a guarantee.

Grading mirrors the runner and never re-runs a step function, so
coverage over recorded traces is deterministic and repeats no side
effects. Preconditions and invariants are graded on the initial state
and on the state before each step, postconditions and invariants on
each graded transition, and trajectory contracts on the accepted
prefix plus the candidate step, exactly as the runner graded them.
Denied and errored steps were never graded past their preconditions,
so their postconditions and trajectory contracts do not count as
checked. Checkpoint re-verification after a rollback is not counted.
Trajectory predicates receive record objects rebuilt from the trace.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import Contract, TrajectoryContract
from .runtime import StepRecord

STATUSES = ("violated", "exercised", "passed", "vacuous", "never_checked")

_SENTINEL = "__coverage_probe__"
_GRADED_STATUSES = ("accepted", "repaired", "violated")
_KNOWN_STATUSES = _GRADED_STATUSES + ("denied", "error")


@dataclass
class ContractCoverage:
    """Coverage counts for one contract over a set of traces."""

    name: str
    phase: str
    severity: str = "error"
    checks: int = 0
    passes: int = 0
    failures: int = 0
    traces: int = 0
    first_failure: Optional[dict] = None
    probes: int = 0
    probe_failures: int = 0
    probe_state: str = "complete"  # complete, disabled, or exhausted

    @property
    def status(self) -> str:
        if self.checks == 0:
            return "never_checked"
        if self.failures:
            return "violated"
        if self.probe_failures:
            return "exercised"
        if self.probe_state == "complete":
            return "vacuous"
        return "passed"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "phase": self.phase,
            "severity": self.severity,
            "status": self.status,
            "checks": self.checks,
            "passes": self.passes,
            "failures": self.failures,
            "traces": self.traces,
            "first_failure": copy.deepcopy(self.first_failure),
            "probes": self.probes,
            "probe_failures": self.probe_failures,
            "probe_state": self.probe_state,
        }


@dataclass
class CoverageReport:
    """Per-contract coverage over a set of traces."""

    entries: list = field(default_factory=list)
    traces: int = 0
    records: int = 0

    def names(self, status: str) -> list:
        return [e.name for e in self.entries if e.status == status]

    @property
    def violated(self) -> list:
        return self.names("violated")

    @property
    def exercised(self) -> list:
        return self.names("exercised")

    @property
    def passed(self) -> list:
        return self.names("passed")

    @property
    def vacuous(self) -> list:
        return self.names("vacuous")

    @property
    def never_checked(self) -> list:
        return self.names("never_checked")

    @property
    def checked(self) -> int:
        return sum(1 for e in self.entries if e.checks)

    @property
    def coverage_rate(self) -> float:
        """Fraction of contracts that fired or probed as sensitive."""
        if not self.entries:
            return 1.0
        covered = sum(
            1 for e in self.entries if e.status in ("violated", "exercised")
        )
        return covered / len(self.entries)

    @property
    def checked_rate(self) -> float:
        if not self.entries:
            return 1.0
        return self.checked / len(self.entries)

    def to_dict(self) -> dict:
        return {
            "traces": self.traces,
            "records": self.records,
            "contracts": len(self.entries),
            "checked": self.checked,
            "checked_rate": round(self.checked_rate, 6),
            "coverage_rate": round(self.coverage_rate, 6),
            "violated": self.violated,
            "exercised": self.exercised,
            "passed": self.passed,
            "vacuous": self.vacuous,
            "never_checked": self.never_checked,
            "entries": [e.to_dict() for e in self.entries],
        }

    def summary(self) -> str:
        covered = len(self.violated) + len(self.exercised)
        lines = [
            "contract coverage: %d of %d contracts exercised or violated "
            "(%.0f%%), %d of %d checked, across %d trace(s), %d record(s)"
            % (
                covered,
                len(self.entries),
                100.0 * self.coverage_rate,
                self.checked,
                len(self.entries),
                self.traces,
                self.records,
            )
        ]
        for entry in self.entries:
            line = "  %-13s %s [%s] checks=%d failures=%d probes=%d" % (
                entry.status,
                entry.name,
                entry.phase,
                entry.checks,
                entry.failures,
                entry.probes,
            )
            if entry.first_failure is not None:
                line += " first failure trace %d step %s" % (
                    entry.first_failure["trace"],
                    entry.first_failure["step_index"],
                )
            elif entry.status == "vacuous":
                line += " (no probe failed)"
            elif entry.status == "passed":
                line += " (probing %s)" % entry.probe_state
            lines.append(line)
        return "\n".join(lines)


@dataclass
class SuiteCoverageReport:
    """Which contracts an eval suite targets, and which it never does."""

    cases: int = 0
    empty_cases: int = 0
    targeted: list = field(default_factory=list)
    untargeted: list = field(default_factory=list)
    unknown: list = field(default_factory=list)

    @property
    def coverage_rate(self) -> float:
        total = len(self.targeted) + len(self.untargeted)
        if not total:
            return 1.0
        return len(self.targeted) / total

    def to_dict(self) -> dict:
        return {
            "cases": self.cases,
            "empty_cases": self.empty_cases,
            "targeted": list(self.targeted),
            "untargeted": list(self.untargeted),
            "unknown": list(self.unknown),
            "coverage_rate": round(self.coverage_rate, 6),
        }

    def summary(self) -> str:
        total = len(self.targeted) + len(self.untargeted)
        lines = [
            "suite coverage: %d of %d contracts targeted by %d case(s) "
            "(%.0f%%)" % (len(self.targeted), total, self.cases,
                           100.0 * self.coverage_rate)
        ]
        if self.untargeted:
            lines.append("  untargeted: %s" % ", ".join(self.untargeted))
        if self.unknown:
            lines.append(
                "  unknown (in cases, not in contract set): %s"
                % ", ".join(self.unknown)
            )
        if self.empty_cases:
            lines.append(
                "  %d case(s) target no contract" % self.empty_cases
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Perturbation variants. One change at a time, deterministic order.
# ---------------------------------------------------------------------------


def _alternatives(value: Any) -> list:
    if isinstance(value, bool):
        candidates = [not value]
    elif isinstance(value, (int, float)):
        candidates = [-1, 0, value + 1, 10 ** 9]
    elif isinstance(value, str):
        candidates = ["", _SENTINEL, value + _SENTINEL]
    elif isinstance(value, list):
        candidates = [[], value + [_SENTINEL] * 10]
    elif isinstance(value, dict):
        candidates = [{}, dict(value, **{_SENTINEL: True})]
    elif value is None:
        candidates = [True, 0, ""]
    else:
        candidates = [None]
    return [c for c in candidates if c != value]


def _state_variants(state: dict) -> list:
    variants = []
    for key in sorted(state, key=str):
        removed = {k: copy.deepcopy(v) for k, v in state.items() if k != key}
        variants.append(removed)
        for alternative in _alternatives(state[key]):
            changed = copy.deepcopy(state)
            changed[key] = copy.deepcopy(alternative)
            variants.append(changed)
    grown = copy.deepcopy(state)
    grown[_SENTINEL] = True
    variants.append(grown)
    return variants


def _record_variants(records: list) -> list:
    """One-record perturbations of a trajectory prefix."""
    variants = []
    tools = []
    for record in records:
        if record.tool not in tools:
            tools.append(record.tool)
    for index, record in enumerate(records):
        variants.append(records[:index] + records[index + 1:])
        duplicated = list(records)
        duplicated.insert(index, copy.deepcopy(record))
        variants.append(duplicated)
        for tool in tools + [_SENTINEL]:
            if tool == record.tool:
                continue
            renamed = copy.deepcopy(records)
            renamed[index].tool = tool
            variants.append(renamed)
        for field_name, big in (("tokens", 10 ** 9), ("cost_usd", 10 ** 9)):
            if getattr(record, field_name) != big:
                charged = copy.deepcopy(records)
                setattr(charged[index], field_name, big)
                variants.append(charged)
    for index, record in enumerate(records):
        for state in _state_variants(record.state_after or {}):
            perturbed = copy.deepcopy(records)
            perturbed[index].state_after = state
            variants.append(perturbed)
    return variants


# ---------------------------------------------------------------------------
# Grading.
# ---------------------------------------------------------------------------


class _Tracker:
    """Accumulates counts and probes for one contract."""

    def __init__(self, contract: Any, phase: str, probe: bool, max_probes: int):
        self.contract = contract
        self.entry = ContractCoverage(
            name=contract.name,
            phase=phase,
            severity=contract.severity,
            probe_state="complete" if probe else "disabled",
        )
        self.probe = probe
        self.max_probes = max_probes
        self.trace_ids = set()
        self.probed_inputs = set()

    @property
    def sensitive(self) -> bool:
        return self.entry.probe_failures > 0

    def record(self, violation, trace_index: int, step_index) -> None:
        entry = self.entry
        entry.checks += 1
        self.trace_ids.add(trace_index)
        if violation is None:
            entry.passes += 1
        else:
            entry.failures += 1
            if entry.first_failure is None:
                entry.first_failure = {
                    "trace": trace_index,
                    "step_index": step_index,
                }

    def probe_variants(self, variants: list, check_variant) -> None:
        """Probe variants until one fails, the list ends, or budget ends."""
        entry = self.entry
        if not self.probe or self.sensitive or entry.failures:
            return
        for variant in variants:
            if entry.probes >= self.max_probes:
                entry.probe_state = "exhausted"
                return
            entry.probes += 1
            if check_variant(variant) is not None:
                entry.probe_failures += 1
                return


def _as_trace_list(traces: Any) -> list:
    if hasattr(traces, "trace") and callable(traces.trace):
        return [traces.trace()]
    if isinstance(traces, dict):
        return [traces]
    result = []
    for trace in traces:
        if hasattr(trace, "trace") and callable(trace.trace):
            result.append(trace.trace())
        elif isinstance(trace, dict):
            result.append(trace)
        else:
            raise TypeError("traces must be RunResult objects or trace dicts")
    return result


def contract_coverage(
    contracts: Iterable[Contract],
    traces: Any,
    trajectory_contracts: Iterable[TrajectoryContract] = (),
    *,
    probe: bool = True,
    max_probes_per_contract: int = 500,
) -> CoverageReport:
    """Report which contracts a set of traces exercised.

    ``contracts`` and ``trajectory_contracts`` are the contract set to
    grade against. ``traces`` is one RunResult or trace dict, or an
    iterable of them. Duplicate name and phase pairs raise, because a
    report keyed by name cannot tell them apart. Probing can be turned
    off with ``probe=False``; passing contracts then report ``passed``
    instead of ``exercised`` or ``vacuous``.
    """
    if max_probes_per_contract < 0:
        raise ValueError("max_probes_per_contract must be >= 0")
    step_contracts = list(contracts)
    trajectory = list(trajectory_contracts)
    for contract in step_contracts:
        if not isinstance(contract, Contract):
            raise TypeError("contracts must be Contract instances")
    for contract in trajectory:
        if not isinstance(contract, TrajectoryContract):
            raise TypeError(
                "trajectory_contracts must be TrajectoryContract instances"
            )
    seen = set()
    for contract in step_contracts:
        key = (contract.name, contract.phase)
        if key in seen:
            raise ValueError("duplicate contract %r in phase %r" % key)
        seen.add(key)
    for contract in trajectory:
        key = (contract.name, "trajectory")
        if key in seen:
            raise ValueError("duplicate trajectory contract %r" % contract.name)
        seen.add(key)

    step_trackers = [
        _Tracker(c, c.phase, probe, max_probes_per_contract)
        for c in step_contracts
    ]
    trajectory_trackers = [
        _Tracker(c, "trajectory", probe, max_probes_per_contract)
        for c in trajectory
    ]
    by_phase = {
        phase: [t for t in step_trackers if t.contract.phase == phase]
        for phase in ("pre", "post", "invariant")
    }

    trace_list = _as_trace_list(traces)
    report = CoverageReport(traces=len(trace_list))

    def grade_state(trackers, state, before, trace_index, step_index):
        for tracker in trackers:
            contract = tracker.contract
            violation = contract.check(
                copy.deepcopy(state),
                before=copy.deepcopy(before) if before is not None else None,
                step_index=step_index,
            )
            tracker.record(violation, trace_index, step_index)
            if violation is not None:
                continue
            signature = repr((state, before if contract.phase == "post" else None))
            if signature in tracker.probed_inputs:
                continue
            tracker.probed_inputs.add(signature)
            if contract.phase == "post":
                variants = [
                    (before, variant) for variant in _state_variants(state)
                ] + [
                    (variant, state)
                    for variant in _state_variants(before or {})
                ]
                tracker.probe_variants(
                    variants,
                    lambda pair: contract.check(
                        copy.deepcopy(pair[1]), before=copy.deepcopy(pair[0])
                    ),
                )
            else:
                tracker.probe_variants(
                    _state_variants(state),
                    lambda variant: contract.check(copy.deepcopy(variant)),
                )

    def grade_trajectory(trackers, records, trace_index, step_index):
        for tracker in trackers:
            contract = tracker.contract
            violation = contract.check(
                copy.deepcopy(records), step_index=step_index
            )
            tracker.record(violation, trace_index, step_index)
            if violation is not None:
                continue
            signature = repr(
                [
                    (r.tool, r.state_after, r.tokens, r.cost_usd)
                    for r in records
                ]
            )
            if signature in tracker.probed_inputs:
                continue
            tracker.probed_inputs.add(signature)
            tracker.probe_variants(
                _record_variants(records),
                lambda variant: contract.check(copy.deepcopy(variant)),
            )

    for trace_index, trace in enumerate(trace_list):
        records = trace.get("records", [])
        report.records += len(records)
        initial = trace.get("initial_state")
        if isinstance(initial, dict):
            grade_state(
                by_phase["pre"] + by_phase["invariant"],
                initial,
                None,
                trace_index,
                None,
            )
        accepted = []
        for raw in records:
            status = raw.get("status", "accepted")
            if status not in _KNOWN_STATUSES:
                raise ValueError("unknown record status %r" % (status,))
            before = raw.get("state_before") or {}
            after = raw.get("state_after") or {}
            step_index = raw.get("index")
            if status == "repaired":
                grade_state(
                    by_phase["pre"] + by_phase["invariant"],
                    after,
                    None,
                    trace_index,
                    step_index,
                )
                grade_state(
                    by_phase["post"], after, before, trace_index, step_index
                )
                accepted.append(StepRecord.from_dict(raw))
                continue
            grade_state(
                by_phase["pre"] + by_phase["invariant"],
                before,
                None,
                trace_index,
                step_index,
            )
            if status not in _GRADED_STATUSES:
                continue
            grade_state(
                by_phase["post"] + by_phase["invariant"],
                after,
                before,
                trace_index,
                step_index,
            )
            candidate = StepRecord.from_dict(raw)
            grade_trajectory(
                trajectory_trackers,
                accepted + [candidate],
                trace_index,
                step_index,
            )
            if status == "accepted":
                accepted.append(candidate)

    for tracker in step_trackers + trajectory_trackers:
        tracker.entry.traces = len(tracker.trace_ids)
        report.entries.append(tracker.entry)
    return report


def suite_coverage(
    suite: Any,
    contracts: Iterable[Contract],
    trajectory_contracts: Iterable[TrajectoryContract] = (),
) -> SuiteCoverageReport:
    """Report which contracts an eval suite targets.

    ``suite`` is a suite dict from ``compile_suite`` or ``load_suite``,
    or an iterable of EvalCase objects or case dicts. A contract is
    targeted when at least one case names it in ``violated_contracts``.
    Names in cases that match no supplied contract are reported as
    unknown: the suite was compiled against a contract that has since
    been renamed or removed, and those cases test nothing.
    """
    if isinstance(suite, dict):
        cases = suite.get("cases", [])
    else:
        cases = list(suite)
    names = []
    for contract in list(contracts) + list(trajectory_contracts):
        if contract.name not in names:
            names.append(contract.name)
    targeted_names = set()
    empty = 0
    for case in cases:
        violated = (
            case.get("violated_contracts", [])
            if isinstance(case, dict)
            else list(case.violated_contracts)
        )
        if not violated:
            empty += 1
        targeted_names.update(violated)
    return SuiteCoverageReport(
        cases=len(cases),
        empty_cases=empty,
        targeted=[name for name in names if name in targeted_names],
        untargeted=[name for name in names if name not in targeted_names],
        unknown=sorted(targeted_names - set(names)),
    )
