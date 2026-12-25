"""Contract gap fuzzing: hunt for bad states your contracts let through.

Coverage reporting asks whether a contract can fail near the inputs a
suite produced. Fuzzing asks the harder question: is there an input
that should never be accepted, and that every contract accepts anyway?

You supply the missing half of that question, an oracle. ``forbidden``
is a predicate over a state (or over a record list, for trajectories)
that returns True for inputs that must never stand: shipped but not
paid, refunded but not charged, a discount over 100 percent, the same
charge twice. The fuzzer mutates seed states and seed trajectories,
grades every candidate against your contracts, and reports each
candidate the oracle condemns but the contracts wave through. That is
a contract gap, with a concrete reproducer attached.

Two phases, both deterministic for a given ``seed``:

1. Systematic. Every single mutation of every seed: a key removed, a
   boolean flipped, a number pushed to a boundary (zero, negative,
   one past, very large), a string emptied or padded, a container
   emptied or grown, a value replaced by None or by another type, an
   unexpected key added. For trajectories: a record dropped,
   duplicated, swapped with its neighbour, renamed to another tool,
   its arguments or resulting state mutated, its token count blown up.
2. Random. Seeded multi-mutations, one to three mutations chained,
   until the candidate budget runs out. This reaches gaps that need
   two changes at once, which single mutations cannot.

Each gap found is shrunk before it is reported: keys (or records)
are removed and values simplified for as long as the smaller input is
still forbidden and still passes every contract. The reported
reproducer is 1-minimal for key or record removal, a local minimum
rather than a proof that nothing smaller exists.

Grading mirrors the runner and never re-runs a step function, so
fuzzing is deterministic and repeats no side effects. Step contracts
are graded the way a proposed step would be: preconditions and
invariants on the candidate state, postconditions on the transition
from the seed state to the candidate. A gap means no error-severity
violation; warn-severity contracts are recorded by the runner but do
not block, so they do not close a gap either.

Read the result honestly. The oracle is yours, so the fuzzer finds
gaps in the rules you wrote relative to the bad states you named. It
cannot name a bad state you did not think of, and finding no gap in
a bounded run is evidence, not proof. An oracle that raises on a
candidate counts as an oracle error, never as a gap: a broken oracle
must not manufacture findings.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

from .contracts import (
    Contract,
    TrajectoryContract,
    check_contracts,
    check_trajectory,
    errors,
    invariant,
    non_negative,
    tool_at_most,
    tool_before,
    value_in_range,
)

_SENTINEL = "__fuzz_probe__"
_SIMPLE_VALUES = (0, 1, True, False, "", None)


def _canonical(value: Any):
    """Hashable frozen form for deduplication, types kept distinct."""
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (repr(k), _canonical(v))
                for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))
            ),
        )
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canonical(v) for v in value))
    try:
        hash(value)
    except TypeError:
        return (type(value).__name__, repr(value))
    return (type(value).__name__, value)


def _value_mutations(value: Any) -> list:
    """Boundary variants of one value, as (label, new value) pairs."""
    variants = [("set to None", None)]
    if isinstance(value, bool):
        variants.append(("flip boolean", not value))
        variants.append(("boolean as int", int(value)))
    elif isinstance(value, (int, float)):
        for label, candidate in (
            ("set to zero", 0),
            ("set to -1", -1),
            ("negate", -value),
            ("one less", value - 1),
            ("one more", value + 1),
            ("times ten", value * 10),
            ("very large", 10 ** 9),
            ("very negative", -(10 ** 9)),
            ("as string", str(value)),
            ("as boolean", bool(value)),
        ):
            variants.append((label, candidate))
    elif isinstance(value, str):
        variants.extend([
            ("empty string", ""),
            ("padded string", value + " "),
            ("upper case", value.upper()),
            ("sentinel string", _SENTINEL),
            ("string as int", 0),
        ])
    elif isinstance(value, (list, tuple)):
        variants.extend([
            ("empty list", []),
            ("list plus sentinel", list(value) + [_SENTINEL]),
            ("list duplicated", list(value) + list(value)),
        ])
    elif isinstance(value, dict):
        variants.extend([
            ("empty dict", {}),
            ("dict plus sentinel", dict(value, **{_SENTINEL: True})),
        ])
    elif value is not None:
        variants.append(("set to sentinel", _SENTINEL))
    seen = set()
    unique = []
    for label, candidate in variants:
        key = _canonical(candidate)
        if key == _canonical(value) or key in seen:
            continue
        seen.add(key)
        unique.append((label, candidate))
    return unique


def mutate_state(state: dict) -> list:
    """Every single mutation of ``state``, as (label, mutated) pairs.

    The input is not modified, results exclude the state itself, and
    duplicates are removed. Order is stable: per key in sorted order,
    key removal first, then value variants, then the added-key probe.
    """
    if not isinstance(state, dict):
        raise TypeError("state must be a dict")
    results = []
    seen = {_canonical(state)}
    for key in sorted(state, key=repr):
        removed = {k: v for k, v in state.items() if k != key}
        candidates = [("remove %r" % (key,), removed)]
        for label, candidate in _value_mutations(state[key]):
            mutated = dict(state)
            mutated[key] = copy.deepcopy(candidate)
            candidates.append(("%r: %s" % (key, label), mutated))
        for label, mutated in candidates:
            marker = _canonical(mutated)
            if marker in seen:
                continue
            seen.add(marker)
            results.append((label, mutated))
    if _SENTINEL not in state:
        grown = dict(state)
        grown[_SENTINEL] = True
        if _canonical(grown) not in seen:
            results.append(("add unexpected key", grown))
    return results


def _random_state_mutation(state: dict, rng: random.Random) -> tuple:
    """One random mutation, chosen directly without enumerating all."""
    keys = sorted(state, key=repr)
    choices = keys + ([_SENTINEL] if _SENTINEL not in state else [])
    if not choices:
        return "add unexpected key", {_SENTINEL: True}
    key = choices[rng.randrange(len(choices))]
    if key == _SENTINEL and key not in state:
        mutated = dict(state)
        mutated[_SENTINEL] = True
        return "add unexpected key", mutated
    if rng.random() < 0.2:
        return "remove %r" % (key,), {
            k: v for k, v in state.items() if k != key
        }
    variants = _value_mutations(state[key])
    if not variants:
        return "remove %r" % (key,), {
            k: v for k, v in state.items() if k != key
        }
    label, candidate = variants[rng.randrange(len(variants))]
    mutated = dict(state)
    mutated[key] = copy.deepcopy(candidate)
    return "%r: %s" % (key, label), mutated


def _random_record_mutation(records: list, rng: random.Random) -> tuple:
    """One random record-list mutation, chosen directly."""
    base = [_normalise_record(r, i) for i, r in enumerate(records)]
    if not base:
        return "add sentinel record", [_normalise_record(
            {"tool": _SENTINEL}, 0)]
    i = rng.randrange(len(base))
    record = base[i]
    tools = sorted({r["tool"] for r in base if isinstance(r["tool"], str)})
    ops = ["drop", "duplicate", "rename", "tokens"]
    if len(base) > 1:
        ops.append("swap")
    for field_name in ("args", "state_after"):
        if isinstance(record.get(field_name), dict) and record[field_name]:
            ops.append(field_name)
    op = ops[rng.randrange(len(ops))]
    if op == "drop":
        return "drop record %d (%s)" % (i, record["tool"]), (
            base[:i] + base[i + 1:])
    if op == "duplicate":
        return "duplicate record %d (%s)" % (i, record["tool"]), (
            base[:i + 1] + [copy.deepcopy(record)] + base[i + 1:])
    if op == "swap":
        j = (i + 1) % len(base)
        swapped = list(base)
        swapped[i], swapped[j] = swapped[j], swapped[i]
        return "swap records %d and %d" % (i, j), swapped
    if op == "rename":
        options = [t for t in tools + [_SENTINEL] if t != record["tool"]]
        if not options:
            return "duplicate record %d (%s)" % (i, record["tool"]), (
                base[:i + 1] + [copy.deepcopy(record)] + base[i + 1:])
        tool = options[rng.randrange(len(options))]
        renamed = list(base)
        changed = dict(record)
        changed["tool"] = tool
        renamed[i] = changed
        return "record %d renamed to %r" % (i, tool), renamed
    if op == "tokens":
        tokens = rng.choice([0, 10 ** 9])
        changed_records = list(base)
        changed = dict(record)
        changed["tokens"] = tokens
        changed_records[i] = changed
        return "record %d tokens %d" % (i, tokens), changed_records
    label, mutated = _random_state_mutation(record[op], rng)
    changed_records = list(base)
    changed = dict(record)
    changed[op] = mutated
    changed_records[i] = changed
    return "record %d %s %s" % (i, op, label), changed_records


@dataclass
class FuzzFinding:
    """One contract gap: forbidden input, no error violation."""

    kind: str  # "state" or "trajectory"
    mutation: str
    state: Optional[dict] = None
    records: Optional[list] = None
    seed_index: int = 0
    shrunk: bool = False

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "mutation": self.mutation,
            "state": copy.deepcopy(self.state),
            "records": copy.deepcopy(self.records),
            "seed_index": self.seed_index,
            "shrunk": self.shrunk,
        }


@dataclass
class FuzzReport:
    """Outcome of one fuzz run. ``ok`` means no gap was found."""

    kind: str
    candidates: int = 0
    systematic_candidates: int = 0
    random_candidates: int = 0
    forbidden_seen: int = 0
    blocked: int = 0
    oracle_errors: int = 0
    findings: list = field(default_factory=list)
    budget_exhausted: bool = False
    space_exhausted: bool = False

    @property
    def ok(self) -> bool:
        return not self.findings

    @property
    def gaps(self) -> int:
        return len(self.findings)

    def summary(self) -> str:
        lines = [
            "fuzz (%s): %d candidates (%d systematic, %d random), "
            "%d forbidden, %d blocked by contracts, %d oracle errors"
            % (
                self.kind,
                self.candidates,
                self.systematic_candidates,
                self.random_candidates,
                self.forbidden_seen,
                self.blocked,
                self.oracle_errors,
            )
        ]
        if self.ok:
            lines.append(
                "no contract gap found in this run; that is evidence, "
                "not proof"
            )
        else:
            lines.append("%d contract gap(s) found:" % self.gaps)
            for finding in self.findings:
                target = (
                    finding.state
                    if finding.kind == "state"
                    else [r.get("tool") for r in finding.records or []]
                )
                lines.append(
                    "  gap via %s (seed %d%s): %r"
                    % (
                        finding.mutation,
                        finding.seed_index,
                        ", shrunk" if finding.shrunk else "",
                        target,
                    )
                )
        if self.budget_exhausted:
            lines.append("candidate budget exhausted before search finished")
        if self.space_exhausted:
            lines.append("candidate space exhausted before budget ran out")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "ok": self.ok,
            "candidates": self.candidates,
            "systematic_candidates": self.systematic_candidates,
            "random_candidates": self.random_candidates,
            "forbidden_seen": self.forbidden_seen,
            "blocked": self.blocked,
            "oracle_errors": self.oracle_errors,
            "budget_exhausted": self.budget_exhausted,
            "space_exhausted": self.space_exhausted,
            "findings": [f.to_dict() for f in self.findings],
        }


def _validate_budget(iterations: int, max_findings: int) -> None:
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if max_findings < 1:
        raise ValueError("max_findings must be >= 1")


def _oracle_says(forbidden: Callable, candidate: Any) -> Optional[bool]:
    """True, False, or None when the oracle raised."""
    try:
        return bool(forbidden(copy.deepcopy(candidate)))
    except Exception:
        return None


def _state_passes(contracts: list, seed: dict, candidate: dict) -> bool:
    violations = check_contracts(
        contracts, ("pre", "invariant"), candidate, before=seed
    )
    violations += check_contracts(
        contracts, ("post",), candidate, before=seed
    )
    return not errors(violations)


def _shrink_state(contracts, seed, candidate, forbidden, cache=None) -> tuple:
    """Greedy key removal and value simplification while still a gap."""
    current = copy.deepcopy(candidate)
    changed = False

    def still_gap(state: dict) -> bool:
        marker = _canonical(state)
        if cache is not None and marker in cache:
            return cache[marker]
        result = (
            _oracle_says(forbidden, state) is True
            and _state_passes(contracts, seed, copy.deepcopy(state))
        )
        if cache is not None:
            cache[marker] = result
        return result

    improved = True
    while improved:
        improved = False
        for key in sorted(current, key=repr):
            trial = {k: v for k, v in current.items() if k != key}
            if still_gap(trial):
                current, changed, improved = trial, True, True
                break
        if improved:
            continue
        for key in sorted(current, key=repr):
            # Only accept a strictly simpler value, by position in
            # _SIMPLE_VALUES, so simplification cannot oscillate
            # between equally simple values such as 1 and True.
            current_rank = next(
                (i for i, s in enumerate(_SIMPLE_VALUES)
                 if _canonical(current[key]) == _canonical(s)),
                len(_SIMPLE_VALUES),
            )
            for simple in _SIMPLE_VALUES[:current_rank]:
                trial = copy.deepcopy(current)
                trial[key] = simple
                if still_gap(trial):
                    current, changed, improved = trial, True, True
                    break
            if improved:
                break
    return current, changed


def fuzz_contracts(
    contracts: Iterable[Contract],
    seed_states: Sequence[dict],
    forbidden: Callable[[dict], bool],
    *,
    iterations: int = 2000,
    seed: int = 0,
    max_findings: int = 20,
    shrink: bool = True,
) -> FuzzReport:
    """Hunt states ``forbidden`` condemns but ``contracts`` accept.

    ``iterations`` caps the total candidates graded, systematic ones
    first. The same ``seed`` always produces the same report. Each
    distinct shrunk gap is reported once, up to ``max_findings``.
    """
    _validate_budget(iterations, max_findings)
    contract_list = list(contracts)
    seeds = [copy.deepcopy(s) for s in seed_states]
    if not seeds:
        raise ValueError("seed_states must not be empty")
    for state in seeds:
        if not isinstance(state, dict):
            raise TypeError("each seed state must be a dict")

    report = FuzzReport(kind="state")
    seen_candidates = set()
    seen_findings = set()
    shrink_cache: dict = {}

    def grade(seed_index: int, label: str, candidate: dict, phase: str) -> bool:
        """Grade one candidate. Returns False when the search should stop."""
        marker = (seed_index, _canonical(candidate))
        if marker in seen_candidates:
            return True
        if report.candidates >= iterations:
            report.budget_exhausted = True
            return False
        seen_candidates.add(marker)
        candidate = copy.deepcopy(candidate)
        report.candidates += 1
        if phase == "systematic":
            report.systematic_candidates += 1
        else:
            report.random_candidates += 1
        verdict = _oracle_says(forbidden, candidate)
        if verdict is None:
            report.oracle_errors += 1
            return True
        if not verdict:
            return True
        report.forbidden_seen += 1
        if not _state_passes(contract_list, seeds[seed_index], candidate):
            report.blocked += 1
            return True
        state, shrunk = candidate, False
        if shrink:
            state, shrunk = _shrink_state(
                contract_list, seeds[seed_index], candidate, forbidden,
                cache=shrink_cache,
            )
        finding_marker = _canonical(state)
        if finding_marker not in seen_findings:
            seen_findings.add(finding_marker)
            report.findings.append(
                FuzzFinding(
                    kind="state",
                    mutation=label,
                    state=copy.deepcopy(state),
                    seed_index=seed_index,
                    shrunk=shrunk,
                )
            )
        return len(report.findings) < max_findings

    for index, state in enumerate(seeds):
        if not grade(index, "seed state itself", state, "systematic"):
            return report
        for label, mutated in mutate_state(state):
            if not grade(index, label, mutated, "systematic"):
                return report

    rng = random.Random(seed)
    attempts = 0
    # Random multi-mutations can repeat candidates; cap attempts so a
    # tiny state space cannot spin forever chasing the budget.
    while report.candidates < iterations and attempts < iterations * 5:
        attempts += 1
        index = rng.randrange(len(seeds))
        candidate = copy.deepcopy(seeds[index])
        labels = []
        for _ in range(rng.randint(1, 3)):
            label, candidate = _random_state_mutation(candidate, rng)
            labels.append(label)
        if not grade(index, " + ".join(labels), candidate, "random"):
            return report
    if report.candidates >= iterations:
        report.budget_exhausted = True
    elif attempts >= iterations * 5:
        report.space_exhausted = True
    return report


def _normalise_record(record: Any, index: int) -> dict:
    if isinstance(record, dict):
        data = dict(record)
        for name in ("args", "state_before", "state_after"):
            if isinstance(data.get(name), dict):
                data[name] = dict(data[name])
    else:
        data = {
            "tool": getattr(record, "tool", "step"),
            "args": copy.deepcopy(getattr(record, "args", {}) or {}),
            "state_before": copy.deepcopy(
                getattr(record, "state_before", {}) or {}
            ),
            "state_after": copy.deepcopy(
                getattr(record, "state_after", {}) or {}
            ),
            "tokens": getattr(record, "tokens", 0),
            "cost_usd": getattr(record, "cost_usd", 0.0),
            "status": getattr(record, "status", "accepted"),
        }
    data.setdefault("tool", "step")
    data.setdefault("args", {})
    data.setdefault("state_before", {})
    data.setdefault("state_after", {})
    data.setdefault("tokens", 0)
    data.setdefault("cost_usd", 0.0)
    data.setdefault("status", "accepted")
    data["index"] = index
    return data


def mutate_records(records: Sequence[dict]) -> list:
    """Every single mutation of a record list, (label, records) pairs."""
    base = [_normalise_record(r, i) for i, r in enumerate(records)]
    tools = sorted({r["tool"] for r in base if isinstance(r["tool"], str)})
    results = []
    seen = {_canonical(base)}

    def offer(label: str, mutated: list) -> None:
        normalised = [_normalise_record(r, i) for i, r in enumerate(mutated)]
        marker = _canonical(normalised)
        if marker in seen:
            return
        seen.add(marker)
        results.append((label, normalised))

    for i, record in enumerate(base):
        offer("drop record %d (%s)" % (i, record["tool"]),
              base[:i] + base[i + 1:])
        offer("duplicate record %d (%s)" % (i, record["tool"]),
              base[:i + 1] + [copy.deepcopy(record)] + base[i + 1:])
        if i + 1 < len(base):
            swapped = list(base)
            swapped[i], swapped[i + 1] = swapped[i + 1], swapped[i]
            offer("swap records %d and %d" % (i, i + 1), swapped)
        for tool in tools + [_SENTINEL]:
            if tool == record["tool"]:
                continue
            renamed = list(base)
            renamed[i] = dict(record, tool=tool)
            offer("record %d renamed to %r" % (i, tool), renamed)
        for field_name in ("args", "state_after"):
            value = record.get(field_name)
            if not isinstance(value, dict):
                continue
            for label, mutated in mutate_state(value):
                changed = list(base)
                changed[i] = dict(record, **{field_name: mutated})
                offer("record %d %s %s" % (i, field_name, label), changed)
        for label, tokens in (("tokens zero", 0), ("tokens huge", 10 ** 9)):
            if record.get("tokens") == tokens:
                continue
            changed = list(base)
            changed[i] = dict(record, tokens=tokens)
            offer("record %d %s" % (i, label), changed)
    return results


def _trajectory_passes(contracts: list, records: list) -> bool:
    return not errors(check_trajectory(contracts, records))


def _shrink_records(contracts, candidate, forbidden, cache=None) -> tuple:
    current = copy.deepcopy(candidate)
    changed = False

    def still_gap(records: list) -> bool:
        normalised = [_normalise_record(r, i) for i, r in enumerate(records)]
        marker = _canonical(normalised)
        if cache is not None and marker in cache:
            return cache[marker]
        result = (
            _oracle_says(forbidden, normalised) is True
            and _trajectory_passes(contracts, copy.deepcopy(normalised))
        )
        if cache is not None:
            cache[marker] = result
        return result

    improved = True
    while improved and len(current) > 1:
        improved = False
        for i in range(len(current)):
            trial = current[:i] + current[i + 1:]
            if still_gap(trial):
                current, changed, improved = trial, True, True
                break
    current = [_normalise_record(r, i) for i, r in enumerate(current)]
    return current, changed


def fuzz_trajectory(
    trajectory_contracts: Iterable[TrajectoryContract],
    seed_records: Sequence[Any],
    forbidden: Callable[[list], bool],
    *,
    iterations: int = 2000,
    seed: int = 0,
    max_findings: int = 20,
    shrink: bool = True,
) -> FuzzReport:
    """Hunt record lists ``forbidden`` condemns but contracts accept.

    Seed records may be StepRecord objects or dicts with tool, args,
    state_after, and tokens. The oracle receives normalised dicts.
    Mutations drop, duplicate, swap, and rename records, and mutate
    argument and state values, so a repeated charge or a ship moved
    before its payment is reachable in one systematic step.
    """
    _validate_budget(iterations, max_findings)
    contract_list = list(trajectory_contracts)
    base = [_normalise_record(r, i) for i, r in enumerate(seed_records)]
    if not base:
        raise ValueError("seed_records must not be empty")

    report = FuzzReport(kind="trajectory")
    seen_candidates = set()
    seen_findings = set()
    shrink_cache: dict = {}

    def grade(label: str, candidate: list, phase: str) -> bool:
        marker = _canonical(candidate)
        if marker in seen_candidates:
            return True
        if report.candidates >= iterations:
            report.budget_exhausted = True
            return False
        seen_candidates.add(marker)
        candidate = copy.deepcopy(candidate)
        report.candidates += 1
        if phase == "systematic":
            report.systematic_candidates += 1
        else:
            report.random_candidates += 1
        verdict = _oracle_says(forbidden, candidate)
        if verdict is None:
            report.oracle_errors += 1
            return True
        if not verdict:
            return True
        report.forbidden_seen += 1
        if not _trajectory_passes(contract_list, candidate):
            report.blocked += 1
            return True
        records, shrunk = candidate, False
        if shrink:
            records, shrunk = _shrink_records(
                contract_list, candidate, forbidden, cache=shrink_cache
            )
        finding_marker = _canonical(records)
        if finding_marker not in seen_findings:
            seen_findings.add(finding_marker)
            report.findings.append(
                FuzzFinding(
                    kind="trajectory",
                    mutation=label,
                    records=copy.deepcopy(records),
                    seed_index=0,
                    shrunk=shrunk,
                )
            )
        return len(report.findings) < max_findings

    if not grade("seed trajectory itself", base, "systematic"):
        return report
    for label, mutated in mutate_records(base):
        if not grade(label, mutated, "systematic"):
            return report

    rng = random.Random(seed)
    attempts = 0
    while report.candidates < iterations and attempts < iterations * 5:
        attempts += 1
        candidate = copy.deepcopy(base)
        labels = []
        for _ in range(rng.randint(1, 3)):
            label, candidate = _random_record_mutation(candidate, rng)
            labels.append(label)
        if not grade(" + ".join(labels), candidate, "random"):
            return report
    if report.candidates >= iterations:
        report.budget_exhausted = True
    elif attempts >= iterations * 5:
        report.space_exhausted = True
    return report


# ---------------------------------------------------------------------------
# Seeded evaluation: planted gaps the fuzzer should find, and clean
# contract sets where it should find none. Synthetic by construction.
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def seeded_fuzz_cases() -> list:
    """Labelled cases: kind, name, planted gap or clean, and a runner."""
    cases = []

    def state_case(name, planted, contracts, seeds, forbidden):
        cases.append({
            "name": name,
            "kind": "state",
            "planted_gap": planted,
            "run": lambda: fuzz_contracts(
                contracts, seeds, forbidden, iterations=150, seed=7
            ),
        })

    def trajectory_case(name, planted, contracts, records, forbidden):
        cases.append({
            "name": name,
            "kind": "trajectory",
            "planted_gap": planted,
            "run": lambda: fuzz_trajectory(
                contracts, records, forbidden, iterations=150, seed=7
            ),
        })

    # Planted gaps: the contract set never states the oracle rule.
    state_case(
        "refund without charge", True,
        [non_negative("balance")],
        [{"balance": 50, "charged": True, "refunded": True}],
        lambda s: bool(s.get("refunded")) and not s.get("charged"),
    )
    state_case(
        "ship without payment", True,
        [non_negative("balance")],
        [{"balance": 50, "paid": True, "shipped": True}],
        lambda s: bool(s.get("shipped")) and not s.get("paid"),
    )
    state_case(
        "discount over 100 percent", True,
        [non_negative("balance")],
        [{"balance": 50, "discount_pct": 10}],
        lambda s: _is_number(s.get("discount_pct"))
        and s["discount_pct"] > 100,
    )
    state_case(
        "delete without approval", True,
        [non_negative("balance")],
        [{"balance": 50, "approved": True, "deleted": True}],
        lambda s: bool(s.get("deleted")) and not s.get("approved"),
    )
    state_case(
        "total disagrees with quantity times price", True,
        [value_in_range("quantity", 0, 10)],
        [{"quantity": 2, "price": 10, "total": 20}],
        lambda s: all(_is_number(s.get(k)) for k in ("quantity", "price", "total"))
        and s["total"] != s["quantity"] * s["price"],
    )
    trajectory_case(
        "two refunds, no cap stated", True,
        [tool_before("pay", "ship")],
        [{"tool": "pay"}, {"tool": "refund", "args": {"amount": 50}}],
        lambda rs: sum(1 for r in rs if r["tool"] == "refund") >= 2,
    )
    trajectory_case(
        "same charge key twice, no exactly-once rule", True,
        [tool_before("pay", "ship")],
        [{"tool": "charge", "args": {"amount": 50, "idempotency_key": "k1"}}],
        lambda rs: sum(
            1 for r in rs
            if r["tool"] == "charge"
            and (r.get("args") or {}).get("idempotency_key") == "k1"
        ) >= 2,
    )

    # Clean sets: the contracts state exactly the oracle rule.
    state_case(
        "negative balance guarded", False,
        [non_negative("balance")],
        [{"balance": 50, "paid": True}],
        lambda s: _is_number(s.get("balance")) and s["balance"] < 0,
    )
    state_case(
        "ship without payment guarded", False,
        [invariant(
            "paid_before_ship",
            lambda s: not s.get("shipped") or bool(s.get("paid"))
            or "shipped before payment",
        )],
        [{"paid": True, "shipped": True, "balance": 50}],
        lambda s: bool(s.get("shipped")) and not s.get("paid"),
    )
    state_case(
        "discount range guarded", False,
        [value_in_range("discount_pct", 0, 100)],
        [{"discount_pct": 10, "balance": 50}],
        lambda s: _is_number(s.get("discount_pct"))
        and not 0 <= s["discount_pct"] <= 100,
    )
    state_case(
        "delete approval guarded", False,
        [invariant(
            "approved_before_delete",
            lambda s: not s.get("deleted") or bool(s.get("approved"))
            or "deleted without approval",
        )],
        [{"approved": True, "deleted": True, "balance": 50}],
        lambda s: bool(s.get("deleted")) and not s.get("approved"),
    )
    trajectory_case(
        "refund cap guarded", False,
        [tool_at_most("refund", 1)],
        [{"tool": "pay"}, {"tool": "refund", "args": {"amount": 50}}],
        lambda rs: sum(1 for r in rs if r["tool"] == "refund") >= 2,
    )
    trajectory_case(
        "pay before ship guarded", False,
        [tool_before("pay", "ship")],
        [{"tool": "pay"}, {"tool": "ship"}],
        lambda rs: any(
            r["tool"] == "ship"
            and not any(p["tool"] == "pay" for p in rs[:i])
            for i, r in enumerate(rs)
        ),
    )
    return cases


def evaluate_fuzzer(cases: Optional[Sequence[dict]] = None) -> dict:
    """Run the seeded cases and report detection and false positives.

    A planted case counts as detected when at least one gap is found.
    A clean case counts as a false positive when any gap is reported,
    which would mean a reported reproducer passed contracts that state
    the oracle rule. Failures are counted, never dropped.
    """
    selected = list(cases) if cases is not None else seeded_fuzz_cases()
    details = []
    planted_total = planted_detected = 0
    clean_total = clean_false_positives = 0
    for case in selected:
        report = case["run"]()
        found = report.gaps > 0
        if case["planted_gap"]:
            planted_total += 1
            planted_detected += 1 if found else 0
        else:
            clean_total += 1
            clean_false_positives += 1 if found else 0
        details.append({
            "name": case["name"],
            "kind": case["kind"],
            "planted_gap": case["planted_gap"],
            "gap_found": found,
            "candidates": report.candidates,
            "forbidden_seen": report.forbidden_seen,
            "blocked": report.blocked,
        })
    return {
        "planted_total": planted_total,
        "planted_detected": planted_detected,
        "clean_total": clean_total,
        "clean_false_positives": clean_false_positives,
        "details": details,
    }
