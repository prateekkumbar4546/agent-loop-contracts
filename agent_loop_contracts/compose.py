"""Contract composition: alternatives, quorums, and guarded rules.

A plain contract list is a conjunction. Every contract in the list
must pass, and that is the only shape a list can express. Real
policies have other shapes:

- Alternatives. A refund is allowed with customer approval or with
  a manager override. Listing both rules as plain contracts demands
  both, which blocks the legitimate override path.
- Quorums. Two of three checks must pass before a payout: identity
  verified, account in good standing, no open dispute.
- Exclusion. Exactly one payment method may be charged, and no
  forbidden state may stand at all.
- Guarded rules. If the order shipped, it must have been paid. The
  requirement only bites when the guard holds, and writing that as
  one hand rolled predicate buries both halves in one lambda.

Composition factories build one contract out of others:

- ``all_of(*contracts)``: every child must pass. The same meaning
  as listing them separately, grouped under one name with one
  combined failure message.
- ``any_of(*contracts)``: at least one child must pass.
- ``none_of(*contracts)``: no child may pass. For forbidden
  states and forbidden tool patterns.
- ``at_least(k, *contracts)``: at least ``k`` children must pass.
- ``exactly_one(*contracts)``: exactly one child must pass.
- ``implies(guard, requirement)``: when the guard passes, the
  requirement must pass. When the guard fails, the composite
  passes vacuously, because the rule does not apply.

The factories dispatch on what they are given. Compose step
contracts and the result is a step contract in the same phase.
Compose trajectory contracts and the result is a trajectory
contract. Either way the composite drops into ``LoopConfig``,
coverage, fuzzing, and minimisation like any other contract, and
composites nest: ``any_of(all_of(a, b), c)`` is a contract.

Rules that keep composition honest:

- Step children must share one phase. An invariant and a
  postcondition grade different inputs, so composing them would
  silently grade one of them against the wrong thing. Mixed
  phases, and mixing step with trajectory contracts, raise at
  construction time instead of failing quietly at grade time.
- Every child is evaluated, with no short circuit, so a failure
  message names every child that failed and why. Write predicates
  as pure checks, as the rest of the library assumes.
- Child severity is ignored inside a composite. A warn child in
  an ``all_of`` still counts as a failure of the composite, and
  the composite severity decides whether the runner blocks. Set
  severity on the composite, not on the parts.
- A child predicate that raises counts as that child failing,
  the same fail closed rule as plain contracts. For the negative
  forms the stakes are higher: ``none_of``, ``exactly_one``, and
  an ``implies`` guard must prove something did not happen, and a
  crashed predicate proves nothing. Those composites fail when a
  relevant predicate raises instead of passing on unknown ground.
  In particular a broken guard never waives its requirement.

``explain`` grades once and returns the tree: which children
passed, which failed, and the message each failure carried, so a
rejected alternative path can be read instead of guessed at.

Honest limits. Composition expresses boolean structure, not
priority or fallback. ``any_of`` does not say which alternative
should be preferred, and it cannot run a repair when the first
alternative fails. A vacuous ``implies`` pass is a pass, so a
guard that never holds makes the composite as vacuous as any
other contract that never fires; contract coverage is the tool
that reports that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

from .contracts import Contract, TrajectoryContract, _interpret, invariant

KINDS = ("all_of", "any_of", "none_of", "at_least", "exactly_one", "implies")


@dataclass(frozen=True)
class _Result:
    contract: Any
    passed: bool
    message: Optional[str]
    raised: bool
    children: tuple = ()


def _leaf_result(contract: Any, call) -> _Result:
    default = contract.message or ("contract %r failed" % contract.name)
    try:
        outcome = call()
    except Exception as exc:  # fail closed, as plain contracts do
        return _Result(
            contract=contract,
            passed=False,
            message="predicate raised %s: %s" % (type(exc).__name__, exc),
            raised=True,
        )
    failure = _interpret(outcome, default)
    return _Result(
        contract=contract,
        passed=failure is None,
        message=failure,
        raised=False,
    )


def _failed_text(results) -> str:
    return "; ".join(
        "%s: %s" % (r.contract.name, r.message) for r in results if not r.passed
    )


def _combine(kind: str, k: Optional[int], results: list) -> Optional[str]:
    """Return None on pass, or the composite failure message."""
    passed = [r for r in results if r.passed]
    raised = [r for r in results if r.raised]

    if kind == "all_of":
        if len(passed) == len(results):
            return None
        return "%d of %d contracts failed: %s" % (
            len(results) - len(passed),
            len(results),
            _failed_text(results),
        )
    if kind == "any_of":
        if passed:
            return None
        return "none of %d alternatives passed: %s" % (
            len(results),
            _failed_text(results),
        )
    if kind == "none_of":
        if raised:
            return (
                "cannot prove no forbidden contract passed, "
                "a predicate raised: %s" % _failed_text(raised)
            )
        if passed:
            return "forbidden contract passed: %s" % ", ".join(
                r.contract.name for r in passed
            )
        return None
    if kind == "at_least":
        if len(passed) >= k:
            return None
        return "only %d of %d contracts passed, need at least %d; failed: %s" % (
            len(passed),
            len(results),
            k,
            _failed_text(results),
        )
    if kind == "exactly_one":
        if raised:
            return (
                "cannot prove exactly one contract passed, "
                "a predicate raised: %s" % _failed_text(raised)
            )
        if len(passed) == 1:
            return None
        if not passed:
            return "exactly one contract must pass, none did: %s" % _failed_text(
                results
            )
        return "exactly one contract must pass, %d did: %s" % (
            len(passed),
            ", ".join(r.contract.name for r in passed),
        )
    if kind == "implies":
        guard, requirement = results
        if guard.raised:
            return (
                "guard %s could not be graded (%s), "
                "requirement %s is not waived"
                % (guard.contract.name, guard.message, requirement.contract.name)
            )
        if not guard.passed:
            return None
        if requirement.passed:
            return None
        return "guard %s passed but requirement %s failed: %s" % (
            guard.contract.name,
            requirement.contract.name,
            requirement.message,
        )
    raise ValueError("unknown composition kind: %r" % (kind,))


def _eval_step(contract: Any, state: dict, before: Optional[dict]) -> _Result:
    if isinstance(contract, CompositeContract):
        results = [_eval_step(child, state, before) for child in contract.children]
        message = _combine(contract.kind, contract.k, results)
        return _Result(
            contract=contract,
            passed=message is None,
            message=message,
            raised=any(r.raised for r in results),
            children=tuple(results),
        )
    if contract.phase == "post":
        return _leaf_result(
            contract, lambda: contract.predicate(before if before is not None else {}, state)
        )
    return _leaf_result(contract, lambda: contract.predicate(state))


def _eval_trajectory(contract: Any, records: list) -> _Result:
    if isinstance(contract, CompositeTrajectoryContract):
        results = [_eval_trajectory(child, records) for child in contract.children]
        message = _combine(contract.kind, contract.k, results)
        return _Result(
            contract=contract,
            passed=message is None,
            message=message,
            raised=any(r.raised for r in results),
            children=tuple(results),
        )
    return _leaf_result(contract, lambda: contract.predicate(list(records)))


def _explain_tree(result: _Result) -> dict:
    contract = result.contract
    if isinstance(contract, (CompositeContract, CompositeTrajectoryContract)):
        kind = contract.kind
    elif isinstance(contract, Contract):
        kind = contract.phase
    else:
        kind = "trajectory"
    return {
        "name": contract.name,
        "kind": kind,
        "passed": result.passed,
        "message": result.message,
        "children": [_explain_tree(child) for child in result.children],
    }


def _validate_spec(kind: str, children: tuple, k: Optional[int]) -> None:
    if kind not in KINDS:
        raise ValueError("kind must be one of %r, got %r" % (KINDS, kind))
    if not children:
        raise ValueError("%s needs at least one contract" % kind)
    if kind == "implies" and len(children) != 2:
        raise ValueError("implies needs a guard and a requirement")
    if kind == "at_least":
        if not isinstance(k, int) or isinstance(k, bool):
            raise ValueError("k must be an int, got %r" % (k,))
        if not 1 <= k <= len(children):
            raise ValueError(
                "k must be between 1 and %d, got %d" % (len(children), k)
            )


@dataclass(frozen=True)
class CompositeContract(Contract):
    """A step contract composed from step contracts in one phase.

    Build these with the factories below rather than directly.
    The predicate is wired in ``__post_init__`` so the contract
    the runner grades and the tree ``explain`` grades are the
    same object and cannot drift apart.
    """

    kind: str = ""
    children: tuple = ()
    k: Optional[int] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_spec(self.kind, self.children, self.k)
        spec = self

        def predicate(*args: Any) -> Any:
            if spec.phase == "post":
                before, state = args
            else:
                before, state = None, args[0]
            message = _eval_step(spec, state, before).message
            return True if message is None else message

        object.__setattr__(self, "predicate", predicate)

    def explain(self, state: dict, before: Optional[dict] = None) -> dict:
        """Grade ``state`` and return the pass and fail tree."""
        return _explain_tree(_eval_step(self, state, before))


@dataclass(frozen=True)
class CompositeTrajectoryContract(TrajectoryContract):
    """A trajectory contract composed from trajectory contracts.

    Build these with the factories below rather than directly.
    """

    kind: str = ""
    children: tuple = ()
    k: Optional[int] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _validate_spec(self.kind, self.children, self.k)
        spec = self

        def predicate(records: list) -> Any:
            message = _eval_trajectory(spec, records).message
            return True if message is None else message

        object.__setattr__(self, "predicate", predicate)

    def explain(self, records: list) -> dict:
        """Grade ``records`` and return the pass and fail tree."""
        return _explain_tree(_eval_trajectory(self, records))


def _flatten(contracts: tuple) -> tuple:
    if len(contracts) == 1 and isinstance(contracts[0], (list, tuple)):
        return tuple(contracts[0])
    return contracts


def _build(kind: str, contracts: tuple, k, name, severity):
    children = _flatten(contracts)
    if name is not None and not name:
        raise ValueError("contract name must not be empty")
    for child in children:
        if not isinstance(child, (Contract, TrajectoryContract)):
            raise TypeError(
                "%s composes contracts, got %r" % (kind, child)
            )
    if not children:
        raise ValueError("%s needs at least one contract" % kind)
    _validate_spec(kind, children, k)
    if name is None:
        inner = ",".join(child.name for child in children)
        if kind == "at_least":
            name = "at_least(%d,%s)" % (k, inner)
        else:
            name = "%s(%s)" % (kind, inner)
    if all(isinstance(child, TrajectoryContract) for child in children):
        return CompositeTrajectoryContract(
            name=name,
            predicate=None,
            severity=severity,
            kind=kind,
            children=children,
            k=k,
        )
    if all(isinstance(child, Contract) for child in children):
        phases = {child.phase for child in children}
        if len(phases) != 1:
            raise ValueError(
                "%s children must share one phase, got %s; "
                "grade different phases as separate contracts"
                % (kind, ", ".join(sorted(phases)))
            )
        return CompositeContract(
            name=name,
            phase=children[0].phase,
            predicate=None,
            severity=severity,
            kind=kind,
            children=children,
            k=k,
        )
    raise TypeError(
        "%s cannot mix step contracts with trajectory contracts" % kind
    )


def all_of(*contracts: Any, name: Optional[str] = None, severity: str = "error"):
    """Every child must pass, grouped under one name and message."""
    return _build("all_of", contracts, None, name, severity)


def any_of(*contracts: Any, name: Optional[str] = None, severity: str = "error"):
    """At least one child must pass. For alternative legitimate paths."""
    return _build("any_of", contracts, None, name, severity)


def none_of(*contracts: Any, name: Optional[str] = None, severity: str = "error"):
    """No child may pass. For forbidden states and tool patterns.

    Fails if a child predicate raises, because a crashed check
    cannot prove the forbidden thing did not happen.
    """
    return _build("none_of", contracts, None, name, severity)


def at_least(
    k: int, *contracts: Any, name: Optional[str] = None, severity: str = "error"
):
    """At least ``k`` children must pass. For quorum style policies."""
    return _build("at_least", contracts, k, name, severity)


def exactly_one(
    *contracts: Any, name: Optional[str] = None, severity: str = "error"
):
    """Exactly one child must pass, no more and no fewer.

    Fails if a child predicate raises, because a crashed check
    cannot prove a second alternative did not also pass.
    """
    return _build("exactly_one", contracts, None, name, severity)


def implies(
    guard: Any,
    requirement: Any,
    name: Optional[str] = None,
    severity: str = "error",
):
    """When ``guard`` passes, ``requirement`` must pass.

    When the guard fails the composite passes vacuously, because
    the rule does not apply. When the guard predicate raises the
    composite fails: a broken guard never waives its requirement.
    """
    return _build("implies", (guard, requirement), None, name, severity)


# ---------------------------------------------------------------------------
# Seeded cases: composites that must fail, and near misses that pass.
# ---------------------------------------------------------------------------


def _flag(key: str):
    return invariant(key, lambda s: bool(s.get(key)) or "%s is not set" % key)


def seeded_composition_cases() -> list:
    """Labelled synthetic cases for ``evaluate_composition``.

    Planted cases are composites that must fail: no alternative
    path taken, a quorum one short, two payment methods charged,
    a forbidden state standing, a guard holding while its
    requirement fails, a guard whose predicate raises. Clean
    cases are the near misses a plain contract list would block
    or a naive composition would condemn: the second alternative
    taken, a quorum met exactly, a guard that does not hold.
    Synthetic by construction; they show the composition rules
    behave as stated, not how often real policies need them.
    """
    from .contracts import tool_before

    def broken_guard(state):
        raise RuntimeError("guard lookup failed")

    cases = [
        {
            "name": "no-approval-path-taken",
            "planted": True,
            "contract": any_of(_flag("approved"), _flag("override")),
            "state": {"approved": False, "override": False},
        },
        {
            "name": "all-of-one-fails",
            "planted": True,
            "contract": all_of(_flag("paid"), _flag("packed")),
            "state": {"paid": True, "packed": False},
        },
        {
            "name": "quorum-one-short",
            "planted": True,
            "contract": at_least(
                2, _flag("identity"), _flag("standing"), _flag("no_dispute")
            ),
            "state": {"identity": True, "standing": False, "no_dispute": False},
        },
        {
            "name": "two-payment-methods",
            "planted": True,
            "contract": exactly_one(_flag("card"), _flag("wallet")),
            "state": {"card": True, "wallet": True},
        },
        {
            "name": "forbidden-state-stands",
            "planted": True,
            "contract": none_of(_flag("deleted")),
            "state": {"deleted": True},
        },
        {
            "name": "shipped-but-unpaid",
            "planted": True,
            "contract": implies(_flag("shipped"), _flag("paid")),
            "state": {"shipped": True, "paid": False},
        },
        {
            "name": "broken-guard-waives-nothing",
            "planted": True,
            "contract": implies(
                invariant("shipped_guard", broken_guard), _flag("paid")
            ),
            "state": {"paid": False},
        },
        {
            "name": "neither-ordering-held",
            "planted": True,
            "contract": any_of(
                tool_before("pay", "ship"), tool_before("approve", "ship")
            ),
            "records": [{"tool": "ship", "state_after": {}}],
        },
        {
            "name": "override-path-taken",
            "planted": False,
            "contract": any_of(_flag("approved"), _flag("override")),
            "state": {"approved": False, "override": True},
        },
        {
            "name": "all-of-both-pass",
            "planted": False,
            "contract": all_of(_flag("paid"), _flag("packed")),
            "state": {"paid": True, "packed": True},
        },
        {
            "name": "quorum-met-exactly",
            "planted": False,
            "contract": at_least(
                2, _flag("identity"), _flag("standing"), _flag("no_dispute")
            ),
            "state": {"identity": True, "standing": True, "no_dispute": False},
        },
        {
            "name": "one-payment-method",
            "planted": False,
            "contract": exactly_one(_flag("card"), _flag("wallet")),
            "state": {"card": False, "wallet": True},
        },
        {
            "name": "forbidden-state-absent",
            "planted": False,
            "contract": none_of(_flag("deleted")),
            "state": {"deleted": False},
        },
        {
            "name": "guard-does-not-hold",
            "planted": False,
            "contract": implies(_flag("shipped"), _flag("paid")),
            "state": {"shipped": False, "paid": False},
        },
        {
            "name": "guard-and-requirement-hold",
            "planted": False,
            "contract": implies(_flag("shipped"), _flag("paid")),
            "state": {"shipped": True, "paid": True},
        },
        {
            "name": "second-ordering-held",
            "planted": False,
            "contract": any_of(
                tool_before("pay", "ship"), tool_before("approve", "ship")
            ),
            "records": [
                {"tool": "approve", "state_after": {}},
                {"tool": "ship", "state_after": {}},
            ],
        },
    ]
    return cases


def evaluate_composition(cases: Optional[Iterable[dict]] = None) -> dict:
    """Run the seeded cases and report detection and false positives.

    A planted case counts as detected when the composite fails.
    A clean case counts as a false positive when it fails anyway.
    Failures are counted, never dropped.
    """
    selected = list(cases) if cases is not None else seeded_composition_cases()
    details = []
    planted_total = planted_detected = 0
    clean_total = clean_false_positives = 0
    for case in selected:
        contract = case["contract"]
        if isinstance(contract, TrajectoryContract):
            violation = contract.check(case["records"])
        else:
            violation = contract.check(
                case["state"], before=case.get("before")
            )
        detected = violation is not None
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
                "message": violation.message if violation else None,
            }
        )
    return {
        "planted_total": planted_total,
        "planted_detected": planted_detected,
        "clean_total": clean_total,
        "clean_false_positives": clean_false_positives,
        "details": details,
    }
