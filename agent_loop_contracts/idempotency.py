"""Exactly-once contracts for side-effecting tool calls.

Rollback restores local state. It cannot uncharge a card, unsend an
email, or unship a parcel. The failure that hurts in production is
often not a bad state but the same good effect applied twice: a retry
after a timeout, a loop that re-issues a charge, a replayed trace that
sends every email again.

This module grades the effect ledger of a run. Every side-effecting
call is fingerprinted from its tool and arguments, and its idempotency
key, when present, is tracked. Findings:

- ``duplicate_effect``: the same key and arguments ran again on a tool
  that does not dedupe by key, so the effect applied twice.
- ``key_reuse_conflict``: one key was reused with different arguments.
  A key names one logical operation. Reusing it for another operation
  either drops the second operation or applies the wrong one, depending
  on the server, so it is always an error.
- ``duplicate_args``: the same tool and arguments ran again with no key
  to tell a retry from a second intended effect. Severity is
  configurable, because two identical charges can be legitimate.
- ``missing_key``: a tool that requires a key ran without one.
- ``safe_retry``: the same key and arguments ran again on a tool
  declared key-aware, meaning the server dedupes by key. Recorded for
  visibility, never an error.

Two calls with the same arguments and different keys are two intended
effects and pass. That distinction is the point of the key.

``idempotent_effects`` packages the check as a trajectory contract, so
the runner grades it after every step like any other rule.
``effect_ledger`` grades a recorded run, trace, or raw record list
without re-running anything. ``replay_safety`` answers the stricter
question: could this trace be replayed without repeating an effect?
That needs every effect keyed and every tool key-aware, because an
unkeyed effect repeats on replay even when it ran only once.

Honest limits. The ledger grades recorded calls. It cannot see a call
the step function made but did not record in ``args``, and it trusts
the declaration that a key-aware tool really dedupes server side.
Declaring a tool key-aware when it is not turns a duplicate into a
safe retry on paper only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract

DUPLICATE_ARGS_MODES = ("error", "warn", "ignore")
DEFAULT_KEY_FIELD = "idempotency_key"
# Statuses whose effect stands. Denied, errored, and violated steps are
# excluded by default: their state never stood. A raw record with no
# status at all is counted, since a tool call log has no such notion.
# Pass include_statuses to grade a different set, for example when a
# violated step may still have fired its external effect.
DEFAULT_STATUSES = ("accepted", "repaired")


def _canonical(value: Any) -> Any:
    """Stable, type-sensitive canonical form for fingerprinting.

    Dict order does not matter. ``1``, ``1.0``, ``True``, and ``"1"``
    are different arguments and fingerprint differently. Lists and
    tuples compare equal, since JSON traces cannot tell them apart.
    Sets are sorted by canonical form. Anything else falls back to its
    type name and repr, which is stable within a process run and
    across runs for value-like objects.
    """
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", repr(value))
    if isinstance(value, str):
        return ("str", value)
    if isinstance(value, dict):
        items = sorted(
            ((_canonical(k), _canonical(v)) for k, v in value.items()),
            key=repr,
        )
        return ("dict", tuple(items))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(_canonical(v) for v in value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted((_canonical(v) for v in value), key=repr)))
    return ("other", type(value).__name__, repr(value))


def effect_fingerprint(
    tool: str,
    args: Any = None,
    key_field: str = DEFAULT_KEY_FIELD,
    ignore_fields: Iterable[str] = (),
) -> str:
    """Short stable fingerprint of one effect: tool plus arguments.

    The idempotency key itself and any ``ignore_fields`` (timestamps,
    request ids, attempt counters) are excluded, so a retry that only
    differs in those fields fingerprints the same as the first call.
    """
    cleaned = _clean_args(args, key_field, ignore_fields)
    material = repr(_canonical({"tool": tool, "args": cleaned}))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _clean_args(args: Any, key_field: str, ignore_fields: Iterable[str]) -> dict:
    if args is None:
        args = {}
    if not isinstance(args, dict):
        args = {"value": args}
    drop = {key_field} | set(ignore_fields)
    return {k: v for k, v in args.items() if k not in drop}


@dataclass(frozen=True)
class EffectFinding:
    """One ledger finding, with both step indexes when it is a repeat."""

    kind: str
    tool: str
    step_index: int
    message: str
    first_step_index: Optional[int] = None
    key: Optional[str] = None
    fingerprint: str = ""
    severity: str = "error"  # error, warn, or info

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "tool": self.tool,
            "step_index": self.step_index,
            "first_step_index": self.first_step_index,
            "key": self.key,
            "fingerprint": self.fingerprint,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass
class EffectLedger:
    """Result of grading the side effects of one run or trace."""

    findings: list = field(default_factory=list)
    effects_checked: int = 0
    tools: tuple = ()
    replay_safe: Optional[bool] = None

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list:
        return [f for f in self.findings if f.severity == "warn"]

    @property
    def safe_retries(self) -> list:
        return [f for f in self.findings if f.kind == "safe_retry"]

    @property
    def ok(self) -> bool:
        """No error findings. Warnings and safe retries still pass."""
        return not self.errors

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "effects_checked": self.effects_checked,
            "tools": list(self.tools),
            "replay_safe": self.replay_safe,
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        lines = [
            "effects checked: %d" % self.effects_checked,
            "findings: %d (%d error, %d warn, %d safe retry)"
            % (
                len(self.findings),
                len(self.errors),
                len(self.warnings),
                len(self.safe_retries),
            ),
        ]
        if self.replay_safe is not None:
            lines.append("replay safe: %s" % self.replay_safe)
        for finding in self.findings:
            lines.append(
                "  step %d [%s/%s] %s"
                % (
                    finding.step_index,
                    finding.severity,
                    finding.kind,
                    finding.message,
                )
            )
        return "\n".join(lines)


def _records_of(source: Any) -> list:
    if source is None:
        return []
    if isinstance(source, dict):
        records = source.get("records")
        if records is None:
            raise ValueError("trace dict has no 'records' list")
        return list(records)
    records = getattr(source, "records", None)
    if records is not None:
        return list(records)
    return list(source)


def _field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _normalise_tools(tools: Optional[Iterable[str]]) -> Optional[tuple]:
    if tools is None:
        return None
    if isinstance(tools, str):
        return (tools,)
    return tuple(tools)


def _validate(duplicate_args: str) -> None:
    if duplicate_args not in DUPLICATE_ARGS_MODES:
        raise ValueError(
            "duplicate_args must be one of %r, got %r"
            % (DUPLICATE_ARGS_MODES, duplicate_args)
        )


def effect_ledger(
    source: Any,
    tools: Optional[Iterable[str]] = None,
    key_aware_tools: Iterable[str] = (),
    key_field: str = DEFAULT_KEY_FIELD,
    require_key: Any = False,
    duplicate_args: str = "error",
    ignore_fields: Iterable[str] = (),
    include_statuses: Optional[Iterable[str]] = None,
) -> EffectLedger:
    """Grade the side effects recorded in a run, trace, or record list.

    ``tools`` names the side-effecting tools to grade. The default
    grades every tool except the runner's internal ``repair`` record,
    which will flag repeated read-only calls, so name your effectful
    tools when reads repeat. ``key_aware_tools`` names tools whose
    server dedupes by idempotency key, making a same-key retry safe.
    ``require_key`` is ``True`` for every graded tool, or an iterable
    of tools that must carry a key. ``duplicate_args`` sets the
    severity for a repeated unkeyed call: ``error``, ``warn``, or
    ``ignore``.
    """
    return _grade(
        source,
        tools=tools,
        key_aware_tools=key_aware_tools,
        key_field=key_field,
        require_key=require_key,
        duplicate_args=duplicate_args,
        ignore_fields=ignore_fields,
        include_statuses=include_statuses,
        replay=False,
    )


def replay_safety(
    source: Any,
    tools: Optional[Iterable[str]] = None,
    key_aware_tools: Iterable[str] = (),
    key_field: str = DEFAULT_KEY_FIELD,
    ignore_fields: Iterable[str] = (),
    include_statuses: Optional[Iterable[str]] = None,
) -> EffectLedger:
    """Could this trace be replayed without repeating an effect?

    Stricter than ``effect_ledger``. Every graded effect must carry a
    key and its tool must be declared key-aware, because replaying an
    unkeyed effect, or a keyed effect on a server that ignores keys,
    applies it a second time. The returned ledger has ``replay_safe``
    set, plus the usual duplicate and conflict findings.
    """
    return _grade(
        source,
        tools=tools,
        key_aware_tools=key_aware_tools,
        key_field=key_field,
        require_key=True,
        duplicate_args="error",
        ignore_fields=ignore_fields,
        include_statuses=include_statuses,
        replay=True,
    )


def _grade(
    source,
    tools,
    key_aware_tools,
    key_field,
    require_key,
    duplicate_args,
    ignore_fields,
    include_statuses,
    replay,
) -> EffectLedger:
    _validate(duplicate_args)
    graded = _normalise_tools(tools)
    key_aware = set(_normalise_tools(key_aware_tools) or ())
    if require_key is True:
        require_all, require_some = True, set()
    elif require_key:
        require_all = False
        require_some = set(_normalise_tools(require_key) or ())
    else:
        require_all, require_some = False, set()
    statuses = (
        None if include_statuses is None else set(include_statuses)
    )

    ledger = EffectLedger(tools=graded or ())
    seen_keys = {}  # (tool, canonical key) -> (step_index, fingerprint)
    seen_effects = {}  # (tool, fingerprint) -> (step_index, had_key)

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool", "step")
        if graded is not None and tool not in graded:
            continue
        if graded is None and tool == "repair":
            continue
        status = _field(record, "status")
        if statuses is not None:
            if status not in statuses:
                continue
        elif status is not None and status not in DEFAULT_STATUSES:
            continue
        step_index = _field(record, "index", position)
        if not isinstance(step_index, int):
            step_index = position
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        key = args.get(key_field)
        has_key = key is not None and key != ""
        fingerprint = effect_fingerprint(tool, args, key_field, ignore_fields)
        ledger.effects_checked += 1

        def add(kind, message, first=None, severity="error"):
            ledger.findings.append(
                EffectFinding(
                    kind=kind,
                    tool=tool,
                    step_index=step_index,
                    first_step_index=first,
                    key=str(key) if has_key else None,
                    fingerprint=fingerprint,
                    severity=severity,
                    message=message,
                )
            )

        if not has_key and (require_all or tool in require_some):
            add(
                "missing_key",
                "tool %r ran at step %d without a %s"
                % (tool, step_index, key_field),
            )
        if replay and has_key and tool not in key_aware:
            add(
                "key_not_honoured",
                "tool %r at step %d carries a %s but is not declared "
                "key-aware, so replay would repeat the effect"
                % (tool, step_index, key_field),
            )

        prior_effect = seen_effects.get((tool, fingerprint))
        if has_key:
            key_id = (tool, _canonical(key))
            prior_key = seen_keys.get(key_id)
            if prior_key is not None:
                first_step, first_fingerprint = prior_key
                if first_fingerprint != fingerprint:
                    add(
                        "key_reuse_conflict",
                        "tool %r reused %s %r at step %d with different "
                        "arguments than step %d"
                        % (tool, key_field, key, step_index, first_step),
                        first=first_step,
                    )
                elif tool in key_aware:
                    add(
                        "safe_retry",
                        "tool %r retried at step %d with the same %s %r "
                        "as step %d, server dedupes by key"
                        % (tool, step_index, key_field, key, first_step),
                        first=first_step,
                        severity="info",
                    )
                else:
                    add(
                        "duplicate_effect",
                        "tool %r applied the same effect at step %d as "
                        "step %d (same %s %r, tool does not dedupe by key)"
                        % (tool, step_index, first_step, key_field, key),
                        first=first_step,
                    )
            elif prior_effect is not None and not prior_effect[1]:
                # First call carried no key, this one does. Nothing
                # proves they are one logical operation or two.
                if duplicate_args != "ignore":
                    add(
                        "duplicate_args",
                        "tool %r repeated the arguments of step %d at "
                        "step %d, and the first call carried no %s"
                        % (tool, prior_effect[0], step_index, key_field),
                        first=prior_effect[0],
                        severity=duplicate_args,
                    )
            seen_keys.setdefault(key_id, (step_index, fingerprint))
        elif prior_effect is not None:
            if duplicate_args != "ignore":
                add(
                    "duplicate_args",
                    "tool %r repeated the arguments of step %d at step "
                    "%d with no %s to tell a retry from a second effect"
                    % (tool, prior_effect[0], step_index, key_field),
                    first=prior_effect[0],
                    severity=duplicate_args,
                )
        seen_effects.setdefault((tool, fingerprint), (step_index, has_key))

    if replay:
        ledger.replay_safe = ledger.ok
    return ledger


def idempotent_effects(
    tools: Optional[Iterable[str]] = None,
    key_aware_tools: Iterable[str] = (),
    key_field: str = DEFAULT_KEY_FIELD,
    require_key: Any = False,
    duplicate_args: str = "error",
    ignore_fields: Iterable[str] = (),
    severity: str = "error",
) -> TrajectoryContract:
    """Trajectory contract: no side effect applies twice.

    Grades the accepted steps so far after every step, so a duplicate
    charge fails the run at the step that repeats it and the repeated
    state never stands. Warn-severity duplicate findings are visible
    in ``effect_ledger`` but do not fail this contract. Pass
    ``severity="warn"`` to record every finding without blocking.
    """
    _validate(duplicate_args)
    graded = _normalise_tools(tools)
    ignore = tuple(ignore_fields)

    def predicate(records: list) -> Any:
        ledger = effect_ledger(
            records,
            tools=graded,
            key_aware_tools=key_aware_tools,
            key_field=key_field,
            require_key=require_key,
            duplicate_args=duplicate_args,
            ignore_fields=ignore,
        )
        if ledger.errors:
            return ledger.errors[0].message
        return True

    name = "idempotent_effects(%s)" % (
        ",".join(graded) if graded else "all tools"
    )
    return TrajectoryContract(name=name, predicate=predicate, severity=severity)


def exactly_once(
    tool: str,
    key_aware: bool = False,
    key_field: str = DEFAULT_KEY_FIELD,
    ignore_fields: Iterable[str] = (),
    severity: str = "error",
) -> TrajectoryContract:
    """One tool, key required, effect applied exactly once.

    Set ``key_aware=True`` only when the tool's server dedupes by
    idempotency key, so a same-key retry is a safe retry rather than
    a duplicate.
    """
    contract = idempotent_effects(
        tools=[tool],
        key_aware_tools=[tool] if key_aware else (),
        key_field=key_field,
        require_key=True,
        ignore_fields=ignore_fields,
        severity=severity,
    )
    return TrajectoryContract(
        name="exactly_once(%s)" % tool,
        predicate=contract.predicate,
        severity=severity,
    )


def _record(step, tool, args, status="accepted"):
    return {
        "index": step,
        "tool": tool,
        "args": args,
        "status": status,
        "state_before": {},
        "state_after": {},
        "tokens": 0,
        "cost_usd": 0.0,
    }


def seeded_idempotency_cases() -> list:
    """Labelled synthetic cases: planted duplicates and clean runs.

    Each case carries the policy it should be graded under and whether
    a violation is expected. Used by the example and the test suite.
    Synthetic records only, no real workload is measured here.
    """
    charge = {"amount": 50, "currency": "USD", "idempotency_key": "pay-1"}
    cases = [
        {
            "name": "double-charge-same-key",
            "expect_violation": True,
            "tools": ["charge"],
            "records": [
                _record(0, "charge", dict(charge)),
                _record(1, "charge", dict(charge)),
            ],
        },
        {
            "name": "key-reuse-different-amount",
            "expect_violation": True,
            "tools": ["charge"],
            "key_aware_tools": ["charge"],
            "records": [
                _record(0, "charge", dict(charge)),
                _record(
                    1,
                    "charge",
                    {"amount": 75, "currency": "USD",
                     "idempotency_key": "pay-1"},
                ),
            ],
        },
        {
            "name": "duplicate-email-no-key",
            "expect_violation": True,
            "tools": ["send_email"],
            "records": [
                _record(0, "send_email", {"to": "a@example.com", "body": "hi"}),
                _record(1, "send_email", {"to": "a@example.com", "body": "hi"}),
            ],
        },
        {
            "name": "missing-required-key",
            "expect_violation": True,
            "tools": ["charge"],
            "require_key": True,
            "records": [_record(0, "charge", {"amount": 50})],
        },
        {
            "name": "duplicate-after-intervening-steps",
            "expect_violation": True,
            "tools": ["charge", "ship"],
            "records": [
                _record(0, "charge", dict(charge)),
                _record(1, "ship", {"order": "o-1", "idempotency_key": "s-1"}),
                _record(2, "charge", dict(charge)),
            ],
        },
        {
            "name": "duplicate-arg-order-shuffled",
            "expect_violation": True,
            "tools": ["charge"],
            "records": [
                _record(0, "charge",
                        {"amount": 50, "meta": {"a": 1, "b": 2}}),
                _record(1, "charge",
                        {"meta": {"b": 2, "a": 1}, "amount": 50}),
            ],
        },
        {
            "name": "empty-key-is-missing",
            "expect_violation": True,
            "tools": ["charge"],
            "require_key": True,
            "records": [
                _record(0, "charge", {"amount": 50, "idempotency_key": ""})
            ],
        },
        {
            "name": "unkeyed-then-keyed-same-args",
            "expect_violation": True,
            "tools": ["charge"],
            "records": [
                _record(0, "charge", {"amount": 50, "currency": "USD"}),
                _record(1, "charge", dict(charge)),
            ],
        },
        {
            "name": "distinct-keys-same-amount",
            "expect_violation": False,
            "tools": ["charge"],
            "require_key": True,
            "records": [
                _record(0, "charge", dict(charge)),
                _record(1, "charge",
                        {"amount": 50, "currency": "USD",
                         "idempotency_key": "pay-2"}),
            ],
        },
        {
            "name": "key-aware-retry",
            "expect_violation": False,
            "tools": ["charge"],
            "key_aware_tools": ["charge"],
            "require_key": True,
            "records": [
                _record(0, "charge", dict(charge)),
                _record(1, "charge", dict(charge)),
            ],
        },
        {
            "name": "read-only-repeat-not-graded",
            "expect_violation": False,
            "tools": ["charge"],
            "records": [
                _record(0, "search", {"query": "refund policy"}),
                _record(1, "search", {"query": "refund policy"}),
                _record(2, "charge", dict(charge)),
            ],
        },
        {
            "name": "different-amounts",
            "expect_violation": False,
            "tools": ["charge"],
            "records": [
                _record(0, "charge", {"amount": 50}),
                _record(1, "charge", {"amount": 75}),
            ],
        },
        {
            "name": "same-key-different-tools",
            "expect_violation": False,
            "tools": ["charge", "ship"],
            "records": [
                _record(0, "charge", dict(charge)),
                _record(1, "ship", {"order": "o-1",
                                    "idempotency_key": "pay-1"}),
            ],
        },
        {
            "name": "denied-duplicate-never-stood",
            "expect_violation": False,
            "tools": ["charge"],
            "records": [
                _record(0, "charge", dict(charge)),
                _record(1, "charge", dict(charge), status="denied"),
            ],
        },
        {
            "name": "amount-type-differs",
            "expect_violation": False,
            "tools": ["charge"],
            "records": [
                _record(0, "charge", {"amount": 50}),
                _record(1, "charge", {"amount": "50"}),
            ],
        },
        {
            "name": "no-effects",
            "expect_violation": False,
            "tools": ["charge"],
            "require_key": True,
            "records": [_record(0, "search", {"query": "x"})],
        },
    ]
    return cases


def evaluate_idempotency(cases: Iterable[dict]) -> dict:
    """Grade labelled cases and report detection and false positives.

    Each case is a dict with ``name``, ``records`` (or ``source``),
    ``expect_violation``, and optional policy keys matching
    ``effect_ledger``: ``tools``, ``key_aware_tools``, ``key_field``,
    ``require_key``, ``duplicate_args``, ``ignore_fields``.
    """
    rows = []
    for case in cases:
        ledger = effect_ledger(
            case.get("records", case.get("source")),
            tools=case.get("tools"),
            key_aware_tools=case.get("key_aware_tools", ()),
            key_field=case.get("key_field", DEFAULT_KEY_FIELD),
            require_key=case.get("require_key", False),
            duplicate_args=case.get("duplicate_args", "error"),
            ignore_fields=case.get("ignore_fields", ()),
        )
        expected = bool(case.get("expect_violation"))
        detected = not ledger.ok
        rows.append(
            {
                "name": case.get("name", "case"),
                "expect_violation": expected,
                "detected": detected,
                "correct": detected == expected,
                "findings": ledger.kinds(),
            }
        )
    faulty = [r for r in rows if r["expect_violation"]]
    clean = [r for r in rows if not r["expect_violation"]]
    detected = sum(1 for r in faulty if r["detected"])
    false_positives = sum(1 for r in clean if r["detected"])
    return {
        "total": len(rows),
        "faulty": len(faulty),
        "clean": len(clean),
        "detected": detected,
        "missed": len(faulty) - detected,
        "false_positives": false_positives,
        "detection_rate": detected / len(faulty) if faulty else 0.0,
        "false_positive_rate": (
            false_positives / len(clean) if clean else 0.0
        ),
        "rows": rows,
    }
