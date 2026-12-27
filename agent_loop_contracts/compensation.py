"""Compensation (saga) contracts for committed effects.

Approval gates an irreversible tool before dispatch and rollback
restores local state, but a multi-step run can commit several
external effects and then fail halfway: the card is charged, the
stock is reserved, and the shipment step errors. Local rollback
cannot uncharge or unreserve anything. The saga pattern answers
with compensating actions, one declared undo per committed effect,
run in strict reverse order when the run fails. The failures are
usually in the bookkeeping, not the idea: an effect commits with
no compensation declared, compensations run in commit order and
undo a step whose dependents still stand, a compensation is not
safe to retry so a second attempt double-refunds, a compensation
fails and the failure is swallowed, or compensations run on a
clean run and undo work that should have stood.

An effect here is declared before it commits. ``declare_effect``
names the tool, its arguments, and the compensating action, and
refuses an irreversible effect with no compensation, or with a
compensation not declared idempotent, at declaration time.
``SagaLedger.commit`` is the pre-commit gate for plans that arrive
any other way, built directly or deserialised: it fails closed
before the effect is applied, so a missing compensation is caught
while refusing is still free. A compensation idempotency key may
name only one effect, since a shared key lets a deduping server
swallow the second undo. ``SagaLedger.rollback`` runs the
compensations of committed effects in strict reverse commit
order. One compensation failing does not stop the rest and is
never swallowed: it is reported as its own finding, the effect
stays pending, and a later ``rollback`` retries only what is
still owed, which is why the idempotent declaration is required.
``SagaLedger.complete`` seals a clean run and runs zero
compensations.

``check_compensations`` grades a recorded run, trace, or record
list after the fact. Effect records name their plan with an
``effect_id`` argument, or match a plan by tool and arguments.
Compensation records name their effect with a ``compensates``
argument, or match a declared compensation by tool and arguments.
Findings name the exact failure: ``missing_compensation``,
``compensation_not_idempotent``, ``undeclared_effect``,
``duplicate_effect_commit``, ``missing_compensation_run``,
``compensation_out_of_order``, ``duplicate_compensation``,
``compensation_on_clean_run``, ``compensation_failed``,
``compensation_for_uncommitted``, and ``undeclared_compensation``.
A compensation that failed and later succeeded reports as
``compensation_recovered`` at info severity, so the failure stays
visible without failing a run that did recover.
``compensation_contract`` packages the checks that are provable
mid-run, declaration, order, and duplicates, as a trajectory
contract for the runner.

Honest limits. This grades declared plans and recorded calls. An
effect the step did not record is invisible, and a compensation
declared idempotent is trusted to be idempotent: the contract
checks the declaration, not the server. It proves the undo was
declared, ordered, and attempted, not that the undo restored the
world, since a refund is not an uncharge and some effects have no
true inverse. Compensation handlers are the caller's code; the
ledger orders and reports them, it does not invent them. The
trajectory contract cannot know a run has ended, so a compensation
that never ran is graded by ``check_compensations`` on the
finished trace with its outcome, not mid-run.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")
FAILED_STATUSES = ("failed", "error", "violated", "step_error")
OUTCOMES = ("committed", "rolled_back", "in_progress")
_OK_VERDICTS = ("ok", "committed", "compensated",
                "nothing_to_compensate")


@dataclass(frozen=True)
class EffectPlan:
    """One effect and its declared compensating action."""

    effect_id: str
    tool: str
    args: dict = field(default_factory=dict)
    compensation_tool: Optional[str] = None
    compensation_args: dict = field(default_factory=dict)
    compensation_idempotent: bool = False
    irreversible: bool = True

    def __post_init__(self):
        for label, value in (("effect_id", self.effect_id),
                             ("tool", self.tool)):
            if not isinstance(value, str) or not value:
                raise ValueError("%s must be a non-empty string" % label)
        if not isinstance(self.args, dict):
            raise ValueError("args must be a dict")
        if not isinstance(self.compensation_args, dict):
            raise ValueError("compensation_args must be a dict")
        if self.compensation_tool is not None and (
                not isinstance(self.compensation_tool, str)
                or not self.compensation_tool):
            raise ValueError(
                "compensation_tool must be a non-empty string or None")
        for label, value in (
                ("compensation_idempotent",
                 self.compensation_idempotent),
                ("irreversible", self.irreversible)):
            if not isinstance(value, bool):
                raise ValueError("%s must be a bool" % label)

    @property
    def needs_compensation(self) -> bool:
        return self.irreversible

    @property
    def compensation_key(self) -> Optional[str]:
        key = self.compensation_args.get("idempotency_key")
        return key if isinstance(key, str) and key else None

    def declaration_problem(self):
        """(kind, message) when this plan may not commit, else None."""
        if self.irreversible and not self.compensation_tool:
            return ("missing_compensation",
                    "effect %r (%s) is irreversible and declares no "
                    "compensating action" % (self.effect_id, self.tool))
        if self.compensation_tool and not self.compensation_idempotent:
            return ("compensation_not_idempotent",
                    "compensation %s for effect %r is not declared "
                    "idempotent, so retrying it is unsafe"
                    % (self.compensation_tool, self.effect_id))
        return None

    @property
    def fingerprint(self) -> str:
        material = repr(_canonical({
            "effect_id": self.effect_id,
            "tool": self.tool,
            "args": self.args,
            "compensation_tool": self.compensation_tool,
            "compensation_args": self.compensation_args,
            "compensation_idempotent": self.compensation_idempotent,
            "irreversible": self.irreversible,
        }))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "effect_id": self.effect_id,
            "tool": self.tool,
            "args": copy.deepcopy(self.args),
            "compensation_tool": self.compensation_tool,
            "compensation_args": copy.deepcopy(self.compensation_args),
            "compensation_idempotent": self.compensation_idempotent,
            "irreversible": self.irreversible,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "EffectPlan":
        allowed = {"effect_id", "tool", "args", "compensation_tool",
                   "compensation_args", "compensation_idempotent",
                   "irreversible", "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown effect plan fields: %r" % sorted(unknown))
        plan = cls(
            effect_id=data["effect_id"],
            tool=data["tool"],
            args=copy.deepcopy(data.get("args") or {}),
            compensation_tool=data.get("compensation_tool"),
            compensation_args=copy.deepcopy(
                data.get("compensation_args") or {}),
            compensation_idempotent=bool(
                data.get("compensation_idempotent", False)),
            irreversible=bool(data.get("irreversible", True)),
        )
        if "fingerprint" in data and data["fingerprint"] != plan.fingerprint:
            raise ValueError(
                "effect plan fingerprint does not match contents")
        return plan


def declare_effect(tool: str, args: Any = None,
                   compensation_tool: Optional[str] = None,
                   compensation_args: Any = None,
                   compensation_idempotent: bool = False,
                   irreversible: bool = True,
                   effect_id: Optional[str] = None) -> EffectPlan:
    """Declare an effect and its compensating action.

    Refuses at declaration time what the ledger would refuse at
    commit time: an irreversible effect with no compensation, and
    a compensation not declared idempotent. Without ``effect_id``
    the id derives from the plan contents, so declaring the
    identical plan twice produces the same id and the duplicate
    is reported instead of silently doubling the obligation.
    """
    clean_args = copy.deepcopy(args) if isinstance(args, dict) else \
        ({} if args is None else {"value": args})
    clean_comp_args = copy.deepcopy(compensation_args) \
        if isinstance(compensation_args, dict) else \
        ({} if compensation_args is None
         else {"value": compensation_args})
    if effect_id is None:
        material = repr(_canonical({
            "tool": tool, "args": clean_args,
            "compensation_tool": compensation_tool,
            "compensation_args": clean_comp_args,
            "compensation_idempotent": compensation_idempotent,
            "irreversible": irreversible}))
        effect_id = "effect-" + hashlib.sha256(
            material.encode("utf-8")).hexdigest()[:12]
    plan = EffectPlan(
        effect_id=effect_id, tool=tool, args=clean_args,
        compensation_tool=compensation_tool,
        compensation_args=clean_comp_args,
        compensation_idempotent=compensation_idempotent,
        irreversible=irreversible)
    problem = plan.declaration_problem()
    if problem is not None:
        raise ValueError(problem[1])
    return plan


@dataclass(frozen=True)
class CompensationFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    effect_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"  # error or info

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "effect_id": self.effect_id, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class SagaDecision:
    """The pre-commit verdict for one proposed effect."""

    allowed: bool
    kind: str  # committed, or a finding kind
    message: str
    effect_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message, "effect_id": self.effect_id}


@dataclass
class CompensationReport:
    verdict: str
    findings: tuple = ()
    committed: tuple = ()
    compensated: tuple = ()
    compensation_order: tuple = ()
    effects_checked: int = 0
    outcome: str = ""

    @property
    def ok(self) -> bool:
        return self.verdict in _OK_VERDICTS and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "committed": list(self.committed),
                "compensated": list(self.compensated),
                "compensation_order": list(self.compensation_order),
                "effects_checked": self.effects_checked,
                "outcome": self.outcome}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "committed effects: %s"
            % (", ".join(self.committed) or "none"),
            "compensations run: %d (%s)"
            % (len(self.compensation_order),
               ", ".join(self.compensation_order) or "none"),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


class SagaLedger:
    """Pre-commit gate and rollback driver for one saga.

    ``handlers`` maps a compensation tool name to a callable taking
    the ``EffectPlan``, or is one callable taking the plan for every
    compensation. ``commit`` checks the declaration before calling
    ``apply``, so a refused effect never happens. ``rollback`` runs
    compensations in strict reverse commit order, reports each
    failure distinctly, keeps going past a failure, and on a later
    call retries only the effects still owed. ``complete`` seals a
    clean run having run zero compensations.
    """

    def __init__(self, handlers: Any = None):
        self.handlers = handlers if handlers is not None else {}
        self._plans = {}
        self._committed = []
        self._compensated = []
        self._order = []
        self._state = "open"  # open, completed, rolled_back

    @property
    def committed_ids(self) -> tuple:
        return tuple(self._committed)

    @property
    def compensated_ids(self) -> tuple:
        return tuple(self._compensated)

    @property
    def pending_ids(self) -> tuple:
        return tuple(
            effect_id for effect_id in self._committed
            if self._plans[effect_id].needs_compensation
            and effect_id not in self._compensated)

    def _handler_for(self, plan: EffectPlan):
        if callable(self.handlers):
            return self.handlers
        if isinstance(self.handlers, dict):
            return self.handlers.get(plan.compensation_tool)
        return None

    def commit(self, plan: Any,
               apply: Optional[Callable[[], Any]] = None
               ) -> SagaDecision:
        if isinstance(plan, dict):
            try:
                plan = EffectPlan.from_dict(plan)
            except (ValueError, KeyError, TypeError) as exc:
                kind = "tampered_plan" if "fingerprint" in str(exc) \
                    else "invalid_plan"
                return SagaDecision(
                    False, kind,
                    "effect plan does not hold: %s" % exc)
        if not isinstance(plan, EffectPlan):
            return SagaDecision(
                False, "invalid_plan",
                "plan %r is not an EffectPlan or a plan dict" % (plan,))
        if self._state != "open":
            return SagaDecision(
                False, "saga_closed",
                "saga is %s, effect %r cannot commit"
                % (self._state, plan.effect_id), plan.effect_id)
        if plan.effect_id in self._plans:
            return SagaDecision(
                False, "duplicate_effect_id",
                "effect id %r already committed; a second commit "
                "would double the compensation obligation"
                % plan.effect_id, plan.effect_id)
        problem = plan.declaration_problem()
        if problem is not None:
            return SagaDecision(False, problem[0], problem[1],
                                plan.effect_id)
        if plan.compensation_key is not None:
            for other_id in self._committed:
                other = self._plans[other_id]
                if other.compensation_key == plan.compensation_key:
                    return SagaDecision(
                        False, "compensation_key_conflict",
                        "compensation idempotency key %r already "
                        "names the undo of effect %r; a deduping "
                        "server would swallow one of the two undos"
                        % (plan.compensation_key, other_id),
                        plan.effect_id)
        if apply is not None:
            try:
                apply()
            except Exception as exc:  # the effect did not commit
                return SagaDecision(
                    False, "effect_failed",
                    "effect %r (%s) failed before committing: %s: %s"
                    % (plan.effect_id, plan.tool,
                       type(exc).__name__, exc), plan.effect_id)
        self._plans[plan.effect_id] = plan
        self._committed.append(plan.effect_id)
        return SagaDecision(
            True, "committed",
            "effect %r (%s) committed with compensation %s declared"
            % (plan.effect_id, plan.tool,
               plan.compensation_tool or "not required"),
            plan.effect_id)

    def rollback(self, reason: str = "") -> CompensationReport:
        if self._state == "completed":
            finding = CompensationFinding(
                "rollback_after_commit",
                "saga already completed cleanly; compensations were "
                "discarded and cannot run now")
            return CompensationReport(
                "violated", (finding,), tuple(self._committed),
                tuple(self._compensated), tuple(self._order),
                len(self._committed), "committed")
        self._state = "rolled_back"
        findings = []
        owed = [effect_id for effect_id in reversed(self._committed)
                if effect_id in self.pending_ids]
        for effect_id in owed:
            plan = self._plans[effect_id]
            handler = self._handler_for(plan)
            if handler is None:
                findings.append(CompensationFinding(
                    "compensation_handler_missing",
                    "no handler for compensation %s of effect %r; "
                    "the effect still stands"
                    % (plan.compensation_tool, effect_id),
                    effect_id=effect_id, tool=plan.compensation_tool))
                continue
            try:
                handler(plan)
            except Exception as exc:  # reported, never swallowed
                findings.append(CompensationFinding(
                    "compensation_failed",
                    "compensation %s for effect %r failed: %s: %s; "
                    "the effect still stands and a later rollback "
                    "will retry it"
                    % (plan.compensation_tool, effect_id,
                       type(exc).__name__, exc),
                    effect_id=effect_id, tool=plan.compensation_tool))
                continue
            self._compensated.append(effect_id)
            self._order.append(effect_id)
        if not self._committed:
            verdict = "nothing_to_compensate"
        elif self.pending_ids:
            verdict = "compensation_failed"
        else:
            verdict = "compensated"
        return CompensationReport(
            verdict, tuple(findings), tuple(self._committed),
            tuple(self._compensated), tuple(self._order),
            len(self._committed), "rolled_back")

    def complete(self) -> CompensationReport:
        if self._state == "rolled_back":
            finding = CompensationFinding(
                "complete_after_rollback",
                "saga already rolled back; it cannot also complete "
                "cleanly")
            return CompensationReport(
                "violated", (finding,), tuple(self._committed),
                tuple(self._compensated), tuple(self._order),
                len(self._committed), "rolled_back")
        self._state = "completed"
        return CompensationReport(
            "committed", (), tuple(self._committed),
            tuple(self._compensated), tuple(self._order),
            len(self._committed), "committed")


def _parse_plans(plans: Iterable[Any]):
    parsed = {}
    findings = []
    for entry in plans or ():
        if isinstance(entry, EffectPlan):
            plan = entry
        elif isinstance(entry, dict):
            try:
                plan = EffectPlan.from_dict(entry)
            except (ValueError, KeyError, TypeError) as exc:
                kind = "tampered_plan" if "fingerprint" in str(exc) \
                    else "invalid_plan"
                findings.append(CompensationFinding(
                    kind, "effect plan %r does not hold: %s"
                    % (entry.get("effect_id"), exc),
                    effect_id=entry.get("effect_id"),
                    tool=entry.get("tool")))
                continue
        else:
            findings.append(CompensationFinding(
                "invalid_plan",
                "plan entry %r is not an EffectPlan or a plan dict"
                % (entry,)))
            continue
        if plan.effect_id in parsed:
            findings.append(CompensationFinding(
                "duplicate_effect_id",
                "effect id %r is declared twice; only the first "
                "counts" % plan.effect_id,
                effect_id=plan.effect_id, tool=plan.tool))
            continue
        parsed[plan.effect_id] = plan
    return parsed, findings


def _args_match(record_args: Any, plan_args: dict) -> bool:
    if not isinstance(record_args, dict):
        record_args = {} if record_args is None else {"value": record_args}
    cleaned = {k: v for k, v in record_args.items()
               if k not in ("effect_id", "compensates")}
    return _canonical(cleaned) == _canonical(plan_args)


def _infer_outcome(source: Any, outcome: Optional[str]) -> str:
    if outcome is not None:
        if outcome not in OUTCOMES:
            raise ValueError(
                "outcome must be one of %r, got %r" % (OUTCOMES, outcome))
        return outcome
    status = source.get("status") if isinstance(source, dict) else \
        getattr(source, "status", None)
    if status in ("violation", "failed", "rolled_back",
                  "budget_denied", "step_error"):
        return "rolled_back"
    return "committed"


def check_compensations(source: Any, plans: Iterable[Any],
                        outcome: Optional[str] = None,
                        include_statuses: Optional[Iterable[str]] = None
                        ) -> CompensationReport:
    """Grade recorded effects and compensations against declared plans.

    ``source`` is a run, a trace dict, or a record list. ``outcome``
    is ``committed`` for a clean run, which must show zero
    compensations, ``rolled_back`` for a failed run, which must
    show every owed compensation succeeding in strict reverse
    commit order, or ``in_progress`` to grade only what is provable
    so far. Without ``outcome`` it is inferred from the trace
    status, defaulting to ``committed``. Effect records count when
    their status is accepted or repaired, or when they carry no
    status; compensation records are read whatever their status,
    so a failed compensation is seen and reported.
    """
    parsed, findings = _parse_plans(plans)
    outcome = _infer_outcome(source, outcome)
    statuses = tuple(include_statuses) if include_statuses is not None \
        else DEFAULT_STATUSES
    comp_tools = {p.compensation_tool for p in parsed.values()
                  if p.compensation_tool}
    committed = []
    compensated = []
    order = []
    failed_attempts = {}
    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        status = _field(record, "status")
        index = _field(record, "index")
        step_index = index if isinstance(index, int) \
            and not isinstance(index, bool) else position
        is_compensation = "compensates" in args or tool in comp_tools
        if is_compensation:
            target = args.get("compensates")
            if target is None:
                matches = [p for p in parsed.values()
                           if p.compensation_tool == tool
                           and _args_match(args, p.compensation_args)]
                target = matches[0].effect_id if len(matches) == 1 \
                    else None
            if target is None or target not in parsed:
                findings.append(CompensationFinding(
                    "undeclared_compensation",
                    "step %d: compensation %s names no declared "
                    "effect" % (step_index, tool),
                    step_index=step_index, tool=tool))
                continue
            plan = parsed[target]
            failed = status in FAILED_STATUSES \
                or args.get("compensation_status") == "failed" \
                or args.get("ok") is False
            if failed:
                failed_attempts.setdefault(target, []).append(step_index)
                continue
            if target not in committed:
                findings.append(CompensationFinding(
                    "compensation_for_uncommitted",
                    "step %d: compensation %s ran for effect %r, "
                    "which never committed"
                    % (step_index, tool, target),
                    step_index=step_index, effect_id=target, tool=tool))
                continue
            if target in compensated:
                findings.append(CompensationFinding(
                    "duplicate_compensation",
                    "step %d: effect %r was compensated again by %s; "
                    "the first undo already stood"
                    % (step_index, target, tool),
                    step_index=step_index, effect_id=target, tool=tool))
                continue
            compensated.append(target)
            order.append(target)
            continue
        if status is not None and status not in statuses:
            continue
        effect_id = args.get("effect_id")
        if effect_id is not None:
            plan = parsed.get(effect_id)
            if plan is None:
                findings.append(CompensationFinding(
                    "undeclared_effect",
                    "step %d: effect %r (%s) committed with no "
                    "declared plan, so no compensation is owed on "
                    "paper and none will run"
                    % (step_index, effect_id, tool),
                    step_index=step_index, effect_id=effect_id,
                    tool=tool))
                continue
        else:
            matches = [p for p in parsed.values()
                       if p.tool == tool
                       and _args_match(args, p.args)
                       and p.effect_id not in committed]
            if not matches:
                continue  # an unrelated tool call, not a declared effect
            plan = matches[0]
        if plan.effect_id in committed:
            findings.append(CompensationFinding(
                "duplicate_effect_commit",
                "step %d: effect %r (%s) committed again; one "
                "declared compensation cannot undo two commits"
                % (step_index, plan.effect_id, tool),
                step_index=step_index, effect_id=plan.effect_id,
                tool=tool))
            continue
        committed.append(plan.effect_id)
        problem = plan.declaration_problem()
        if problem is not None:
            findings.append(CompensationFinding(
                problem[0],
                "step %d: %s" % (step_index, problem[1]),
                step_index=step_index, effect_id=plan.effect_id,
                tool=plan.tool))
    for effect_id, steps in failed_attempts.items():
        if effect_id in compensated:
            findings.append(CompensationFinding(
                "compensation_recovered",
                "compensation for effect %r failed at step %s and "
                "later succeeded" % (effect_id, steps[0]),
                step_index=steps[0], effect_id=effect_id,
                severity="info"))
        else:
            findings.append(CompensationFinding(
                "compensation_failed",
                "compensation for effect %r failed at step %s and "
                "never succeeded; the effect still stands"
                % (effect_id, steps[0]),
                step_index=steps[0], effect_id=effect_id))
    expected = [effect_id for effect_id in reversed(committed)
                if parsed[effect_id].needs_compensation]
    positions = [expected.index(effect_id) for effect_id in order
                 if effect_id in expected]
    if positions != sorted(positions):
        findings.append(CompensationFinding(
            "compensation_out_of_order",
            "compensations ran as %s; strict reverse commit order "
            "is %s" % (", ".join(order), ", ".join(expected))))
    if outcome == "committed" and (order or failed_attempts):
        findings.append(CompensationFinding(
            "compensation_on_clean_run",
            "run committed cleanly but compensations ran for %s; "
            "a clean run runs zero compensations"
            % ", ".join(order or sorted(failed_attempts))))
    if outcome == "rolled_back":
        for effect_id in expected:
            plan = parsed[effect_id]
            if effect_id not in compensated \
                    and plan.compensation_tool \
                    and effect_id not in failed_attempts:
                findings.append(CompensationFinding(
                    "missing_compensation_run",
                    "effect %r (%s) committed and the run rolled "
                    "back, but its compensation %s never ran"
                    % (effect_id, plan.tool, plan.compensation_tool),
                    effect_id=effect_id, tool=plan.compensation_tool))
    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return CompensationReport(
        verdict, tuple(findings), tuple(committed),
        tuple(compensated), tuple(order), len(committed), outcome)


def compensation_contract(plans: Iterable[Any],
                          name: str = "compensation"
                          ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades what is provable mid-run: every committed effect has a
    declared idempotent compensation, compensations seen so far
    run in strict reverse order, and none runs twice or for an
    effect that never committed. Whether every owed compensation
    eventually ran needs the finished trace and its outcome, so
    grade that with ``check_compensations`` after the run. When
    the step function fires the external effect itself, gate with
    ``SagaLedger.commit`` before dispatch instead.
    """
    declared = list(plans)

    def predicate(records):
        report = check_compensations(
            records, declared, outcome="in_progress")
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="committed effect has no declared compensation, or "
                "compensations ran out of reverse order")


def seeded_compensation_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean near misses."""
    charge = declare_effect(
        "charge", {"amount": 50, "account": "a1"},
        compensation_tool="refund",
        compensation_args={"amount": 50, "account": "a1",
                           "idempotency_key": "refund-1"},
        compensation_idempotent=True, effect_id="charge-1")
    reserve = declare_effect(
        "reserve_stock", {"sku": "s1", "qty": 2},
        compensation_tool="release_stock",
        compensation_args={"sku": "s1", "qty": 2,
                           "idempotency_key": "release-1"},
        compensation_idempotent=True, effect_id="reserve-1")
    ship = declare_effect(
        "ship", {"order": "o1"},
        compensation_tool="recall_shipment",
        compensation_args={"order": "o1",
                           "idempotency_key": "recall-1"},
        compensation_idempotent=True, effect_id="ship-1")
    note = declare_effect(
        "write_note", {"text": "called"}, irreversible=False,
        effect_id="note-1")
    bare = EffectPlan(effect_id="charge-bare", tool="charge",
                      args={"amount": 50, "account": "a1"})
    shaky = EffectPlan(
        effect_id="charge-shaky", tool="charge",
        args={"amount": 50, "account": "a1"},
        compensation_tool="refund",
        compensation_args={"amount": 50, "account": "a1"},
        compensation_idempotent=False)

    def effect(plan, index, status="accepted"):
        return {"index": index, "tool": plan.tool,
                "args": dict(plan.args, effect_id=plan.effect_id),
                "status": status}

    def undo(plan, index, status="accepted"):
        return {"index": index, "tool": plan.compensation_tool,
                "args": dict(plan.compensation_args,
                             compensates=plan.effect_id),
                "status": status}

    def case(name, planted, records, plans, outcome):
        return {"name": name, "planted": planted, "records": records,
                "plans": plans, "outcome": outcome}

    cases = [
        case("missing-compensation", True,
             [effect(bare, 0)], [bare], "rolled_back"),
        case("compensation-not-idempotent", True,
             [effect(shaky, 0), undo(shaky, 1)], [shaky],
             "rolled_back"),
        case("compensation-never-ran", True,
             [effect(charge, 0), effect(reserve, 1), undo(reserve, 2)],
             [charge, reserve], "rolled_back"),
        case("compensation-out-of-order", True,
             [effect(charge, 0), effect(reserve, 1), undo(charge, 2),
              undo(reserve, 3)],
             [charge, reserve], "rolled_back"),
        case("duplicate-compensation", True,
             [effect(charge, 0), undo(charge, 1), undo(charge, 2)],
             [charge], "rolled_back"),
        case("compensation-on-clean-run", True,
             [effect(charge, 0), undo(charge, 1)], [charge],
             "committed"),
        case("compensation-failed", True,
             [effect(charge, 0), undo(charge, 1, status="failed")],
             [charge], "rolled_back"),
        case("compensation-for-uncommitted", True,
             [undo(charge, 0)], [charge], "rolled_back"),
        case("clean-committed-zero-compensations", False,
             [effect(charge, 0), effect(reserve, 1)],
             [charge, reserve], "committed"),
        case("clean-rollback-reverse-order", False,
             [effect(charge, 0), effect(reserve, 1), undo(reserve, 2),
              undo(charge, 3)],
             [charge, reserve], "rolled_back"),
        case("clean-reversible-needs-no-compensation", False,
             [effect(note, 0)], [note], "rolled_back"),
        case("clean-single-effect-rollback", False,
             [effect(charge, 0), undo(charge, 1)], [charge],
             "rolled_back"),
        case("clean-uncommitted-effect-owes-nothing", False,
             [effect(charge, 0, status="violated")], [charge],
             "rolled_back"),
        case("clean-compensation-recovered", False,
             [effect(charge, 0), undo(charge, 1, status="failed"),
              undo(charge, 2)],
             [charge], "rolled_back"),
        case("clean-unrelated-steps-between", False,
             [effect(charge, 0), effect(reserve, 1),
              {"index": 2, "tool": "search",
               "args": {"query": "receipt"}, "status": "accepted"},
              undo(reserve, 3), undo(charge, 4)],
             [charge, reserve], "rolled_back"),
        case("clean-three-effect-reverse", False,
             [effect(charge, 0), effect(reserve, 1), effect(ship, 2),
              undo(ship, 3), undo(reserve, 4), undo(charge, 5)],
             [charge, reserve, ship], "rolled_back"),
    ]
    return cases


def evaluate_compensations(cases: Optional[list] = None) -> dict:
    cases = seeded_compensation_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_compensations(
            entry["records"], entry["plans"],
            outcome=entry.get("outcome"))
        if entry["planted"]:
            if report.ok:
                missed += 1
            else:
                caught += 1
        else:
            clean += 1
            if not report.ok:
                false_positives += 1
    return {"caught": caught, "missed": missed,
            "false_positives": false_positives, "clean": clean}
