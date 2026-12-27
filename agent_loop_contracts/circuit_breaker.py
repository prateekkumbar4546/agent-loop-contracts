"""Circuit breaker contracts for failing dependencies.

Budget contracts cap total spend and stall detection catches a loop
cycling through legal states, but neither stops the retry storm: a
dependency starts failing, and the loop keeps calling it every step,
paying full price for each failure, crowding out the fallback path,
and hammering a service that is already down. Every call is locally
legal and under budget. The harm is cumulative, and a per-step check
cannot see it, because no single call is the problem.

The answer is the circuit breaker, stated as a contract. After a
declared number of consecutive failures the breaker opens and calls
are refused before they run, for a declared cooldown in steps. When
the cooldown passes the breaker is half-open: a small number of
probe calls are admitted, and their outcomes decide. Enough probe
successes close the breaker and normal traffic resumes. One probe
failure reopens it at once, with the cooldown grown by a backoff
factor up to a declared cap, so a dependency that keeps failing is
probed less and less often instead of on a fixed drumbeat. A success
in the closed state resets the consecutive failure count, so a
dependency that fails twice, recovers, and fails twice more never
trips a threshold of three.

``CircuitBreaker`` is the live gate for one dependency. ``admit``
decides whether a call may run and reserves the slot, and every
admission must be settled with ``record_success`` or
``record_failure``; an outcome with no admission behind it is
refused, so successes cannot be invented to close a breaker and
failures cannot be invented to trip one. ``call`` runs a callable
through the gate and settles it from the outcome, so a refused call
never executes. A late outcome from a call admitted before the
breaker tripped is named and ignored: it neither closes the breaker
nor extends the cooldown, since only a probe admitted after the
cooldown is evidence the dependency recovered. ``BreakerLedger``
holds one breaker per dependency and fails closed on a dependency
nobody registered. The step clock only moves forward per breaker,
so a stale clock cannot make a cooldown look finished.

``check_breakers`` grades a recorded run, trace, or record list
after the fact. A graded record names its dependency in ``args``,
or its tool is named in ``tools`` and the tool is the dependency,
and carries ``outcome`` as ``success`` or ``failure`` in ``args``
(or a boolean ``ok``). Findings name the exact failure:
``call_while_open``, ``probe_limit_exceeded``,
``unknown_dependency``, ``invalid_breaker_record``, and
``step_regression``. A success recorded while the breaker is open
is still a call that should have been refused, and it does not
close the breaker in the grading either. ``breaker_contract``
packages the grading as a trajectory contract.

Honest limits. The breaker only governs calls that pass through the
gate, here ``admit`` or ``call``, and grading only sees calls the
trace recorded with a dependency and an outcome. Outcomes are
trusted as recorded; wire them to the real result of the call, not
to model output. Step indexes are the cooldown clock, so a cooldown
in steps says nothing about wall time. An admitted probe that is
never settled holds its slot and the breaker stays half-open, so
settle every admission. Consecutive failures are the trip signal;
a dependency failing half its calls forever without three in a row
never trips, and choosing thresholds that match the dependency is
still on you. This proves calls stopped when the contract said
stop, not that the fallback path was wise.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")
STATES = ("closed", "open", "half_open")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


@dataclass(frozen=True)
class BreakerPolicy:
    """When a breaker trips, how long it rests, how it recovers.

    ``failure_threshold`` consecutive failures open the breaker.
    ``cooldown_steps`` is the first rest before a probe is admitted.
    In the half-open state at most ``half_open_probes`` probes are
    admitted, and ``success_threshold`` of them must succeed to
    close; one probe failure reopens immediately. Each reopening
    multiplies the cooldown by ``backoff_factor``, capped at
    ``max_cooldown_steps`` when set. A factor of 1.0 keeps the
    cooldown fixed.
    """

    failure_threshold: int = 3
    cooldown_steps: int = 5
    half_open_probes: int = 1
    success_threshold: int = 1
    backoff_factor: float = 2.0
    max_cooldown_steps: Optional[int] = None

    def __post_init__(self):
        for label, value in (
                ("failure_threshold", self.failure_threshold),
                ("cooldown_steps", self.cooldown_steps),
                ("half_open_probes", self.half_open_probes),
                ("success_threshold", self.success_threshold)):
            if not _is_int(value) or value < 1:
                raise ValueError("%s must be an integer >= 1" % label)
        if self.success_threshold > self.half_open_probes:
            raise ValueError(
                "success_threshold must not exceed half_open_probes, "
                "or the breaker could never close")
        if isinstance(self.backoff_factor, bool) or not isinstance(
                self.backoff_factor, (int, float)) \
                or not math.isfinite(self.backoff_factor) \
                or self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must be a number >= 1.0")
        if self.max_cooldown_steps is not None and (
                not _is_int(self.max_cooldown_steps)
                or self.max_cooldown_steps < self.cooldown_steps):
            raise ValueError(
                "max_cooldown_steps must be an integer >= "
                "cooldown_steps or None")

    def grown_cooldown(self, current: int) -> int:
        """The cooldown after a reopening, grown and capped."""
        grown = int(math.ceil(current * self.backoff_factor))
        grown = max(grown, current)
        if self.max_cooldown_steps is not None:
            grown = min(grown, self.max_cooldown_steps)
        return grown

    @property
    def fingerprint(self) -> str:
        material = repr(_canonical(self._contents()))
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]

    def _contents(self) -> dict:
        return {
            "failure_threshold": self.failure_threshold,
            "cooldown_steps": self.cooldown_steps,
            "half_open_probes": self.half_open_probes,
            "success_threshold": self.success_threshold,
            "backoff_factor": float(self.backoff_factor),
            "max_cooldown_steps": self.max_cooldown_steps,
        }

    def to_dict(self) -> dict:
        data = self._contents()
        data["fingerprint"] = self.fingerprint
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "BreakerPolicy":
        if not isinstance(data, dict):
            raise ValueError("breaker policy must be a dict")
        allowed = {"failure_threshold", "cooldown_steps",
                   "half_open_probes", "success_threshold",
                   "backoff_factor", "max_cooldown_steps",
                   "fingerprint"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                "unknown breaker policy fields: %r" % sorted(unknown))
        policy = cls(
            failure_threshold=data.get("failure_threshold", 3),
            cooldown_steps=data.get("cooldown_steps", 5),
            half_open_probes=data.get("half_open_probes", 1),
            success_threshold=data.get("success_threshold", 1),
            backoff_factor=data.get("backoff_factor", 2.0),
            max_cooldown_steps=data.get("max_cooldown_steps"),
        )
        if "fingerprint" in data \
                and data["fingerprint"] != policy.fingerprint:
            raise ValueError(
                "breaker policy fingerprint does not match contents")
        return policy


@dataclass(frozen=True)
class BreakerFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    dependency: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"  # error or info

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "dependency": self.dependency, "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class BreakerDecision:
    """The verdict for one admission, outcome, or gated call.

    ``allowed`` means the call was admitted, or the outcome was
    accepted as evidence. A call that ran and failed was allowed;
    its ``kind`` says how it ended.
    """

    allowed: bool
    kind: str
    message: str
    dependency: Optional[str] = None
    state: Optional[str] = None
    retry_step: Optional[int] = None
    consecutive_failures: int = 0
    result: Any = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "dependency": self.dependency, "state": self.state,
                "retry_step": self.retry_step,
                "consecutive_failures": self.consecutive_failures}


@dataclass
class BreakerReport:
    verdict: str
    findings: tuple = ()
    calls_checked: int = 0
    admitted_calls: int = 0
    refused_calls: int = 0
    successes: int = 0
    failures: int = 0
    trips: int = 0
    reopens: int = 0
    closes: int = 0
    dependencies: tuple = ()
    final_states: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict() for f in self.findings],
                "calls_checked": self.calls_checked,
                "admitted_calls": self.admitted_calls,
                "refused_calls": self.refused_calls,
                "successes": self.successes,
                "failures": self.failures,
                "trips": self.trips, "reopens": self.reopens,
                "closes": self.closes,
                "dependencies": list(self.dependencies),
                "final_states": dict(self.final_states)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "calls checked: %d, admitted: %d, refused: %d, "
            "trips: %d, reopens: %d, closes: %d" % (
                self.calls_checked, self.admitted_calls,
                self.refused_calls, self.trips, self.reopens,
                self.closes),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity, finding.kind,
                finding.message))
        return "\n".join(lines)


class CircuitBreaker:
    """The live gate for one dependency.

    ``admit`` reserves a slot, ``record_success`` and
    ``record_failure`` settle it, and ``call`` does all three around
    a callable. Refused calls never run their callable.
    """

    def __init__(self, dependency: str,
                 policy: Optional[BreakerPolicy] = None):
        if not _is_name(dependency):
            raise ValueError("dependency must be a non-empty string")
        if policy is not None and not isinstance(policy, BreakerPolicy):
            raise ValueError("policy must be a BreakerPolicy")
        self.dependency = dependency
        self.policy = policy if policy is not None else BreakerPolicy()
        self._state = "closed"
        self._consecutive_failures = 0
        self._pending = 0
        self._probes_used = 0
        self._probe_successes = 0
        self._opened_step = None
        self._retry_step = None
        self._cooldown = self.policy.cooldown_steps
        self._last_step = None

    @property
    def state(self) -> str:
        """The stored state. See ``state_at`` for cooldown expiry."""
        return self._state

    def state_at(self, step: int) -> str:
        """The state a call arriving at ``step`` would meet."""
        if self._state == "open" and self._retry_step is not None \
                and step >= self._retry_step:
            return "half_open"
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def retry_step(self) -> Optional[int]:
        return self._retry_step if self._state == "open" else None

    def snapshot(self) -> dict:
        return {
            "dependency": self.dependency,
            "state": self._state,
            "consecutive_failures": self._consecutive_failures,
            "pending_calls": self._pending,
            "probes_used": self._probes_used,
            "probe_successes": self._probe_successes,
            "opened_step": self._opened_step,
            "retry_step": self.retry_step,
            "cooldown_steps": self._cooldown,
            "policy": self.policy.to_dict(),
        }

    def _decision(self, allowed, kind, message, result=None):
        return BreakerDecision(
            allowed, kind, message, dependency=self.dependency,
            state=self._state, retry_step=self.retry_step,
            consecutive_failures=self._consecutive_failures,
            result=result)

    def _check_step(self, step):
        """A refusal decision when the step is unusable, else None."""
        if not _is_int(step) or step < 0:
            return self._decision(
                False, "invalid_request",
                "step must be an integer >= 0")
        if self._last_step is not None and step < self._last_step:
            return self._decision(
                False, "step_regression",
                "step %d for dependency %r is earlier than step %d "
                "already seen; a stale clock makes a cooldown look "
                "finished" % (step, self.dependency, self._last_step))
        self._last_step = step
        return None

    def admit(self, step: int) -> BreakerDecision:
        """Decide whether a call may run, and reserve its slot."""
        refusal = self._check_step(step)
        if refusal:
            return refusal
        if self._state == "open":
            if step < self._retry_step:
                return self._decision(
                    False, "circuit_open",
                    "breaker for %r is open after %d consecutive "
                    "failures; calls are refused until step %d, "
                    "when a probe may test recovery"
                    % (self.dependency, self._consecutive_failures,
                       self._retry_step))
            self._state = "half_open"
            self._probes_used = 0
            self._probe_successes = 0
        if self._state == "half_open":
            if self._probes_used >= self.policy.half_open_probes:
                return self._decision(
                    False, "probe_limit_reached",
                    "breaker for %r is half-open and its %d probe "
                    "slot(s) are already spoken for; wait for a "
                    "probe outcome before calling again"
                    % (self.dependency, self.policy.half_open_probes))
            self._probes_used += 1
            self._pending += 1
            return self._decision(
                True, "probe_allowed",
                "probe %d of %d admitted for %r; its outcome "
                "decides whether the breaker closes or reopens"
                % (self._probes_used, self.policy.half_open_probes,
                   self.dependency))
        self._pending += 1
        return self._decision(
            True, "call_allowed",
            "breaker for %r is closed; call admitted"
            % self.dependency)

    def _settle(self, step: int, succeeded: bool) -> BreakerDecision:
        refusal = self._check_step(step)
        if refusal:
            return refusal
        if self._pending < 1:
            return self._decision(
                False, "no_pending_call",
                "outcome reported for %r with no admitted call "
                "behind it; admit first, so outcomes cannot be "
                "invented to trip or close the breaker"
                % self.dependency)
        self._pending -= 1
        if self._state == "open":
            return self._decision(
                False, "late_outcome_ignored",
                "late %s for %r from a call admitted before the "
                "breaker opened; it neither closes the breaker nor "
                "extends the cooldown, which still ends at step %d"
                % ("success" if succeeded else "failure",
                   self.dependency, self._retry_step))
        if self._state == "half_open":
            if not succeeded:
                self._cooldown = self.policy.grown_cooldown(
                    self._cooldown)
                self._state = "open"
                self._opened_step = step
                self._retry_step = step + self._cooldown
                self._consecutive_failures += 1
                return self._decision(
                    True, "breaker_reopened",
                    "probe of %r failed, so the breaker reopens "
                    "at once with the cooldown grown to %d steps; "
                    "next probe at step %d"
                    % (self.dependency, self._cooldown,
                       self._retry_step))
            self._probe_successes += 1
            if self._probe_successes >= self.policy.success_threshold:
                self._state = "closed"
                self._consecutive_failures = 0
                self._cooldown = self.policy.cooldown_steps
                self._opened_step = None
                self._retry_step = None
                self._probes_used = 0
                self._probe_successes = 0
                return self._decision(
                    True, "breaker_closed",
                    "probe of %r succeeded %d time(s), so the "
                    "breaker closes and normal calls resume"
                    % (self.dependency,
                       self.policy.success_threshold))
            return self._decision(
                True, "probe_succeeded",
                "probe of %r succeeded (%d of %d needed to close)"
                % (self.dependency, self._probe_successes,
                   self.policy.success_threshold))
        if succeeded:
            self._consecutive_failures = 0
            return self._decision(
                True, "call_succeeded",
                "call to %r succeeded; consecutive failure count "
                "reset" % self.dependency)
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.policy.failure_threshold:
            self._state = "open"
            self._opened_step = step
            self._retry_step = step + self._cooldown
            return self._decision(
                True, "breaker_tripped",
                "call to %r failed %d times in a row, so the "
                "breaker opens; calls are refused until step %d, "
                "when a probe may test recovery"
                % (self.dependency, self._consecutive_failures,
                   self._retry_step))
        return self._decision(
            True, "call_failed",
            "call to %r failed (%d of %d consecutive failures "
            "before the breaker opens)"
            % (self.dependency, self._consecutive_failures,
               self.policy.failure_threshold))

    def record_success(self, step: int) -> BreakerDecision:
        """Settle one admitted call as a success."""
        return self._settle(step, True)

    def record_failure(self, step: int) -> BreakerDecision:
        """Settle one admitted call as a failure."""
        return self._settle(step, False)

    def call(self, step: int,
             apply: Optional[Callable[[], Any]] = None
             ) -> BreakerDecision:
        """Run ``apply`` through the gate and settle its outcome.

        A refused call never runs ``apply``. An ``apply`` that
        raises counts as a failure and the exception is reported in
        the decision, not re-raised. Without ``apply`` this only
        admits, and the caller must settle with ``record_success``
        or ``record_failure``.
        """
        decision = self.admit(step)
        if not decision.allowed or apply is None:
            return decision
        try:
            result = apply()
        except Exception as exc:
            settled = self.record_failure(step)
            return BreakerDecision(
                True, settled.kind,
                "%s (call raised %s: %s)"
                % (settled.message, type(exc).__name__, exc),
                dependency=self.dependency, state=settled.state,
                retry_step=settled.retry_step,
                consecutive_failures=settled.consecutive_failures)
        settled = self.record_success(step)
        return BreakerDecision(
            True, settled.kind, settled.message,
            dependency=self.dependency, state=settled.state,
            retry_step=settled.retry_step,
            consecutive_failures=settled.consecutive_failures,
            result=result)

    def reset(self, step: int) -> BreakerDecision:
        """Operator reset to closed, clearing every counter.

        This is a trusted operator action, not something the loop
        should reach for on its own; a reset breaker has no memory
        of the failures that opened it.
        """
        refusal = self._check_step(step)
        if refusal:
            return refusal
        self._state = "closed"
        self._consecutive_failures = 0
        self._pending = 0
        self._probes_used = 0
        self._probe_successes = 0
        self._opened_step = None
        self._retry_step = None
        self._cooldown = self.policy.cooldown_steps
        return self._decision(
            True, "breaker_reset",
            "breaker for %r reset to closed by the operator; "
            "failure history cleared" % self.dependency)


class BreakerLedger:
    """One breaker per dependency, failing closed on the unknown.

    Register each dependency with its policy, or pass a
    ``default_policy`` to admit new dependencies under it. A call
    naming a dependency with neither is refused by name instead of
    silently running unguarded.
    """

    def __init__(self, default_policy: Optional[BreakerPolicy] = None):
        if default_policy is not None and not isinstance(
                default_policy, BreakerPolicy):
            raise ValueError("default_policy must be a BreakerPolicy")
        self.default_policy = default_policy
        self._breakers = {}

    def register(self, dependency: str,
                 policy: Optional[BreakerPolicy] = None
                 ) -> CircuitBreaker:
        if dependency in self._breakers:
            raise ValueError(
                "dependency %r is already registered; refusing to "
                "swap its policy silently" % dependency)
        breaker = CircuitBreaker(dependency, policy)
        self._breakers[dependency] = breaker
        return breaker

    def get(self, dependency: str) -> Optional[CircuitBreaker]:
        return self._breakers.get(dependency)

    def dependencies(self) -> tuple:
        return tuple(sorted(self._breakers))

    def _resolve(self, dependency):
        """(breaker, refusal) for one dependency name."""
        if not _is_name(dependency):
            return None, BreakerDecision(
                False, "invalid_request",
                "dependency must be a non-empty string")
        breaker = self._breakers.get(dependency)
        if breaker is None and self.default_policy is not None:
            breaker = self.register(dependency, self.default_policy)
        if breaker is None:
            return None, BreakerDecision(
                False, "unknown_dependency",
                "no breaker is registered for dependency %r and "
                "no default policy was declared, so the call is "
                "refused instead of running unguarded" % dependency,
                dependency=dependency)
        return breaker, None

    def admit(self, dependency: str, step: int) -> BreakerDecision:
        breaker, refusal = self._resolve(dependency)
        return refusal if refusal else breaker.admit(step)

    def record_success(self, dependency: str,
                       step: int) -> BreakerDecision:
        breaker, refusal = self._resolve(dependency)
        return refusal if refusal else breaker.record_success(step)

    def record_failure(self, dependency: str,
                       step: int) -> BreakerDecision:
        breaker, refusal = self._resolve(dependency)
        return refusal if refusal else breaker.record_failure(step)

    def call(self, dependency: str, step: int,
             apply: Optional[Callable[[], Any]] = None
             ) -> BreakerDecision:
        breaker, refusal = self._resolve(dependency)
        return refusal if refusal else breaker.call(step, apply)

    def snapshot(self) -> dict:
        return {name: self._breakers[name].snapshot()
                for name in self.dependencies()}


def _normalise_tools(tools):
    if tools is None:
        return None
    if isinstance(tools, str):
        return (tools,)
    return tuple(tools)


def _policy_for(policies, dependency):
    """(policy, known) for one dependency under ``policies``."""
    if policies is None:
        return BreakerPolicy(), True
    if isinstance(policies, BreakerPolicy):
        return policies, True
    if isinstance(policies, dict):
        if dependency not in policies:
            return None, False
        policy = policies[dependency]
        if isinstance(policy, dict):
            policy = BreakerPolicy.from_dict(policy)
        return policy, True
    raise ValueError(
        "policies must be a BreakerPolicy, a dict of dependency "
        "to policy, or None")


def _outcome_of(args):
    """True for success, False for failure, None when undeclared."""
    outcome = args.get("outcome")
    if outcome == "success":
        return True
    if outcome == "failure":
        return False
    ok = args.get("ok")
    if isinstance(ok, bool):
        return ok
    return None


def check_breakers(source: Any, policies: Any = None,
                   tools: Optional[Iterable[str]] = None,
                   include_statuses: Optional[Iterable[str]] = None
                   ) -> BreakerReport:
    """Grade recorded calls against circuit breaker policies.

    ``source`` is a run, a trace dict, or a record list. A record
    is graded when its tool is named in ``tools`` (the tool is the
    dependency unless ``args`` names one) or, without ``tools``,
    when ``args`` names a ``dependency``. Each graded record must
    carry ``outcome`` as ``success`` or ``failure`` in ``args``, or
    a boolean ``ok``. Records count when their status is accepted
    or repaired, or when they carry no status. ``policies`` is one
    ``BreakerPolicy`` for every dependency, a dict of dependency
    to policy, or None for the default policy everywhere. Step
    indexes are the cooldown clock.
    """
    graded_tools = _normalise_tools(tools)
    statuses = tuple(include_statuses) if include_statuses is not None \
        else DEFAULT_STATUSES
    findings = []
    breakers = {}
    last_step = {}
    calls = admitted = refused = successes = failures = 0
    trips = reopens = closes = 0

    def finding(kind, message, step, dependency, tool):
        findings.append(BreakerFinding(
            kind, "step %d: %s" % (step, message), step_index=step,
            dependency=dependency if _is_name(dependency) else None,
            tool=tool))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        dependency = args.get("dependency")
        if graded_tools is not None:
            if tool not in graded_tools:
                continue
            if not _is_name(dependency):
                dependency = tool
        elif not _is_name(dependency):
            continue
        index = _field(record, "index")
        step = index if _is_int(index) else position
        calls += 1
        if not _is_name(dependency):
            finding("invalid_breaker_record",
                    "graded record names no usable dependency",
                    step, dependency, tool)
            continue
        policy, known = _policy_for(policies, dependency)
        if not known:
            finding("unknown_dependency",
                    "call to dependency %r has no declared breaker "
                    "policy, so nothing governed it" % dependency,
                    step, dependency, tool)
            continue
        outcome = _outcome_of(args)
        if outcome is None:
            finding("invalid_breaker_record",
                    "call to dependency %r records no outcome as "
                    "success or failure, so the breaker cannot "
                    "learn from it" % dependency,
                    step, dependency, tool)
            continue
        breaker = breakers.get(dependency)
        if breaker is None:
            breaker = CircuitBreaker(dependency, policy)
            breakers[dependency] = breaker
        last_step[dependency] = step
        decision = breaker.admit(step)
        if not decision.allowed:
            refused += 1
            if decision.kind == "circuit_open":
                finding("call_while_open",
                        "call to %r ran while its breaker was open "
                        "and should have been refused until step "
                        "%d; its recorded %s does not close the "
                        "breaker, since only a probe admitted "
                        "after the cooldown is evidence of recovery"
                        % (dependency, decision.retry_step,
                           "success" if outcome else "failure"),
                        step, dependency, tool)
            elif decision.kind == "probe_limit_reached":
                finding("probe_limit_exceeded",
                        "call to %r ran while its breaker was "
                        "half-open with every probe slot already "
                        "spoken for" % dependency,
                        step, dependency, tool)
            else:
                finding(decision.kind, decision.message, step,
                        dependency, tool)
            continue
        admitted += 1
        before = breaker.state
        settled = breaker.record_success(step) if outcome \
            else breaker.record_failure(step)
        if outcome:
            successes += 1
        else:
            failures += 1
        if settled.kind == "breaker_tripped":
            trips += 1
        elif settled.kind == "breaker_reopened":
            reopens += 1
        elif settled.kind == "breaker_closed":
            closes += 1
        elif before == "half_open" and settled.state == "open":
            reopens += 1

    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    final_states = {
        name: breakers[name].state_at(last_step.get(name, 0))
        for name in sorted(breakers)}
    return BreakerReport(
        verdict, tuple(findings), calls, admitted, refused,
        successes, failures, trips, reopens, closes,
        tuple(sorted(breakers)), final_states)


def breaker_contract(policies: Any = None,
                     tools: Optional[Iterable[str]] = None,
                     name: str = "circuit-breaker"
                     ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded call so far: no call stands while its
    dependency breaker is open, and no probe runs before its
    cooldown passes. When the step function fires the call itself,
    gate with ``CircuitBreaker.call`` before dispatch instead,
    since the trajectory form can only grade a call that already
    ran.
    """
    graded = _normalise_tools(tools)

    def predicate(records):
        report = check_breakers(records, policies=policies,
                                tools=graded)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a call ran while its dependency circuit breaker "
                "was open")


def seeded_breaker_cases() -> list:
    """Labelled synthetic cases: planted breaks and clean near misses."""
    base = BreakerPolicy(failure_threshold=3, cooldown_steps=5)

    def call(index, outcome, dependency="payments"):
        return {"index": index, "tool": "call_dependency",
                "args": {"dependency": dependency,
                         "outcome": outcome},
                "status": "accepted"}

    def fail(index, dependency="payments"):
        return call(index, "failure", dependency)

    def ok(index, dependency="payments"):
        return call(index, "success", dependency)

    def case(name, planted, records, policies=None):
        return {"name": name, "planted": planted, "records": records,
                "policies": base if policies is None else policies}

    trip = [fail(0), fail(1), fail(2)]  # opens, retry at step 7
    cases = [
        case("call-while-open", True, trip + [ok(3)]),
        case("probe-before-cooldown", True, trip + [fail(6)]),
        case("call-before-escalated-cooldown", True,
             trip + [fail(7), ok(16)]),  # reopened, retry at 17
        case("success-while-open-claims-close", True,
             trip + [ok(3), ok(4)]),
        case("unknown-dependency", True,
             [ok(0, "shipping")], policies={"payments": base}),
        case("invalid-outcome", True,
             [{"index": 0, "tool": "call_dependency",
               "args": {"dependency": "payments",
                        "outcome": "timeout"},
               "status": "accepted"}]),
        case("threshold-exact-then-call", True,
             [fail(0), fail(1), fail(2)],
             policies=BreakerPolicy(failure_threshold=2,
                                    cooldown_steps=5)),
        case("other-dependency-does-not-reset", True,
             [fail(0), fail(1, "shipping"), fail(2), fail(3),
              ok(4)],
             policies={"payments": base, "shipping": base}),
        case("step-regression", True, [ok(5), ok(3)]),
        case("clean-below-threshold-success-resets", False,
             [fail(0), fail(1), ok(2), fail(3), fail(4), ok(5)]),
        case("clean-trip-wait-probe-close", False,
             trip + [ok(7), ok(8)]),
        case("clean-escalated-cooldown-respected", False,
             trip + [fail(7), ok(17), ok(18)]),
        case("clean-two-dependencies-independent", False,
             trip + [ok(3, "shipping"), ok(4, "shipping")],
             policies={"payments": base, "shipping": base}),
        case("clean-two-probe-close", False,
             trip + [ok(7), ok(8), ok(9)],
             policies=BreakerPolicy(failure_threshold=3,
                                    cooldown_steps=5,
                                    half_open_probes=2,
                                    success_threshold=2)),
        case("clean-fixed-cooldown-no-backoff", False,
             trip + [fail(7), ok(12)],
             policies=BreakerPolicy(failure_threshold=3,
                                    cooldown_steps=5,
                                    backoff_factor=1.0)),
        case("clean-single-failure-then-success", False,
             [fail(0), ok(1), ok(2)]),
        case("clean-trip-then-silence", False, list(trip)),
        case("clean-probe-at-retry-step", False,
             [fail(0), ok(5), ok(6)],
             policies=BreakerPolicy(failure_threshold=1,
                                    cooldown_steps=5)),
    ]
    return cases


def evaluate_breakers(cases: Optional[list] = None) -> dict:
    cases = seeded_breaker_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_breakers(entry["records"],
                                policies=entry.get("policies"))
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
