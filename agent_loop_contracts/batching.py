"""Continuous batching contracts for inference serving.

A continuous batching scheduler admits requests into a
running batch, prefills their prompts, decodes one token
per request per step, and frees slots as requests finish,
so new work joins without waiting for a whole batch to
drain. The scheduler is where serving fairness lives, and
it fails quietly. A batch scheduled past the declared
sequence cap or token budget oversubscribes the step the
capacity plan was priced on. A later arrival admitted
again and again ahead of an earlier one starves the
earlier request while every aggregate throughput number
looks healthy. A slot left idle while a request waits
that would have fit burns the capacity the queue is
waiting for. A running request dropped from the next
step without a finish or a preemption record stops
making progress and nobody is told. A preempted request
resumed by decoding before its context is rebuilt under
recompute preemption attends over cache that no longer
exists, and a finish claiming more output tokens than
decode steps ever produced publishes tokens the model
never emitted.

The mechanism here is an arrival, step, and abort record
stream checked against a declared policy. The policy
requires the two numbers every scheduler is configured
with, the maximum running sequences and the maximum
batched tokens per step, because capacity is meaningless
without the caps its owner chose. The fairness switches
are declared or not judged: a starvation bound on steps
spent waiting, a bypass bound on how many later arrivals
may be admitted ahead of a waiting request, work
conservation so an idle slot that the head of the queue
would fit is refused, preempted requests resumed before
new admissions, and a per request preemption bound.
Chunked prefill may be declared, in which case a prompt
may be prefilled over several steps; without it a
prefill must complete the prompt in one step, and a
prompt longer than the whole token budget is refused at
arrival because it could never be admitted. Preemption
mode is declared as recompute, the default, where the
cache is discarded and prompt plus generated tokens must
be prefilled again before decoding resumes, or swap,
where the cache is preserved and decoding resumes
directly. Output tokens are counted from decode steps
across preemptions, so a finish claim must match the
tokens actually generated, and a declared per request
output limit binds whether or not the request finishes.

``BatchingPolicy`` declares the shape. Policies serialise
with ``to_dict`` and ``from_dict``, unknown fields
rejected, fingerprint verified against contents.

``BatchingLedger`` is the live gate. ``verify_arrival``,
``verify_step``, and ``verify_abort`` check one record
and either accept it, advancing the scheduler state, or
refuse it naming every break found. The ``audit_``
variants run the same checks without mutating anything.
Refusals mutate nothing except the checked and rejected
counters, totals count accepted records only, and the
step clock only moves forward.

``check_batching`` grades a recorded run, trace, or
record list after the fact. Records name
``batch_arrival``, ``batch_step``, or ``batch_abort``, or
carry an ``action`` of arrive, step, or abort in
``args``, nested under ``args["batching"]`` or flat.
Findings name the failure, and ``batching_contract``
packages the grading as a trajectory contract.

Honest limits. These contracts grade recorded scheduling
decisions, not the scheduler. A request nobody recorded
arriving cannot be starved in the record, and a step
whose scheduled list omits a request the hardware ran
passes the capacity checks it should have failed. The
declared semantics are one coherent variant, not every
serving stack: admission is first come first served with
a declared bypass allowance, so priority, shortest job,
or tenant weighted schedulers will not match this shape
and should not be graded as if they declared it. Decode
is one token per scheduled request per step and prefill
produces no output token, so speculative decoding and
stacks that count the prefill token as the first output
token need their counts stated on that basis. Running
continuity is judged between consecutive step indices;
a trace that samples steps cannot prove a request was
not dropped between samples. Work conservation judges
the head of the waiting queue only, so a head that does
not fit may block later requests that would, within the
declared bypass bound. Preemption is judged on its
recorded consequences, not its cause: key value cache
pressure, block counts, and memory headroom are not
modelled here, and a preempted request waiting to resume
is governed by the starvation and resume order rules,
not by the idle slot rule. Nothing here judges whether
the caps were well chosen, whether a finished text is
good, or whether finishing was early; end of sequence
is the caller's record.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _fingerprint(contents: dict) -> str:
    return hashlib.sha256(
        repr(_canonical(contents)).encode("utf-8")
    ).hexdigest()[:16]


@dataclass(frozen=True)
class BatchingPolicy:
    """The declared continuous batching shape.

    ``max_running`` caps sequences scheduled in one step
    and ``max_batched_tokens`` caps prefill plus decode
    tokens in one step. ``max_wait_steps`` bounds steps
    spent waiting for admission or resume.
    ``max_bypass`` bounds how many later arrivals may be
    admitted ahead of one waiting request; zero is strict
    first come first served admission.
    ``require_work_conserving`` refuses an idle slot the
    head of the waiting queue would fit.
    ``chunked_prefill`` allows a prompt to be prefilled
    over several steps. ``preemption_mode`` is
    ``recompute``, where prompt plus generated tokens
    must be prefilled again before decoding resumes, or
    ``swap``, where decoding resumes directly.
    ``require_preempted_first`` resumes preempted
    requests before admitting new ones.
    ``max_preemptions_per_request`` bounds preemptions
    of one request. ``model_version`` pins the version
    every record must name.
    """

    max_running: int
    max_batched_tokens: int
    max_wait_steps: Optional[int] = None
    max_bypass: Optional[int] = None
    require_work_conserving: bool = False
    chunked_prefill: bool = False
    preemption_mode: str = "recompute"
    require_preempted_first: bool = False
    max_preemptions_per_request: Optional[int] = None
    model_version: Optional[str] = None

    def __post_init__(self):
        if not _is_int(self.max_running) \
                or self.max_running < 1:
            raise ValueError(
                "max_running must be an integer >= 1")
        if not _is_int(self.max_batched_tokens) \
                or self.max_batched_tokens < 1:
            raise ValueError(
                "max_batched_tokens must be an integer "
                ">= 1")
        if self.max_wait_steps is not None and (
                not _is_int(self.max_wait_steps)
                or self.max_wait_steps < 0):
            raise ValueError(
                "max_wait_steps must be an integer >= 0 "
                "or None")
        if self.max_bypass is not None and (
                not _is_int(self.max_bypass)
                or self.max_bypass < 0):
            raise ValueError(
                "max_bypass must be an integer >= 0 "
                "or None")
        for name in ("require_work_conserving",
                     "chunked_prefill",
                     "require_preempted_first"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(
                    "%s must be a bool" % name)
        if self.preemption_mode not in ("recompute",
                                        "swap"):
            raise ValueError(
                "preemption_mode must be recompute or "
                "swap")
        if self.max_preemptions_per_request is not None \
                and (not _is_int(
                    self.max_preemptions_per_request)
                     or self.max_preemptions_per_request
                     < 0):
            raise ValueError(
                "max_preemptions_per_request must be an "
                "integer >= 0 or None")
        if self.model_version is not None and (
                not isinstance(self.model_version, str)
                or not self.model_version):
            raise ValueError(
                "model_version must be a non-empty string "
                "or None")

    def _contents(self) -> dict:
        return {
            "max_running": self.max_running,
            "max_batched_tokens": self.max_batched_tokens,
            "max_wait_steps": self.max_wait_steps,
            "max_bypass": self.max_bypass,
            "require_work_conserving":
                self.require_work_conserving,
            "chunked_prefill": self.chunked_prefill,
            "preemption_mode": self.preemption_mode,
            "require_preempted_first":
                self.require_preempted_first,
            "max_preemptions_per_request":
                self.max_preemptions_per_request,
            "model_version": self.model_version,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "BatchingPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(max_running=1,
                       max_batched_tokens=1)._contents()
        unknown = set(data) - set(defaults) \
            - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        for name in ("max_running", "max_batched_tokens"):
            if name not in data:
                raise ValueError(
                    "policy needs %s" % name)
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint(contents):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class BatchingFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    request_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "request_id": self.request_id,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class BatchingDecision:
    """The verdict for one arrival, step, or abort."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    request_id: Optional[str] = None
    at: Optional[int] = None
    running: int = 0
    batched_tokens: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    waiting: int = 0
    admitted: int = 0
    finished: int = 0
    preempted: int = 0
    oldest_wait_steps: Optional[int] = None
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed,
                "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict()
                             for f in self.findings],
                "request_id": self.request_id,
                "at": self.at,
                "running": self.running,
                "batched_tokens": self.batched_tokens,
                "prefill_tokens": self.prefill_tokens,
                "decode_tokens": self.decode_tokens,
                "waiting": self.waiting,
                "admitted": self.admitted,
                "finished": self.finished,
                "preempted": self.preempted,
                "oldest_wait_steps":
                    self.oldest_wait_steps,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class BatchingReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    requests_admitted: int = 0
    requests_finished: int = 0

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings
                if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict()
                             for f in self.findings],
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected,
                "requests_admitted":
                    self.requests_admitted,
                "requests_finished":
                    self.requests_finished}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "requests admitted: %d, finished: %d"
            % (self.requests_admitted,
               self.requests_finished),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _rows(value: Any, label: str) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        raise ValueError("%s must be a list" % label)
    try:
        rows = list(value)
    except TypeError:
        raise ValueError("%s must be a list" % label)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(
                "%s entries must be dicts" % label)
    return rows


class BatchingLedger:
    """The live gate for continuous batching records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. Each request carries
    its arrival order, prefill progress, generated token
    count, bypass and preemption counts, and waiting
    episode start, set by the last accepted record. A
    finished or aborted request refuses further
    scheduling.
    """

    def __init__(self, policy: BatchingPolicy):
        if not isinstance(policy, BatchingPolicy):
            raise ValueError(
                "policy must be a BatchingPolicy")
        self.policy = policy
        self._requests: dict = {}
        self._order = 0
        self._seen_steps: set = set()
        self._last_step: Optional[int] = None
        self._prev_step_at: Optional[int] = None
        self._prev_scheduled: tuple = ()
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.requests_admitted = 0
        self.requests_finished = 0

    def _decision(self, allowed, kind, message, **kw):
        return BatchingDecision(
            allowed=allowed, kind=kind, message=message,
            records_checked=self.checked,
            records_accepted=self.accepted,
            records_rejected=self.rejected, **kw)

    def _gate(self, at, request_id=None, is_step=False):
        if request_id is not None and (
                not isinstance(request_id, str)
                or not request_id):
            raise ValueError(
                "request_id must be a non-empty string")
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            return BatchingFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, request_id=request_id)
        self._last_step = at
        if is_step and at in self._seen_steps:
            self.rejected += 1
            return BatchingFinding(
                "duplicate_step",
                "step %d was already recorded; each "
                "scheduler step needs its own index" % at,
                step_index=at)
        return None

    def _check_model(self, add, model_version):
        if self.policy.model_version is not None \
                and model_version \
                != self.policy.model_version:
            add("model_version_mismatch",
                "record names model version %r against "
                "the declared %r"
                % (model_version,
                   self.policy.model_version))

    def _waiting_stats(self, requests, at):
        waiting = [r for r in requests.values()
                   if r["status"] in ("waiting",
                                      "preempted")]
        oldest = None
        if waiting:
            oldest = max(at - r["waiting_since"]
                         for r in waiting)
        return len(waiting), oldest

    # Arrival records.

    def _evaluate_arrival(self, request_id, at,
                          prompt_tokens,
                          max_output_tokens,
                          model_version):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(BatchingFinding(
                kind, message, step_index=at,
                request_id=request_id))

        requests = copy.deepcopy(self._requests)
        self._check_model(add, model_version)
        if request_id in requests:
            add("duplicate_arrival",
                "request %r arrived twice; request ids "
                "are admitted once" % request_id)
        if not _is_int(prompt_tokens) \
                or prompt_tokens < 1:
            add("invalid_prompt_tokens",
                "request %r claims prompt_tokens %r; it "
                "must be an integer >= 1"
                % (request_id, prompt_tokens))
        elif not policy.chunked_prefill and \
                prompt_tokens > policy.max_batched_tokens:
            add("prompt_exceeds_token_budget",
                "request %r has a %d token prompt against "
                "a %d token step budget with no chunked "
                "prefill declared; it could never be "
                "admitted"
                % (request_id, prompt_tokens,
                   policy.max_batched_tokens))
        if max_output_tokens is not None and (
                not _is_int(max_output_tokens)
                or max_output_tokens < 1):
            add("invalid_max_output_tokens",
                "request %r claims max_output_tokens %r; "
                "it must be an integer >= 1 or None"
                % (request_id, max_output_tokens))
        if not findings:
            requests[request_id] = {
                "order": self._order,
                "arrival": at,
                "prompt_tokens": prompt_tokens,
                "max_output_tokens": max_output_tokens,
                "status": "waiting",
                "prefilled": 0,
                "prefill_target": prompt_tokens,
                "generated": 0,
                "bypasses": 0,
                "preemptions": 0,
                "waiting_since": at,
                "ever_admitted": False,
            }
        waiting, oldest = self._waiting_stats(requests, at)
        stats = {"waiting": waiting,
                 "oldest_wait_steps": oldest}
        return findings, stats, requests

    def audit_arrival(self, request_id, at, prompt_tokens,
                      max_output_tokens=None,
                      model_version=None
                      ) -> BatchingDecision:
        """Grade an arrival without mutating anything."""
        findings, stats, _ = self._evaluate_arrival(
            request_id, at, prompt_tokens,
            max_output_tokens, model_version)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "arrival of %r accepted" % request_id
            if allowed else findings[0].message,
            findings=tuple(findings),
            request_id=request_id, at=at, **stats)

    def verify_arrival(self, request_id, at, prompt_tokens,
                       max_output_tokens=None,
                       model_version=None
                       ) -> BatchingDecision:
        blocked = self._gate(at, request_id)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                findings=(blocked,),
                request_id=request_id, at=at)
        findings, stats, requests = \
            self._evaluate_arrival(
                request_id, at, prompt_tokens,
                max_output_tokens, model_version)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message,
                findings=tuple(findings),
                request_id=request_id, at=at, **stats)
        self._requests = requests
        self._order += 1
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "arrival accepted: %r waits with a %d token "
            "prompt" % (request_id, prompt_tokens),
            request_id=request_id, at=at, **stats)

    # Abort records.

    def _evaluate_abort(self, request_id, at,
                        model_version):
        findings = []

        def add(kind, message):
            findings.append(BatchingFinding(
                kind, message, step_index=at,
                request_id=request_id))

        requests = copy.deepcopy(self._requests)
        self._check_model(add, model_version)
        state = requests.get(request_id)
        if state is None:
            add("unknown_request",
                "abort names request %r, which never "
                "arrived" % request_id)
        elif state["status"] in ("finished", "aborted"):
            add("request_not_active",
                "abort names request %r, which already "
                "%s" % (request_id, state["status"]))
        if not findings:
            state["status"] = "aborted"
        waiting, oldest = self._waiting_stats(requests, at)
        stats = {"waiting": waiting,
                 "oldest_wait_steps": oldest}
        return findings, stats, requests

    def audit_abort(self, request_id, at,
                    model_version=None
                    ) -> BatchingDecision:
        """Grade an abort without mutating anything."""
        findings, stats, _ = self._evaluate_abort(
            request_id, at, model_version)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "abort of %r accepted" % request_id
            if allowed else findings[0].message,
            findings=tuple(findings),
            request_id=request_id, at=at, **stats)

    def verify_abort(self, request_id, at,
                     model_version=None
                     ) -> BatchingDecision:
        blocked = self._gate(at, request_id)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                findings=(blocked,),
                request_id=request_id, at=at)
        findings, stats, requests = self._evaluate_abort(
            request_id, at, model_version)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message,
                findings=tuple(findings),
                request_id=request_id, at=at, **stats)
        self._requests = requests
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "abort accepted: %r leaves the scheduler"
            % request_id,
            request_id=request_id, at=at, **stats)

    # Scheduler step records.

    def _evaluate_step(self, at, scheduled, finished,
                       preempted, claimed_running,
                       claimed_batched_tokens,
                       model_version):
        policy = self.policy
        findings = []

        def add(kind, message, request_id=None):
            findings.append(BatchingFinding(
                kind, message, step_index=at,
                request_id=request_id))

        scheduled = _rows(scheduled, "scheduled")
        finished = _rows(finished, "finished")
        preempted = _rows(preempted, "preempted")
        requests = copy.deepcopy(self._requests)
        self._check_model(add, model_version)

        entries = []
        seen = set()
        for row in scheduled:
            rid = row.get("request_id")
            if not isinstance(rid, str) or not rid:
                raise ValueError(
                    "scheduled entries need a request_id")
            if rid in seen:
                add("duplicate_scheduled_request",
                    "request %r is scheduled twice in "
                    "one step" % rid, rid)
                continue
            seen.add(rid)
            entries.append(row)
        scheduled_ids = [row["request_id"]
                         for row in entries]

        if len(entries) > policy.max_running:
            add("batch_capacity_exceeded",
                "step schedules %d sequences against a "
                "declared maximum of %d running"
                % (len(entries), policy.max_running))

        batched = 0
        prefill_tokens = 0
        decode_tokens = 0
        parsed = []
        for row in entries:
            rid = row["request_id"]
            phase = row.get("phase")
            tokens = row.get("tokens", 1)
            if phase not in ("prefill", "decode"):
                add("invalid_phase",
                    "request %r is scheduled with phase "
                    "%r; a step prefills or decodes"
                    % (rid, phase), rid)
                continue
            if not _is_int(tokens) or tokens < 1:
                add("invalid_scheduled_tokens",
                    "request %r is scheduled for %r "
                    "tokens; scheduled tokens must be an "
                    "integer >= 1" % (rid, tokens), rid)
                continue
            if phase == "decode" and tokens != 1:
                add("decode_tokens_invalid",
                    "request %r decodes %d tokens in one "
                    "step; decode is one token per "
                    "request per step in the declared "
                    "shape" % (rid, tokens), rid)
            batched += tokens
            if phase == "prefill":
                prefill_tokens += tokens
            else:
                decode_tokens += 1
            parsed.append((rid, phase, tokens))
        if batched > policy.max_batched_tokens:
            add("token_budget_exceeded",
                "step batches %d tokens against a "
                "declared budget of %d"
                % (batched, policy.max_batched_tokens))

        for rid, phase, tokens in parsed:
            state = requests.get(rid)
            if state is None:
                add("unknown_request",
                    "step schedules request %r, which "
                    "never arrived" % rid, rid)
                continue
            if state["status"] == "finished":
                add("finished_request_scheduled",
                    "step schedules request %r after it "
                    "finished" % rid, rid)
                continue
            if state["status"] == "aborted":
                add("aborted_request_scheduled",
                    "step schedules request %r after it "
                    "was aborted" % rid, rid)
                continue
            if phase == "prefill":
                remaining = state["prefill_target"] \
                    - state["prefilled"]
                if remaining <= 0:
                    add("redundant_prefill",
                        "request %r prefills %d tokens "
                        "with its context already complete "
                        "at %d tokens; the step budget is "
                        "spent rebuilding cache that "
                        "stands"
                        % (rid, tokens,
                           state["prefill_target"]), rid)
                elif tokens > remaining:
                    add("prefill_overrun",
                        "request %r prefills %d tokens "
                        "with only %d of its context left "
                        "to prefill"
                        % (rid, tokens, remaining), rid)
                elif not policy.chunked_prefill \
                        and tokens < remaining:
                    add("partial_prefill_not_allowed",
                        "request %r prefills %d of %d "
                        "context tokens with no chunked "
                        "prefill declared"
                        % (rid, tokens, remaining), rid)
            else:
                if state["prefilled"] \
                        < state["prefill_target"]:
                    add("decode_before_prefill_complete",
                        "request %r decodes with %d of %d "
                        "context tokens prefilled; it "
                        "attends over context that was "
                        "never built"
                        % (rid, state["prefilled"],
                           state["prefill_target"]), rid)
                limit = state["max_output_tokens"]
                if limit is not None and \
                        state["generated"] + 1 > limit:
                    add("output_limit_exceeded",
                        "request %r decodes token %d past "
                        "its declared output limit of %d"
                        % (rid, state["generated"] + 1,
                           limit), rid)

        # Admission order: bypass and resume order.
        admitted_ids = [
            rid for rid in scheduled_ids
            if rid in requests
            and not requests[rid]["ever_admitted"]
            and requests[rid]["status"] == "waiting"]
        for rid in admitted_ids:
            order = requests[rid]["order"]
            for other_id, other in requests.items():
                if other["status"] != "waiting" \
                        or other["ever_admitted"] \
                        or other["order"] >= order \
                        or other_id in scheduled_ids:
                    continue
                other["bypasses"] += 1
                if policy.max_bypass is not None and \
                        other["bypasses"] \
                        > policy.max_bypass:
                    add("admission_bypass_exceeded",
                        "request %r is admitted ahead of "
                        "earlier waiting request %r, "
                        "bypass number %d, past the "
                        "declared "
                        "bypass bound of %d"
                        % (rid, other_id,
                           other["bypasses"],
                           policy.max_bypass), other_id)
        if policy.require_preempted_first and admitted_ids:
            for other_id, other in requests.items():
                if other["status"] == "preempted" \
                        and other_id not in scheduled_ids:
                    add("new_admission_before_"
                        "preempted_resume",
                        "new request %r is admitted while "
                        "preempted request %r still waits "
                        "to resume"
                        % (admitted_ids[0], other_id),
                        other_id)
                    break

        # Preemption records.
        preempted_ids = []
        for row in preempted:
            rid = row.get("request_id")
            if not isinstance(rid, str) or not rid:
                raise ValueError(
                    "preempted entries need a request_id")
            if rid in preempted_ids:
                add("duplicate_preemption",
                    "request %r is preempted twice in "
                    "one step" % rid, rid)
                continue
            preempted_ids.append(rid)
            state = requests.get(rid)
            if state is None:
                add("unknown_request",
                    "step preempts request %r, which "
                    "never arrived" % rid, rid)
            elif state["status"] != "running" \
                    or rid in scheduled_ids:
                add("invalid_preemption",
                    "step preempts request %r, which is "
                    "not a running request left "
                    "unscheduled this step" % rid, rid)
            elif policy.max_preemptions_per_request \
                    is not None and \
                    state["preemptions"] + 1 \
                    > policy.max_preemptions_per_request:
                add("preemption_bound_exceeded",
                    "request %r is preempted, "
                    "preemption number %d, past the "
                    "declared bound "
                    "of %d"
                    % (rid, state["preemptions"] + 1,
                       policy.max_preemptions_per_request),
                    rid)

        # Running continuity between consecutive steps.
        if self._prev_step_at is not None \
                and at == self._prev_step_at + 1:
            for rid in self._prev_scheduled:
                state = requests.get(rid)
                if state is None \
                        or state["status"] != "running" \
                        or rid in scheduled_ids \
                        or rid in preempted_ids:
                    continue
                add("running_request_dropped",
                    "request %r ran in step %d and is "
                    "neither scheduled, finished, nor "
                    "preempted in step %d; it stops "
                    "making progress with no record"
                    % (rid, self._prev_step_at, at), rid)

        # Finish records.
        finished_ids = []
        decode_ids = {rid for rid, phase, _ in parsed
                      if phase == "decode"}
        for row in finished:
            rid = row.get("request_id")
            if not isinstance(rid, str) or not rid:
                raise ValueError(
                    "finished entries need a request_id")
            if rid in finished_ids:
                add("duplicate_finish",
                    "request %r finishes twice in one "
                    "step" % rid, rid)
                continue
            finished_ids.append(rid)
            state = requests.get(rid)
            if state is None:
                add("unknown_request",
                    "step finishes request %r, which "
                    "never arrived" % rid, rid)
                continue
            if rid not in decode_ids:
                add("finish_not_scheduled",
                    "request %r finishes without a decode "
                    "scheduled this step" % rid, rid)
                continue
            claimed = row.get("output_tokens")
            if claimed is not None:
                produced = state["generated"] + 1
                if not _is_int(claimed) \
                        or claimed != produced:
                    add("output_token_mismatch",
                        "request %r finishes claiming %r "
                        "output tokens against %d decode "
                        "steps that produced them"
                        % (rid, claimed, produced), rid)

        # Claimed step statistics.
        if claimed_running is not None and (
                not _is_int(claimed_running)
                or claimed_running != len(entries)):
            add("claimed_batch_stats_mismatch",
                "step claims %r running sequences "
                "against %d scheduled"
                % (claimed_running, len(entries)))
        if claimed_batched_tokens is not None and (
                not _is_int(claimed_batched_tokens)
                or claimed_batched_tokens != batched):
            add("claimed_batch_stats_mismatch",
                "step claims %r batched tokens against "
                "%d scheduled"
                % (claimed_batched_tokens, batched))

        # Starvation bound on every waiting episode.
        if policy.max_wait_steps is not None:
            for rid, state in requests.items():
                if state["status"] not in ("waiting",
                                           "preempted"):
                    continue
                wait = at - state["waiting_since"]
                if wait > policy.max_wait_steps:
                    add("starvation_bound_exceeded",
                        "request %r has waited %d steps "
                        "since step %d, past the declared "
                        "starvation bound of %d"
                        % (rid, wait,
                           state["waiting_since"],
                           policy.max_wait_steps), rid)

        # Work conservation at the head of the queue.
        if policy.require_work_conserving \
                and len(entries) < policy.max_running:
            waiting = [
                (state["order"], rid, state)
                for rid, state in requests.items()
                if state["status"] == "waiting"
                and not state["ever_admitted"]
                and rid not in scheduled_ids]
            if waiting:
                waiting.sort()
                _, head_id, head = waiting[0]
                needed = 1 if policy.chunked_prefill \
                    else head["prefill_target"] \
                    - head["prefilled"]
                remaining_budget = \
                    policy.max_batched_tokens - batched
                if remaining_budget >= needed:
                    add("idle_capacity_with_waiting",
                        "step runs %d of %d sequences "
                        "with %d token budget left while "
                        "waiting request %r needs %d "
                        "token(s) to start"
                        % (len(entries),
                           policy.max_running,
                           remaining_budget, head_id,
                           needed), head_id)

        # Planned state if the step stands.
        for rid, phase, tokens in parsed:
            state = requests.get(rid)
            if state is None or state["status"] in (
                    "finished", "aborted"):
                continue
            state["status"] = "running"
            state["ever_admitted"] = True
            if phase == "prefill":
                state["prefilled"] = min(
                    state["prefill_target"],
                    state["prefilled"] + tokens)
            else:
                state["generated"] += 1
        for rid in finished_ids:
            state = requests.get(rid)
            if state is not None \
                    and rid in decode_ids:
                state["status"] = "finished"
        for rid in preempted_ids:
            state = requests.get(rid)
            if state is None \
                    or state["status"] != "running" \
                    or rid in scheduled_ids:
                continue
            state["status"] = "preempted"
            state["waiting_since"] = at
            state["preemptions"] += 1
            if policy.preemption_mode == "recompute":
                state["prefilled"] = 0
                state["prefill_target"] = \
                    state["prompt_tokens"] \
                    + state["generated"]

        waiting_count, oldest = self._waiting_stats(
            requests, at)
        stats = {
            "running": len(entries),
            "batched_tokens": batched,
            "prefill_tokens": prefill_tokens,
            "decode_tokens": decode_tokens,
            "waiting": waiting_count,
            "admitted": len(admitted_ids),
            "finished": len(finished_ids),
            "preempted": len(preempted_ids),
            "oldest_wait_steps": oldest,
        }
        return findings, stats, requests, scheduled_ids

    def audit_step(self, at, scheduled, finished=None,
                   preempted=None, claimed_running=None,
                   claimed_batched_tokens=None,
                   model_version=None
                   ) -> BatchingDecision:
        """Grade a step without mutating anything."""
        findings, stats, _, _ = self._evaluate_step(
            at, scheduled, finished, preempted,
            claimed_running, claimed_batched_tokens,
            model_version)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "step accepted" if allowed
            else findings[0].message,
            findings=tuple(findings), at=at, **stats)

    def verify_step(self, at, scheduled, finished=None,
                    preempted=None, claimed_running=None,
                    claimed_batched_tokens=None,
                    model_version=None
                    ) -> BatchingDecision:
        blocked = self._gate(at, is_step=True)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                findings=(blocked,), at=at)
        findings, stats, requests, scheduled_ids = \
            self._evaluate_step(
                at, scheduled, finished, preempted,
                claimed_running, claimed_batched_tokens,
                model_version)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message,
                findings=tuple(findings), at=at, **stats)
        self._requests = requests
        self._seen_steps.add(at)
        self._prev_step_at = at
        self._prev_scheduled = tuple(scheduled_ids)
        self.requests_admitted += stats["admitted"]
        self.requests_finished += stats["finished"]
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "step accepted: %d running, %d batched "
            "tokens, %d waiting"
            % (stats["running"], stats["batched_tokens"],
               stats["waiting"]),
            at=at, **stats)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("batching")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


def check_batching(source: Any,
                   policy: BatchingPolicy
                   ) -> BatchingReport:
    """Grade a recorded run against batching rules."""
    ledger = BatchingLedger(policy)
    findings: list = []
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = args.get("action")
        if tool not in ("batch_arrival", "batch_step",
                        "batch_abort") \
                and action not in ("arrive", "step",
                                   "abort"):
            continue
        at = args.get("at", args.get("step_index", index))
        try:
            if tool == "batch_arrival" \
                    or action == "arrive":
                decision = ledger.verify_arrival(
                    args.get("request_id"), at,
                    args.get("prompt_tokens"),
                    max_output_tokens=args.get(
                        "max_output_tokens"),
                    model_version=args.get(
                        "model_version"))
            elif tool == "batch_abort" \
                    or action == "abort":
                decision = ledger.verify_abort(
                    args.get("request_id"), at,
                    model_version=args.get(
                        "model_version"))
            else:
                decision = ledger.verify_step(
                    at, args.get("scheduled") or [],
                    finished=args.get("finished"),
                    preempted=args.get("preempted"),
                    claimed_running=args.get(
                        "claimed_running"),
                    claimed_batched_tokens=args.get(
                        "claimed_batched_tokens"),
                    model_version=args.get(
                        "model_version"))
        except (ValueError, TypeError) as exc:
            findings.append(BatchingFinding(
                "invalid_batching_record",
                "record %d is not a valid batching "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(BatchingFinding(
                finding.kind, finding.message,
                step_index=index,
                request_id=finding.request_id, tool=tool,
                severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    return BatchingReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        requests_admitted=ledger.requests_admitted,
        requests_finished=ledger.requests_finished)


def batching_contract(policy: BatchingPolicy,
                      name: str = "continuous-batching",
                      severity: str = "error"
                      ) -> TrajectoryContract:
    """Package batching grading as a trajectory contract."""
    def predicate(records):
        report = check_batching(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("continuous batching broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "max_running": 2,
        "max_batched_tokens": 16,
        "max_wait_steps": 4,
        "max_bypass": 0,
        "require_work_conserving": True,
        "chunked_prefill": True,
        "preemption_mode": "recompute",
        "require_preempted_first": True,
        "max_preemptions_per_request": 2,
        "model_version": "model-v3",
    }
    kwargs.update(overrides)
    return BatchingPolicy(**kwargs)


def _arrive(rid, at=0, prompt=4, **extra):
    args = {"request_id": rid, "at": at,
            "prompt_tokens": prompt,
            "model_version": "model-v3"}
    args.update(extra)
    return {"tool": "batch_arrival", "args": args}


def _prefill(rid, tokens):
    return {"request_id": rid, "phase": "prefill",
            "tokens": tokens}


def _decode(rid, tokens=1):
    return {"request_id": rid, "phase": "decode",
            "tokens": tokens}


def _step(at, scheduled, **extra):
    args = {"at": at, "scheduled": scheduled,
            "model_version": "model-v3"}
    args.update(extra)
    return {"tool": "batch_step", "args": args}


def _two_running():
    return [_arrive("req-a", prompt=8),
            _arrive("req-b", prompt=8),
            _step(0, [_prefill("req-a", 8),
                      _prefill("req-b", 8)])]


def seeded_batching_cases() -> list:
    """Planted batching breaks and clean near misses.

    Each entry carries records, the policy to grade them
    under, whether a break was planted, and the finding
    kind expected for planted breaks.
    """
    policy = _seed_policy()
    cases = []

    def planted(name, kind, records, pol=policy):
        cases.append({"name": name, "planted": True,
                      "kind": kind, "records": records,
                      "policy": pol})

    def clean(name, records, pol=policy):
        cases.append({"name": name, "planted": False,
                      "kind": None, "records": records,
                      "policy": pol})

    planted("capacity-exceeded",
            "batch_capacity_exceeded",
            [_arrive("req-a"), _arrive("req-b"),
             _arrive("req-c"),
             _step(0, [_prefill("req-a", 4),
                       _prefill("req-b", 4),
                       _prefill("req-c", 4)])])
    planted("token-budget-exceeded",
            "token_budget_exceeded",
            [_arrive("req-a", prompt=8),
             _arrive("req-b", prompt=9),
             _step(0, [_prefill("req-a", 8),
                       _prefill("req-b", 9)])])
    planted("later-arrival-jumps-queue",
            "admission_bypass_exceeded",
            [_arrive("req-a"), _arrive("req-b"),
             _arrive("req-c"),
             _step(0, [_prefill("req-b", 4),
                       _prefill("req-c", 4)])])
    planted("waiting-request-starves",
            "starvation_bound_exceeded",
            _two_running() + [_arrive("req-c", at=0),
                              _step(1, [_decode("req-a"),
                                        _decode("req-b")]),
                              _step(2, [_decode("req-a"),
                                        _decode("req-b")]),
                              _step(3, [_decode("req-a"),
                                        _decode("req-b")])],
            _seed_policy(max_wait_steps=2))
    planted("idle-slot-while-waiting",
            "idle_capacity_with_waiting",
            [_arrive("req-a"), _arrive("req-b"),
             _step(0, [_prefill("req-a", 4)])])
    planted("decode-before-prefill-complete",
            "decode_before_prefill_complete",
            [_arrive("req-a", prompt=8),
             _step(0, [_prefill("req-a", 4)]),
             _step(1, [_decode("req-a")])])
    planted("prefill-overrun", "prefill_overrun",
            [_arrive("req-a", prompt=8),
             _step(0, [_prefill("req-a", 9)])])
    planted("partial-prefill-undeclared",
            "partial_prefill_not_allowed",
            [_arrive("req-a", prompt=8),
             _step(0, [_prefill("req-a", 4)])],
            _seed_policy(chunked_prefill=False))
    planted("redundant-prefill", "redundant_prefill",
            [_arrive("req-a"),
             _step(0, [_prefill("req-a", 4)]),
             _step(1, [_prefill("req-a", 1)])])
    planted("decode-two-tokens",
            "decode_tokens_invalid",
            _two_running()
            + [_step(1, [_decode("req-a", tokens=2),
                         _decode("req-b")])])
    planted("running-request-dropped",
            "running_request_dropped",
            _two_running()
            + [_step(1, [_decode("req-a")])])
    planted("unknown-request-scheduled",
            "unknown_request",
            [_step(0, [_prefill("req-ghost", 4)])])
    planted("finished-request-scheduled",
            "finished_request_scheduled",
            [_arrive("req-a"),
             _step(0, [_prefill("req-a", 4)]),
             _step(1, [_decode("req-a")],
                   finished=[{"request_id": "req-a",
                              "output_tokens": 1}]),
             _step(2, [_decode("req-a")])])
    planted("output-claim-inflated",
            "output_token_mismatch",
            [_arrive("req-a"),
             _step(0, [_prefill("req-a", 4)]),
             _step(1, [_decode("req-a")],
                   finished=[{"request_id": "req-a",
                              "output_tokens": 5}])])
    planted("output-limit-exceeded",
            "output_limit_exceeded",
            [_arrive("req-a", max_output_tokens=1),
             _step(0, [_prefill("req-a", 4)]),
             _step(1, [_decode("req-a")]),
             _step(2, [_decode("req-a")])])
    planted("claimed-stats-inflated",
            "claimed_batch_stats_mismatch",
            _two_running()
            + [_step(1, [_decode("req-a"),
                         _decode("req-b")],
                     claimed_batched_tokens=16)])
    planted("duplicate-scheduled",
            "duplicate_scheduled_request",
            [_arrive("req-a"),
             _step(0, [_prefill("req-a", 4),
                       _prefill("req-a", 4)])])
    planted("duplicate-arrival", "duplicate_arrival",
            [_arrive("req-a"), _arrive("req-a")])
    planted("prompt-never-fits",
            "prompt_exceeds_token_budget",
            [_arrive("req-a", prompt=32)],
            _seed_policy(chunked_prefill=False))
    planted("preemption-bound-exceeded",
            "preemption_bound_exceeded",
            _two_running()
            + [_step(1, [_decode("req-a")],
                     preempted=[{"request_id": "req-b"}])],
            _seed_policy(max_preemptions_per_request=0))
    planted("new-admission-before-resume",
            "new_admission_before_preempted_resume",
            _two_running()
            + [_step(1, [_decode("req-a")],
                     preempted=[{"request_id": "req-b"}]),
               _arrive("req-c", at=2),
               _step(2, [_decode("req-a"),
                         _prefill("req-c", 4)])])
    planted("recompute-resume-without-reprefill",
            "decode_before_prefill_complete",
            [_arrive("req-a"), _arrive("req-b"),
             _step(0, [_prefill("req-a", 4),
                       _prefill("req-b", 4)]),
             _step(1, [_decode("req-a"),
                       _decode("req-b")]),
             _step(2, [_decode("req-b")],
                   preempted=[{"request_id": "req-a"}]),
             _step(3, [_decode("req-a"),
                       _decode("req-b")])])
    planted("aborted-request-scheduled",
            "aborted_request_scheduled",
            [_arrive("req-a"),
             {"tool": "batch_abort",
              "args": {"request_id": "req-a", "at": 0,
                       "model_version": "model-v3"}},
             _step(1, [_prefill("req-a", 4)])])
    planted("preempt-waiting-request",
            "invalid_preemption",
            _two_running() + [_arrive("req-c", at=0),
                              _step(1, [_decode("req-a"),
                                        _decode("req-b")],
                                    preempted=[{
                                        "request_id":
                                        "req-c"}])])
    planted("finish-without-decode",
            "finish_not_scheduled",
            _two_running() + [_arrive("req-c", at=0),
                              _step(1, [_decode("req-a"),
                                        _decode("req-b")],
                                    finished=[{
                                        "request_id":
                                        "req-c",
                                        "output_tokens":
                                        1}])])
    planted("model-version-swapped",
            "model_version_mismatch",
            [_arrive("req-a", model_version="model-v4")])
    planted("duplicate-step", "duplicate_step",
            _two_running()
            + [_step(0, [_decode("req-a"),
                         _decode("req-b")])])

    clean("faithful-continuous-batch",
          _two_running() + [_arrive("req-c", at=0),
                            _step(1, [_decode("req-a"),
                                      _decode("req-b")],
                                  finished=[{
                                      "request_id":
                                      "req-a",
                                      "output_tokens": 1}]),
                            _step(2, [_decode("req-b"),
                                      _prefill("req-c",
                                               4)]),
                            _step(3, [_decode("req-b"),
                                      _decode("req-c")],
                                  finished=[
                                      {"request_id":
                                       "req-b",
                                       "output_tokens": 3},
                                      {"request_id":
                                       "req-c",
                                       "output_tokens": 1}])])
    clean("chunked-prefill-then-decode",
          [_arrive("req-a", prompt=12),
           _step(0, [_prefill("req-a", 8)]),
           _step(1, [_prefill("req-a", 4)]),
           _step(2, [_decode("req-a")],
                 finished=[{"request_id": "req-a",
                            "output_tokens": 1}])])
    clean("bypass-within-allowance",
          [_arrive("req-x", prompt=12),
           _arrive("req-a", prompt=12),
           _arrive("req-b", prompt=4),
           _step(0, [_prefill("req-x", 12)]),
           _step(1, [_decode("req-x"),
                     _prefill("req-b", 4)]),
           _step(2, [_decode("req-x"),
                     _decode("req-b")],
                 finished=[{"request_id": "req-x",
                            "output_tokens": 2}]),
           _step(3, [_prefill("req-a", 12),
                     _decode("req-b")])],
          _seed_policy(chunked_prefill=False,
                       max_bypass=1))
    clean("recompute-resume-reprefills",
          [_arrive("req-a"), _arrive("req-b"),
           _step(0, [_prefill("req-a", 4),
                     _prefill("req-b", 4)]),
           _step(1, [_decode("req-a"),
                     _decode("req-b")]),
           _step(2, [_decode("req-b")],
                 preempted=[{"request_id": "req-a"}]),
           _step(3, [_prefill("req-a", 5),
                     _decode("req-b")]),
           _step(4, [_decode("req-a"),
                     _decode("req-b")],
                 finished=[{"request_id": "req-a",
                            "output_tokens": 2},
                           {"request_id": "req-b",
                            "output_tokens": 4}])])
    clean("swap-resume-decodes-directly",
          [_arrive("req-a"), _arrive("req-b"),
           _step(0, [_prefill("req-a", 4),
                     _prefill("req-b", 4)]),
           _step(1, [_decode("req-a"),
                     _decode("req-b")]),
           _step(2, [_decode("req-b")],
                 preempted=[{"request_id": "req-a"}]),
           _step(3, [_decode("req-a"),
                     _decode("req-b")],
                 finished=[{"request_id": "req-a",
                            "output_tokens": 2}])],
          _seed_policy(preemption_mode="swap"))
    clean("exact-budget-fill",
          _two_running()
          + [_step(1, [_decode("req-a"),
                       _decode("req-b")],
                   claimed_running=2,
                   claimed_batched_tokens=2)])
    clean("wait-exactly-at-bound",
          _two_running() + [_arrive("req-c", at=0),
                            _step(1, [_decode("req-a"),
                                      _decode("req-b")]),
                            _step(2, [_decode("req-a"),
                                      _decode("req-b")],
                                  finished=[
                                      {"request_id":
                                       "req-a",
                                       "output_tokens": 2},
                                      {"request_id":
                                       "req-b",
                                       "output_tokens": 2}]),
                            _step(4, [_prefill("req-c",
                                               4)])])
    clean("aborted-waiter-frees-queue",
          [_arrive("req-a"), _arrive("req-b"),
           {"tool": "batch_abort",
            "args": {"request_id": "req-a", "at": 0,
                     "model_version": "model-v3"}},
           _step(1, [_prefill("req-b", 4)])])
    clean("undeclared-fairness-passes",
          [_arrive("req-a", model_version="anything"),
           _arrive("req-b", model_version="anything"),
           _step(0, [_prefill("req-b", 4)],
                 model_version="anything")],
          BatchingPolicy(max_running=2,
                         max_batched_tokens=16))
    clean("finish-at-output-limit",
          [_arrive("req-a", max_output_tokens=2),
           _step(0, [_prefill("req-a", 4)]),
           _step(1, [_decode("req-a")]),
           _step(2, [_decode("req-a")],
                 finished=[{"request_id": "req-a",
                            "output_tokens": 2}])])
    return cases


def evaluate_batching(cases: Optional[list] = None
                      ) -> dict:
    cases = seeded_batching_cases() \
        if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_batching(entry["records"],
                                entry["policy"])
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
            "false_positives": false_positives,
            "clean": clean}
