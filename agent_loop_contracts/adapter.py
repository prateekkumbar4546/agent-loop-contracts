"""LoRA adapter contracts.

A low rank adapter is a small set of matrices trained
against a frozen base model, then either served beside
the base or merged into it. The failures are quiet and
they compound. An adapter trained against one base
checkpoint gets served on another with the same shape,
so every matrix loads and the arithmetic is still
wrong. The scaling factor is recomputed from alpha and
rank at load time, so a config that quietly changes
either one rescales the update the model actually
receives. A merged adapter stays in the serving stack,
so its delta is applied twice, once folded into the
weights and once again at inference. Two adapters that
were each evaluated alone get stacked on the same
modules, and their combined rank and delta norm were
never checked against anything. And the trainable
parameter share in the run summary is whatever the
training script claimed, not what the declared modules
add up to.

The mechanism here is a declare, training, evaluation,
merge, and serve record stream checked against a
declared policy. The policy requires the base model and
the maximum trainable share, because an adapter gate is
meaningless without the base it was trained against and
the parameter budget its owner chose. Declaration
records the target modules with their shapes, rank, and
alpha. Trainable parameters are recomputed as rank
times in plus out features per module, the share is
recomputed against the base parameter count, and the
scaling is recomputed from alpha and rank under the
declared scaling mode, so a claimed value that does not
match the arithmetic is refused by name. A claimed
delta norm must fit under the factor bound, scaling
times the A norm times the B norm, because no product
of those two matrices can have a larger Frobenius norm;
a claim above the bound is impossible, not optimistic.
Training records must name the same frozen base
checksum, so a base that moved during training is
refused instead of absorbed. Evaluation records carry
the adapter score and the base score on the same set,
the delta is recomputed, and a regression past the
declared bound blocks merge and serve until a later
evaluation passes, so one bad eval cannot be averaged
away by earlier good ones. Merge requires the declared
run of consecutive passing evaluations and folds the
adapter into an artifact with exactly the base
parameter count. Serving a merged adapter again is
refused as a double counted delta. Serving several
adapters at once is a stack: the count, the combined
rank on any one module, each serving weight, and the
combined delta norm under the triangle bound, the sum
of weight times delta norm per adapter, are all held
to declared bounds, and a claimed combined norm above
the triangle bound is refused as impossible.

``AdapterPolicy`` declares the gate. Policies serialise
with ``to_dict`` and ``from_dict``, unknown fields
rejected, fingerprint verified against contents.

``AdapterLedger`` is the live gate. ``verify_declare``,
``verify_training``, ``verify_evaluation``,
``verify_merge``, and ``verify_serve`` check one record
and either accept it, advancing the adapter state, or
refuse it naming every break found. The ``audit_``
variants run the same checks without mutating anything,
including the evaluation block. A refused evaluation
mutates nothing except the checked and rejected
counters and the block it sets, and the step clock only
moves forward.

``check_adapter`` grades a recorded run, trace, or
record list after the fact. Records name
``adapter_declare``, ``adapter_training``,
``adapter_evaluation``, ``adapter_merge``, or
``adapter_serve``, or carry an ``action`` of declare,
train, evaluate, merge, or serve in ``args``, nested
under ``args["adapter"]`` or flat. Findings name the
failure, and ``adapter_contract`` packages the grading
as a trajectory contract.

Honest limits. These contracts grade recorded shapes,
ranks, norms, checksums, and scores, not weights. An
adapter whose A and B matrices are garbage passes if
the record is internally consistent, and a checksum
only proves the record named the same string, not that
the bytes behind it were the frozen base. The delta
norm bound is an upper bound, so a claimed norm under
it can still be wrong; the gate refuses impossible
claims and claims past a declared cap, it does not
measure the true norm. The combined stack bound is the
triangle inequality, which is loose when adapters
partly cancel and exact only when they align, so a
stack inside the bound can still interfere in ways the
record does not show. Evaluation scores are compared
against a declared regression bound, not judged for
significance: a small eval set can pass by luck.
Nothing here judges whether the rank, alpha, target
modules, or bounds were well chosen, or whether the
adapter is good; merge and serve mean the recorded
evidence met the declared gate, not that the artifact
is safe to ship.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

SCALING_MODES = ("alpha_over_rank", "alpha_over_sqrt_rank",
                 "alpha")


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


def adapter_scaling(alpha: float, rank: int,
                    mode: str = "alpha_over_rank") -> float:
    """The scaling a declared alpha and rank produce."""
    if mode == "alpha_over_rank":
        return alpha / rank
    if mode == "alpha_over_sqrt_rank":
        return alpha / math.sqrt(rank)
    if mode == "alpha":
        return float(alpha)
    raise ValueError("unknown scaling mode %r" % (mode,))


@dataclass(frozen=True)
class AdapterPolicy:
    """The declared adapter gate.

    ``base_model`` names the frozen base every record
    must name and ``max_trainable_share`` caps trainable
    parameters as a share of base plus trainable. Both
    are required. ``base_checksum`` and ``base_params``
    pin the base identity and size. ``rank`` and
    ``alpha`` pin the adapter shape, ``scaling_mode``
    declares how scaling is derived from them, and
    ``max_rank`` caps any module rank.
    ``expected_modules`` names the target modules a
    declaration must cover exactly. ``max_delta_norm``
    caps the claimed delta norm of one module and
    ``max_total_delta_norm`` caps a whole adapter or a
    served stack. ``max_grad_norm`` bounds a training
    record. ``max_eval_regression`` bounds how far an
    evaluation score may fall below the base score, and
    ``min_passing_evals`` is the run of consecutive
    passing evaluations merge and serve require.
    ``eval_set`` pins the evaluation set records must
    name. ``max_stacked_adapters`` caps a serve stack,
    ``max_combined_rank`` caps the summed rank on any
    one module, and ``max_serving_weight`` caps each
    serving weight. ``allow_merge`` permits folding an
    adapter into the base. ``claim_tolerance`` is the
    relative tolerance for recomputed claims.
    """

    base_model: str
    max_trainable_share: float
    base_checksum: Optional[str] = None
    base_params: Optional[int] = None
    rank: Optional[int] = None
    alpha: Optional[float] = None
    scaling_mode: str = "alpha_over_rank"
    max_rank: Optional[int] = None
    expected_modules: Optional[tuple] = None
    max_delta_norm: Optional[float] = None
    max_total_delta_norm: Optional[float] = None
    max_grad_norm: Optional[float] = None
    max_eval_regression: Optional[float] = None
    min_passing_evals: int = 1
    eval_set: Optional[str] = None
    max_stacked_adapters: int = 1
    max_combined_rank: Optional[int] = None
    max_serving_weight: Optional[float] = None
    allow_merge: bool = True
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not isinstance(self.base_model, str) \
                or not self.base_model:
            raise ValueError(
                "base_model must be a non-empty string")
        if not _is_number(self.max_trainable_share) \
                or not 0 < self.max_trainable_share <= 1:
            raise ValueError(
                "max_trainable_share must be a number "
                "in (0, 1]")
        for name in ("base_checksum", "eval_set"):
            value = getattr(self, name)
            if value is not None and (
                    not isinstance(value, str) or not value):
                raise ValueError(
                    "%s must be a non-empty string or None"
                    % name)
        if self.base_params is not None and (
                not _is_int(self.base_params)
                or self.base_params < 1):
            raise ValueError(
                "base_params must be an integer >= 1 or None")
        for name in ("rank", "max_rank", "max_combined_rank"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None" % name)
        if self.alpha is not None and (
                not _is_number(self.alpha) or self.alpha <= 0):
            raise ValueError(
                "alpha must be a number > 0 or None")
        if self.scaling_mode not in SCALING_MODES:
            raise ValueError(
                "scaling_mode must be one of %r"
                % (SCALING_MODES,))
        if self.expected_modules is not None:
            modules = self.expected_modules
            if isinstance(modules, (str, bytes)):
                raise ValueError(
                    "expected_modules must be a list of "
                    "module names or None")
            try:
                modules = tuple(modules)
            except TypeError:
                raise ValueError(
                    "expected_modules must be a list of "
                    "module names or None")
            if not modules or any(
                    not isinstance(name, str) or not name
                    for name in modules):
                raise ValueError(
                    "expected_modules must name at least "
                    "one non-empty module")
            if len(set(modules)) != len(modules):
                raise ValueError(
                    "expected_modules must not repeat a "
                    "module")
            object.__setattr__(self, "expected_modules",
                               modules)
        for name in ("max_delta_norm",
                     "max_total_delta_norm",
                     "max_grad_norm",
                     "max_eval_regression",
                     "max_serving_weight"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_number(value) or value < 0):
                raise ValueError(
                    "%s must be a number >= 0 or None" % name)
        if not _is_int(self.min_passing_evals) \
                or self.min_passing_evals < 1:
            raise ValueError(
                "min_passing_evals must be an integer >= 1")
        if not _is_int(self.max_stacked_adapters) \
                or self.max_stacked_adapters < 1:
            raise ValueError(
                "max_stacked_adapters must be an "
                "integer >= 1")
        if not isinstance(self.allow_merge, bool):
            raise ValueError("allow_merge must be a bool")
        if not _is_number(self.claim_tolerance) \
                or self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "base_model": self.base_model,
            "max_trainable_share":
                self.max_trainable_share,
            "base_checksum": self.base_checksum,
            "base_params": self.base_params,
            "rank": self.rank,
            "alpha": self.alpha,
            "scaling_mode": self.scaling_mode,
            "max_rank": self.max_rank,
            "expected_modules":
                list(self.expected_modules)
                if self.expected_modules is not None
                else None,
            "max_delta_norm": self.max_delta_norm,
            "max_total_delta_norm":
                self.max_total_delta_norm,
            "max_grad_norm": self.max_grad_norm,
            "max_eval_regression":
                self.max_eval_regression,
            "min_passing_evals": self.min_passing_evals,
            "eval_set": self.eval_set,
            "max_stacked_adapters":
                self.max_stacked_adapters,
            "max_combined_rank": self.max_combined_rank,
            "max_serving_weight":
                self.max_serving_weight,
            "allow_merge": self.allow_merge,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "AdapterPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(base_model="base",
                       max_trainable_share=0.01)._contents()
        unknown = set(data) - set(defaults) \
            - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        for name in ("base_model", "max_trainable_share"):
            if name not in data:
                raise ValueError("policy needs %s" % name)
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
class AdapterFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    module: Optional[str] = None
    adapter_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "module": self.module,
                "adapter_id": self.adapter_id,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class AdapterDecision:
    """The verdict for one adapter record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    adapter_id: Optional[str] = None
    adapters: int = 0
    trainable_params: Optional[int] = None
    trainable_share: Optional[float] = None
    scaling: Optional[float] = None
    delta_norm_total: Optional[float] = None
    passing_evals: int = 0
    eval_blocked: bool = False
    merged_artifact: Optional[str] = None
    serving: tuple = ()
    combined_rank: Optional[int] = None
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed,
                "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict()
                             for f in self.findings],
                "at": self.at,
                "adapter_id": self.adapter_id,
                "adapters": self.adapters,
                "trainable_params":
                    self.trainable_params,
                "trainable_share": self.trainable_share,
                "scaling": self.scaling,
                "delta_norm_total":
                    self.delta_norm_total,
                "passing_evals": self.passing_evals,
                "eval_blocked": self.eval_blocked,
                "merged_artifact": self.merged_artifact,
                "serving": list(self.serving),
                "combined_rank": self.combined_rank,
                "records_checked": self.records_checked,
                "records_accepted":
                    self.records_accepted,
                "records_rejected":
                    self.records_rejected}


@dataclass
class AdapterReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    declarations: int = 0
    trainings: int = 0
    evaluations_passed: int = 0
    merges: int = 0
    serves: int = 0
    adapters: int = 0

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
                "declarations": self.declarations,
                "trainings": self.trainings,
                "evaluations_passed":
                    self.evaluations_passed,
                "merges": self.merges,
                "serves": self.serves,
                "adapters": self.adapters}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "declarations: %d, trainings: %d, "
            "evaluations passed: %d, merges: %d, "
            "serves: %d, adapters: %d"
            % (self.declarations, self.trainings,
               self.evaluations_passed, self.merges,
               self.serves, self.adapters),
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


class AdapterLedger:
    """The live gate for adapter records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds each
    declared adapter with its modules, trainable count,
    scaling, delta norm total, training steps, run of
    consecutive passing evaluations, evaluation block,
    and merge state.
    """

    def __init__(self, policy: AdapterPolicy):
        if not isinstance(policy, AdapterPolicy):
            raise ValueError(
                "policy must be an AdapterPolicy")
        self.policy = policy
        self._adapters: dict = {}
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.declarations = 0
        self.trainings = 0
        self.evaluations_passed = 0
        self.merges = 0
        self.serves = 0

    def _decision(self, allowed, kind, message, adapters,
                  adapter_id=None, **kw):
        entry = adapters.get(adapter_id) \
            if adapter_id else None
        defaults = {
            "adapter_id": adapter_id,
            "adapters": len(adapters),
            "trainable_params":
                entry["trainable_params"] if entry
                else None,
            "trainable_share":
                entry["trainable_share"] if entry
                else None,
            "scaling": entry["scaling"] if entry
            else None,
            "delta_norm_total":
                entry["delta_norm_total"] if entry
                else None,
            "passing_evals":
                entry["passing_evals"] if entry else 0,
            "eval_blocked":
                entry["eval_blocked"] if entry else False,
            "merged_artifact":
                entry["merged_artifact"] if entry
                else None,
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return AdapterDecision(
            allowed=allowed, kind=kind, message=message,
            **defaults)

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    def _run(self, at, evaluate, commit_counter,
             adapter_id=None, audit=False):
        """Gate one record through an evaluator.

        The evaluator works on a deep copy of the adapter
        state and returns findings, the new state, an
        info dict for the decision, and whether a refused
        record still commits its block. Audit runs change
        nothing, counters and clock included.
        """
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        if audit:
            findings, state, info, _block = evaluate(
                copy.deepcopy(self._adapters))
            info.pop("message", None)
            allowed = not findings
            return self._decision(
                allowed,
                "ok" if allowed else findings[0].kind,
                "audit: record would be %s"
                % ("accepted" if allowed else "refused"),
                state, adapter_id=adapter_id, at=at,
                findings=tuple(findings), **info)
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            finding = AdapterFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, adapter_id=adapter_id)
            return self._decision(
                False, finding.kind, finding.message,
                self._adapters, adapter_id=adapter_id,
                at=at, findings=(finding,))
        self._last_step = at
        findings, state, info, block = evaluate(
            copy.deepcopy(self._adapters))
        if findings:
            self.rejected += 1
            if block:
                self._adapters = state
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._adapters,
                adapter_id=adapter_id, at=at,
                findings=tuple(findings), **info)
        self._adapters = state
        self.accepted += 1
        setattr(self, commit_counter,
                getattr(self, commit_counter) + 1)
        return self._decision(
            True, "ok", info.pop("message", "accepted"),
            self._adapters, adapter_id=adapter_id, at=at,
            **info)

    def _check_base(self, add, base_model, base_checksum):
        policy = self.policy
        if base_model != policy.base_model:
            add("base_model_mismatch",
                "record names base model %r against the "
                "declared %r; an adapter trained on one "
                "base does not transfer to another"
                % (base_model, policy.base_model))
        if policy.base_checksum is not None \
                and base_checksum != policy.base_checksum:
            add("base_checksum_mismatch",
                "record names base checksum %r against "
                "the declared frozen base %r"
                % (base_checksum, policy.base_checksum))

    # Declaration records.

    def _evaluate_declare(self, at, adapter_id, modules,
                          meta):
        policy = self.policy
        findings = []

        def add(kind, message, module=None):
            findings.append(AdapterFinding(
                kind, message, step_index=at,
                module=module, adapter_id=adapter_id))

        def evaluate(adapters):
            self._check_base(add, meta.get("base_model"),
                             meta.get("base_checksum"))
            if not isinstance(adapter_id, str) \
                    or not adapter_id:
                add("invalid_adapter_id",
                    "adapter id %r is not a non-empty "
                    "name" % (adapter_id,))
            elif adapter_id in adapters:
                add("duplicate_adapter",
                    "adapter %r is already declared; a "
                    "second declaration would silently "
                    "replace its modules" % adapter_id)
            dropout = meta.get("dropout")
            if dropout is not None and (
                    not _is_number(dropout)
                    or not 0 <= dropout < 1):
                add("invalid_dropout",
                    "adapter %r claims dropout %r; it "
                    "must be a number in [0, 1)"
                    % (adapter_id, dropout))
            record_rank = meta.get("rank")
            record_alpha = meta.get("alpha")
            if policy.rank is not None \
                    and record_rank is not None \
                    and record_rank != policy.rank:
                add("rank_mismatch",
                    "record names rank %r against the "
                    "declared %d"
                    % (record_rank, policy.rank))
            if policy.alpha is not None \
                    and record_alpha is not None \
                    and not self._close(record_alpha,
                                        policy.alpha):
                add("alpha_mismatch",
                    "record names alpha %r against the "
                    "declared %r; changing alpha "
                    "rescales the update"
                    % (record_alpha, policy.alpha))
            alpha = record_alpha if record_alpha \
                is not None else policy.alpha
            if alpha is None:
                add("missing_alpha",
                    "adapter %r declares no alpha and "
                    "the policy pins none; scaling is "
                    "undefined" % (adapter_id,))
            elif not _is_number(alpha) or alpha <= 0:
                add("invalid_alpha",
                    "adapter %r claims alpha %r; it "
                    "must be a number > 0"
                    % (adapter_id, alpha))
                alpha = None
            base_params = meta.get("base_params")
            if policy.base_params is not None \
                    and base_params is not None \
                    and base_params != policy.base_params:
                add("base_params_mismatch",
                    "record names %r base parameters "
                    "against the declared %d"
                    % (base_params, policy.base_params))
            if base_params is None:
                base_params = policy.base_params
            if base_params is not None and (
                    not _is_int(base_params)
                    or base_params < 1):
                add("invalid_base_params",
                    "base parameter count %r must be an "
                    "integer >= 1" % (base_params,))
                base_params = None
            rows = _rows(modules, "modules")
            if not rows:
                add("empty_declaration",
                    "adapter %r declares no target "
                    "modules" % (adapter_id,))
            declared = {}
            trainable = 0
            delta_squares = 0.0
            delta_known = True
            scalings = set()
            for row in rows:
                name = row.get("module")
                if not isinstance(name, str) or not name:
                    add("invalid_module",
                        "target module %r is not a "
                        "non-empty name" % (name,))
                    continue
                if name in declared:
                    add("duplicate_module",
                        "module %r is declared twice; "
                        "its adapter would apply twice"
                        % name, module=name)
                    continue
                in_features = row.get("in_features")
                out_features = row.get("out_features")
                rank = row.get("rank", record_rank)
                if rank is None:
                    rank = policy.rank
                valid = True
                if not _is_int(in_features) \
                        or in_features < 1 \
                        or not _is_int(out_features) \
                        or out_features < 1:
                    add("invalid_module_shape",
                        "module %r claims shape %r by "
                        "%r; both must be integers >= 1"
                        % (name, in_features,
                           out_features), module=name)
                    valid = False
                if rank is None:
                    add("missing_rank",
                        "module %r declares no rank and "
                        "neither record nor policy pins "
                        "one" % name, module=name)
                    valid = False
                elif not _is_int(rank) or rank < 1:
                    add("invalid_rank",
                        "module %r claims rank %r; it "
                        "must be an integer >= 1"
                        % (name, rank), module=name)
                    valid = False
                else:
                    if policy.rank is not None \
                            and rank != policy.rank:
                        add("rank_mismatch",
                            "module %r claims rank %d "
                            "against the declared %d"
                            % (name, rank, policy.rank),
                            module=name)
                    if policy.max_rank is not None \
                            and rank > policy.max_rank:
                        add("rank_exceeds_cap",
                            "module %r claims rank %d "
                            "against the cap %d"
                            % (name, rank,
                               policy.max_rank),
                            module=name)
                    if valid and rank > min(in_features,
                                            out_features):
                        add("rank_exceeds_module",
                            "module %r is %d by %d, so "
                            "rank %d is not low rank "
                            "against it"
                            % (name, out_features,
                               in_features, rank),
                            module=name)
                if not valid:
                    continue
                module_trainable = rank * (
                    in_features + out_features)
                claimed_module = row.get(
                    "claimed_trainable_params")
                if claimed_module is not None \
                        and claimed_module \
                        != module_trainable:
                    add("claimed_trainable_params_mismatch",
                        "module %r claims %r trainable "
                        "parameters; rank %d on %d by "
                        "%d is %d"
                        % (name, claimed_module, rank,
                           out_features, in_features,
                           module_trainable), module=name)
                trainable += module_trainable
                scaling = None
                if alpha is not None:
                    scaling = adapter_scaling(
                        alpha, rank, policy.scaling_mode)
                    scalings.add(scaling)
                a_norm = row.get("a_norm")
                b_norm = row.get("b_norm")
                claimed_delta = row.get(
                    "claimed_delta_norm")
                for label, value in (
                        ("a_norm", a_norm),
                        ("b_norm", b_norm),
                        ("claimed_delta_norm",
                         claimed_delta)):
                    if value is not None and (
                            not _is_number(value)
                            or value < 0):
                        add("invalid_delta_norm",
                            "module %r claims %s %r; it "
                            "must be a number >= 0"
                            % (name, label, value),
                            module=name)
                delta_norm = None
                if _is_number(claimed_delta) \
                        and claimed_delta >= 0:
                    delta_norm = float(claimed_delta)
                    if scaling is not None \
                            and _is_number(a_norm) \
                            and _is_number(b_norm):
                        bound = scaling * a_norm * b_norm
                        if claimed_delta > bound + max(
                                policy.claim_tolerance,
                                policy.claim_tolerance
                                * bound):
                            add("delta_norm_exceeds_factor_bound",
                                "module %r claims delta "
                                "norm %r but scaling %r "
                                "times A norm %r times B "
                                "norm %r bounds it at "
                                "%r; the claim is "
                                "impossible"
                                % (name, claimed_delta,
                                   scaling, a_norm, b_norm,
                                   bound), module=name)
                elif scaling is not None \
                        and _is_number(a_norm) \
                        and _is_number(b_norm):
                    # No claimed norm: the factor bound
                    # is the worst case the gate can
                    # hold the module to.
                    delta_norm = scaling * a_norm * b_norm
                if policy.max_delta_norm is not None:
                    if delta_norm is None:
                        add("missing_delta_norm",
                            "module %r reports no delta "
                            "norm and no factor norms, "
                            "so the declared cap cannot "
                            "be checked" % name,
                            module=name)
                    elif delta_norm \
                            > policy.max_delta_norm:
                        add("delta_norm_exceeded",
                            "module %r delta norm %r "
                            "passes the cap %r"
                            % (name, delta_norm,
                               policy.max_delta_norm),
                            module=name)
                if delta_norm is None:
                    delta_known = False
                else:
                    delta_squares += delta_norm ** 2
                declared[name] = {
                    "in_features": in_features,
                    "out_features": out_features,
                    "rank": rank,
                    "scaling": scaling,
                    "trainable_params":
                        module_trainable,
                    "delta_norm": delta_norm,
                }
            if policy.expected_modules is not None:
                for name in policy.expected_modules:
                    if name not in declared:
                        add("missing_module",
                            "expected module %r has no "
                            "adapter declared" % name,
                            module=name)
                for name in declared:
                    if name not in \
                            policy.expected_modules:
                        add("unexpected_module",
                            "module %r carries an "
                            "adapter but is not a "
                            "declared target" % name,
                            module=name)
            share = None
            if base_params is None:
                add("missing_base_params",
                    "adapter %r names no base parameter "
                    "count and the policy pins none, so "
                    "the trainable share cap cannot be "
                    "checked" % (adapter_id,))
            elif declared:
                share = trainable / (
                    base_params + trainable)
                if share > policy.max_trainable_share:
                    add("trainable_share_exceeded",
                        "adapter %r trains %d of %d "
                        "parameters, share %.6f "
                        "against the cap %.6f"
                        % (adapter_id, trainable,
                           base_params + trainable, share,
                           policy.max_trainable_share))
            claimed_trainable = meta.get(
                "claimed_trainable_params")
            if claimed_trainable is not None \
                    and claimed_trainable != trainable:
                add("claimed_trainable_params_mismatch",
                    "adapter %r claims %r trainable "
                    "parameters; its modules add up to "
                    "%d" % (adapter_id, claimed_trainable,
                            trainable))
            claimed_share = meta.get(
                "claimed_trainable_share")
            if claimed_share is not None and share \
                    is not None \
                    and not self._close(claimed_share,
                                        share):
                add("claimed_trainable_share_mismatch",
                    "adapter %r claims trainable share "
                    "%r; recomputed it is %r"
                    % (adapter_id, claimed_share, share))
            scaling = scalings.pop() \
                if len(scalings) == 1 else None
            claimed_scaling = meta.get("claimed_scaling")
            if claimed_scaling is not None:
                if scaling is None:
                    add("claimed_scaling_mismatch",
                        "adapter %r claims one scaling "
                        "%r but its modules do not share "
                        "one" % (adapter_id,
                                 claimed_scaling))
                elif not self._close(claimed_scaling,
                                     scaling):
                    add("claimed_scaling_mismatch",
                        "adapter %r claims scaling %r; "
                        "alpha %r and rank under %s "
                        "give %r"
                        % (adapter_id, claimed_scaling,
                           alpha, policy.scaling_mode,
                           scaling))
            delta_total = math.sqrt(delta_squares) \
                if delta_known and declared else None
            if policy.max_total_delta_norm is not None:
                if delta_total is None:
                    add("missing_delta_norm",
                        "adapter %r reports no total "
                        "delta norm, so the declared "
                        "cap cannot be checked"
                        % (adapter_id,))
                elif delta_total \
                        > policy.max_total_delta_norm:
                    add("total_delta_norm_exceeded",
                        "adapter %r total delta norm "
                        "%r passes the cap %r"
                        % (adapter_id, delta_total,
                           policy.max_total_delta_norm))
            info = {"trainable_params": trainable
                    if declared else None,
                    "trainable_share": share,
                    "scaling": scaling,
                    "delta_norm_total": delta_total}
            if findings:
                return findings, adapters, info, False
            adapters[adapter_id] = {
                "modules": declared,
                "trainable_params": trainable,
                "trainable_share": share,
                "scaling": scaling,
                "delta_norm_total": delta_total,
                "base_params": base_params,
                "total_steps": 0,
                "passing_evals": 0,
                "eval_blocked": False,
                "merged_artifact": None,
                "serving": False,
            }
            info["message"] = (
                "adapter %r declared on %d module(s), "
                "%d trainable parameters, share %.6f"
                % (adapter_id, len(declared), trainable,
                   share))
            return findings, adapters, info, False

        return evaluate

    def verify_declare(self, at, adapter_id, modules,
                       **meta):
        return self._run(
            at, self._evaluate_declare(
                at, adapter_id, modules, meta),
            "declarations", adapter_id=adapter_id)

    def audit_declare(self, at, adapter_id, modules,
                      **meta):
        return self._run(
            at, self._evaluate_declare(
                at, adapter_id, modules, meta),
            "declarations", adapter_id=adapter_id,
            audit=True)

    # Training records.

    def _evaluate_training(self, at, adapter_id, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(AdapterFinding(
                kind, message, step_index=at,
                adapter_id=adapter_id))

        def evaluate(adapters):
            self._check_base(add, meta.get("base_model"),
                             meta.get("base_checksum"))
            entry = adapters.get(adapter_id)
            if entry is None:
                add("unknown_adapter",
                    "training names adapter %r, which "
                    "was never declared" % (adapter_id,))
                return findings, adapters, {}, False
            if entry["merged_artifact"] is not None:
                add("training_after_merge",
                    "adapter %r was merged into %r; "
                    "training it further trains a delta "
                    "the artifact already carries"
                    % (adapter_id,
                       entry["merged_artifact"]))
            steps = meta.get("steps")
            if steps is None:
                add("missing_training_steps",
                    "training for adapter %r records no "
                    "step count" % (adapter_id,))
            elif not _is_int(steps) or steps < 1:
                add("invalid_training_steps",
                    "training for adapter %r claims %r "
                    "steps; it must be an integer >= 1"
                    % (adapter_id, steps))
                steps = None
            claimed_total = meta.get("claimed_total_steps")
            if claimed_total is not None and steps \
                    is not None and claimed_total != \
                    entry["total_steps"] + steps:
                add("claimed_total_steps_mismatch",
                    "adapter %r claims %r total steps; "
                    "%d recorded plus %d new is %d"
                    % (adapter_id, claimed_total,
                       entry["total_steps"], steps,
                       entry["total_steps"] + steps))
            claimed_trainable = meta.get(
                "claimed_trainable_params")
            if claimed_trainable is not None \
                    and claimed_trainable != \
                    entry["trainable_params"]:
                add("claimed_trainable_params_mismatch",
                    "training claims %r trainable "
                    "parameters; adapter %r declared %d"
                    % (claimed_trainable, adapter_id,
                       entry["trainable_params"]))
            grad_norm = meta.get("grad_norm")
            if grad_norm is not None and (
                    not _is_number(grad_norm)
                    or grad_norm < 0):
                add("invalid_grad_norm",
                    "training claims grad norm %r; it "
                    "must be a number >= 0"
                    % (grad_norm,))
            elif policy.max_grad_norm is not None:
                if grad_norm is None:
                    add("missing_grad_norm",
                        "training for adapter %r reports "
                        "no grad norm, so the declared "
                        "cap cannot be checked"
                        % (adapter_id,))
                elif grad_norm > policy.max_grad_norm:
                    add("grad_norm_exceeded",
                        "training grad norm %r passes "
                        "the cap %r"
                        % (grad_norm,
                           policy.max_grad_norm))
            loss = meta.get("loss")
            if loss is not None and not _is_number(loss):
                add("invalid_loss",
                    "training claims loss %r; it must "
                    "be a finite number" % (loss,))
            if findings:
                return findings, adapters, {}, False
            entry["total_steps"] += steps
            # New training invalidates earlier eval
            # evidence: the weights moved.
            entry["passing_evals"] = 0
            return findings, adapters, {
                "message":
                "adapter %r trained %d step(s), %d "
                "total, base frozen"
                % (adapter_id, steps,
                   entry["total_steps"])}, False

        return evaluate

    def verify_training(self, at, adapter_id, **meta):
        return self._run(
            at, self._evaluate_training(
                at, adapter_id, meta),
            "trainings", adapter_id=adapter_id)

    def audit_training(self, at, adapter_id, **meta):
        return self._run(
            at, self._evaluate_training(
                at, adapter_id, meta),
            "trainings", adapter_id=adapter_id,
            audit=True)

    # Evaluation records.

    def _evaluate_evaluation(self, at, adapter_id, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(AdapterFinding(
                kind, message, step_index=at,
                adapter_id=adapter_id))

        def evaluate(adapters):
            entry = adapters.get(adapter_id)
            if entry is None:
                add("unknown_adapter",
                    "evaluation names adapter %r, "
                    "which was never declared"
                    % (adapter_id,))
                return findings, adapters, {}, False
            if policy.eval_set is not None \
                    and meta.get("eval_set") \
                    != policy.eval_set:
                add("eval_set_mismatch",
                    "evaluation names set %r against "
                    "the declared %r"
                    % (meta.get("eval_set"),
                       policy.eval_set))
            score = meta.get("score")
            base_score = meta.get("base_score")
            if not _is_number(score) \
                    or not _is_number(base_score):
                add("missing_eval_scores",
                    "evaluation for adapter %r records "
                    "score %r and base score %r; both "
                    "must be finite numbers on the "
                    "same set"
                    % (adapter_id, score, base_score))
                return findings, adapters, {}, False
            delta = score - base_score
            claimed_delta = meta.get("claimed_delta")
            if claimed_delta is not None \
                    and not self._close(claimed_delta,
                                        delta):
                add("claimed_eval_delta_mismatch",
                    "evaluation claims delta %r; score "
                    "%r minus base %r is %r"
                    % (claimed_delta, score, base_score,
                       delta))
            regression = False
            if policy.max_eval_regression is not None \
                    and delta < \
                    -policy.max_eval_regression \
                    - policy.claim_tolerance:
                regression = True
                add("eval_regression_exceeded",
                    "adapter %r scores %r against base "
                    "%r, a regression of %r past the "
                    "bound %r"
                    % (adapter_id, score, base_score,
                       -delta,
                       policy.max_eval_regression))
            if findings:
                block = regression and len(findings) == 1
                if block:
                    entry["passing_evals"] = 0
                    entry["eval_blocked"] = True
                return findings, adapters, {}, block
            entry["passing_evals"] += 1
            entry["eval_blocked"] = False
            return findings, adapters, {
                "message":
                "adapter %r evaluation passed, delta "
                "%r, %d consecutive passing"
                % (adapter_id, delta,
                   entry["passing_evals"])}, False

        return evaluate

    def verify_evaluation(self, at, adapter_id, **meta):
        return self._run(
            at, self._evaluate_evaluation(
                at, adapter_id, meta),
            "evaluations_passed", adapter_id=adapter_id)

    def audit_evaluation(self, at, adapter_id, **meta):
        return self._run(
            at, self._evaluate_evaluation(
                at, adapter_id, meta),
            "evaluations_passed", adapter_id=adapter_id,
            audit=True)

    # Merge and serve records.

    def _check_eval_gate(self, add, adapter_id, entry,
                         action):
        if entry["eval_blocked"]:
            add("eval_blocked_%s" % action,
                "adapter %r has an unresolved "
                "evaluation regression; a passing "
                "evaluation must clear it before %s"
                % (adapter_id, action))
        elif entry["passing_evals"] < \
                self.policy.min_passing_evals:
            add("insufficient_passing_evals",
                "adapter %r has %d consecutive "
                "passing evaluation(s) against the "
                "declared %d required before %s"
                % (adapter_id, entry["passing_evals"],
                   self.policy.min_passing_evals, action))

    def _evaluate_merge(self, at, adapter_id, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(AdapterFinding(
                kind, message, step_index=at,
                adapter_id=adapter_id))

        def evaluate(adapters):
            self._check_base(add, meta.get("base_model"),
                             meta.get("base_checksum"))
            entry = adapters.get(adapter_id)
            if entry is None:
                add("unknown_adapter",
                    "merge names adapter %r, which was "
                    "never declared" % (adapter_id,))
                return findings, adapters, {}, False
            artifact = meta.get("merged_artifact")
            if not isinstance(artifact, str) \
                    or not artifact:
                add("invalid_merged_artifact",
                    "merge names artifact %r; it must "
                    "be a non-empty name" % (artifact,))
            if not policy.allow_merge:
                add("merge_not_allowed",
                    "the policy does not allow merging; "
                    "adapter %r must be served beside "
                    "the base" % (adapter_id,))
            if entry["merged_artifact"] is not None:
                add("duplicate_merge",
                    "adapter %r was already merged "
                    "into %r; merging again folds its "
                    "delta in twice"
                    % (adapter_id,
                       entry["merged_artifact"]))
            self._check_eval_gate(add, adapter_id, entry,
                                  "merge")
            claimed_params = meta.get(
                "claimed_merged_params")
            if claimed_params is not None \
                    and entry["base_params"] is not None \
                    and claimed_params != \
                    entry["base_params"]:
                add("claimed_merged_params_mismatch",
                    "merged artifact claims %r "
                    "parameters; folding an adapter "
                    "into the base leaves exactly the "
                    "base count %d"
                    % (claimed_params,
                       entry["base_params"]))
            claimed_evals = meta.get(
                "claimed_passing_evals")
            if claimed_evals is not None \
                    and claimed_evals != \
                    entry["passing_evals"]:
                add("claimed_passing_evals_mismatch",
                    "merge claims %r passing "
                    "evaluations; %d are on record"
                    % (claimed_evals,
                       entry["passing_evals"]))
            if findings:
                return findings, adapters, {}, False
            entry["merged_artifact"] = artifact
            entry["serving"] = False
            return findings, adapters, {
                "merged_artifact": artifact,
                "message":
                "adapter %r merged into %r after %d "
                "passing evaluation(s)"
                % (adapter_id, artifact,
                   entry["passing_evals"])}, False

        return evaluate

    def verify_merge(self, at, adapter_id, **meta):
        return self._run(
            at, self._evaluate_merge(at, adapter_id, meta),
            "merges", adapter_id=adapter_id)

    def audit_merge(self, at, adapter_id, **meta):
        return self._run(
            at, self._evaluate_merge(at, adapter_id, meta),
            "merges", adapter_id=adapter_id, audit=True)

    def _evaluate_serve(self, at, adapter_ids, meta):
        policy = self.policy
        findings = []

        def add(kind, message, adapter_id=None):
            findings.append(AdapterFinding(
                kind, message, step_index=at,
                adapter_id=adapter_id))

        def evaluate(adapters):
            self._check_base(add, meta.get("base_model"),
                             meta.get("base_checksum"))
            if isinstance(adapter_ids, (str, bytes)) \
                    or adapter_ids is None:
                ids = [adapter_ids] \
                    if isinstance(adapter_ids, str) \
                    else []
            else:
                try:
                    ids = list(adapter_ids)
                except TypeError:
                    ids = []
            if not ids:
                add("empty_serve_stack",
                    "serve record names no adapters")
            if len(ids) > policy.max_stacked_adapters:
                add("stack_size_exceeded",
                    "serve stack holds %d adapters "
                    "against the cap %d; adapters "
                    "evaluated alone do not compose "
                    "for free"
                    % (len(ids),
                       policy.max_stacked_adapters))
            seen = set()
            for adapter_id in ids:
                if adapter_id in seen:
                    add("duplicate_adapter_in_stack",
                        "adapter %r appears twice in "
                        "the serve stack; its delta "
                        "would apply twice"
                        % (adapter_id,),
                        adapter_id=adapter_id)
                seen.add(adapter_id)
            weights = meta.get("weights")
            weight_of = {}
            if isinstance(weights, dict):
                weight_of = dict(weights)
            elif weights is not None:
                try:
                    weight_list = list(weights)
                except TypeError:
                    weight_list = []
                if len(weight_list) != len(ids):
                    add("invalid_serving_weights",
                        "serve record carries %d "
                        "weights for %d adapters"
                        % (len(weight_list), len(ids)))
                else:
                    weight_of = dict(zip(ids,
                                         weight_list))
            combined_rank_by_module: dict = {}
            triangle_bound = 0.0
            bound_known = True
            for adapter_id in ids:
                entry = adapters.get(adapter_id)
                if entry is None:
                    add("unknown_adapter",
                        "serve stack names adapter %r, "
                        "which was never declared"
                        % (adapter_id,),
                        adapter_id=adapter_id)
                    bound_known = False
                    continue
                if entry["merged_artifact"] is not None:
                    add("merged_adapter_served_again",
                        "adapter %r was merged into %r "
                        "and is still in the serve "
                        "stack; its delta would apply "
                        "twice"
                        % (adapter_id,
                           entry["merged_artifact"]),
                        adapter_id=adapter_id)

                def gated(kind, message,
                          adapter_id=adapter_id):
                    add(kind, message,
                        adapter_id=adapter_id)

                self._check_eval_gate(
                    gated, adapter_id, entry, "serve")
                weight = weight_of.get(adapter_id, 1.0)
                if not _is_number(weight) or weight <= 0:
                    add("invalid_serving_weight",
                        "adapter %r serving weight %r "
                        "must be a number > 0"
                        % (adapter_id, weight),
                        adapter_id=adapter_id)
                    weight = None
                elif policy.max_serving_weight \
                        is not None \
                        and weight > \
                        policy.max_serving_weight:
                    add("serving_weight_exceeded",
                        "adapter %r serving weight %r "
                        "passes the cap %r"
                        % (adapter_id, weight,
                           policy.max_serving_weight),
                        adapter_id=adapter_id)
                for module, spec in \
                        entry["modules"].items():
                    combined_rank_by_module[module] = \
                        combined_rank_by_module.get(
                            module, 0) + spec["rank"]
                if weight is None \
                        or entry["delta_norm_total"] \
                        is None:
                    bound_known = False
                else:
                    triangle_bound += abs(weight) * \
                        entry["delta_norm_total"]
            combined_rank = max(
                combined_rank_by_module.values(),
                default=None)
            if policy.max_combined_rank is not None:
                for module, rank in \
                        combined_rank_by_module.items():
                    if rank > policy.max_combined_rank:
                        findings.append(AdapterFinding(
                            "combined_rank_exceeded",
                            "stacked adapters sum to "
                            "rank %d on module %r "
                            "against the cap %d"
                            % (rank, module,
                               policy.max_combined_rank),
                            step_index=at, module=module))
            claimed_rank = meta.get(
                "claimed_combined_rank")
            if claimed_rank is not None \
                    and combined_rank is not None \
                    and claimed_rank != combined_rank:
                add("claimed_combined_rank_mismatch",
                    "serve record claims combined "
                    "rank %r; the stack sums to %d on "
                    "its most stacked module"
                    % (claimed_rank, combined_rank))
            claimed_total = meta.get(
                "claimed_total_delta_norm")
            if claimed_total is not None:
                if not _is_number(claimed_total) \
                        or claimed_total < 0:
                    add("invalid_delta_norm",
                        "claimed total delta norm %r "
                        "must be a number >= 0"
                        % (claimed_total,))
                elif bound_known and claimed_total > \
                        triangle_bound + max(
                            policy.claim_tolerance,
                            policy.claim_tolerance
                            * triangle_bound):
                    add("combined_delta_norm_exceeds_triangle_bound",
                        "serve record claims combined "
                        "delta norm %r but the "
                        "triangle bound over the stack "
                        "is %r; the claim is impossible"
                        % (claimed_total,
                           triangle_bound))
            effective_total = claimed_total \
                if _is_number(claimed_total) \
                else (triangle_bound if bound_known
                      else None)
            if policy.max_total_delta_norm is not None:
                if effective_total is None:
                    add("missing_delta_norm",
                        "serve stack reports no total "
                        "delta norm, so the declared "
                        "cap cannot be checked")
                elif effective_total > \
                        policy.max_total_delta_norm:
                    add("total_delta_norm_exceeded",
                        "serve stack total delta norm "
                        "%r passes the cap %r"
                        % (effective_total,
                           policy.max_total_delta_norm))
            info = {"serving": tuple(ids),
                    "combined_rank": combined_rank,
                    "delta_norm_total":
                    triangle_bound if bound_known
                    else None}
            if findings:
                return findings, adapters, info, False
            for adapter_id in ids:
                adapters[adapter_id]["serving"] = True
            info["message"] = (
                "serving %d adapter(s) on base %r, "
                "combined rank %r, delta norm bound %r"
                % (len(ids), policy.base_model,
                   combined_rank,
                   round(triangle_bound, 6)))
            return findings, adapters, info, False

        return evaluate

    def verify_serve(self, at, adapter_ids, **meta):
        first = adapter_ids[0] if isinstance(
            adapter_ids, (list, tuple)) and adapter_ids \
            else adapter_ids \
            if isinstance(adapter_ids, str) else None
        return self._run(
            at, self._evaluate_serve(
                at, adapter_ids, meta),
            "serves", adapter_id=first)

    def audit_serve(self, at, adapter_ids, **meta):
        first = adapter_ids[0] if isinstance(
            adapter_ids, (list, tuple)) and adapter_ids \
            else adapter_ids \
            if isinstance(adapter_ids, str) else None
        return self._run(
            at, self._evaluate_serve(
                at, adapter_ids, meta),
            "serves", adapter_id=first, audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("adapter")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_META_KEYS = (
    "base_model", "base_checksum", "base_params", "rank",
    "alpha", "dropout", "claimed_scaling",
    "claimed_trainable_params", "claimed_trainable_share",
    "steps", "claimed_total_steps", "grad_norm", "loss",
    "score", "base_score", "claimed_delta", "eval_set",
    "merged_artifact", "claimed_merged_params",
    "claimed_passing_evals", "weights",
    "claimed_combined_rank", "claimed_total_delta_norm")


def check_adapter(source: Any,
                  policy: AdapterPolicy) -> AdapterReport:
    """Grade a recorded run against adapter rules."""
    ledger = AdapterLedger(policy)
    findings: list = []
    tools = {
        "adapter_declare": "declare",
        "adapter_training": "train",
        "adapter_evaluation": "evaluate",
        "adapter_merge": "merge",
        "adapter_serve": "serve",
    }
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("declare", "train", "evaluate",
                          "merge", "serve"):
            continue
        at = args.get("at", args.get("step_index", index))
        meta = {key: args[key] for key in _META_KEYS
                if key in args}
        try:
            if action == "declare":
                decision = ledger.verify_declare(
                    at, args.get("adapter_id"),
                    args.get("modules") or [], **meta)
            elif action == "train":
                decision = ledger.verify_training(
                    at, args.get("adapter_id"), **meta)
            elif action == "evaluate":
                decision = ledger.verify_evaluation(
                    at, args.get("adapter_id"), **meta)
            elif action == "merge":
                decision = ledger.verify_merge(
                    at, args.get("adapter_id"), **meta)
            else:
                ids = args.get("adapter_ids")
                if ids is None:
                    ids = args.get("adapter_id")
                decision = ledger.verify_serve(
                    at, ids, **meta)
        except (ValueError, TypeError) as exc:
            findings.append(AdapterFinding(
                "invalid_adapter_record",
                "record %d is not a valid adapter "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(AdapterFinding(
                finding.kind, finding.message,
                step_index=index, module=finding.module,
                adapter_id=finding.adapter_id, tool=tool,
                severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    return AdapterReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        declarations=ledger.declarations,
        trainings=ledger.trainings,
        evaluations_passed=ledger.evaluations_passed,
        merges=ledger.merges, serves=ledger.serves,
        adapters=len(ledger._adapters))


def adapter_contract(policy: AdapterPolicy,
                     name: str = "adapter-contracts",
                     severity: str = "error"
                     ) -> TrajectoryContract:
    """Package adapter grading as a contract."""
    def predicate(records):
        report = check_adapter(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("adapter contract broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "base_model": "base-v3",
        "max_trainable_share": 0.02,
        "base_checksum": "sha-base-v3",
        "base_params": 1000000,
        "rank": 8,
        "alpha": 16,
        "expected_modules": ("q_proj", "v_proj"),
        "max_delta_norm": 0.25,
        "max_total_delta_norm": 0.5,
        "max_grad_norm": 1.0,
        "max_eval_regression": 0.01,
        "min_passing_evals": 2,
        "eval_set": "eval-v1",
        "max_stacked_adapters": 2,
        "max_combined_rank": 16,
        "max_serving_weight": 1.0,
    }
    kwargs.update(overrides)
    return AdapterPolicy(**kwargs)


def _modules(**overrides):
    rows = [
        {"module": "q_proj", "in_features": 512,
         "out_features": 512, "a_norm": 0.3,
         "b_norm": 0.4, "claimed_delta_norm": 0.2,
         "claimed_trainable_params": 8192},
        {"module": "v_proj", "in_features": 512,
         "out_features": 512, "a_norm": 0.3,
         "b_norm": 0.4, "claimed_delta_norm": 0.2,
         "claimed_trainable_params": 8192},
    ]
    for row in rows:
        row.update(overrides.get(row["module"], {}))
    return rows


def _record(tool, at, **args):
    args.setdefault("base_model", "base-v3")
    args.setdefault("base_checksum", "sha-base-v3")
    args["at"] = at
    return {"tool": tool, "args": args}


def _declare(at=0, adapter_id="adapter-a", modules=None,
             **extra):
    extra.setdefault("rank", 8)
    extra.setdefault("alpha", 16)
    extra.setdefault("claimed_scaling", 2.0)
    extra.setdefault("claimed_trainable_params", 16384)
    return _record(
        "adapter_declare", at, adapter_id=adapter_id,
        modules=_modules() if modules is None else modules,
        **extra)


def _train(at=1, adapter_id="adapter-a", **extra):
    extra.setdefault("steps", 100)
    extra.setdefault("grad_norm", 0.5)
    return _record("adapter_training", at,
                   adapter_id=adapter_id, **extra)


def _evaluate(at=2, adapter_id="adapter-a", **extra):
    extra.setdefault("score", 0.82)
    extra.setdefault("base_score", 0.80)
    extra.setdefault("claimed_delta", 0.02)
    extra.setdefault("eval_set", "eval-v1")
    return _record("adapter_evaluation", at,
                   adapter_id=adapter_id, **extra)


def _merge(at=4, adapter_id="adapter-a", **extra):
    extra.setdefault("merged_artifact", "base-v3-plus-a")
    extra.setdefault("claimed_merged_params", 1000000)
    extra.setdefault("claimed_passing_evals", 2)
    return _record("adapter_merge", at,
                   adapter_id=adapter_id, **extra)


def _serve(at=4, adapter_ids=("adapter-a",), **extra):
    return _record("adapter_serve", at,
                   adapter_ids=list(adapter_ids), **extra)


def _ready(adapter_id="adapter-a"):
    return [_declare(adapter_id=adapter_id),
            _train(adapter_id=adapter_id),
            _evaluate(adapter_id=adapter_id),
            _evaluate(at=3, adapter_id=adapter_id)]


def seeded_adapter_cases() -> list:
    """Planted adapter breaks and clean near misses.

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

    planted("served-on-wrong-base",
            "base_model_mismatch",
            [_declare(base_model="base-v4")])
    planted("base-checksum-swapped",
            "base_checksum_mismatch",
            [_declare(base_checksum="sha-other")])
    planted("alpha-rescaled-silently", "alpha_mismatch",
            [_declare(alpha=32, claimed_scaling=4.0)])
    planted("rank-swapped", "rank_mismatch",
            [_declare(rank=16,
                      claimed_trainable_params=32768,
                      claimed_scaling=1.0,
                      modules=_modules(
                          q_proj={
                              "claimed_trainable_params":
                              16384},
                          v_proj={
                              "claimed_trainable_params":
                              16384}))],
            _seed_policy(max_trainable_share=0.05))
    planted("trainable-share-past-cap",
            "trainable_share_exceeded", [_declare()],
            _seed_policy(max_trainable_share=0.01))
    planted("claimed-trainable-understated",
            "claimed_trainable_params_mismatch",
            [_declare(claimed_trainable_params=8000)])
    planted("claimed-scaling-wrong",
            "claimed_scaling_mismatch",
            [_declare(claimed_scaling=1.0)])
    planted("delta-norm-impossible",
            "delta_norm_exceeds_factor_bound",
            [_declare(modules=_modules(
                q_proj={"claimed_delta_norm": 0.3}))],
            _seed_policy(max_delta_norm=0.5,
                         max_total_delta_norm=1.0))
    planted("delta-norm-past-cap", "delta_norm_exceeded",
            [_declare(modules=_modules(
                q_proj={"a_norm": 0.5, "b_norm": 0.5,
                        "claimed_delta_norm": 0.4}))],
            _seed_policy(max_total_delta_norm=1.0))
    planted("target-module-omitted", "missing_module",
            [_declare(modules=_modules()[:1],
                      claimed_trainable_params=8192)])
    planted("undeclared-target-module",
            "unexpected_module",
            [_declare(modules=_modules() + [
                {"module": "o_proj", "in_features": 512,
                 "out_features": 512, "a_norm": 0.1,
                 "b_norm": 0.1,
                 "claimed_delta_norm": 0.02}],
                claimed_trainable_params=24576)],
            _seed_policy(max_trainable_share=0.05))
    planted("module-declared-twice", "duplicate_module",
            [_declare(modules=_modules()
                      + [_modules()[0]],
                      claimed_trainable_params=16384)])
    planted("base-moved-during-training",
            "base_checksum_mismatch",
            [_declare(),
             _train(base_checksum="sha-moved")])
    planted("grad-norm-past-cap", "grad_norm_exceeded",
            [_declare(), _train(grad_norm=2.0)])
    planted("claimed-total-steps-inflated",
            "claimed_total_steps_mismatch",
            [_declare(),
             _train(claimed_total_steps=500)])
    planted("eval-regression-blocks-merge",
            "eval_blocked_merge",
            [_declare(), _train(), _evaluate(),
             _evaluate(at=3, score=0.75,
                       claimed_delta=-0.05),
             _merge(claimed_passing_evals=0)])
    planted("claimed-eval-delta-inflated",
            "claimed_eval_delta_mismatch",
            [_declare(), _train(),
             _evaluate(claimed_delta=0.10)])
    planted("merge-after-one-eval",
            "insufficient_passing_evals",
            [_declare(), _train(), _evaluate(),
             _merge(at=3, claimed_passing_evals=1)])
    planted("merged-adapter-served-again",
            "merged_adapter_served_again",
            _ready() + [_merge(), _serve(at=5)])
    planted("merged-twice", "duplicate_merge",
            _ready() + [_merge(), _merge(at=5)])
    planted("merged-params-keep-adapter",
            "claimed_merged_params_mismatch",
            _ready() + [_merge(
                claimed_merged_params=1016384)])
    planted("stack-past-cap", "stack_size_exceeded",
            _ready() + _ready("adapter-b")
            + [_serve(at=8, adapter_ids=(
                "adapter-a", "adapter-b", "adapter-c"))],
            _seed_policy(max_total_delta_norm=2.0))
    planted("adapter-twice-in-stack",
            "duplicate_adapter_in_stack",
            _ready() + [_serve(adapter_ids=(
                "adapter-a", "adapter-a"))])
    planted("combined-rank-past-cap",
            "combined_rank_exceeded",
            _ready() + [
                _declare(at=4, adapter_id="adapter-b"),
                _train(at=5, adapter_id="adapter-b"),
                _evaluate(at=6, adapter_id="adapter-b"),
                _evaluate(at=7, adapter_id="adapter-b"),
                _serve(at=8, adapter_ids=(
                    "adapter-a", "adapter-b"))],
            _seed_policy(max_combined_rank=12,
                         max_total_delta_norm=2.0))
    planted("combined-norm-impossible",
            "combined_delta_norm_exceeds_triangle_bound",
            _ready() + [_serve(
                claimed_total_delta_norm=0.9)])
    planted("serving-weight-past-cap",
            "serving_weight_exceeded",
            _ready() + [_serve(weights=[1.5])],
            _seed_policy(max_total_delta_norm=2.0))
    planted("serve-before-eval",
            "insufficient_passing_evals",
            [_declare(), _train(), _serve(at=2)])
    planted("training-after-merge",
            "training_after_merge",
            _ready() + [_merge(), _train(at=5)])
    planted("unknown-adapter-served", "unknown_adapter",
            [_serve(at=0, adapter_ids=("ghost",))])
    planted("eval-on-wrong-set", "eval_set_mismatch",
            [_declare(), _train(),
             _evaluate(eval_set="eval-v2")])

    clean("declare-train-eval-serve",
          _ready() + [_serve()])
    clean("declare-train-eval-merge",
          _ready() + [_merge()])
    clean("share-exactly-at-cap", [_declare()],
          _seed_policy(
              max_trainable_share=16384 / 1016384))
    clean("regression-exactly-at-bound",
          [_declare(), _train(),
           _evaluate(score=0.79, claimed_delta=-0.01),
           _evaluate(at=3), _serve()])
    clean("serving-weight-exactly-at-cap",
          _ready() + [_serve(weights=[1.0])],
          _seed_policy(max_total_delta_norm=2.0))
    clean("two-adapters-stacked-inside-caps",
          _ready() + [
              _declare(at=4, adapter_id="adapter-b"),
              _train(at=5, adapter_id="adapter-b"),
              _evaluate(at=6, adapter_id="adapter-b"),
              _evaluate(at=7, adapter_id="adapter-b"),
              _serve(at=8, adapter_ids=(
                  "adapter-a", "adapter-b"),
                  weights=[0.5, 0.5],
                  claimed_combined_rank=16)],
          _seed_policy(max_total_delta_norm=2.0))
    clean("sqrt-rank-scaling",
          [_declare(alpha=8, claimed_scaling=8 / 2.8284271247461903)],
          _seed_policy(
              alpha=8, scaling_mode="alpha_over_sqrt_rank",
              max_delta_norm=0.5))
    clean("retrain-resets-eval-evidence-then-reevals",
          _ready() + [_train(at=4), _evaluate(at=5),
                      _evaluate(at=6), _merge(at=7)])
    clean("factor-bound-as-worst-case-norm",
          [_declare(modules=[
              {key: value for key, value in row.items()
               if key != "claimed_delta_norm"}
              for row in _modules()])])
    clean("minimal-policy",
          [_record("adapter_declare", 0,
                   adapter_id="adapter-a",
                   modules=[{"module": "q_proj",
                             "in_features": 64,
                             "out_features": 64}],
                   rank=4, alpha=8, base_params=100000),
           _record("adapter_evaluation", 1,
                   adapter_id="adapter-a", score=0.9,
                   base_score=0.8),
           _record("adapter_serve", 2,
                   adapter_ids=["adapter-a"])],
          AdapterPolicy(base_model="base-v3",
                        max_trainable_share=0.05))
    return cases


def evaluate_adapter(cases: Optional[list] = None
                     ) -> dict:
    cases = seeded_adapter_cases() \
        if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_adapter(entry["records"],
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
