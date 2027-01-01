"""Quantization calibration drift contracts.

Post-training quantization picks a scale and zero point
per layer from a calibration set, then serves traffic
whose activations were never in that set. The failure is
quiet. Live activations grow past the calibrated clip
range, so a rising share of values saturates at the clip
bounds and the model answers with clipped arithmetic
while latency and throughput look better than ever. A
scale refit on live traffic, or swapped in by a config
reload, changes the arithmetic under a version string
that never moved. A layer dropped from the drift report
hides exactly the layer that drifted. And an artifact
promoted after one lucky window, or after a window that
already breached, ships the drift to every caller.

The mechanism here is a calibration, observation window,
recalibration, and promotion record stream checked
against a declared policy. The policy requires the two
numbers every quantization scheme is configured with,
the bit width and the maximum saturation share, because
a drift gate is meaningless without the scheme and the
clipping budget its owner chose. Calibration records
the per layer scale, zero point, clip range, and sample
count as the baseline of an epoch. The clip range must
fit inside the representable range the scale, zero
point, and bit width can express, and under a declared
symmetric scheme it must be symmetric. Each observation
window must report every calibrated layer, no more and
no fewer, with observed range, saturated and total
counts, and whichever error metrics the policy declares
bounds for: relative error against the reference root
mean square, cosine similarity to the reference output,
output mean shift in reference standard deviations, and
perplexity delta against the reference model. A bound
whose metric the window omits is refused, because an
unreported metric cannot prove it stayed inside. The
scale is pinned to the calibration baseline unless the
policy declares a drift allowance, and the zero point
never moves inside an epoch. Changing either honestly
means an explicit recalibration with a recorded reason,
which starts a new epoch and resets the evidence.
Promotion requires a declared run of consecutive passing
windows since calibration, no unresolved drift breach,
and a calibration that has not gone stale. A refused
window blocks promotion until a later window passes, so
a breach cannot be averaged away by earlier clean
windows. Claimed saturation shares, relative errors,
and perplexity deltas are recomputed from the recorded
counts and metrics.

``QuantizationPolicy`` declares the scheme. Policies
serialise with ``to_dict`` and ``from_dict``, unknown
fields rejected, fingerprint verified against contents.

``QuantizationLedger`` is the live gate.
``verify_calibration``, ``verify_window``,
``verify_recalibration``, and ``verify_promotion`` check
one record and either accept it, advancing the epoch
state, or refuse it naming every break found. The
``audit_`` variants run the same checks without
mutating anything, including the promotion block. A
refused window mutates nothing except the checked and
rejected counters and the promotion block it sets, and
the step clock only moves forward.

``check_quantization`` grades a recorded run, trace, or
record list after the fact. Records name
``quantization_calibration``, ``quantization_window``,
``quantization_recalibration``, or
``quantization_promotion``, or carry an ``action`` of
calibrate, window, recalibrate, or promote in ``args``,
nested under ``args["quantization"]`` or flat. Findings
name the failure, and ``quantization_contract``
packages the grading as a trajectory contract.

Honest limits. These contracts grade recorded scales,
ranges, counts, and error metrics, not activations. A
layer whose saturation nobody counted, a calibration
set that never resembled live traffic, and a reference
metric computed on the wrong prompts all pass if the
record is internally consistent. The representable range
check assumes unsigned affine quantization with codes
from zero to two to the bits minus one; signed schemes
must state their zero point on that basis. Saturation
share counts values at the clip bounds as recorded, so
a stack that counts only overflow past the bounds, or
that clips before counting, reports a different number
than the gate assumes. Error metrics are compared
against declared bounds, not judged for statistical
significance: a window with few samples can pass a
cosine floor by luck, and the sample floor binds
calibration, not windows, unless the caller records
totals honestly. Nothing here judges whether the bit
width or the bounds were well chosen, whether the
calibration set was representative, or whether the
quantized model is good enough to serve; promotion
means the recorded evidence met the declared gate, not
that the artifact is safe.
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
class QuantizationPolicy:
    """The declared quantization scheme and drift gate.

    ``bits`` is the code width and
    ``max_saturation_share`` caps the share of values at
    the clip bounds in any layer of any window. Both are
    required. ``group_size`` and ``symmetric`` declare
    the scheme shape. ``min_calibration_samples`` floors
    the calibration sample count per layer.
    ``max_scale_drift`` is the relative scale movement
    allowed inside an epoch; zero, the default, pins the
    scale to calibration. ``max_range_expansion`` caps
    how far the observed range may pass the clip range,
    as a share of the clip width.
    ``max_relative_error``, ``min_cosine_similarity``,
    ``max_output_mean_shift``, and
    ``max_perplexity_delta`` bound the error metrics a
    window must then report. ``max_windows_since_
    calibration`` and ``max_calibration_age_steps``
    declare when a calibration goes stale.
    ``min_passing_windows`` is the run of consecutive
    passing windows promotion requires.
    ``allow_recalibration`` permits an explicit new epoch
    with a recorded reason. ``expected_layers`` names
    the layers calibration must cover exactly.
    ``model_version``, ``calibration_set``, and
    ``quantizer_version`` pin the versions records must
    name. ``claim_tolerance`` is the relative tolerance
    for recomputed claims.
    """

    bits: int
    max_saturation_share: float
    group_size: Optional[int] = None
    symmetric: bool = False
    min_calibration_samples: Optional[int] = None
    max_scale_drift: float = 0.0
    max_range_expansion: Optional[float] = None
    max_relative_error: Optional[float] = None
    min_cosine_similarity: Optional[float] = None
    max_output_mean_shift: Optional[float] = None
    max_perplexity_delta: Optional[float] = None
    max_windows_since_calibration: Optional[int] = None
    max_calibration_age_steps: Optional[int] = None
    min_passing_windows: int = 1
    allow_recalibration: bool = True
    expected_layers: Optional[tuple] = None
    model_version: Optional[str] = None
    calibration_set: Optional[str] = None
    quantizer_version: Optional[str] = None
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.bits) or not 2 <= self.bits <= 16:
            raise ValueError(
                "bits must be an integer between 2 and 16")
        if not _is_number(self.max_saturation_share) \
                or not 0 <= self.max_saturation_share <= 1:
            raise ValueError(
                "max_saturation_share must be a number "
                "between 0 and 1")
        if self.group_size is not None and (
                not _is_int(self.group_size)
                or self.group_size < 1):
            raise ValueError(
                "group_size must be an integer >= 1 or None")
        for name in ("symmetric", "allow_recalibration"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError("%s must be a bool" % name)
        if self.min_calibration_samples is not None and (
                not _is_int(self.min_calibration_samples)
                or self.min_calibration_samples < 1):
            raise ValueError(
                "min_calibration_samples must be an "
                "integer >= 1 or None")
        if not _is_number(self.max_scale_drift) \
                or self.max_scale_drift < 0:
            raise ValueError(
                "max_scale_drift must be a number >= 0")
        for name in ("max_range_expansion",
                     "max_relative_error",
                     "max_output_mean_shift",
                     "max_perplexity_delta"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_number(value) or value < 0):
                raise ValueError(
                    "%s must be a number >= 0 or None" % name)
        if self.min_cosine_similarity is not None and (
                not _is_number(self.min_cosine_similarity)
                or not -1 <= self.min_cosine_similarity <= 1):
            raise ValueError(
                "min_cosine_similarity must be a number "
                "between -1 and 1 or None")
        for name in ("max_windows_since_calibration",
                     "max_calibration_age_steps"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_int(value) or value < 0):
                raise ValueError(
                    "%s must be an integer >= 0 or None"
                    % name)
        if not _is_int(self.min_passing_windows) \
                or self.min_passing_windows < 1:
            raise ValueError(
                "min_passing_windows must be an integer "
                ">= 1")
        if self.expected_layers is not None:
            layers = self.expected_layers
            if isinstance(layers, (str, bytes)):
                raise ValueError(
                    "expected_layers must be a list of "
                    "layer names or None")
            try:
                layers = tuple(layers)
            except TypeError:
                raise ValueError(
                    "expected_layers must be a list of "
                    "layer names or None")
            if not layers or any(
                    not isinstance(name, str) or not name
                    for name in layers):
                raise ValueError(
                    "expected_layers must name at least "
                    "one non-empty layer")
            if len(set(layers)) != len(layers):
                raise ValueError(
                    "expected_layers must not repeat a "
                    "layer")
            object.__setattr__(self, "expected_layers",
                               layers)
        for name in ("model_version", "calibration_set",
                     "quantizer_version"):
            value = getattr(self, name)
            if value is not None and (
                    not isinstance(value, str) or not value):
                raise ValueError(
                    "%s must be a non-empty string or None"
                    % name)
        if not _is_number(self.claim_tolerance) \
                or self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    @property
    def max_code(self) -> int:
        return 2 ** self.bits - 1

    def _contents(self) -> dict:
        return {
            "bits": self.bits,
            "max_saturation_share":
                self.max_saturation_share,
            "group_size": self.group_size,
            "symmetric": self.symmetric,
            "min_calibration_samples":
                self.min_calibration_samples,
            "max_scale_drift": self.max_scale_drift,
            "max_range_expansion":
                self.max_range_expansion,
            "max_relative_error": self.max_relative_error,
            "min_cosine_similarity":
                self.min_cosine_similarity,
            "max_output_mean_shift":
                self.max_output_mean_shift,
            "max_perplexity_delta":
                self.max_perplexity_delta,
            "max_windows_since_calibration":
                self.max_windows_since_calibration,
            "max_calibration_age_steps":
                self.max_calibration_age_steps,
            "min_passing_windows": self.min_passing_windows,
            "allow_recalibration":
                self.allow_recalibration,
            "expected_layers": list(self.expected_layers)
            if self.expected_layers is not None else None,
            "model_version": self.model_version,
            "calibration_set": self.calibration_set,
            "quantizer_version": self.quantizer_version,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "QuantizationPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(bits=8,
                       max_saturation_share=0.01)._contents()
        unknown = set(data) - set(defaults) \
            - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        for name in ("bits", "max_saturation_share"):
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
class QuantizationFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    layer: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "layer": self.layer,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class QuantizationDecision:
    """The verdict for one quantization record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    epoch: int = 0
    layers: int = 0
    windows_since_calibration: int = 0
    consecutive_passing_windows: int = 0
    drift_blocked: bool = False
    promoted_artifact: Optional[str] = None
    max_saturation_share: Optional[float] = None
    mean_saturation_share: Optional[float] = None
    max_scale_drift: Optional[float] = None
    max_range_expansion: Optional[float] = None
    worst_layer: Optional[str] = None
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
                "epoch": self.epoch,
                "layers": self.layers,
                "windows_since_calibration":
                    self.windows_since_calibration,
                "consecutive_passing_windows":
                    self.consecutive_passing_windows,
                "drift_blocked": self.drift_blocked,
                "promoted_artifact":
                    self.promoted_artifact,
                "max_saturation_share":
                    self.max_saturation_share,
                "mean_saturation_share":
                    self.mean_saturation_share,
                "max_scale_drift": self.max_scale_drift,
                "max_range_expansion":
                    self.max_range_expansion,
                "worst_layer": self.worst_layer,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class QuantizationReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    calibrations: int = 0
    windows_passed: int = 0
    promotions: int = 0
    epoch: int = 0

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
                "calibrations": self.calibrations,
                "windows_passed": self.windows_passed,
                "promotions": self.promotions,
                "epoch": self.epoch}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "calibrations: %d, windows passed: %d, "
            "promotions: %d, epoch: %d"
            % (self.calibrations, self.windows_passed,
               self.promotions, self.epoch),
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


class QuantizationLedger:
    """The live gate for quantization records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds the
    calibration baseline of the current epoch, the count
    of windows since calibration, the run of consecutive
    passing windows, and whether an unresolved drift
    breach blocks promotion.
    """

    def __init__(self, policy: QuantizationPolicy):
        if not isinstance(policy, QuantizationPolicy):
            raise ValueError(
                "policy must be a QuantizationPolicy")
        self.policy = policy
        self._state = self._fresh_state()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.calibrations = 0
        self.windows_passed = 0
        self.promotions = 0

    @staticmethod
    def _fresh_state() -> dict:
        return {"baseline": None, "epoch": 0,
                "calibrated_at": None,
                "windows_since_calibration": 0,
                "consecutive_passing": 0,
                "drift_blocked": False,
                "promoted_artifact": None,
                "seen_windows": set()}

    def _decision(self, allowed, kind, message, state,
                  **kw):
        return QuantizationDecision(
            allowed=allowed, kind=kind, message=message,
            epoch=state["epoch"],
            layers=len(state["baseline"] or {}),
            windows_since_calibration=
            state["windows_since_calibration"],
            consecutive_passing_windows=
            state["consecutive_passing"],
            drift_blocked=state["drift_blocked"],
            promoted_artifact=state["promoted_artifact"],
            records_checked=self.checked,
            records_accepted=self.accepted,
            records_rejected=self.rejected, **kw)

    def _gate(self, at, is_window=False):
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            return QuantizationFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at)
        self._last_step = at
        if is_window and at in self._state["seen_windows"]:
            self.rejected += 1
            return QuantizationFinding(
                "duplicate_window",
                "window at step %d was already recorded; "
                "each observation window needs its own "
                "index" % at, step_index=at)
        return None

    def _check_pins(self, add, meta, names):
        for name in names:
            declared = getattr(self.policy, name)
            if declared is not None \
                    and meta.get(name) != declared:
                add("%s_mismatch" % name,
                    "record names %s %r against the "
                    "declared %r"
                    % (name, meta.get(name), declared))

    def _close(self, claimed, actual) -> bool:
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    # Calibration and recalibration records.

    def _evaluate_calibration(self, at, layers, meta,
                              recalibrate, reason):
        policy = self.policy
        findings = []

        def add(kind, message, layer=None):
            findings.append(QuantizationFinding(
                kind, message, step_index=at, layer=layer))

        self._check_pins(
            add, meta,
            ("model_version", "calibration_set",
             "quantizer_version"))
        state = copy.deepcopy(self._state)
        if recalibrate:
            if state["baseline"] is None:
                add("recalibration_without_baseline",
                    "recalibration at step %d has no "
                    "calibration to replace" % at)
            if not policy.allow_recalibration:
                add("recalibration_not_allowed",
                    "the policy does not allow "
                    "recalibration; the epoch %d baseline "
                    "stands" % state["epoch"])
            if not isinstance(reason, str) or not reason:
                add("missing_recalibration_reason",
                    "recalibration at step %d records no "
                    "reason; a new baseline needs its "
                    "cause on record" % at)
        elif state["baseline"] is not None:
            add("duplicate_calibration",
                "calibration at step %d would silently "
                "replace the epoch %d baseline; record a "
                "recalibration with a reason instead"
                % (at, state["epoch"]))
        rows = _rows(layers, "layers")
        if not rows:
            add("empty_calibration",
                "calibration at step %d names no layers"
                % at)
        baseline = {}
        shares = []
        for row in rows:
            name = row.get("layer")
            if not isinstance(name, str) or not name:
                add("invalid_layer",
                    "calibration layer %r is not a "
                    "non-empty name" % (name,))
                continue
            if name in baseline:
                add("duplicate_layer",
                    "layer %r is calibrated twice" % name,
                    layer=name)
                continue
            scale = row.get("scale")
            zero_point = row.get("zero_point", 0)
            clip_min = row.get("clip_min")
            clip_max = row.get("clip_max")
            valid = True
            if not _is_number(scale) or scale <= 0:
                add("invalid_scale",
                    "layer %r claims scale %r; it must "
                    "be a number > 0" % (name, scale),
                    layer=name)
                valid = False
            if not _is_int(zero_point) or not (
                    0 <= zero_point <= policy.max_code):
                add("zero_point_out_of_range",
                    "layer %r claims zero point %r "
                    "outside the %d bit code range 0 to "
                    "%d" % (name, zero_point, policy.bits,
                            policy.max_code),
                    layer=name)
                valid = False
            if not _is_number(clip_min) \
                    or not _is_number(clip_max) \
                    or clip_min >= clip_max:
                add("invalid_clip_range",
                    "layer %r claims clip range %r to "
                    "%r; it must be numbers with the low "
                    "bound below the high bound"
                    % (name, clip_min, clip_max),
                    layer=name)
                valid = False
            samples = row.get("samples")
            if samples is not None and (
                    not _is_int(samples) or samples < 1):
                add("invalid_calibration_samples",
                    "layer %r claims %r calibration "
                    "samples; it must be an integer >= 1"
                    % (name, samples), layer=name)
                valid = False
            elif policy.min_calibration_samples is not None \
                    and (samples is None or samples
                         < policy.min_calibration_samples):
                add("insufficient_calibration_samples",
                    "layer %r calibrated on %r samples "
                    "against the declared floor of %d"
                    % (name, samples,
                       policy.min_calibration_samples),
                    layer=name)
            if policy.group_size is not None \
                    and row.get("group_size") is not None \
                    and row.get("group_size") \
                    != policy.group_size:
                add("group_size_mismatch",
                    "layer %r claims group size %r "
                    "against the declared %d"
                    % (name, row.get("group_size"),
                       policy.group_size), layer=name)
            saturated = row.get("saturated")
            total = row.get("total")
            if (saturated is None) != (total is None):
                add("invalid_saturation_counts",
                    "layer %r records saturated %r and "
                    "total %r; counts come as a pair"
                    % (name, saturated, total), layer=name)
            elif saturated is not None:
                if not _is_int(saturated) \
                        or not _is_int(total) \
                        or total < 1 \
                        or not 0 <= saturated <= total:
                    add("invalid_saturation_counts",
                        "layer %r claims %r saturated of "
                        "%r total; saturated must be an "
                        "integer between 0 and the total"
                        % (name, saturated, total),
                        layer=name)
                else:
                    share = saturated / total
                    shares.append((name, share,
                                   saturated, total))
                    if share > policy.max_saturation_share:
                        add("saturation_share_exceeded",
                            "layer %r already saturates "
                            "%.4f of calibration values "
                            "against the cap %.4f"
                            % (name, share,
                               policy.max_saturation_share),
                            layer=name)
            if not valid:
                continue
            representable_min = scale * (0 - zero_point)
            representable_max = scale * (
                policy.max_code - zero_point)
            tolerance = policy.claim_tolerance * max(
                1.0, representable_max
                - representable_min)
            if clip_min < representable_min - tolerance \
                    or clip_max > representable_max \
                    + tolerance:
                add("clip_outside_representable_range",
                    "layer %r clips at %r to %r but "
                    "scale %r, zero point %d, and %d "
                    "bits only represent %r to %r"
                    % (name, clip_min, clip_max, scale,
                       zero_point, policy.bits,
                       representable_min,
                       representable_max), layer=name)
            if policy.symmetric and abs(
                    clip_min + clip_max) > tolerance:
                add("asymmetric_clip_under_symmetric_scheme",
                    "layer %r clips at %r to %r under a "
                    "declared symmetric scheme"
                    % (name, clip_min, clip_max),
                    layer=name)
            baseline[name] = {
                "scale": float(scale),
                "zero_point": zero_point,
                "clip_min": float(clip_min),
                "clip_max": float(clip_max),
                "samples": samples}
        if policy.expected_layers is not None:
            for name in policy.expected_layers:
                if name not in baseline:
                    add("missing_calibrated_layer",
                        "expected layer %r has no "
                        "calibration" % name, layer=name)
            for name in baseline:
                if name not in policy.expected_layers:
                    add("unexpected_calibrated_layer",
                        "layer %r is calibrated but not "
                        "in the declared layer set" % name,
                        layer=name)
        stats = {}
        if shares:
            stats["max_saturation_share"] = max(
                share for _, share, _, _ in shares)
            stats["mean_saturation_share"] = (
                sum(sat for _, _, sat, _ in shares)
                / sum(total for _, _, _, total in shares))
            stats["worst_layer"] = max(
                shares, key=lambda entry: entry[1])[0]
        if not findings:
            state = self._fresh_state()
            state["baseline"] = baseline
            state["epoch"] = self._state["epoch"] + 1
            state["calibrated_at"] = at
        return findings, stats, state

    def audit_calibration(self, at, layers,
                          recalibrate=False, reason=None,
                          **meta) -> QuantizationDecision:
        """Grade a calibration without mutating anything."""
        findings, stats, state = \
            self._evaluate_calibration(
                at, layers, meta, recalibrate, reason)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "calibration accepted" if allowed
            else findings[0].message,
            state, findings=tuple(findings), at=at, **stats)

    def verify_calibration(self, at, layers,
                           recalibrate=False, reason=None,
                           **meta) -> QuantizationDecision:
        blocked = self._gate(at)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                self._state, findings=(blocked,), at=at)
        findings, stats, state = \
            self._evaluate_calibration(
                at, layers, meta, recalibrate, reason)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._state,
                findings=tuple(findings), at=at, **stats)
        self._state = state
        self.calibrations += 1
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "%s accepted: epoch %d baseline over %d "
            "layer(s)"
            % ("recalibration" if recalibrate
               else "calibration", state["epoch"],
               len(state["baseline"])),
            state, at=at, **stats)

    def verify_recalibration(self, at, layers, reason=None,
                             **meta) -> QuantizationDecision:
        return self.verify_calibration(
            at, layers, recalibrate=True, reason=reason,
            **meta)

    def audit_recalibration(self, at, layers, reason=None,
                            **meta) -> QuantizationDecision:
        return self.audit_calibration(
            at, layers, recalibrate=True, reason=reason,
            **meta)

    # Observation window records.

    def _evaluate_window(self, at, layers, meta):
        policy = self.policy
        findings = []

        def add(kind, message, layer=None):
            findings.append(QuantizationFinding(
                kind, message, step_index=at, layer=layer))

        self._check_pins(add, meta,
                         ("model_version",
                          "calibration_set",
                          "quantizer_version"))
        state = copy.deepcopy(self._state)
        baseline = state["baseline"]
        if baseline is None:
            add("window_before_calibration",
                "window at step %d has no calibration "
                "baseline to drift from" % at)
            baseline = {}
        if policy.max_windows_since_calibration is not None \
                and state["baseline"] is not None \
                and state["windows_since_calibration"] + 1 \
                > policy.max_windows_since_calibration:
            add("calibration_stale",
                "window at step %d is window %d since "
                "calibration against the declared limit "
                "of %d; recalibrate before trusting it"
                % (at,
                   state["windows_since_calibration"] + 1,
                   policy.max_windows_since_calibration))
        if policy.max_calibration_age_steps is not None \
                and state["calibrated_at"] is not None \
                and at - state["calibrated_at"] \
                > policy.max_calibration_age_steps:
            add("calibration_stale",
                "window at step %d is %d steps after "
                "calibration against the declared age "
                "limit of %d"
                % (at, at - state["calibrated_at"],
                   policy.max_calibration_age_steps))
        rows = _rows(layers, "layers")
        seen = {}
        shares = []
        drifts = []
        expansions = []
        for row in rows:
            name = row.get("layer")
            if not isinstance(name, str) or not name:
                add("invalid_layer",
                    "window layer %r is not a non-empty "
                    "name" % (name,))
                continue
            if name in seen:
                add("duplicate_layer",
                    "layer %r is reported twice in one "
                    "window" % name, layer=name)
                continue
            seen[name] = row
            base = baseline.get(name)
            if base is None:
                if state["baseline"] is not None:
                    add("unknown_layer",
                        "window reports layer %r, which "
                        "was never calibrated" % name,
                        layer=name)
                continue
            observed_min = row.get("observed_min")
            observed_max = row.get("observed_max")
            if not _is_number(observed_min) \
                    or not _is_number(observed_max) \
                    or observed_min > observed_max:
                add("invalid_observed_range",
                    "layer %r claims observed range %r "
                    "to %r" % (name, observed_min,
                               observed_max), layer=name)
            else:
                clip_width = base["clip_max"] \
                    - base["clip_min"]
                excess = max(
                    0.0, base["clip_min"] - observed_min,
                    observed_max - base["clip_max"])
                expansion = excess / clip_width
                expansions.append(expansion)
                if policy.max_range_expansion is not None \
                        and expansion \
                        > policy.max_range_expansion:
                    add("range_expansion_exceeded",
                        "layer %r observed %r to %r, "
                        "expanding %.4f of the clip "
                        "width past the calibrated range "
                        "against the cap %.4f"
                        % (name, observed_min,
                           observed_max, expansion,
                           policy.max_range_expansion),
                        layer=name)
            saturated = row.get("saturated")
            total = row.get("total")
            if not _is_int(saturated) or not _is_int(total) \
                    or total < 1 \
                    or not 0 <= saturated <= total:
                add("invalid_saturation_counts",
                    "layer %r claims %r saturated of %r "
                    "total; saturated must be an integer "
                    "between 0 and the total"
                    % (name, saturated, total), layer=name)
            else:
                share = saturated / total
                shares.append((name, share, saturated,
                               total))
                if share > policy.max_saturation_share:
                    add("saturation_share_exceeded",
                        "layer %r saturates %.4f of "
                        "window values against the cap "
                        "%.4f; live activations have "
                        "outgrown the calibrated clip "
                        "range"
                        % (name, share,
                           policy.max_saturation_share),
                        layer=name)
            scale = row.get("scale")
            if scale is not None:
                if not _is_number(scale) or scale <= 0:
                    add("invalid_scale",
                        "layer %r claims scale %r; it "
                        "must be a number > 0"
                        % (name, scale), layer=name)
                else:
                    drift = abs(scale - base["scale"]) \
                        / base["scale"]
                    drifts.append(drift)
                    if drift > policy.max_scale_drift:
                        add("scale_drift_exceeded",
                            "layer %r scale moved from "
                            "%r to %r, a drift of %.4f "
                            "against the allowance %.4f, "
                            "with no recalibration on "
                            "record"
                            % (name, base["scale"], scale,
                               drift,
                               policy.max_scale_drift),
                            layer=name)
            zero_point = row.get("zero_point")
            if zero_point is not None \
                    and zero_point != base["zero_point"]:
                add("zero_point_changed",
                    "layer %r zero point moved from %d "
                    "to %r inside epoch %d"
                    % (name, base["zero_point"],
                       zero_point, state["epoch"]),
                    layer=name)
            self._check_error_metrics(add, name, row)
        for name in baseline:
            if name not in seen:
                add("missing_layer",
                    "window omits calibrated layer %r; "
                    "its drift is unreported" % name,
                    layer=name)
        self._check_window_claims(add, meta, shares)
        stats = {}
        if shares:
            stats["max_saturation_share"] = max(
                share for _, share, _, _ in shares)
            stats["mean_saturation_share"] = (
                sum(sat for _, _, sat, _ in shares)
                / sum(total for _, _, _, total in shares))
            stats["worst_layer"] = max(
                shares, key=lambda entry: entry[1])[0]
        if drifts:
            stats["max_scale_drift"] = max(drifts)
        if expansions:
            stats["max_range_expansion"] = max(expansions)
        if findings:
            state["consecutive_passing"] = 0
            state["drift_blocked"] = True
        else:
            state["windows_since_calibration"] += 1
            state["consecutive_passing"] += 1
            state["drift_blocked"] = False
            state["seen_windows"].add(at)
        return findings, stats, state

    def _check_error_metrics(self, add, name, row):
        policy = self.policy
        mae = row.get("mean_abs_error")
        rms = row.get("reference_rms")
        claimed_rel = row.get("claimed_relative_error")
        if policy.max_relative_error is not None \
                or claimed_rel is not None:
            if not _is_number(mae) or mae < 0 \
                    or not _is_number(rms) or rms <= 0:
                add("missing_error_metric",
                    "layer %r does not report a usable "
                    "mean_abs_error and reference_rms, "
                    "so relative error cannot be proved"
                    % name, layer=name)
            else:
                relative = mae / rms
                if policy.max_relative_error is not None \
                        and relative \
                        > policy.max_relative_error:
                    add("relative_error_exceeded",
                        "layer %r relative error %.4f "
                        "against the cap %.4f"
                        % (name, relative,
                           policy.max_relative_error),
                        layer=name)
                if claimed_rel is not None and not \
                        self._close(claimed_rel, relative):
                    add("claimed_relative_error_mismatch",
                        "layer %r claims relative error "
                        "%r but mean_abs_error over "
                        "reference_rms is %.6f"
                        % (name, claimed_rel, relative),
                        layer=name)
        if policy.min_cosine_similarity is not None:
            cosine = row.get("cosine_similarity")
            if not _is_number(cosine) \
                    or not -1 <= cosine <= 1:
                add("missing_cosine_similarity",
                    "layer %r does not report a usable "
                    "cosine_similarity against the "
                    "reference output" % name, layer=name)
            elif cosine < policy.min_cosine_similarity:
                add("cosine_similarity_below_floor",
                    "layer %r cosine similarity %.4f "
                    "against the floor %.4f"
                    % (name, cosine,
                       policy.min_cosine_similarity),
                    layer=name)
        if policy.max_output_mean_shift is not None:
            ref_mean = row.get("reference_mean")
            quant_mean = row.get("quantized_mean")
            ref_std = row.get("reference_std")
            if not _is_number(ref_mean) \
                    or not _is_number(quant_mean) \
                    or not _is_number(ref_std) \
                    or ref_std < 0:
                add("missing_output_mean_metric",
                    "layer %r does not report reference "
                    "and quantized means with a "
                    "reference standard deviation"
                    % name, layer=name)
            else:
                shift = abs(quant_mean - ref_mean) / ref_std \
                    if ref_std > 0 else (
                        0.0 if quant_mean == ref_mean
                        else math.inf)
                if shift > policy.max_output_mean_shift:
                    add("output_mean_shift_exceeded",
                        "layer %r output mean shifted "
                        "%.4f reference standard "
                        "deviations against the cap %.4f"
                        % (name, shift,
                           policy.max_output_mean_shift),
                        layer=name)

    def _check_window_claims(self, add, meta, shares):
        policy = self.policy
        claimed_max = meta.get(
            "claimed_max_saturation_share")
        claimed_mean = meta.get(
            "claimed_mean_saturation_share")
        if shares and claimed_max is not None:
            actual = max(share for _, share, _, _ in shares)
            if not self._close(claimed_max, actual):
                add("claimed_quantization_stats_mismatch",
                    "window claims max saturation share "
                    "%r but the recorded counts give "
                    "%.6f" % (claimed_max, actual))
        if shares and claimed_mean is not None:
            actual = (
                sum(sat for _, _, sat, _ in shares)
                / sum(total for _, _, _, total in shares))
            if not self._close(claimed_mean, actual):
                add("claimed_quantization_stats_mismatch",
                    "window claims mean saturation share "
                    "%r but the recorded counts give "
                    "%.6f" % (claimed_mean, actual))
        reference_ppl = meta.get("reference_perplexity")
        quantized_ppl = meta.get("quantized_perplexity")
        claimed_delta = meta.get(
            "claimed_perplexity_delta")
        if policy.max_perplexity_delta is not None \
                or claimed_delta is not None:
            if not _is_number(reference_ppl) \
                    or reference_ppl <= 0 \
                    or not _is_number(quantized_ppl) \
                    or quantized_ppl <= 0:
                add("missing_perplexity",
                    "window does not report usable "
                    "reference and quantized perplexity, "
                    "so the delta cannot be proved")
            else:
                delta = quantized_ppl - reference_ppl
                if policy.max_perplexity_delta is not None \
                        and delta \
                        > policy.max_perplexity_delta:
                    add("perplexity_delta_exceeded",
                        "quantized perplexity rose %.4f "
                        "over the reference against the "
                        "cap %.4f"
                        % (delta,
                           policy.max_perplexity_delta))
                if claimed_delta is not None and not \
                        self._close(claimed_delta, delta):
                    add("claimed_perplexity_delta_mismatch",
                        "window claims perplexity delta "
                        "%r but quantized minus reference "
                        "is %.6f" % (claimed_delta, delta))

    def audit_window(self, at, layers,
                     **meta) -> QuantizationDecision:
        """Grade a window without mutating anything."""
        findings, stats, state = self._evaluate_window(
            at, layers, meta)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "window accepted" if allowed
            else findings[0].message,
            state, findings=tuple(findings), at=at, **stats)

    def verify_window(self, at, layers,
                      **meta) -> QuantizationDecision:
        blocked = self._gate(at, is_window=True)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                self._state, findings=(blocked,), at=at)
        findings, stats, state = self._evaluate_window(
            at, layers, meta)
        # A refused window still sets the promotion
        # block, so earlier clean windows cannot average
        # a breach away. Nothing else about the epoch
        # moves.
        self._state = state
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, state,
                findings=tuple(findings), at=at, **stats)
        self.windows_passed += 1
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "window accepted: %d consecutive passing "
            "window(s) in epoch %d"
            % (state["consecutive_passing"],
               state["epoch"]),
            state, at=at, **stats)

    # Promotion records.

    def _evaluate_promotion(self, at, artifact_version,
                            meta):
        policy = self.policy
        findings = []

        def add(kind, message, layer=None):
            findings.append(QuantizationFinding(
                kind, message, step_index=at, layer=layer))

        self._check_pins(add, meta, ("model_version",))
        state = copy.deepcopy(self._state)
        if not isinstance(artifact_version, str) \
                or not artifact_version:
            add("invalid_artifact_version",
                "promotion names artifact %r; it must be "
                "a non-empty version string"
                % (artifact_version,))
        if state["baseline"] is None:
            add("promotion_before_calibration",
                "artifact %r is promoted with no "
                "calibration baseline on record"
                % (artifact_version,))
        if state["promoted_artifact"] is not None:
            add("duplicate_promotion",
                "epoch %d already promoted artifact %r; "
                "a second promotion needs a new epoch"
                % (state["epoch"],
                   state["promoted_artifact"]))
        if state["drift_blocked"]:
            add("promotion_after_drift_breach",
                "artifact %r is promoted while a drift "
                "breach is unresolved; a passing window "
                "must clear it first"
                % (artifact_version,))
        if state["consecutive_passing"] \
                < policy.min_passing_windows:
            add("insufficient_passing_windows",
                "artifact %r is promoted after %d "
                "consecutive passing window(s) against "
                "the declared requirement of %d"
                % (artifact_version,
                   state["consecutive_passing"],
                   policy.min_passing_windows))
        if policy.max_calibration_age_steps is not None \
                and state["calibrated_at"] is not None \
                and at - state["calibrated_at"] \
                > policy.max_calibration_age_steps:
            add("calibration_stale",
                "artifact %r is promoted %d steps after "
                "calibration against the declared age "
                "limit of %d"
                % (artifact_version,
                   at - state["calibrated_at"],
                   policy.max_calibration_age_steps))
        claimed_epoch = meta.get("claimed_epoch")
        if claimed_epoch is not None \
                and claimed_epoch != state["epoch"]:
            add("claimed_epoch_mismatch",
                "promotion claims epoch %r but the "
                "calibration on record is epoch %d"
                % (claimed_epoch, state["epoch"]))
        claimed_passing = meta.get(
            "claimed_passing_windows")
        if claimed_passing is not None \
                and claimed_passing \
                != state["consecutive_passing"]:
            add("claimed_passing_windows_mismatch",
                "promotion claims %r passing windows "
                "but %d consecutive windows passed"
                % (claimed_passing,
                   state["consecutive_passing"]))
        if not findings:
            state["promoted_artifact"] = artifact_version
        return findings, {}, state

    def audit_promotion(self, at, artifact_version,
                        **meta) -> QuantizationDecision:
        """Grade a promotion without mutating anything."""
        findings, stats, state = self._evaluate_promotion(
            at, artifact_version, meta)
        allowed = not findings
        return self._decision(
            allowed,
            "accepted" if allowed else findings[0].kind,
            "promotion accepted" if allowed
            else findings[0].message,
            state, findings=tuple(findings), at=at, **stats)

    def verify_promotion(self, at, artifact_version,
                         **meta) -> QuantizationDecision:
        blocked = self._gate(at)
        if blocked is not None:
            return self._decision(
                False, blocked.kind, blocked.message,
                self._state, findings=(blocked,), at=at)
        findings, stats, state = self._evaluate_promotion(
            at, artifact_version, meta)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._state,
                findings=tuple(findings), at=at, **stats)
        self._state = state
        self.promotions += 1
        self.accepted += 1
        return self._decision(
            True, "accepted",
            "promotion accepted: artifact %r ships "
            "epoch %d after %d consecutive passing "
            "window(s)"
            % (artifact_version, state["epoch"],
               state["consecutive_passing"]),
            state, at=at, **stats)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("quantization")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_META_KEYS = (
    "model_version", "calibration_set",
    "quantizer_version", "claimed_max_saturation_share",
    "claimed_mean_saturation_share",
    "reference_perplexity", "quantized_perplexity",
    "claimed_perplexity_delta", "claimed_epoch",
    "claimed_passing_windows")


def check_quantization(source: Any,
                       policy: QuantizationPolicy
                       ) -> QuantizationReport:
    """Grade a recorded run against quantization rules."""
    ledger = QuantizationLedger(policy)
    findings: list = []
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = args.get("action")
        if tool not in ("quantization_calibration",
                        "quantization_window",
                        "quantization_recalibration",
                        "quantization_promotion") \
                and action not in ("calibrate", "window",
                                   "recalibrate",
                                   "promote"):
            continue
        at = args.get("at", args.get("step_index", index))
        meta = {key: args[key] for key in _META_KEYS
                if key in args}
        try:
            if tool == "quantization_calibration" \
                    or action == "calibrate":
                decision = ledger.verify_calibration(
                    at, args.get("layers") or [], **meta)
            elif tool == "quantization_recalibration" \
                    or action == "recalibrate":
                decision = ledger.verify_recalibration(
                    at, args.get("layers") or [],
                    reason=args.get("reason"), **meta)
            elif tool == "quantization_promotion" \
                    or action == "promote":
                decision = ledger.verify_promotion(
                    at, args.get("artifact_version"),
                    **meta)
            else:
                decision = ledger.verify_window(
                    at, args.get("layers") or [], **meta)
        except (ValueError, TypeError) as exc:
            findings.append(QuantizationFinding(
                "invalid_quantization_record",
                "record %d is not a valid quantization "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(QuantizationFinding(
                finding.kind, finding.message,
                step_index=index, layer=finding.layer,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    return QuantizationReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        calibrations=ledger.calibrations,
        windows_passed=ledger.windows_passed,
        promotions=ledger.promotions,
        epoch=ledger._state["epoch"])


def quantization_contract(policy: QuantizationPolicy,
                          name: str = "quantization-drift",
                          severity: str = "error"
                          ) -> TrajectoryContract:
    """Package quantization grading as a contract."""
    def predicate(records):
        report = check_quantization(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("quantization drift broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "bits": 8,
        "max_saturation_share": 0.01,
        "group_size": 128,
        "min_calibration_samples": 512,
        "max_scale_drift": 0.02,
        "max_range_expansion": 0.05,
        "max_relative_error": 0.02,
        "min_cosine_similarity": 0.99,
        "max_output_mean_shift": 0.05,
        "max_perplexity_delta": 0.1,
        "max_windows_since_calibration": 4,
        "min_passing_windows": 2,
        "expected_layers": ("layer-a", "layer-b"),
        "model_version": "model-v3",
        "calibration_set": "calib-v1",
        "quantizer_version": "quant-v2",
    }
    kwargs.update(overrides)
    return QuantizationPolicy(**kwargs)


def _calibration_layers(**overrides):
    layers = [
        {"layer": "layer-a", "scale": 0.01,
         "zero_point": 128, "clip_min": -1.28,
         "clip_max": 1.27, "samples": 1024,
         "group_size": 128, "saturated": 5,
         "total": 1000},
        {"layer": "layer-b", "scale": 0.02,
         "zero_point": 100, "clip_min": -2.0,
         "clip_max": 3.1, "samples": 1024,
         "group_size": 128, "saturated": 8,
         "total": 1000},
    ]
    for layer in layers:
        layer.update(overrides.get(layer["layer"], {}))
    return layers


def _window_layers(**overrides):
    layers = [
        {"layer": "layer-a", "observed_min": -1.2,
         "observed_max": 1.2, "saturated": 5,
         "total": 1000, "scale": 0.0101,
         "zero_point": 128, "mean_abs_error": 0.001,
         "reference_rms": 0.1,
         "claimed_relative_error": 0.01,
         "cosine_similarity": 0.995,
         "reference_mean": 0.0, "quantized_mean": 0.001,
         "reference_std": 0.1},
        {"layer": "layer-b", "observed_min": -1.9,
         "observed_max": 3.0, "saturated": 8,
         "total": 1000, "scale": 0.02,
         "zero_point": 100, "mean_abs_error": 0.002,
         "reference_rms": 0.2,
         "claimed_relative_error": 0.01,
         "cosine_similarity": 0.994,
         "reference_mean": 0.1,
         "quantized_mean": 0.102,
         "reference_std": 0.2},
    ]
    for layer in layers:
        layer.update(overrides.get(layer["layer"], {}))
    return layers


def _record(tool, at, **args):
    args.setdefault("model_version", "model-v3")
    args["at"] = at
    return {"tool": tool, "args": args}


def _calibrate(at=0, layers=None, **extra):
    extra.setdefault("calibration_set", "calib-v1")
    extra.setdefault("quantizer_version", "quant-v2")
    return _record(
        "quantization_calibration", at,
        layers=_calibration_layers() if layers is None
        else layers, **extra)


def _window(at=1, layers=None, **extra):
    extra.setdefault("calibration_set", "calib-v1")
    extra.setdefault("quantizer_version", "quant-v2")
    extra.setdefault("reference_perplexity", 10.0)
    extra.setdefault("quantized_perplexity", 10.05)
    extra.setdefault("claimed_perplexity_delta", 0.05)
    extra.setdefault("claimed_max_saturation_share",
                     0.008)
    extra.setdefault("claimed_mean_saturation_share",
                     0.0065)
    return _record(
        "quantization_window", at,
        layers=_window_layers() if layers is None
        else layers, **extra)


def _promote(at=3, **extra):
    extra.setdefault("claimed_epoch", 1)
    extra.setdefault("claimed_passing_windows", 2)
    return _record("quantization_promotion", at,
                   artifact_version="model-v3-int8",
                   **extra)


def seeded_quantization_cases() -> list:
    """Planted quantization breaks and clean near misses.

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

    def drifted(layer, **change):
        return _window_layers(**{layer: change})

    planted("saturation-past-cap",
            "saturation_share_exceeded",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", saturated=40),
                 claimed_max_saturation_share=0.04,
                 claimed_mean_saturation_share=0.024)])
    planted("scale-refit-silently",
            "scale_drift_exceeded",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", scale=0.011))])
    planted("zero-point-moved", "zero_point_changed",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-b", zero_point=101))])
    planted("drifted-layer-omitted", "missing_layer",
            [_calibrate(),
             _window(layers=_window_layers()[:1])])
    planted("uncalibrated-layer-reported",
            "unknown_layer",
            [_calibrate(),
             _window(layers=_window_layers() + [
                 {"layer": "layer-c",
                  "observed_min": -1.0,
                  "observed_max": 1.0, "saturated": 0,
                  "total": 1000}])])
    planted("range-outgrows-clip",
            "range_expansion_exceeded",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", observed_max=1.6))])
    planted("relative-error-past-cap",
            "relative_error_exceeded",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", mean_abs_error=0.005,
                 claimed_relative_error=0.05))])
    planted("cosine-below-floor",
            "cosine_similarity_below_floor",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", cosine_similarity=0.97))])
    planted("output-mean-shifts",
            "output_mean_shift_exceeded",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", quantized_mean=0.02))])
    planted("perplexity-jumps",
            "perplexity_delta_exceeded",
            [_calibrate(),
             _window(quantized_perplexity=10.4,
                     claimed_perplexity_delta=0.4)])
    planted("claimed-saturation-understated",
            "claimed_quantization_stats_mismatch",
            [_calibrate(),
             _window(claimed_max_saturation_share=0.001)])
    planted("claimed-relative-error-understated",
            "claimed_relative_error_mismatch",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a",
                 claimed_relative_error=0.001))])
    planted("silent-rebaseline", "duplicate_calibration",
            [_calibrate(), _calibrate(at=1)])
    planted("recalibration-without-reason",
            "missing_recalibration_reason",
            [_calibrate(),
             _record("quantization_recalibration", 1,
                     layers=_calibration_layers(),
                     calibration_set="calib-v1",
                     quantizer_version="quant-v2")])
    planted("promotion-after-one-window",
            "insufficient_passing_windows",
            [_calibrate(), _window(),
             _promote(at=2, claimed_passing_windows=1)])
    planted("promotion-after-breach",
            "promotion_after_drift_breach",
            [_calibrate(), _window(), _window(at=2),
             _window(at=3, layers=drifted(
                 "layer-a", saturated=40),
                 claimed_max_saturation_share=0.04,
                 claimed_mean_saturation_share=0.024),
             _promote(at=4, claimed_passing_windows=0)])
    planted("window-past-stale-limit",
            "calibration_stale",
            [_calibrate(), _window(), _window(at=2)],
            _seed_policy(max_windows_since_calibration=1))
    planted("calibration-too-thin",
            "insufficient_calibration_samples",
            [_calibrate(layers=_calibration_layers(
                **{"layer-a": {"samples": 64}}))])
    planted("clip-beyond-representable",
            "clip_outside_representable_range",
            [_calibrate(layers=_calibration_layers(
                **{"layer-a": {"clip_max": 1.5}}))])
    planted("asymmetric-under-symmetric",
            "asymmetric_clip_under_symmetric_scheme",
            [_calibrate()],
            _seed_policy(symmetric=True))
    planted("zero-point-outside-codes",
            "zero_point_out_of_range",
            [_calibrate(layers=_calibration_layers(
                **{"layer-a": {"zero_point": 300}}))])
    planted("saturation-counts-impossible",
            "invalid_saturation_counts",
            [_calibrate(),
             _window(layers=drifted(
                 "layer-a", saturated=1001))])
    planted("model-version-swapped",
            "model_version_mismatch",
            [_calibrate(model_version="model-v4")])
    planted("calibration-set-swapped",
            "calibration_set_mismatch",
            [_calibrate(calibration_set="calib-v2")])
    planted("epoch-claim-inflated",
            "claimed_epoch_mismatch",
            [_calibrate(), _window(), _window(at=2),
             _promote(claimed_epoch=2)])
    planted("duplicate-window", "duplicate_window",
            [_calibrate(), _window(), _window(at=1)])
    planted("window-before-calibration",
            "window_before_calibration", [_window()])
    planted("cosine-metric-omitted",
            "missing_cosine_similarity",
            [_calibrate(),
             _window(layers=[
                 {key: value for key, value
                  in layer.items()
                  if key != "cosine_similarity"}
                 for layer in _window_layers()])])
    planted("expected-layer-uncalibrated",
            "missing_calibrated_layer",
            [_calibrate(layers=_calibration_layers()[:1])])
    planted("group-size-swapped", "group_size_mismatch",
            [_calibrate(layers=_calibration_layers(
                **{"layer-a": {"group_size": 64}}))])

    clean("faithful-calibrate-window-promote",
          [_calibrate(), _window(), _window(at=2),
           _promote()])
    clean("drift-inside-allowance",
          [_calibrate(),
           _window(layers=drifted(
               "layer-a", scale=0.01019)),
           _window(at=2), _promote()])
    clean("saturation-exactly-at-cap",
          [_calibrate(),
           _window(layers=drifted(
               "layer-a", saturated=10,
               **{}),
               claimed_max_saturation_share=0.01,
               claimed_mean_saturation_share=0.009),
           _window(at=2), _promote()])
    clean("recalibrate-with-reason-then-promote",
          [_calibrate(), _window(),
           _record("quantization_recalibration", 2,
                   layers=_calibration_layers(),
                   reason="live range outgrew the clip",
                   calibration_set="calib-v1",
                   quantizer_version="quant-v2"),
           _window(at=3), _window(at=4),
           _promote(at=5, claimed_epoch=2)])
    clean("undeclared-bounds-pass",
          [_record("quantization_calibration", 0,
                   layers=[{"layer": "layer-a",
                            "scale": 0.01,
                            "zero_point": 128,
                            "clip_min": -1.28,
                            "clip_max": 1.27}]),
           _record("quantization_window", 1,
                   layers=[{"layer": "layer-a",
                            "observed_min": -1.2,
                            "observed_max": 1.2,
                            "saturated": 5,
                            "total": 1000}]),
           _record("quantization_promotion", 2,
                   artifact_version="model-v3-int8")],
          QuantizationPolicy(bits=8,
                             max_saturation_share=0.01))
    clean("symmetric-clip",
          [_calibrate(layers=_calibration_layers(
              **{"layer-a": {"clip_min": -1.27},
                 "layer-b": {"zero_point": 128,
                             "clip_min": -2.54,
                             "clip_max": 2.54}}))],
          _seed_policy(symmetric=True))
    clean("clip-narrower-than-representable",
          [_calibrate(layers=_calibration_layers(
              **{"layer-a": {"clip_min": -1.0,
                             "clip_max": 1.0}}))])
    clean("perplexity-improves",
          [_calibrate(),
           _window(quantized_perplexity=9.95,
                   claimed_perplexity_delta=-0.05),
           _window(at=2), _promote()])
    clean("scale-omitted-stays-pinned",
          [_calibrate(),
           _window(layers=[
               {key: value for key, value in layer.items()
                if key not in ("scale", "zero_point")}
               for layer in _window_layers()]),
           _window(at=2), _promote()])
    clean("exact-window-limit",
          [_calibrate(), _window(), _window(at=2),
           _promote()],
          _seed_policy(max_windows_since_calibration=2))
    return cases


def evaluate_quantization(cases: Optional[list] = None
                          ) -> dict:
    cases = seeded_quantization_cases() \
        if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_quantization(entry["records"],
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
