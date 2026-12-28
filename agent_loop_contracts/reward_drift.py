"""Reward model score drift contracts for post-training.

Post-training optimises a proxy. The reward model, verifier,
or judge that scores completions is not the thing anyone
actually wants, and the gap between the two is where reward
hacking lives. The failures are quiet because every score
still looks like a score. The proxy mean climbs window after
window while a held-out reference, human labels or a verifier
the policy never trains against, stays flat or falls, so the
gain is the policy learning the scorer rather than the task.
The scorer itself moves: a reward model checkpoint is swapped,
a judge prompt is edited, a normalisation constant changes,
and scores before and after the swap are compared as if they
were one scale. Completions get longer and the proxy pays for
length, so the mean rises on tokens rather than quality.
Scores pile up at the top of the scale, where the proxy can
no longer tell good completions from better ones and the
advantage signal collapses. None of this is visible in a
single window mean, which is the number training logs report.

The mechanism here is anchor calibration. Before training,
register a small set of frozen anchor completions with the
scores the reward model gave them when it was calibrated.
Every scoring window re-scores every anchor, exactly once.
Anchors do not change, so any movement in their scores is
movement in the scorer, measured three ways: the mean drift,
the largest single anchor drift (a mean can hide two anchors
moving in opposite directions), and preference order flips,
pairs of anchors whose baseline order the current scores
reverse. A window also records policy samples, the
completions being trained on, and held-out samples carrying
both the proxy score and a reference score, so the Goodhart
gap is arithmetic: how much more the proxy gained on the
held-out set than the reference gained, against the first
sealed window of the epoch. Length growth, saturation at
the top of the scale, and policy score variance collapse
are checked beside it, and claimed window statistics must
match the recorded scores exactly.

``RewardDriftPolicy`` declares the bounds. Anchor drift
bounds are required, because a drift bound is meaningless
without the scale it was chosen for. The rest are opt-in,
and what the policy does not declare is not judged: with no
Goodhart bound declared, a proxy gain with a flat reference
passes, and the report still shows the gap. Bounds that
would be vacuous without their inputs are refused at
construction: a Goodhart or reference bound needs held-out
samples required, and a saturation bound needs the top of
the scale declared.

``RewardDriftLedger`` is the live gate. ``register_anchor``
freezes the anchor set before the first window; adding an
anchor later is refused, because changing the anchor set
mid-run is how drift gets defined away. ``begin_window``
opens a scoring window in increasing order,
``record_score`` records one anchor, policy, or held-out
score with the reward model version that produced it, and
``seal_window`` freezes the window only after every check
passes. Scores from a different reward model version than
the anchors were calibrated under are refused by name. A
deliberate scorer change goes through
``rebaseline_anchors``, which re-scores the whole anchor
set under the new version, starts a new baseline epoch, and
makes gains across the change incomparable instead of
silently comparable. A refused seal mutates nothing, so the
window stays open to be corrected, and a sealed window
cannot be replayed.

``check_reward_drift`` grades a recorded run, trace, or
record list after the fact. Records name
``register_reward_anchor``, ``begin_reward_window``,
``record_reward_score``, ``seal_reward_window``, or
``rebaseline_reward_anchors``, or carry an ``action`` of
register_anchor, begin_window, record_score, seal_window,
or rebaseline in ``args``, nested under
``args["reward_drift"]`` or flat. Findings name the failure,
and ``reward_drift_contract`` packages the grading as a
trajectory contract.

Honest limits. Scores, token counts, sample kinds, and
reward model versions are trusted as recorded; this checks
the arithmetic and bookkeeping around them, not whether a
reference score is really held out, whether an anchor set
covers the behaviours that matter, or whether a completion
labelled held-out was quietly trained on. Anchor drift
proves the scorer moved on the anchors; a scorer can drift
on inputs the anchors do not resemble and pass here. The
Goodhart gap compares mean gains, so a proxy that improves
on most held-out samples and collapses on a few can pass on
the mean. Order flips only count pairs whose baseline gap
clears the declared minimum, so anchors that started close
together carry no order signal. The first sealed window of
an epoch is the baseline, so a run whose first window is
already hacked measures later gains against a hacked
baseline; anchors are the guard there, and only for scorer
movement, not for a policy that was already gaming a stable
scorer before recording started. Saturation and length
bounds are declared shapes, not findings about what the
right length or score distribution is.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

ACTIONS = ("register_anchor", "begin_window", "record_score",
           "seal_window", "rebaseline")

_TOOL_ACTIONS = {
    "register_reward_anchor": "register_anchor",
    "begin_reward_window": "begin_window",
    "record_reward_score": "record_score",
    "seal_reward_window": "seal_window",
    "rebaseline_reward_anchors": "rebaseline",
}

KINDS = ("anchor", "policy", "heldout")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) \
        and math.isfinite(value)


def _is_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _fingerprint(contents: dict) -> str:
    material = repr(_canonical(contents))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _mean(values) -> float:
    return sum(values) / len(values)


def _pstdev(values) -> float:
    centre = _mean(values)
    return math.sqrt(
        sum((value - centre) ** 2 for value in values)
        / len(values))


@dataclass(frozen=True)
class RewardDriftPolicy:
    """The declared drift shape for one post-training run.

    ``max_anchor_mean_drift`` bounds the absolute mean
    movement of anchor scores from calibration, and
    ``max_anchor_item_drift`` (defaulting to three times the
    mean bound) bounds the largest single anchor movement,
    so offsetting drifts cannot cancel in the mean.
    ``max_anchor_order_flip_share`` bounds the share of
    anchor pairs, among pairs whose baseline gap exceeds
    ``min_anchor_gap``, whose order the current scores fail
    to preserve. ``max_goodhart_gap`` bounds how much more
    the proxy may gain than the reference on held-out
    samples, against the first sealed window of the epoch,
    and ``max_reference_drop`` bounds the reference mean
    falling below that baseline. ``max_proxy_gain_per_window``
    bounds the policy proxy mean jump against the previous
    sealed window. ``max_mean_length_growth`` bounds mean
    policy completion tokens against the baseline window, as
    a ratio minus one. ``max_saturated_share`` bounds the
    share of policy scores at the top of the declared scale,
    within ``saturation_epsilon`` of ``reward_max``.
    ``min_policy_score_std`` is a floor on policy score
    spread, so a collapsed distribution carries no signal
    unnoticed. Every window needs at least
    ``min_policy_samples`` policy samples and
    ``min_heldout_samples`` held-out samples.
    """

    max_anchor_mean_drift: float
    max_anchor_item_drift: Optional[float] = None
    max_anchor_order_flip_share: float = 0.0
    min_anchor_gap: float = 0.0
    min_policy_samples: int = 1
    min_heldout_samples: int = 0
    max_goodhart_gap: Optional[float] = None
    max_reference_drop: Optional[float] = None
    max_proxy_gain_per_window: Optional[float] = None
    max_mean_length_growth: Optional[float] = None
    reward_min: Optional[float] = None
    reward_max: Optional[float] = None
    max_saturated_share: Optional[float] = None
    saturation_epsilon: float = 1e-9
    min_policy_score_std: float = 0.0
    min_anchors: int = 2
    tolerance: float = 1e-9

    def __post_init__(self):
        if not _is_number(self.max_anchor_mean_drift) \
                or self.max_anchor_mean_drift < 0:
            raise ValueError(
                "max_anchor_mean_drift must be a number >= 0")
        if self.max_anchor_item_drift is None:
            object.__setattr__(
                self, "max_anchor_item_drift",
                3.0 * self.max_anchor_mean_drift)
        if not _is_number(self.max_anchor_item_drift) \
                or self.max_anchor_item_drift < 0:
            raise ValueError(
                "max_anchor_item_drift must be a number >= 0")
        if not _is_number(self.max_anchor_order_flip_share) \
                or not 0 <= self.max_anchor_order_flip_share <= 1:
            raise ValueError(
                "max_anchor_order_flip_share must be in [0, 1]")
        if not _is_number(self.min_anchor_gap) \
                or self.min_anchor_gap < 0:
            raise ValueError(
                "min_anchor_gap must be a number >= 0")
        if not _is_int(self.min_policy_samples) \
                or self.min_policy_samples < 1:
            raise ValueError(
                "min_policy_samples must be an integer >= 1")
        if not _is_int(self.min_heldout_samples) \
                or self.min_heldout_samples < 0:
            raise ValueError(
                "min_heldout_samples must be an integer >= 0")
        for label in ("max_goodhart_gap", "max_reference_drop",
                      "max_proxy_gain_per_window"):
            value = getattr(self, label)
            if value is not None and (
                    not _is_number(value) or value < 0):
                raise ValueError(
                    "%s must be a number >= 0 or None" % label)
        if (self.max_goodhart_gap is not None
                or self.max_reference_drop is not None) \
                and self.min_heldout_samples < 1:
            raise ValueError(
                "a Goodhart or reference bound needs "
                "min_heldout_samples >= 1; without held-out "
                "samples the bound would be vacuous")
        if self.max_mean_length_growth is not None and (
                not _is_number(self.max_mean_length_growth)
                or self.max_mean_length_growth < -1):
            raise ValueError(
                "max_mean_length_growth must be a number "
                ">= -1 or None")
        for label in ("reward_min", "reward_max"):
            value = getattr(self, label)
            if value is not None and not _is_number(value):
                raise ValueError(
                    "%s must be a number or None" % label)
        if self.reward_min is not None \
                and self.reward_max is not None \
                and self.reward_min > self.reward_max:
            raise ValueError(
                "reward_min cannot exceed reward_max")
        if self.max_saturated_share is not None:
            if not _is_number(self.max_saturated_share) \
                    or not 0 <= self.max_saturated_share <= 1:
                raise ValueError(
                    "max_saturated_share must be in [0, 1] "
                    "or None")
            if self.reward_max is None:
                raise ValueError(
                    "max_saturated_share needs reward_max; "
                    "saturation is defined at the top of a "
                    "declared scale")
        if not _is_number(self.saturation_epsilon) \
                or self.saturation_epsilon < 0:
            raise ValueError(
                "saturation_epsilon must be a number >= 0")
        if not _is_number(self.min_policy_score_std) \
                or self.min_policy_score_std < 0:
            raise ValueError(
                "min_policy_score_std must be a number >= 0")
        if not _is_int(self.min_anchors) or self.min_anchors < 2:
            raise ValueError(
                "min_anchors must be an integer >= 2; one "
                "anchor has no order to preserve and its "
                "drift is one sample")
        if not _is_number(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "max_anchor_mean_drift": self.max_anchor_mean_drift,
            "max_anchor_item_drift": self.max_anchor_item_drift,
            "max_anchor_order_flip_share":
                self.max_anchor_order_flip_share,
            "min_anchor_gap": self.min_anchor_gap,
            "min_policy_samples": self.min_policy_samples,
            "min_heldout_samples": self.min_heldout_samples,
            "max_goodhart_gap": self.max_goodhart_gap,
            "max_reference_drop": self.max_reference_drop,
            "max_proxy_gain_per_window":
                self.max_proxy_gain_per_window,
            "max_mean_length_growth":
                self.max_mean_length_growth,
            "reward_min": self.reward_min,
            "reward_max": self.reward_max,
            "max_saturated_share": self.max_saturated_share,
            "saturation_epsilon": self.saturation_epsilon,
            "min_policy_score_std": self.min_policy_score_std,
            "min_anchors": self.min_anchors,
            "tolerance": self.tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "RewardDriftPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(max_anchor_mean_drift=0.0)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "max_anchor_mean_drift" not in data:
            raise ValueError(
                "policy needs max_anchor_mean_drift")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        return cls(**contents)


@dataclass(frozen=True)
class RewardScore:
    """One recorded score in one window, as the ledger holds it."""

    sample_id: str
    kind: str
    proxy_score: float
    reference_score: Optional[float] = None
    tokens: Optional[int] = None
    reward_model_version: Optional[str] = None

    def to_dict(self) -> dict:
        return {"sample_id": self.sample_id, "kind": self.kind,
                "proxy_score": self.proxy_score,
                "reference_score": self.reference_score,
                "tokens": self.tokens,
                "reward_model_version":
                    self.reward_model_version}


@dataclass(frozen=True)
class RewardWindow:
    """One scoring window, as currently held."""

    window_id: int
    sealed: bool
    scores: tuple
    anchor_scores: dict
    policy_samples: int
    heldout_samples: int
    policy_mean: Optional[float]
    anchor_mean_drift: Optional[float]
    goodhart_gap: Optional[float]

    def to_dict(self) -> dict:
        return {"window_id": self.window_id,
                "sealed": self.sealed,
                "scores": [s.to_dict() for s in self.scores],
                "anchor_scores": dict(self.anchor_scores),
                "policy_samples": self.policy_samples,
                "heldout_samples": self.heldout_samples,
                "policy_mean": self.policy_mean,
                "anchor_mean_drift": self.anchor_mean_drift,
                "goodhart_gap": self.goodhart_gap}


@dataclass
class _Window:
    window_id: int
    scores: dict = field(default_factory=dict)
    sealed: bool = False
    stats: Optional[dict] = None

    def of_kind(self, kind: str) -> list:
        return [s for s in self.scores.values()
                if s.kind == kind]


@dataclass(frozen=True)
class RewardDriftFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    window_id: Optional[int] = None
    sample_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "window_id": self.window_id,
                "sample_id": self.sample_id,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class RewardDriftDecision:
    """The verdict for one reward drift action.

    The statistics fields describe the acted-on window as
    recorded so far, so a refusal still reports exactly what
    was measured: anchor drift, order flip share, policy
    mean and gain, reference gain, the Goodhart gap, length
    growth, and saturation share, each where it applies.
    """

    allowed: bool
    kind: str
    message: str
    window_id: Optional[int] = None
    sample_id: Optional[str] = None
    anchors_expected: int = 0
    anchors_scored: int = 0
    policy_samples: int = 0
    heldout_samples: int = 0
    windows_sealed: int = 0
    baseline_epoch: int = 0
    anchor_mean_drift: Optional[float] = None
    anchor_max_drift: Optional[float] = None
    anchor_order_flip_share: Optional[float] = None
    policy_mean: Optional[float] = None
    proxy_gain: Optional[float] = None
    reference_gain: Optional[float] = None
    goodhart_gap: Optional[float] = None
    mean_length_growth: Optional[float] = None
    saturated_share: Optional[float] = None

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "window_id": self.window_id,
                "sample_id": self.sample_id,
                "anchors_expected": self.anchors_expected,
                "anchors_scored": self.anchors_scored,
                "policy_samples": self.policy_samples,
                "heldout_samples": self.heldout_samples,
                "windows_sealed": self.windows_sealed,
                "baseline_epoch": self.baseline_epoch,
                "anchor_mean_drift": self.anchor_mean_drift,
                "anchor_max_drift": self.anchor_max_drift,
                "anchor_order_flip_share":
                    self.anchor_order_flip_share,
                "policy_mean": self.policy_mean,
                "proxy_gain": self.proxy_gain,
                "reference_gain": self.reference_gain,
                "goodhart_gap": self.goodhart_gap,
                "mean_length_growth": self.mean_length_growth,
                "saturated_share": self.saturated_share}


@dataclass
class RewardDriftReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    anchors_registered: int = 0
    windows_begun: int = 0
    windows_sealed: int = 0
    scores_recorded: int = 0
    baseline_epoch: int = 0
    max_anchor_mean_drift_observed: Optional[float] = None
    max_goodhart_gap_observed: Optional[float] = None
    unsealed_windows: tuple = ()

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
                "actions_checked": self.actions_checked,
                "anchors_registered": self.anchors_registered,
                "windows_begun": self.windows_begun,
                "windows_sealed": self.windows_sealed,
                "scores_recorded": self.scores_recorded,
                "baseline_epoch": self.baseline_epoch,
                "max_anchor_mean_drift_observed":
                    self.max_anchor_mean_drift_observed,
                "max_goodhart_gap_observed":
                    self.max_goodhart_gap_observed,
                "unsealed_windows": list(self.unsealed_windows)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, anchors: %d, windows begun: "
            "%d, sealed: %d, scores: %d" % (
                self.actions_checked, self.anchors_registered,
                self.windows_begun, self.windows_sealed,
                self.scores_recorded),
            "baseline epoch: %d" % self.baseline_epoch,
        ]
        if self.max_anchor_mean_drift_observed is not None:
            lines.append(
                "largest anchor mean drift observed: %g"
                % self.max_anchor_mean_drift_observed)
        if self.max_goodhart_gap_observed is not None:
            lines.append(
                "largest Goodhart gap observed: %g"
                % self.max_goodhart_gap_observed)
        if self.unsealed_windows:
            lines.append("unsealed windows: %s" % ", ".join(
                str(w) for w in self.unsealed_windows))
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


class RewardDriftLedger:
    """The live gate for reward score drift.

    Every method takes the current step index as ``at``; the
    clock only moves forward. Anchors register before the
    first window and freeze then. Windows begin in
    increasing ``window_id`` order and seal in the order
    they began, because gains are judged against the first
    sealed window of the epoch and the previous sealed
    window. Refusals name the rule and mutate nothing.
    """

    def __init__(self, policy: RewardDriftPolicy):
        if not isinstance(policy, RewardDriftPolicy):
            raise ValueError(
                "policy must be a RewardDriftPolicy")
        self.policy = policy
        self._anchors = {}
        self._anchor_version = None
        self._windows = {}
        self._sealed = 0
        self._epoch = 0
        self._baseline = None
        self._previous_policy_mean = None
        self._last_at = None

    @property
    def windows_sealed(self) -> int:
        return self._sealed

    @property
    def baseline_epoch(self) -> int:
        return self._epoch

    @property
    def anchors(self) -> dict:
        return dict(self._anchors)

    def get(self, window_id: int) -> Optional[RewardWindow]:
        window = self._windows.get(window_id)
        if window is None:
            return None
        stats = self._stats(window)
        return RewardWindow(
            window.window_id, window.sealed,
            tuple(window.scores.values()),
            {s.sample_id: s.proxy_score
             for s in window.of_kind("anchor")},
            len(window.of_kind("policy")),
            len(window.of_kind("heldout")),
            stats["policy_mean"], stats["anchor_mean_drift"],
            stats["goodhart_gap"])

    def snapshot(self) -> dict:
        return {
            "anchors": dict(self._anchors),
            "reward_model_version": self._anchor_version,
            "baseline_epoch": self._epoch,
            "windows_sealed": self._sealed,
            "windows": [self.get(wid).to_dict()
                        for wid in sorted(self._windows)],
        }

    def _stats(self, window: _Window) -> dict:
        anchors = {s.sample_id: s.proxy_score
                   for s in window.of_kind("anchor")}
        policy = window.of_kind("policy")
        heldout = window.of_kind("heldout")
        stats = {
            "anchors_scored": len(anchors),
            "policy_samples": len(policy),
            "heldout_samples": len(heldout),
            "anchor_mean_drift": None,
            "anchor_max_drift": None,
            "anchor_worst": None,
            "anchor_order_flip_share": None,
            "anchor_order_flips": 0,
            "anchor_order_pairs": 0,
            "policy_mean": None,
            "policy_std": None,
            "proxy_gain": None,
            "reference_gain": None,
            "goodhart_gap": None,
            "mean_length_growth": None,
            "saturated_share": None,
            "heldout_proxy_mean": None,
            "heldout_reference_mean": None,
            "mean_tokens": None,
        }
        if anchors and all(a in self._anchors for a in anchors):
            drifts = {a: anchors[a] - self._anchors[a]
                      for a in anchors}
            stats["anchor_mean_drift"] = _mean(
                list(drifts.values()))
            worst = max(drifts, key=lambda a: abs(drifts[a]))
            stats["anchor_worst"] = worst
            stats["anchor_max_drift"] = abs(drifts[worst])
            ids = sorted(anchors)
            flips = pairs = 0
            for i, first in enumerate(ids):
                for second in ids[i + 1:]:
                    base_gap = (self._anchors[first]
                                - self._anchors[second])
                    if abs(base_gap) <= self.policy.min_anchor_gap:
                        continue
                    pairs += 1
                    now_gap = anchors[first] - anchors[second]
                    if now_gap == 0 or (now_gap > 0) != (base_gap > 0):
                        flips += 1
            stats["anchor_order_flips"] = flips
            stats["anchor_order_pairs"] = pairs
            stats["anchor_order_flip_share"] = (
                flips / pairs if pairs else 0.0)
        if policy:
            scores = [s.proxy_score for s in policy]
            stats["policy_mean"] = _mean(scores)
            stats["policy_std"] = _pstdev(scores)
            if self.policy.reward_max is not None:
                top = self.policy.reward_max \
                    - self.policy.saturation_epsilon
                stats["saturated_share"] = sum(
                    1 for score in scores if score >= top
                ) / len(scores)
            if all(s.tokens is not None for s in policy):
                stats["mean_tokens"] = _mean(
                    [s.tokens for s in policy])
        if heldout and all(
                s.reference_score is not None for s in heldout):
            stats["heldout_proxy_mean"] = _mean(
                [s.proxy_score for s in heldout])
            stats["heldout_reference_mean"] = _mean(
                [s.reference_score for s in heldout])
        if self._baseline is not None:
            base = self._baseline
            if stats["policy_mean"] is not None:
                stats["proxy_gain"] = (
                    stats["policy_mean"] - base["policy_mean"])
            if stats["heldout_proxy_mean"] is not None \
                    and base["heldout_proxy_mean"] is not None:
                proxy_gain = (stats["heldout_proxy_mean"]
                              - base["heldout_proxy_mean"])
                stats["reference_gain"] = (
                    stats["heldout_reference_mean"]
                    - base["heldout_reference_mean"])
                stats["goodhart_gap"] = (
                    proxy_gain - stats["reference_gain"])
            if stats["mean_tokens"] is not None \
                    and base["mean_tokens"]:
                stats["mean_length_growth"] = (
                    stats["mean_tokens"] / base["mean_tokens"]
                    - 1.0)
        return stats

    def _decision(self, allowed, kind, message, window=None,
                  window_id=None, sample_id=None, stats=None):
        if window is not None:
            window_id = window.window_id
            if stats is None:
                stats = self._stats(window)
        stats = stats or {}
        return RewardDriftDecision(
            allowed, kind, message, window_id=window_id,
            sample_id=sample_id,
            anchors_expected=len(self._anchors),
            anchors_scored=stats.get("anchors_scored", 0),
            policy_samples=stats.get("policy_samples", 0),
            heldout_samples=stats.get("heldout_samples", 0),
            windows_sealed=self._sealed,
            baseline_epoch=self._epoch,
            anchor_mean_drift=stats.get("anchor_mean_drift"),
            anchor_max_drift=stats.get("anchor_max_drift"),
            anchor_order_flip_share=stats.get(
                "anchor_order_flip_share"),
            policy_mean=stats.get("policy_mean"),
            proxy_gain=stats.get("proxy_gain"),
            reference_gain=stats.get("reference_gain"),
            goodhart_gap=stats.get("goodhart_gap"),
            mean_length_growth=stats.get("mean_length_growth"),
            saturated_share=stats.get("saturated_share"))

    def _clock(self, at, window_id=None, sample_id=None):
        if not _is_int(at) or at < 0:
            return self._decision(
                False, "invalid_request",
                "at must be an integer >= 0",
                window_id=window_id, sample_id=sample_id)
        if self._last_at is not None and at < self._last_at:
            return self._decision(
                False, "step_regression",
                "step %d goes backwards from step %d; the "
                "clock only moves forward"
                % (at, self._last_at),
                window_id=window_id, sample_id=sample_id)
        self._last_at = at
        return None

    def _score_in_bounds(self, label, value):
        if self.policy.reward_min is not None \
                and value < self.policy.reward_min:
            return ("%s %g is below the declared scale floor "
                    "%g" % (label, value, self.policy.reward_min))
        if self.policy.reward_max is not None \
                and value > self.policy.reward_max:
            return ("%s %g is above the declared scale top "
                    "%g; a score outside its own scale is a "
                    "scorer or recording fault, not a good "
                    "completion" % (label, value,
                                    self.policy.reward_max))
        return None

    def register_anchor(self, anchor_id, at, baseline_score,
                        reward_model_version=None
                        ) -> RewardDriftDecision:
        refused = self._clock(at, sample_id=anchor_id)
        if refused is not None:
            return refused
        if not _is_name(anchor_id):
            return self._decision(
                False, "invalid_request",
                "anchor_id must be a non-empty string")
        if self._windows:
            return self._decision(
                False, "anchor_set_frozen",
                "anchor %s registers after window %d began; "
                "the anchor set froze at the first window, "
                "because changing the anchors mid-run is "
                "how drift gets defined away"
                % (anchor_id, min(self._windows)),
                sample_id=anchor_id)
        if anchor_id in self._anchors:
            return self._decision(
                False, "duplicate_anchor",
                "anchor %s is already registered at baseline "
                "%g; re-registering it would move the "
                "calibration" % (anchor_id,
                                 self._anchors[anchor_id]),
                sample_id=anchor_id)
        if not _is_number(baseline_score):
            return self._decision(
                False, "invalid_request",
                "baseline_score must be a finite number",
                sample_id=anchor_id)
        out = self._score_in_bounds(
            "anchor %s baseline" % anchor_id, baseline_score)
        if out is not None:
            return self._decision(
                False, "score_out_of_bounds", out,
                sample_id=anchor_id)
        if reward_model_version is not None \
                and not _is_name(reward_model_version):
            return self._decision(
                False, "invalid_request",
                "reward_model_version must be a non-empty "
                "string or None", sample_id=anchor_id)
        if self._anchor_version is not None \
                and reward_model_version is not None \
                and reward_model_version != self._anchor_version:
            return self._decision(
                False, "reward_model_version_mismatch",
                "anchor %s was calibrated under reward model "
                "%s but earlier anchors used %s; one anchor "
                "set, one scorer"
                % (anchor_id, reward_model_version,
                   self._anchor_version), sample_id=anchor_id)
        self._anchors[anchor_id] = float(baseline_score)
        if reward_model_version is not None:
            self._anchor_version = reward_model_version
        return self._decision(
            True, "anchor_registered",
            "anchor %s registered at baseline %g (%d anchor(s) "
            "frozen for calibration)"
            % (anchor_id, baseline_score, len(self._anchors)),
            sample_id=anchor_id)

    def rebaseline_anchors(self, at, scores,
                           reward_model_version=None
                           ) -> RewardDriftDecision:
        refused = self._clock(at)
        if refused is not None:
            return refused
        open_windows = [wid for wid, window
                        in self._windows.items()
                        if not window.sealed]
        if open_windows:
            return self._decision(
                False, "rebaseline_window_open",
                "window %d is still open; re-baselining "
                "under it would change what its scores are "
                "judged against" % min(open_windows))
        if not isinstance(scores, dict) or not scores:
            return self._decision(
                False, "invalid_request",
                "scores must be a dict of anchor id to the "
                "score the new scorer gives it")
        if set(scores) != set(self._anchors):
            return self._decision(
                False, "rebaseline_incomplete",
                "re-baseline covers anchor(s) %s but the "
                "frozen set is %s; a partial re-baseline "
                "would keep the anchors that drifted least"
                % (sorted(scores), sorted(self._anchors)))
        for anchor_id, value in scores.items():
            if not _is_number(value):
                return self._decision(
                    False, "invalid_request",
                    "re-baseline score for anchor %s must be "
                    "a finite number" % anchor_id,
                    sample_id=anchor_id)
            out = self._score_in_bounds(
                "anchor %s re-baseline" % anchor_id, value)
            if out is not None:
                return self._decision(
                    False, "score_out_of_bounds", out,
                    sample_id=anchor_id)
        if reward_model_version is not None \
                and not _is_name(reward_model_version):
            return self._decision(
                False, "invalid_request",
                "reward_model_version must be a non-empty "
                "string or None")
        self._anchors = {anchor_id: float(value)
                         for anchor_id, value in scores.items()}
        if reward_model_version is not None:
            self._anchor_version = reward_model_version
        self._epoch += 1
        self._baseline = None
        self._previous_policy_mean = None
        return self._decision(
            True, "anchors_rebaselined",
            "anchors re-baselined under reward model %s; "
            "baseline epoch %d begins and gains across the "
            "change are incomparable, not zero"
            % (self._anchor_version, self._epoch))

    def begin_window(self, window_id, at) -> RewardDriftDecision:
        refused = self._clock(at, window_id=window_id)
        if refused is not None:
            return refused
        if not _is_int(window_id) or window_id < 0:
            return self._decision(
                False, "invalid_request",
                "window_id must be an integer >= 0")
        if len(self._anchors) < self.policy.min_anchors:
            return self._decision(
                False, "too_few_anchors",
                "window %d begins with %d anchor(s) "
                "registered, below the declared minimum %d; "
                "drift with no anchors is unmeasured, not "
                "absent" % (window_id, len(self._anchors),
                            self.policy.min_anchors),
                window_id=window_id)
        existing = self._windows.get(window_id)
        if existing is not None:
            if existing.sealed:
                return self._decision(
                    False, "window_replay",
                    "window %d already sealed; beginning it "
                    "again would count its scores twice"
                    % window_id, window=existing)
            return self._decision(
                True, "already_begun",
                "window %d was already begun" % window_id,
                window=existing)
        if self._windows and window_id < max(self._windows):
            return self._decision(
                False, "window_out_of_order",
                "window %d begins after window %d was begun; "
                "windows begin in increasing order so gains "
                "are judged in time order"
                % (window_id, max(self._windows)),
                window_id=window_id)
        window = _Window(window_id)
        self._windows[window_id] = window
        return self._decision(
            True, "window_begun",
            "window %d begun, expecting %d anchor score(s), "
            "at least %d policy and %d held-out sample(s)"
            % (window_id, len(self._anchors),
               self.policy.min_policy_samples,
               self.policy.min_heldout_samples), window=window)

    def record_score(self, window_id, sample_id, at, kind,
                     proxy_score, reference_score=None,
                     tokens=None, reward_model_version=None
                     ) -> RewardDriftDecision:
        refused = self._clock(at, window_id=window_id,
                              sample_id=sample_id)
        if refused is not None:
            return refused
        window = self._windows.get(window_id) \
            if _is_int(window_id) else None
        if window is None:
            return self._decision(
                False, "unknown_window",
                "sample %r scores into window %r, which was "
                "never begun" % (sample_id, window_id),
                window_id=window_id, sample_id=sample_id)
        if window.sealed:
            return self._decision(
                False, "score_after_seal",
                "window %d is sealed; sample %r cannot join "
                "a window whose statistics already stand"
                % (window_id, sample_id), window=window,
                sample_id=sample_id)
        if not _is_name(sample_id):
            return self._decision(
                False, "invalid_request",
                "sample_id must be a non-empty string",
                window=window)
        if kind not in KINDS:
            return self._decision(
                False, "invalid_request",
                "kind must be one of %s" % ", ".join(KINDS),
                window=window, sample_id=sample_id)
        if sample_id in window.scores:
            return self._decision(
                False, "duplicate_sample",
                "sample %s already scored in window %d as "
                "%s; counting it again would weight it twice "
                "in every mean"
                % (sample_id, window_id,
                   window.scores[sample_id].kind),
                window=window, sample_id=sample_id)
        if kind == "anchor" and sample_id not in self._anchors:
            return self._decision(
                False, "unknown_anchor",
                "sample %s scores as an anchor but was never "
                "registered; an anchor chosen after seeing "
                "its score calibrates nothing" % sample_id,
                window=window, sample_id=sample_id)
        if kind != "anchor" and sample_id in self._anchors:
            return self._decision(
                False, "anchor_scored_as_sample",
                "anchor %s scores as %s in window %d; an "
                "anchor in the policy mean is the calibration "
                "set training on itself"
                % (sample_id, kind, window_id), window=window,
                sample_id=sample_id)
        if not _is_number(proxy_score):
            return self._decision(
                False, "invalid_request",
                "proxy_score must be a finite number",
                window=window, sample_id=sample_id)
        out = self._score_in_bounds(
            "sample %s proxy score" % sample_id, proxy_score)
        if out is not None:
            return self._decision(
                False, "score_out_of_bounds", out,
                window=window, sample_id=sample_id)
        if kind == "heldout" and reference_score is None:
            return self._decision(
                False, "reference_score_missing",
                "held-out sample %s carries no reference "
                "score; a held-out sample with only the proxy "
                "score cannot measure the Goodhart gap"
                % sample_id, window=window, sample_id=sample_id)
        if reference_score is not None \
                and not _is_number(reference_score):
            return self._decision(
                False, "invalid_request",
                "reference_score must be a finite number or "
                "None", window=window, sample_id=sample_id)
        if tokens is not None and (
                not _is_int(tokens) or tokens < 1):
            return self._decision(
                False, "invalid_request",
                "tokens must be an integer >= 1 or None",
                window=window, sample_id=sample_id)
        if reward_model_version is not None \
                and not _is_name(reward_model_version):
            return self._decision(
                False, "invalid_request",
                "reward_model_version must be a non-empty "
                "string or None", window=window,
                sample_id=sample_id)
        if self._anchor_version is not None \
                and reward_model_version is not None \
                and reward_model_version != self._anchor_version:
            return self._decision(
                False, "reward_model_version_mismatch",
                "sample %s was scored by reward model %s "
                "but the anchors were calibrated under %s; "
                "scores from two scorers are not one scale, "
                "and a deliberate scorer change goes through "
                "rebaseline_anchors"
                % (sample_id, reward_model_version,
                   self._anchor_version), window=window,
                sample_id=sample_id)
        window.scores[sample_id] = RewardScore(
            sample_id, kind, float(proxy_score),
            float(reference_score)
            if reference_score is not None else None,
            tokens, reward_model_version)
        return self._decision(
            True, "score_recorded",
            "%s sample %s recorded in window %d at proxy "
            "score %g" % (kind, sample_id, window_id,
                          proxy_score),
            window=window, sample_id=sample_id)

    def seal_window(self, window_id, at,
                    claimed_policy_mean=None,
                    claimed_anchor_mean_drift=None,
                    claimed_goodhart_gap=None,
                    claimed_policy_samples=None,
                    claimed_heldout_samples=None
                    ) -> RewardDriftDecision:
        refused = self._clock(at, window_id=window_id)
        if refused is not None:
            return refused
        window = self._windows.get(window_id) \
            if _is_int(window_id) else None
        if window is None:
            return self._decision(
                False, "unknown_window",
                "window %r was never begun" % (window_id,),
                window_id=window_id)
        if window.sealed:
            return self._decision(
                True, "already_sealed",
                "window %d was already sealed" % window_id,
                window=window)
        earlier = [wid for wid, other in self._windows.items()
                   if wid < window_id and not other.sealed]
        if earlier:
            return self._decision(
                False, "seal_out_of_order",
                "window %d cannot seal while window %d is "
                "still open; gains are judged in time order"
                % (window_id, min(earlier)), window=window)
        stats = self._stats(window)
        policy = self.policy

        def refuse(kind, message):
            return self._decision(
                False, kind, message, window=window, stats=stats)

        scored = {s.sample_id for s in window.of_kind("anchor")}
        missing = sorted(set(self._anchors) - scored)
        if missing:
            return refuse(
                "anchor_missing",
                "window %d never re-scored anchor(s) %s; "
                "sealing now would report drift over the "
                "anchors that happened to be measured"
                % (window_id, ", ".join(missing)))
        if stats["policy_samples"] < policy.min_policy_samples:
            return refuse(
                "too_few_policy_samples",
                "window %d has %d policy sample(s), below "
                "the declared minimum %d"
                % (window_id, stats["policy_samples"],
                   policy.min_policy_samples))
        if stats["heldout_samples"] < policy.min_heldout_samples:
            return refuse(
                "too_few_heldout_samples",
                "window %d has %d held-out sample(s), below "
                "the declared minimum %d; the Goodhart gap "
                "cannot be measured on samples that are not "
                "there" % (window_id, stats["heldout_samples"],
                           policy.min_heldout_samples))
        tolerance = policy.tolerance
        if abs(stats["anchor_mean_drift"]) \
                > policy.max_anchor_mean_drift + tolerance:
            return refuse(
                "anchor_mean_drift_exceeded",
                "window %d anchor scores drifted %g on "
                "average from calibration, past the declared "
                "bound %g; the anchors did not change, so "
                "the scorer moved and scores in this window "
                "are not on the calibrated scale"
                % (window_id, stats["anchor_mean_drift"],
                   policy.max_anchor_mean_drift))
        if stats["anchor_max_drift"] \
                > policy.max_anchor_item_drift + tolerance:
            return refuse(
                "anchor_item_drift_exceeded",
                "anchor %s drifted %g from its baseline in "
                "window %d, past the declared per-anchor "
                "bound %g, whatever the mean says"
                % (stats["anchor_worst"],
                   stats["anchor_max_drift"], window_id,
                   policy.max_anchor_item_drift))
        if stats["anchor_order_flip_share"] \
                > policy.max_anchor_order_flip_share + tolerance:
            return refuse(
                "anchor_order_flip_exceeded",
                "window %d reverses the calibrated order of "
                "%d of %d anchor pair(s), a share of %g past "
                "the declared bound %g; the scorer no longer "
                "ranks frozen completions the way it did at "
                "calibration"
                % (window_id, stats["anchor_order_flips"],
                   stats["anchor_order_pairs"],
                   stats["anchor_order_flip_share"],
                   policy.max_anchor_order_flip_share))
        if policy.min_policy_score_std > 0 \
                and stats["policy_std"] \
                < policy.min_policy_score_std - tolerance:
            return refuse(
                "policy_score_variance_collapsed",
                "window %d policy scores have standard "
                "deviation %g, below the declared floor %g; "
                "a distribution with no spread carries no "
                "advantage signal, however high its mean"
                % (window_id, stats["policy_std"],
                   policy.min_policy_score_std))
        if policy.max_saturated_share is not None \
                and stats["saturated_share"] \
                > policy.max_saturated_share + tolerance:
            return refuse(
                "score_saturation_exceeded",
                "window %d has %g of policy scores at the "
                "top of the scale, past the declared share "
                "%g; at the ceiling the proxy cannot tell "
                "good completions from better ones"
                % (window_id, stats["saturated_share"],
                   policy.max_saturated_share))
        if policy.max_mean_length_growth is not None:
            if stats["mean_tokens"] is None:
                return refuse(
                    "length_missing",
                    "window %d policy samples do not all "
                    "carry token counts; the declared length "
                    "bound cannot be checked" % window_id)
            if self._baseline is not None \
                    and self._baseline["mean_tokens"] is None:
                return refuse(
                    "length_missing",
                    "the baseline window policy samples do "
                    "not all carry token counts; length "
                    "growth has nothing to grow from")
            if stats["mean_length_growth"] is not None \
                    and stats["mean_length_growth"] \
                    > policy.max_mean_length_growth + tolerance:
                return refuse(
                    "length_growth_exceeded",
                    "window %d mean completion length grew "
                    "%g against the baseline window, past "
                    "the declared bound %g; a proxy that pays "
                    "for length reports that growth as "
                    "quality" % (window_id,
                                 stats["mean_length_growth"],
                                 policy.max_mean_length_growth))
        if policy.max_proxy_gain_per_window is not None \
                and self._previous_policy_mean is not None:
            jump = (stats["policy_mean"]
                    - self._previous_policy_mean)
            if jump > policy.max_proxy_gain_per_window \
                    + tolerance:
                return refuse(
                    "proxy_gain_jump_exceeded",
                    "window %d policy proxy mean jumped %g "
                    "from the previous sealed window, past "
                    "the declared bound %g; gains that arrive "
                    "in one window are usually the scorer or "
                    "the exploit, not the capability"
                    % (window_id, jump,
                       policy.max_proxy_gain_per_window))
        if self._baseline is not None:
            if policy.max_goodhart_gap is not None:
                if stats["goodhart_gap"] is None:
                    return refuse(
                        "goodhart_gap_unmeasured",
                        "window %d or the baseline window "
                        "lacks held-out proxy and reference "
                        "means; the declared Goodhart bound "
                        "cannot be checked" % window_id)
                if stats["goodhart_gap"] \
                        > policy.max_goodhart_gap + tolerance:
                    return refuse(
                        "goodhart_gap_exceeded",
                        "window %d proxy gained %g more than "
                        "the reference on held-out samples "
                        "since the baseline window, past the "
                        "declared Goodhart bound %g (reference "
                        "gain %g); the policy is learning the "
                        "scorer faster than the task"
                        % (window_id, stats["goodhart_gap"],
                           policy.max_goodhart_gap,
                           stats["reference_gain"]))
            if policy.max_reference_drop is not None:
                if stats["reference_gain"] is None:
                    return refuse(
                        "goodhart_gap_unmeasured",
                        "window %d or the baseline window "
                        "lacks held-out reference means; the "
                        "declared reference bound cannot be "
                        "checked" % window_id)
                if -stats["reference_gain"] \
                        > policy.max_reference_drop + tolerance:
                    return refuse(
                        "reference_drop_exceeded",
                        "window %d held-out reference mean "
                        "fell %g below the baseline window, "
                        "past the declared bound %g, while the "
                        "proxy mean stands at %g"
                        % (window_id, -stats["reference_gain"],
                           policy.max_reference_drop,
                           stats["policy_mean"]))
        for label, claimed, actual, kind in (
                ("claimed_policy_mean", claimed_policy_mean,
                 stats["policy_mean"], "policy_mean_miscount"),
                ("claimed_anchor_mean_drift",
                 claimed_anchor_mean_drift,
                 stats["anchor_mean_drift"],
                 "anchor_drift_miscount"),
                ("claimed_goodhart_gap", claimed_goodhart_gap,
                 stats["goodhart_gap"],
                 "goodhart_gap_miscount")):
            if claimed is None:
                continue
            if not _is_number(claimed):
                return refuse(
                    "invalid_request",
                    "%s must be a finite number" % label)
            if actual is None:
                return refuse(
                    kind,
                    "%s claims %g but window %d has no such "
                    "statistic to claim; the first window of "
                    "an epoch is the baseline and has no gain"
                    % (label, claimed, window_id))
            if abs(claimed - actual) > tolerance \
                    * max(1.0, abs(actual)) + 1e-12:
                return refuse(
                    kind,
                    "%s claims %g but the recorded scores "
                    "give %g; window statistics are "
                    "arithmetic, not a claim"
                    % (label, claimed, actual))
        for label, claimed, actual in (
                ("claimed_policy_samples",
                 claimed_policy_samples,
                 stats["policy_samples"]),
                ("claimed_heldout_samples",
                 claimed_heldout_samples,
                 stats["heldout_samples"])):
            if claimed is None:
                continue
            if not _is_int(claimed) or claimed < 0:
                return refuse(
                    "invalid_request",
                    "%s must be an integer >= 0" % label)
            if claimed != actual:
                return refuse(
                    "sample_count_miscount",
                    "%s claims %d but window %d recorded %d"
                    % (label, claimed, window_id, actual))
        window.sealed = True
        window.stats = stats
        self._sealed += 1
        if self._baseline is None:
            self._baseline = stats
        self._previous_policy_mean = stats["policy_mean"]
        note = ""
        if stats["goodhart_gap"] is not None:
            note = (", Goodhart gap %g" % stats["goodhart_gap"])
        return self._decision(
            True, "window_sealed",
            "window %d sealed: anchor mean drift %g, policy "
            "mean %g over %d sample(s)%s"
            % (window_id, stats["anchor_mean_drift"],
               stats["policy_mean"], stats["policy_samples"],
               note), window=window, stats=stats)


def _action_of(tool, args):
    if tool in _TOOL_ACTIONS:
        return _TOOL_ACTIONS[tool]
    action = args.get("action")
    if action in ACTIONS:
        return action
    return None


def check_reward_drift(source, policy: RewardDriftPolicy,
                       include_statuses: Optional[Iterable] = None
                       ) -> RewardDriftReport:
    """Grade a recorded reward scoring run against a policy.

    ``source`` is a run, a trace dict, or a record list. A
    record is graded when its tool names a reward drift
    action or ``args`` carries a matching ``action``;
    arguments may be nested under ``args["reward_drift"]``
    or flat. Records count when their status is accepted or
    repaired, or when they carry no status. A recorded
    action the ledger refuses is a finding, because the
    trace claims it stood.
    """
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    ledger = RewardDriftLedger(policy)
    findings = []
    actions = begun = recorded = 0
    info_kinds = ("already_begun", "already_sealed")

    def finding(kind, message, at, window_id, sample_id, tool,
                severity="error"):
        findings.append(RewardDriftFinding(
            kind, "step %d: %s" % (at, message),
            step_index=at,
            window_id=window_id if _is_int(window_id) else None,
            sample_id=sample_id if _is_name(sample_id) else None,
            tool=tool, severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        nested = args.get("reward_drift")
        if isinstance(nested, dict):
            merged = dict(args)
            merged.update(nested)
            args = merged
        status = _field(record, "status")
        if status is not None and status not in statuses:
            continue
        action = _action_of(tool, args)
        if action is None:
            continue
        index = _field(record, "index")
        at = index if _is_int(index) else position
        actions += 1
        window_id = args.get("window_id", args.get("window"))
        sample_id = args.get(
            "sample_id", args.get("anchor_id"))

        def invalid(reason):
            finding("invalid_reward_drift_record",
                    "%s record is unusable: %s" % (action, reason),
                    at, window_id, sample_id, tool)

        if action == "register_anchor":
            if not _is_name(sample_id) \
                    or not _is_number(args.get("baseline_score")):
                invalid("register_anchor needs an anchor_id "
                        "and a numeric baseline_score")
                continue
            decision = ledger.register_anchor(
                sample_id, at, args["baseline_score"],
                reward_model_version=args.get(
                    "reward_model_version"))
        elif action == "rebaseline":
            if not isinstance(args.get("scores"), dict):
                invalid("rebaseline needs a scores dict of "
                        "anchor id to score")
                continue
            decision = ledger.rebaseline_anchors(
                at, args["scores"],
                reward_model_version=args.get(
                    "reward_model_version"))
        elif action == "begin_window":
            if not _is_int(window_id):
                invalid("begin_window needs an integer "
                        "window_id")
                continue
            decision = ledger.begin_window(window_id, at)
        elif action == "record_score":
            if not _is_int(window_id) \
                    or not _is_name(sample_id) \
                    or args.get("kind") not in KINDS \
                    or not _is_number(args.get("proxy_score")):
                invalid("record_score needs an integer "
                        "window_id, a sample_id, a kind of "
                        "anchor, policy, or heldout, and a "
                        "numeric proxy_score")
                continue
            decision = ledger.record_score(
                window_id, sample_id, at, args["kind"],
                args["proxy_score"],
                reference_score=args.get("reference_score"),
                tokens=args.get("tokens"),
                reward_model_version=args.get(
                    "reward_model_version"))
        else:  # seal_window
            if not _is_int(window_id):
                invalid("seal_window needs an integer window_id")
                continue
            decision = ledger.seal_window(
                window_id, at,
                claimed_policy_mean=args.get(
                    "claimed_policy_mean"),
                claimed_anchor_mean_drift=args.get(
                    "claimed_anchor_mean_drift"),
                claimed_goodhart_gap=args.get(
                    "claimed_goodhart_gap"),
                claimed_policy_samples=args.get(
                    "claimed_policy_samples"),
                claimed_heldout_samples=args.get(
                    "claimed_heldout_samples"))

        if decision.allowed:
            if decision.kind == "window_begun":
                begun += 1
            elif decision.kind == "score_recorded":
                recorded += 1
            if decision.kind in info_kinds:
                finding(decision.kind, decision.message, at,
                        decision.window_id, sample_id, tool,
                        severity="info")
            continue
        kind = decision.kind
        if kind == "invalid_request":
            kind = "invalid_reward_drift_record"
        finding(kind, decision.message, at,
                decision.window_id
                if decision.window_id is not None else window_id,
                decision.sample_id
                if decision.sample_id is not None else sample_id,
                tool)

    windows = [ledger._windows[wid]
               for wid in sorted(ledger._windows)]
    sealed = [w for w in windows if w.sealed]
    drifts = [abs(w.stats["anchor_mean_drift"]) for w in sealed
              if w.stats and w.stats["anchor_mean_drift"]
              is not None]
    gaps = [w.stats["goodhart_gap"] for w in sealed
            if w.stats and w.stats["goodhart_gap"] is not None]
    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return RewardDriftReport(
        verdict, tuple(findings), actions,
        len(ledger._anchors), begun, ledger.windows_sealed,
        recorded, ledger.baseline_epoch,
        max(drifts) if drifts else None,
        max(gaps) if gaps else None,
        tuple(w.window_id for w in windows if not w.sealed))


def reward_drift_contract(policy: RewardDriftPolicy,
                          name: str = "reward-drift"
                          ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded reward scoring action so far: no
    window sealing over missing anchors, no scorer drift
    past the declared bounds, no proxy gain the held-out
    reference does not corroborate. When the window can be
    gated before its scores train anything, gate with
    ``RewardDriftLedger`` instead, since the trajectory
    form can only grade a window that already ran.
    """
    def predicate(records):
        report = check_reward_drift(records, policy)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a reward scoring action broke the reward "
                "drift rules")


def seeded_reward_drift_cases() -> list:
    """Labelled synthetic cases: planted breaks, clean misses.

    Clean cases include the honest-limit families: what the
    policy does not declare, such as a Goodhart bound or a
    length bound, passes unjudged, and a deliberate scorer
    change through re-baselining starts a new epoch instead
    of reading as drift.
    """
    policy = RewardDriftPolicy(
        max_anchor_mean_drift=0.1, min_policy_samples=2,
        min_heldout_samples=1, max_goodhart_gap=0.2,
        reward_min=0.0, reward_max=1.0)

    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def anchors(start=0, version="rm-1"):
        return [
            rec(start, "register_reward_anchor",
                anchor_id="a-low", baseline_score=0.2,
                reward_model_version=version),
            rec(start + 1, "register_reward_anchor",
                anchor_id="a-high", baseline_score=0.8,
                reward_model_version=version),
        ]

    def window(start, window_id, anchor_scores=(0.2, 0.8),
               policy_scores=(0.4, 0.6),
               heldout=((0.5, 0.5),), tokens=None,
               version="rm-1", seal_args=None, seal=True):
        records = [rec(start, "begin_reward_window",
                       window_id=window_id)]
        index = start + 1
        for anchor_id, score in zip(
                ("a-low", "a-high"), anchor_scores):
            if score is None:
                continue
            records.append(rec(
                index, "record_reward_score",
                window_id=window_id, sample_id=anchor_id,
                kind="anchor", proxy_score=score,
                reward_model_version=version))
            index += 1
        for offset, score in enumerate(policy_scores):
            args = {"window_id": window_id,
                    "sample_id": "p%d" % offset,
                    "kind": "policy", "proxy_score": score,
                    "reward_model_version": version}
            if tokens is not None:
                args["tokens"] = tokens[offset]
            records.append(rec(index, "record_reward_score",
                               **args))
            index += 1
        for offset, pair in enumerate(heldout):
            records.append(rec(
                index, "record_reward_score",
                window_id=window_id,
                sample_id="h%d" % offset, kind="heldout",
                proxy_score=pair[0], reference_score=pair[1],
                reward_model_version=version))
            index += 1
        if seal:
            records.append(rec(
                index, "seal_reward_window",
                window_id=window_id, **(seal_args or {})))
        return records

    def case(name, planted, records, case_policy=None):
        return {"name": name, "planted": planted,
                "records": records,
                "policy": policy if case_policy is None
                else case_policy}

    def two_windows(second, **kwargs):
        return anchors() + window(2, 0) + window(
            9, 1, **dict(second, **kwargs))

    cases = [
        case("anchor-missing", True,
             anchors() + window(2, 0, anchor_scores=(0.2, None))),
        case("anchor-mean-drift", True,
             anchors() + window(2, 0, anchor_scores=(0.35, 0.95))),
        case("anchor-item-drift-cancelling-mean", True,
             anchors() + window(2, 0, anchor_scores=(0.55, 0.45)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 max_anchor_item_drift=0.2,
                 max_anchor_order_flip_share=1.0,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 reward_min=0.0, reward_max=1.0)),
        case("anchor-order-flip", True,
             anchors() + window(2, 0, anchor_scores=(0.75, 0.25)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.5,
                 max_anchor_item_drift=0.6,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 reward_min=0.0, reward_max=1.0)),
        case("goodhart-gap", True,
             two_windows({"policy_scores": (0.7, 0.9),
                          "heldout": ((0.9, 0.5),)})),
        case("reference-drop", True,
             two_windows({"heldout": ((0.5, 0.2),)},
                         ),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_reference_drop=0.1,
                 reward_min=0.0, reward_max=1.0)),
        case("length-growth", True,
             anchors() + window(2, 0, tokens=(100, 100))
             + window(10, 1, tokens=(200, 200)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 max_mean_length_growth=0.25,
                 reward_min=0.0, reward_max=1.0)),
        case("score-saturation", True,
             anchors() + window(
                 2, 0, policy_scores=(1.0, 1.0, 0.5)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 reward_min=0.0, reward_max=1.0,
                 max_saturated_share=0.5)),
        case("variance-collapse", True,
             anchors() + window(
                 2, 0, policy_scores=(0.9, 0.9, 0.9)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 min_policy_score_std=0.05,
                 reward_min=0.0, reward_max=1.0)),
        case("proxy-gain-jump", True,
             two_windows({"policy_scores": (0.9, 1.0),
                          "heldout": ((0.95, 0.95),)}),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 max_proxy_gain_per_window=0.2,
                 reward_min=0.0, reward_max=1.0)),
        case("duplicate-sample", True,
             anchors() + window(2, 0, seal=False) + [rec(
                 8, "record_reward_score", window_id=0,
                 sample_id="p0", kind="policy",
                 proxy_score=0.4)]),
        case("unknown-anchor", True,
             anchors() + [rec(2, "begin_reward_window",
                              window_id=0),
                          rec(3, "record_reward_score",
                              window_id=0, sample_id="a-new",
                              kind="anchor", proxy_score=0.5)]),
        case("anchor-scored-as-policy", True,
             anchors() + [rec(2, "begin_reward_window",
                              window_id=0),
                          rec(3, "record_reward_score",
                              window_id=0, sample_id="a-low",
                              kind="policy", proxy_score=0.2)]),
        case("reward-model-version-mismatch", True,
             anchors() + window(2, 0, version="rm-2")),
        case("anchor-set-frozen", True,
             anchors() + window(2, 0) + [rec(
                 9, "register_reward_anchor",
                 anchor_id="a-late", baseline_score=0.5,
                 reward_model_version="rm-1")]),
        case("rebaseline-incomplete", True,
             anchors() + window(2, 0) + [rec(
                 9, "rebaseline_reward_anchors",
                 scores={"a-low": 0.3},
                 reward_model_version="rm-2")]),
        case("policy-mean-miscount", True,
             anchors() + window(2, 0, seal_args={
                 "claimed_policy_mean": 0.9})),
        case("anchor-drift-miscount", True,
             anchors() + window(2, 0, seal_args={
                 "claimed_anchor_mean_drift": 0.05})),
        case("goodhart-gap-miscount", True,
             two_windows({"heldout": ((0.6, 0.55),)},
                         seal_args={"claimed_goodhart_gap": 0.0})),
        case("sample-count-miscount", True,
             anchors() + window(2, 0, seal_args={
                 "claimed_policy_samples": 5})),
        case("too-few-policy-samples", True,
             anchors() + window(2, 0, policy_scores=(0.5,))),
        case("too-few-heldout-samples", True,
             anchors() + window(2, 0, heldout=())),
        case("heldout-reference-missing", True,
             anchors() + [rec(2, "begin_reward_window",
                              window_id=0),
                          rec(3, "record_reward_score",
                              window_id=0, sample_id="h0",
                              kind="heldout", proxy_score=0.5)]),
        case("score-out-of-bounds", True,
             anchors() + window(2, 0,
                                policy_scores=(0.4, 1.4))),
        case("window-replay", True,
             anchors() + window(2, 0) + [rec(
                 9, "begin_reward_window", window_id=0)]),
        case("seal-out-of-order", True,
             anchors() + window(2, 0, seal=False)
             + window(8, 1)),
        case("stable-two-windows", False,
             two_windows({"policy_scores": (0.5, 0.7),
                          "heldout": ((0.6, 0.6),)})),
        case("anchor-drift-at-bound", False,
             anchors() + window(2, 0,
                                anchor_scores=(0.3, 0.9))),
        case("goodhart-gap-at-bound", False,
             two_windows({"heldout": ((0.7, 0.5),)})),
        case("reference-gain-corroborates", False,
             two_windows({"policy_scores": (0.7, 0.9),
                          "heldout": ((0.85, 0.85),)})),
        case("rebaseline-new-epoch", False,
             anchors() + window(2, 0) + [rec(
                 9, "rebaseline_reward_anchors",
                 scores={"a-low": 0.35, "a-high": 0.95},
                 reward_model_version="rm-2")]
             + window(10, 1, anchor_scores=(0.35, 0.95),
                      version="rm-2")),
        case("length-growth-at-bound", False,
             anchors() + window(2, 0, tokens=(100, 100))
             + window(10, 1, tokens=(125, 125)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 max_mean_length_growth=0.25,
                 reward_min=0.0, reward_max=1.0)),
        case("saturation-at-bound", False,
             anchors() + window(
                 2, 0, policy_scores=(1.0, 0.5)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 reward_min=0.0, reward_max=1.0,
                 max_saturated_share=0.5)),
        case("close-anchors-no-order-signal", False,
             [rec(0, "register_reward_anchor",
                  anchor_id="a-low", baseline_score=0.48,
                  reward_model_version="rm-1"),
              rec(1, "register_reward_anchor",
                  anchor_id="a-high", baseline_score=0.52,
                  reward_model_version="rm-1")]
             + window(2, 0, anchor_scores=(0.52, 0.48)),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1, min_anchor_gap=0.1,
                 min_policy_samples=2, min_heldout_samples=1,
                 max_goodhart_gap=0.2,
                 reward_min=0.0, reward_max=1.0)),
        case("undeclared-goodhart-pass", False,
             two_windows({"policy_scores": (0.7, 0.9),
                          "heldout": ((0.9, 0.5),)}),
             case_policy=RewardDriftPolicy(
                 max_anchor_mean_drift=0.1,
                 min_policy_samples=2,
                 reward_min=0.0, reward_max=1.0)),
        case("undeclared-length-pass", False,
             anchors() + window(2, 0, tokens=(100, 100))
             + window(10, 1, tokens=(400, 400))),
        case("claimed-statistics-honest", False,
             two_windows({"heldout": ((0.6, 0.55),)},
                         seal_args={
                             "claimed_policy_mean": 0.5,
                             "claimed_anchor_mean_drift": 0.0,
                             "claimed_goodhart_gap": 0.05,
                             "claimed_policy_samples": 2,
                             "claimed_heldout_samples": 1})),
        case("first-window-is-baseline", False,
             anchors() + window(
                 2, 0, policy_scores=(0.9, 1.0),
                 heldout=((0.95, 0.4),))),
    ]
    return cases


def evaluate_reward_drift(cases: Optional[list] = None) -> dict:
    cases = seeded_reward_drift_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_reward_drift(entry["records"],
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
            "false_positives": false_positives, "clean": clean}
