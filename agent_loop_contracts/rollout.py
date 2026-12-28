"""Rollout contracts for group-relative post-training.

Group-relative policy optimisation and its relatives train on
groups of sampled completions for one prompt: the group mean is
the baseline, the spread sets the scale, and each completion is
pushed up or down by its advantage. The failure modes are quiet
ones. A group sampled from a policy several versions old is
trained as if it were fresh, so the update optimises a
distribution the model no longer has. A group where every reward
is identical carries no signal, yet still consumes an update
and, with a careless normalisation, can manufacture advantages
out of rounding. Advantages get clipped before they are
normalised instead of after, so the bound the run claims is not
the bound it applies. The same group is replayed into a second
update and counted twice. A truncated completion is scored as
if it had finished. The KL drift of an update goes unreported,
so nobody can say how far one step moved the policy.

``RolloutPolicy`` declares the training shape: the exact group
size, the oldest behaviour policy a trained group may come
from, the KL cap one update may not pass, how advantages are
computed (mean centred, or mean centred and divided by the
group standard deviation), the clip applied last, the reward
range a grader may legitimately return, completion and
per-update rollout token caps, the share of truncated
completions an update may contain, and how many epochs one
group may be trained for.

``RolloutLedger`` is the live gate. ``begin_group`` opens a
group under one behaviour policy version, ``record_rollout``
adds completions (one policy version per group, each rollout
id exactly once), ``seal_group`` freezes a full group and
computes its baseline, and ``apply_update`` trains on sealed
groups only after checking policy lag, KL, degenerate groups,
truncation share, token budget, epoch count, and any claimed
advantages against a recomputation in the declared order:
centre, normalise, clip. ``advance_policy`` moves the current
version forward and never back.

``check_rollouts`` grades a recorded run, trace, or record
list after the fact. Records name ``begin_rollout_group``,
``record_rollout``, ``seal_rollout_group``,
``apply_policy_update``, or ``advance_policy_version``, or
carry an ``action`` of begin_group, record, seal,
apply_update, or advance_policy in ``args``, nested under
``args["rollout"]`` or flat. Findings name the failure, and
``rollout_contract`` packages the grading as a trajectory
contract.

Honest limits. Rewards, token counts, truncation flags, policy
versions, and the KL figure are trusted as recorded; this
checks the arithmetic and the bookkeeping around them, not
whether the grader rewarded the right thing or the KL estimate
matches the true divergence. The standard deviation is the
population form over the group; a trainer using the sample
form will see its claimed advantages refused, which is the
point of declaring the order, but it means the declaration has
to match the trainer. A lag bound counts policy versions, not
wall time or gradient steps inside a version, and it cannot
make a stale group fresh, only refuse to train on it. Nothing
here judges whether the reward itself is hackable; a bounded,
exactly-once, fresh group can still teach the wrong lesson.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

DEFAULT_STATUSES = ("accepted", "repaired")

ADVANTAGE_MODES = ("mean_std", "mean_centered")

ACTIONS = ("begin_group", "record", "seal", "apply_update",
           "advance_policy")

_TOOL_ACTIONS = {
    "begin_rollout_group": "begin_group",
    "record_rollout": "record",
    "seal_rollout_group": "seal",
    "apply_policy_update": "apply_update",
    "advance_policy_version": "advance_policy",
}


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


@dataclass(frozen=True)
class RolloutPolicy:
    """The declared training shape for group-relative updates.

    ``group_size`` is the exact number of completions one
    prompt group must hold before it can be sealed.
    ``max_policy_lag`` bounds how many versions behind the
    current policy a trained group may have been sampled from.
    ``max_kl_per_update`` caps the KL drift one update may
    report, and makes the figure mandatory. Advantages are
    computed by centring on the group mean, optionally
    dividing by the population standard deviation
    (``advantage_mode``), then clipping to ``advantage_clip``
    last. A group whose reward standard deviation is at or
    below ``min_reward_std`` is degenerate: its advantages are
    zero, and training on it is refused unless
    ``allow_zero_variance`` is set. ``std_floor`` guards the
    division for near-degenerate groups that are still trained.
    """

    group_size: int
    max_policy_lag: Optional[int] = None
    max_kl_per_update: Optional[float] = None
    advantage_mode: str = "mean_std"
    advantage_clip: Optional[float] = None
    std_floor: float = 1e-4
    min_reward_std: float = 0.0
    allow_zero_variance: bool = False
    reward_min: Optional[float] = None
    reward_max: Optional[float] = None
    max_completion_tokens: Optional[int] = None
    max_rollout_tokens_per_update: Optional[int] = None
    max_truncated_share: float = 0.0
    max_epochs_per_group: int = 1
    advantage_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_int(self.group_size) or self.group_size < 2:
            raise ValueError(
                "group_size must be an integer >= 2; a group of "
                "one has no baseline")
        if self.max_policy_lag is not None and (
                not _is_int(self.max_policy_lag)
                or self.max_policy_lag < 0):
            raise ValueError(
                "max_policy_lag must be an integer >= 0 or None")
        if self.max_kl_per_update is not None and (
                not _is_number(self.max_kl_per_update)
                or self.max_kl_per_update < 0):
            raise ValueError(
                "max_kl_per_update must be a number >= 0 or None")
        if self.advantage_mode not in ADVANTAGE_MODES:
            raise ValueError(
                "advantage_mode must be one of %r"
                % (ADVANTAGE_MODES,))
        if self.advantage_clip is not None and (
                not _is_number(self.advantage_clip)
                or self.advantage_clip <= 0):
            raise ValueError(
                "advantage_clip must be a number > 0 or None")
        if not _is_number(self.std_floor) or self.std_floor <= 0:
            raise ValueError("std_floor must be a number > 0")
        if not _is_number(self.min_reward_std) \
                or self.min_reward_std < 0:
            raise ValueError(
                "min_reward_std must be a number >= 0")
        if not isinstance(self.allow_zero_variance, bool):
            raise ValueError("allow_zero_variance must be a bool")
        for label in ("reward_min", "reward_max"):
            value = getattr(self, label)
            if value is not None and not _is_number(value):
                raise ValueError(
                    "%s must be a finite number or None" % label)
        if self.reward_min is not None \
                and self.reward_max is not None \
                and self.reward_min > self.reward_max:
            raise ValueError(
                "reward_min cannot exceed reward_max")
        for label in ("max_completion_tokens",
                      "max_rollout_tokens_per_update"):
            value = getattr(self, label)
            if value is not None and (
                    not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None" % label)
        if not _is_number(self.max_truncated_share) \
                or not 0 <= self.max_truncated_share <= 1:
            raise ValueError(
                "max_truncated_share must be a number in [0, 1]")
        if not _is_int(self.max_epochs_per_group) \
                or self.max_epochs_per_group < 1:
            raise ValueError(
                "max_epochs_per_group must be an integer >= 1")
        if not _is_number(self.advantage_tolerance) \
                or self.advantage_tolerance < 0:
            raise ValueError(
                "advantage_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "group_size": self.group_size,
            "max_policy_lag": self.max_policy_lag,
            "max_kl_per_update": self.max_kl_per_update,
            "advantage_mode": self.advantage_mode,
            "advantage_clip": self.advantage_clip,
            "std_floor": self.std_floor,
            "min_reward_std": self.min_reward_std,
            "allow_zero_variance": self.allow_zero_variance,
            "reward_min": self.reward_min,
            "reward_max": self.reward_max,
            "max_completion_tokens": self.max_completion_tokens,
            "max_rollout_tokens_per_update":
                self.max_rollout_tokens_per_update,
            "max_truncated_share": self.max_truncated_share,
            "max_epochs_per_group": self.max_epochs_per_group,
            "advantage_tolerance": self.advantage_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "RolloutPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(group_size=2)._contents()
        unknown = set(data) - set(defaults) - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        if "group_size" not in data:
            raise ValueError("policy needs group_size")
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != _fingerprint(
                contents):
            raise ValueError(
                "policy fingerprint does not match its contents")
        return cls(**contents)


@dataclass(frozen=True)
class Rollout:
    """One sampled completion, as the ledger holds it."""

    rollout_id: str
    group_id: str
    reward: float
    tokens: int = 0
    truncated: bool = False
    policy_version: int = 0

    def to_dict(self) -> dict:
        return {"rollout_id": self.rollout_id,
                "group_id": self.group_id,
                "reward": self.reward, "tokens": self.tokens,
                "truncated": self.truncated,
                "policy_version": self.policy_version}


@dataclass(frozen=True)
class RolloutGroup:
    """One prompt group and its baseline, as currently held."""

    group_id: str
    prompt_id: Optional[str]
    policy_version: int
    sealed: bool
    rollouts: tuple
    mean_reward: Optional[float]
    reward_std: Optional[float]
    degenerate: bool
    epochs_trained: int

    def to_dict(self) -> dict:
        return {"group_id": self.group_id,
                "prompt_id": self.prompt_id,
                "policy_version": self.policy_version,
                "sealed": self.sealed,
                "rollouts": [r.to_dict() for r in self.rollouts],
                "mean_reward": self.mean_reward,
                "reward_std": self.reward_std,
                "degenerate": self.degenerate,
                "epochs_trained": self.epochs_trained}


@dataclass
class _Group:
    group_id: str
    prompt_id: Optional[str]
    policy_version: int
    rollouts: dict = field(default_factory=dict)
    sealed: bool = False
    epochs_trained: int = 0

    @property
    def rewards(self) -> list:
        return [r.reward for r in self.rollouts.values()]

    @property
    def mean_reward(self) -> Optional[float]:
        if not self.rollouts:
            return None
        return sum(self.rewards) / len(self.rewards)

    @property
    def reward_std(self) -> Optional[float]:
        if not self.rollouts:
            return None
        mean = self.mean_reward
        variance = sum((r - mean) ** 2 for r in self.rewards) \
            / len(self.rewards)
        return math.sqrt(variance)

    @property
    def tokens(self) -> int:
        return sum(r.tokens for r in self.rollouts.values())

    @property
    def truncated(self) -> int:
        return sum(1 for r in self.rollouts.values()
                   if r.truncated)


@dataclass(frozen=True)
class RolloutFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    group_id: Optional[str] = None
    rollout_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "message": self.message,
                "step_index": self.step_index,
                "group_id": self.group_id,
                "rollout_id": self.rollout_id,
                "tool": self.tool, "severity": self.severity}


@dataclass(frozen=True)
class RolloutDecision:
    """The verdict for one rollout action.

    ``lag`` is how many versions behind the current policy the
    acted-on group was sampled from, ``mean_reward`` and
    ``reward_std`` describe that group once it holds rollouts,
    and ``advantages`` carries the recomputed advantages for a
    sealed group or an applied update.
    """

    allowed: bool
    kind: str
    message: str
    group_id: Optional[str] = None
    rollout_id: Optional[str] = None
    policy_version: Optional[int] = None
    current_policy_version: int = 0
    lag: Optional[int] = None
    mean_reward: Optional[float] = None
    reward_std: Optional[float] = None
    advantages: dict = field(default_factory=dict)
    tokens: int = 0
    updates: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed, "kind": self.kind,
                "message": self.message,
                "group_id": self.group_id,
                "rollout_id": self.rollout_id,
                "policy_version": self.policy_version,
                "current_policy_version":
                    self.current_policy_version,
                "lag": self.lag,
                "mean_reward": self.mean_reward,
                "reward_std": self.reward_std,
                "advantages": dict(self.advantages),
                "tokens": self.tokens, "updates": self.updates}


@dataclass
class RolloutReport:
    verdict: str
    findings: tuple = ()
    actions_checked: int = 0
    groups_begun: int = 0
    groups_sealed: int = 0
    rollouts_recorded: int = 0
    updates_applied: int = 0
    groups_trained: int = 0
    trained_tokens: int = 0
    cumulative_kl: float = 0.0
    current_policy_version: int = 0
    degenerate_groups: tuple = ()
    untrained_groups: tuple = ()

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
                "groups_begun": self.groups_begun,
                "groups_sealed": self.groups_sealed,
                "rollouts_recorded": self.rollouts_recorded,
                "updates_applied": self.updates_applied,
                "groups_trained": self.groups_trained,
                "trained_tokens": self.trained_tokens,
                "cumulative_kl": self.cumulative_kl,
                "current_policy_version":
                    self.current_policy_version,
                "degenerate_groups": list(self.degenerate_groups),
                "untrained_groups": list(self.untrained_groups)}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "actions checked: %d, groups begun: %d, sealed: %d, "
            "rollouts: %d" % (self.actions_checked,
                               self.groups_begun,
                               self.groups_sealed,
                               self.rollouts_recorded),
            "updates applied: %d, groups trained: %d, trained "
            "tokens: %d, cumulative KL: %g, current policy "
            "version: %d" % (self.updates_applied,
                             self.groups_trained,
                             self.trained_tokens,
                             self.cumulative_kl,
                             self.current_policy_version),
        ]
        if self.degenerate_groups:
            lines.append("degenerate groups: %s"
                         % ", ".join(self.degenerate_groups))
        if self.untrained_groups:
            lines.append("sealed but untrained groups: %s"
                         % ", ".join(self.untrained_groups))
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


class RolloutLedger:
    """The live gate for group-relative post-training.

    Every method takes the current step index; the step clock
    only moves forward, so a stale clock cannot make a group
    look freshly sampled. Refusals name the rule and mutate
    nothing, so a refused update trains on no group at all,
    not on the groups that happened to pass.
    """

    def __init__(self, policy: RolloutPolicy,
                 current_policy_version: int = 0):
        if not isinstance(policy, RolloutPolicy):
            raise ValueError("policy must be a RolloutPolicy")
        if not _is_int(current_policy_version) \
                or current_policy_version < 0:
            raise ValueError(
                "current_policy_version must be an integer >= 0")
        self.policy = policy
        self._current = current_policy_version
        self._groups = {}
        self._rollout_group = {}
        self._updates = 0
        self._trained_tokens = 0
        self._cumulative_kl = 0.0
        self._last_step = None

    @property
    def current_policy_version(self) -> int:
        return self._current

    @property
    def updates(self) -> int:
        return self._updates

    @property
    def trained_tokens(self) -> int:
        return self._trained_tokens

    @property
    def cumulative_kl(self) -> float:
        return self._cumulative_kl

    def _degenerate(self, group: _Group) -> bool:
        std = group.reward_std
        return std is not None \
            and std <= self.policy.min_reward_std

    def advantages(self, group_id: str) -> dict:
        """Recomputed advantages for a sealed group.

        The order is the contract: centre on the group mean,
        divide by the population standard deviation when the
        mode says so, clip last. A degenerate group has zero
        advantages, never advantages manufactured by dividing
        rounding noise by a floored standard deviation.
        """
        group = self._groups.get(group_id)
        if group is None:
            raise ValueError("unknown group %r" % (group_id,))
        if not group.sealed:
            raise ValueError(
                "group %r is not sealed" % (group_id,))
        return self._advantages_of(group)

    def _advantages_of(self, group: _Group) -> dict:
        if self._degenerate(group):
            return {rid: 0.0 for rid in group.rollouts}
        mean = group.mean_reward
        scale = 1.0
        if self.policy.advantage_mode == "mean_std":
            scale = max(group.reward_std, self.policy.std_floor)
        out = {}
        for rid, rollout in group.rollouts.items():
            value = (rollout.reward - mean) / scale
            if self.policy.advantage_clip is not None:
                clip = self.policy.advantage_clip
                value = max(-clip, min(clip, value))
            out[rid] = value
        return out

    def get(self, group_id: str) -> Optional[RolloutGroup]:
        group = self._groups.get(group_id)
        if group is None:
            return None
        return RolloutGroup(
            group.group_id, group.prompt_id,
            group.policy_version, group.sealed,
            tuple(group.rollouts.values()), group.mean_reward,
            group.reward_std, self._degenerate(group),
            group.epochs_trained)

    def snapshot(self) -> dict:
        return {
            "current_policy_version": self._current,
            "updates": self._updates,
            "trained_tokens": self._trained_tokens,
            "cumulative_kl": self._cumulative_kl,
            "groups": [self.get(gid).to_dict()
                       for gid in sorted(self._groups)],
        }

    def _decision(self, allowed, kind, message, group=None,
                  group_id=None, rollout_id=None, tokens=0,
                  advantages=None):
        if group is not None:
            group_id = group.group_id
        return RolloutDecision(
            allowed, kind, message, group_id=group_id,
            rollout_id=rollout_id,
            policy_version=group.policy_version
            if group is not None else None,
            current_policy_version=self._current,
            lag=self._current - group.policy_version
            if group is not None else None,
            mean_reward=group.mean_reward
            if group is not None else None,
            reward_std=group.reward_std
            if group is not None else None,
            advantages=dict(advantages or {}),
            tokens=tokens, updates=self._updates)

    def _clock(self, step, group_id=None, rollout_id=None):
        if not _is_int(step) or step < 0:
            return self._decision(
                False, "invalid_request",
                "step must be an integer >= 0",
                group_id=group_id, rollout_id=rollout_id)
        if self._last_step is not None and step < self._last_step:
            return self._decision(
                False, "step_regression",
                "step %d goes backwards from step %d; the "
                "clock only moves forward"
                % (step, self._last_step),
                group_id=group_id, rollout_id=rollout_id)
        self._last_step = step
        return None

    def advance_policy(self, version, step) -> RolloutDecision:
        refused = self._clock(step)
        if refused is not None:
            return refused
        if not _is_int(version) or version < 0:
            return self._decision(
                False, "invalid_request",
                "policy version must be an integer >= 0")
        if version < self._current:
            return self._decision(
                False, "policy_version_regression",
                "policy version %d goes backwards from %d; a "
                "version number is never reused"
                % (version, self._current))
        if version == self._current:
            return self._decision(
                True, "policy_version_unchanged",
                "policy is already at version %d" % version)
        self._current = version
        return self._decision(
            True, "policy_advanced",
            "current policy version is now %d" % version)

    def begin_group(self, group_id, step, policy_version=None,
                    prompt_id=None) -> RolloutDecision:
        refused = self._clock(step, group_id=group_id)
        if refused is not None:
            return refused
        if not _is_name(group_id):
            return self._decision(
                False, "invalid_request",
                "group_id must be a non-empty string")
        if policy_version is None:
            policy_version = self._current
        if not _is_int(policy_version) or policy_version < 0:
            return self._decision(
                False, "invalid_request",
                "policy_version must be an integer >= 0",
                group_id=group_id)
        if prompt_id is not None and not _is_name(prompt_id):
            return self._decision(
                False, "invalid_request",
                "prompt_id must be a non-empty string or None",
                group_id=group_id)
        existing = self._groups.get(group_id)
        if existing is not None:
            if existing.policy_version == policy_version \
                    and existing.prompt_id == prompt_id:
                return self._decision(
                    True, "already_begun",
                    "group %s was already begun under policy "
                    "version %d" % (group_id, policy_version),
                    group=existing)
            return self._decision(
                False, "group_conflict",
                "group %s already exists under policy version "
                "%d for prompt %r; the same id cannot name a "
                "second group" % (group_id,
                                  existing.policy_version,
                                  existing.prompt_id),
                group=existing)
        if policy_version > self._current:
            return self._decision(
                False, "future_policy_group",
                "group %s claims policy version %d but the "
                "current version is %d; rollouts cannot come "
                "from a policy that does not exist yet"
                % (group_id, policy_version, self._current),
                group_id=group_id)
        group = _Group(group_id, prompt_id, policy_version)
        self._groups[group_id] = group
        return self._decision(
            True, "group_begun",
            "group %s begun under policy version %d"
            % (group_id, policy_version), group=group)

    def record_rollout(self, group_id, rollout_id, step,
                       reward, tokens=0, truncated=False,
                       policy_version=None) -> RolloutDecision:
        refused = self._clock(step, group_id=group_id,
                              rollout_id=rollout_id)
        if refused is not None:
            return refused
        if not _is_name(group_id) or not _is_name(rollout_id):
            return self._decision(
                False, "invalid_request",
                "group_id and rollout_id must be non-empty "
                "strings", group_id=group_id,
                rollout_id=rollout_id)
        group = self._groups.get(group_id)
        if group is None:
            return self._decision(
                False, "unknown_group",
                "rollout %s names group %s, which was never "
                "begun" % (rollout_id, group_id),
                group_id=group_id, rollout_id=rollout_id)
        if group.sealed:
            return self._decision(
                False, "rollout_after_seal",
                "group %s is sealed; its baseline is frozen "
                "and rollout %s cannot join it"
                % (group_id, rollout_id),
                group=group, rollout_id=rollout_id)
        if rollout_id in self._rollout_group:
            return self._decision(
                False, "duplicate_rollout",
                "rollout %s was already recorded in group %s; "
                "counting it again would move the baseline"
                % (rollout_id, self._rollout_group[rollout_id]),
                group=group, rollout_id=rollout_id)
        if policy_version is not None \
                and policy_version != group.policy_version:
            return self._decision(
                False, "mixed_policy_group",
                "rollout %s was sampled from policy version "
                "%r but group %s is version %d; one baseline "
                "cannot span two behaviour policies"
                % (rollout_id, policy_version, group_id,
                   group.policy_version),
                group=group, rollout_id=rollout_id)
        if not _is_number(reward):
            return self._decision(
                False, "invalid_request",
                "reward must be a finite number",
                group=group, rollout_id=rollout_id)
        if self.policy.reward_min is not None \
                and reward < self.policy.reward_min:
            return self._decision(
                False, "reward_out_of_bounds",
                "rollout %s reward %g is below the declared "
                "floor %g; the grader or the record is wrong"
                % (rollout_id, reward, self.policy.reward_min),
                group=group, rollout_id=rollout_id)
        if self.policy.reward_max is not None \
                and reward > self.policy.reward_max:
            return self._decision(
                False, "reward_out_of_bounds",
                "rollout %s reward %g is above the declared "
                "ceiling %g; the grader or the record is wrong"
                % (rollout_id, reward, self.policy.reward_max),
                group=group, rollout_id=rollout_id)
        if not _is_int(tokens) or tokens < 0:
            return self._decision(
                False, "invalid_request",
                "tokens must be an integer >= 0",
                group=group, rollout_id=rollout_id)
        if not isinstance(truncated, bool):
            return self._decision(
                False, "invalid_request",
                "truncated must be a bool",
                group=group, rollout_id=rollout_id)
        if self.policy.max_completion_tokens is not None \
                and tokens > self.policy.max_completion_tokens:
            return self._decision(
                False, "completion_too_long",
                "rollout %s is %d tokens, past the completion "
                "cap of %d" % (rollout_id, tokens,
                               self.policy.max_completion_tokens),
                group=group, rollout_id=rollout_id,
                tokens=tokens)
        if len(group.rollouts) >= self.policy.group_size:
            return self._decision(
                False, "group_size_exceeded",
                "group %s already holds %d rollouts, the "
                "declared group size; rollout %s would change "
                "the baseline shape"
                % (group_id, self.policy.group_size,
                   rollout_id),
                group=group, rollout_id=rollout_id)
        group.rollouts[rollout_id] = Rollout(
            rollout_id, group_id, float(reward), tokens,
            truncated, group.policy_version)
        self._rollout_group[rollout_id] = group_id
        return self._decision(
            True, "rollout_recorded",
            "rollout %s recorded in group %s (%d of %d)"
            % (rollout_id, group_id, len(group.rollouts),
               self.policy.group_size),
            group=group, rollout_id=rollout_id, tokens=tokens)

    def seal_group(self, group_id, step) -> RolloutDecision:
        refused = self._clock(step, group_id=group_id)
        if refused is not None:
            return refused
        group = self._groups.get(group_id) \
            if _is_name(group_id) else None
        if group is None:
            return self._decision(
                False, "unknown_group",
                "group %r was never begun" % (group_id,),
                group_id=group_id)
        if group.sealed:
            return self._decision(
                True, "already_sealed",
                "group %s was already sealed" % group_id,
                group=group,
                advantages=self._advantages_of(group))
        if len(group.rollouts) != self.policy.group_size:
            return self._decision(
                False, "incomplete_group",
                "group %s holds %d of %d rollouts; a partial "
                "group has no declared baseline"
                % (group_id, len(group.rollouts),
                   self.policy.group_size), group=group)
        group.sealed = True
        note = " and is degenerate (reward std %g); it carries "\
            "no signal" % group.reward_std \
            if self._degenerate(group) else ""
        return self._decision(
            True, "group_sealed",
            "group %s sealed at mean reward %g, reward std "
            "%g%s" % (group_id, group.mean_reward,
                      group.reward_std, note),
            group=group, advantages=self._advantages_of(group),
            tokens=group.tokens)

    def apply_update(self, step, group_ids, kl=None,
                     claimed_advantages=None,
                     new_policy_version=None) -> RolloutDecision:
        refused = self._clock(step)
        if refused is not None:
            return refused
        if isinstance(group_ids, str) \
                or not isinstance(group_ids, Iterable):
            return self._decision(
                False, "invalid_request",
                "group_ids must be a list of group ids")
        group_ids = list(group_ids)
        if not group_ids:
            return self._decision(
                False, "empty_update",
                "an update over no groups trains on nothing "
                "and still moves the version")
        if any(not _is_name(gid) for gid in group_ids):
            return self._decision(
                False, "invalid_request",
                "group_ids must be non-empty strings")
        if len(set(group_ids)) != len(group_ids):
            return self._decision(
                False, "duplicate_group_in_update",
                "the update lists a group twice; its rollouts "
                "would be counted twice in one step")
        groups = []
        for gid in group_ids:
            group = self._groups.get(gid)
            if group is None:
                return self._decision(
                    False, "unknown_group",
                    "the update names group %s, which was "
                    "never begun" % gid, group_id=gid)
            groups.append(group)
        for group in groups:
            if not group.sealed:
                return self._decision(
                    False, "group_not_sealed",
                    "group %s is not sealed; its baseline is "
                    "not frozen" % group.group_id, group=group)
            if group.epochs_trained \
                    >= self.policy.max_epochs_per_group:
                return self._decision(
                    False, "group_replayed",
                    "group %s was already trained for %d "
                    "epoch(s), the declared maximum; replaying "
                    "it counts the same rollouts again"
                    % (group.group_id, group.epochs_trained),
                    group=group)
            lag = self._current - group.policy_version
            if self.policy.max_policy_lag is not None \
                    and lag > self.policy.max_policy_lag:
                return self._decision(
                    False, "stale_policy_group",
                    "group %s was sampled from policy version "
                    "%d, %d version(s) behind current %d, past "
                    "the lag bound of %d"
                    % (group.group_id, group.policy_version,
                       lag, self._current,
                       self.policy.max_policy_lag), group=group)
            if self._degenerate(group) \
                    and not self.policy.allow_zero_variance:
                return self._decision(
                    False, "zero_variance_group_trained",
                    "group %s has reward std %g; every "
                    "advantage is zero and training on it "
                    "spends an update on no signal"
                    % (group.group_id, group.reward_std),
                    group=group)
        total_rollouts = sum(len(g.rollouts) for g in groups)
        truncated = sum(g.truncated for g in groups)
        share = truncated / total_rollouts if total_rollouts \
            else 0.0
        if share > self.policy.max_truncated_share:
            return self._decision(
                False, "truncated_share_exceeded",
                "%d of %d rollouts in this update are "
                "truncated, a share of %.3f past the declared "
                "%.3f; truncated completions were scored as "
                "if they had finished"
                % (truncated, total_rollouts, share,
                   self.policy.max_truncated_share))
        tokens = sum(g.tokens for g in groups)
        if self.policy.max_rollout_tokens_per_update is not None \
                and tokens > \
                self.policy.max_rollout_tokens_per_update:
            return self._decision(
                False, "rollout_token_budget_exceeded",
                "this update trains on %d rollout tokens, "
                "past the per-update cap of %d"
                % (tokens,
                   self.policy.max_rollout_tokens_per_update),
                tokens=tokens)
        if kl is not None and (not _is_number(kl) or kl < 0):
            return self._decision(
                False, "invalid_request",
                "kl must be a number >= 0")
        if self.policy.max_kl_per_update is not None:
            if kl is None:
                return self._decision(
                    False, "kl_not_reported",
                    "the policy caps KL per update at %g but "
                    "this update reports no KL; drift that is "
                    "not measured is not bounded"
                    % self.policy.max_kl_per_update)
            if kl > self.policy.max_kl_per_update:
                return self._decision(
                    False, "kl_cap_exceeded",
                    "this update reports KL %g, past the cap "
                    "of %g; one step moved the policy further "
                    "than declared"
                    % (kl, self.policy.max_kl_per_update))
        expected = {}
        for group in groups:
            expected.update(self._advantages_of(group))
        if claimed_advantages is not None:
            if not isinstance(claimed_advantages, dict):
                return self._decision(
                    False, "invalid_request",
                    "claimed_advantages must be a dict of "
                    "rollout id to advantage")
            unknown = sorted(set(claimed_advantages)
                             - set(expected))
            if unknown:
                return self._decision(
                    False, "unknown_rollout_advantage",
                    "claimed advantages name rollout(s) %s, "
                    "which are not in this update"
                    % ", ".join(unknown))
            missing = sorted(set(expected)
                             - set(claimed_advantages))
            if missing:
                return self._decision(
                    False, "advantage_claim_incomplete",
                    "claimed advantages omit rollout(s) %s; a "
                    "partial claim cannot be checked against "
                    "the baseline" % ", ".join(missing))
            for rid in sorted(expected):
                claimed = claimed_advantages[rid]
                if not _is_number(claimed):
                    return self._decision(
                        False, "invalid_request",
                        "claimed advantage for %s must be a "
                        "finite number" % rid, rollout_id=rid)
                if abs(claimed - expected[rid]) \
                        > self.policy.advantage_tolerance:
                    return self._decision(
                        False, "advantage_mismatch",
                        "rollout %s claimed advantage %g but "
                        "the declared order (centre, %sclip "
                        "last) gives %g"
                        % (rid, claimed,
                           "normalise, "
                           if self.policy.advantage_mode
                           == "mean_std" else "",
                           expected[rid]),
                        group=self._groups[
                            self._rollout_group[rid]],
                        rollout_id=rid, advantages=expected)
        if new_policy_version is not None:
            if not _is_int(new_policy_version) \
                    or new_policy_version < 0:
                return self._decision(
                    False, "invalid_request",
                    "new_policy_version must be an integer >= 0")
            if new_policy_version <= self._current:
                return self._decision(
                    False, "policy_version_regression",
                    "the update claims to produce policy "
                    "version %d but the current version is %d; "
                    "a version number is never reused"
                    % (new_policy_version, self._current))
        for group in groups:
            group.epochs_trained += 1
        self._updates += 1
        self._trained_tokens += tokens
        if kl is not None:
            self._cumulative_kl += float(kl)
        if new_policy_version is not None:
            self._current = new_policy_version
        return self._decision(
            True, "update_applied",
            "update %d trained on %d group(s), %d rollout "
            "token(s)%s" % (
                self._updates, len(groups), tokens,
                ", KL %g" % kl if kl is not None else ""),
            tokens=tokens, advantages=expected)


def _action_of(tool, args):
    if tool in _TOOL_ACTIONS:
        return _TOOL_ACTIONS[tool]
    action = args.get("action")
    if action in ACTIONS:
        return action
    return None


def check_rollouts(source, policy: RolloutPolicy,
                   current_policy_version: int = 0,
                   include_statuses: Optional[Iterable] = None
                   ) -> RolloutReport:
    """Grade a recorded post-training run against a policy.

    ``source`` is a run, a trace dict, or a record list. A
    record is graded when its tool names a rollout action or
    ``args`` carries a matching ``action``; arguments may be
    nested under ``args["rollout"]`` or flat. Records count
    when their status is accepted or repaired, or when they
    carry no status. A recorded action the ledger refuses is a
    finding, because the trace claims it stood.
    """
    statuses = tuple(include_statuses) \
        if include_statuses is not None else DEFAULT_STATUSES
    ledger = RolloutLedger(
        policy, current_policy_version=current_policy_version)
    findings = []
    actions = begun = sealed = recorded = 0
    info_kinds = ("already_begun", "already_sealed",
                  "policy_version_unchanged")

    def finding(kind, message, step, group_id, rollout_id,
                tool, severity="error"):
        findings.append(RolloutFinding(
            kind, "step %d: %s" % (step, message),
            step_index=step,
            group_id=group_id if _is_name(group_id) else None,
            rollout_id=rollout_id if _is_name(rollout_id)
            else None, tool=tool, severity=severity))

    for position, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _field(record, "args") or {}
        if not isinstance(args, dict):
            args = {"value": args}
        nested = args.get("rollout")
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
        step = index if _is_int(index) else position
        actions += 1
        group_id = args.get("group_id", args.get("id"))
        rollout_id = args.get("rollout_id")

        def invalid(reason):
            finding("invalid_rollout_record",
                    "%s record is unusable: %s" % (action, reason),
                    step, group_id, rollout_id, tool)

        if action == "begin_group":
            if not _is_name(group_id):
                invalid("begin_group needs a group_id")
                continue
            decision = ledger.begin_group(
                group_id, step,
                policy_version=args.get("policy_version"),
                prompt_id=args.get("prompt_id"))
        elif action == "record":
            reward = args.get("reward")
            tokens = args.get("tokens",
                              args.get("completion_tokens", 0))
            truncated = args.get("truncated", False)
            if not _is_name(group_id) \
                    or not _is_name(rollout_id) \
                    or not _is_number(reward) \
                    or not _is_int(tokens) \
                    or not isinstance(truncated, bool):
                invalid("record needs a group_id, a rollout_id, "
                        "and a numeric reward")
                continue
            decision = ledger.record_rollout(
                group_id, rollout_id, step, reward,
                tokens=tokens, truncated=truncated,
                policy_version=args.get("policy_version"))
        elif action == "seal":
            if not _is_name(group_id):
                invalid("seal needs a group_id")
                continue
            decision = ledger.seal_group(group_id, step)
        elif action == "apply_update":
            group_ids = args.get("group_ids")
            if group_ids is None and _is_name(group_id):
                group_ids = [group_id]
            if not isinstance(group_ids, list):
                invalid("apply_update needs group_ids")
                continue
            decision = ledger.apply_update(
                step, group_ids, kl=args.get("kl"),
                claimed_advantages=args.get(
                    "claimed_advantages",
                    args.get("advantages")),
                new_policy_version=args.get(
                    "new_policy_version"))
        else:  # advance_policy
            version = args.get("policy_version",
                               args.get("version"))
            if not _is_int(version):
                invalid("advance_policy needs an integer "
                        "policy_version")
                continue
            decision = ledger.advance_policy(version, step)

        if decision.allowed:
            if decision.kind == "group_begun":
                begun += 1
            elif decision.kind == "group_sealed":
                sealed += 1
            elif decision.kind == "rollout_recorded":
                recorded += 1
            if decision.kind in info_kinds:
                finding(decision.kind, decision.message, step,
                        decision.group_id or group_id,
                        rollout_id, tool, severity="info")
            continue
        kind = decision.kind
        if kind == "invalid_request":
            kind = "invalid_rollout_record"
        finding(kind, decision.message, step,
                decision.group_id or group_id,
                decision.rollout_id or rollout_id, tool)

    groups = [ledger.get(gid) for gid in sorted(ledger._groups)]
    verdict = "violated" if any(
        f.severity == "error" for f in findings) else "ok"
    return RolloutReport(
        verdict, tuple(findings), actions, begun, sealed,
        recorded, ledger.updates,
        sum(1 for g in groups if g.epochs_trained > 0),
        ledger.trained_tokens, ledger.cumulative_kl,
        ledger.current_policy_version,
        tuple(g.group_id for g in groups
              if g.sealed and g.degenerate),
        tuple(g.group_id for g in groups
              if g.sealed and g.epochs_trained == 0))


def rollout_contract(policy: RolloutPolicy,
                     current_policy_version: int = 0,
                     name: str = "rollout-training"
                     ) -> TrajectoryContract:
    """Trajectory contract form, for the runner.

    Grades every recorded rollout action so far: no stale
    group trained, no update past its KL cap, no group counted
    twice, no claimed advantage the declared order does not
    produce. When the trainer can be gated before the update
    runs, gate with ``RolloutLedger`` instead, since the
    trajectory form can only grade an update that already ran.
    """
    def predicate(records):
        report = check_rollouts(
            records, policy,
            current_policy_version=current_policy_version)
        if report.ok:
            return True
        return report.errors[0].message

    return TrajectoryContract(
        name=name, predicate=predicate,
        message="a rollout action broke the training rules")


def seeded_rollout_cases() -> list:
    """Labelled synthetic cases: planted breaks, clean misses."""
    policy = RolloutPolicy(
        group_size=4, max_policy_lag=1,
        max_kl_per_update=0.02, advantage_clip=1.5,
        reward_min=0.0, reward_max=1.0,
        max_completion_tokens=512,
        max_rollout_tokens_per_update=1500,
        max_truncated_share=0.25)

    def rec(index, tool, **args):
        return {"index": index, "tool": tool, "args": args,
                "status": "accepted"}

    def group(start, gid, rewards, version=None, tokens=100,
              truncated=()):
        records = [rec(start, "begin_rollout_group",
                       group_id=gid, policy_version=version)]
        for offset, reward in enumerate(rewards):
            records.append(rec(
                start + 1 + offset, "record_rollout",
                group_id=gid,
                rollout_id="%s-r%d" % (gid, offset),
                reward=reward, tokens=tokens,
                truncated=offset in truncated))
        records.append(rec(start + 1 + len(rewards),
                           "seal_rollout_group", group_id=gid))
        return records

    def case(name, planted, records, case_policy=None):
        return {"name": name, "planted": planted,
                "records": records,
                "policy": policy if case_policy is None
                else case_policy}

    cases = [
        case("stale-group-trained", True,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "advance_policy_version",
                    policy_version=2),
                rec(7, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("kl-cap-exceeded", True,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.05)]),
        case("kl-not-reported", True,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"])]),
        case("duplicate-rollout", True, [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1),
            rec(2, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1)]),
        case("group-replayed", True,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01),
                rec(7, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("incomplete-group-sealed", True, [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1),
            rec(2, "seal_rollout_group", group_id="g1")]),
        case("unsealed-group-trained", True, [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1),
            rec(2, "apply_policy_update", group_ids=["g1"],
                kl=0.01)]),
        case("advantage-clipped-before-normalising", True,
             group(0, "g1", [0, 0, 0, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01,
                    claimed_advantages={
                        "g1-r0": -0.5773503,
                        "g1-r1": -0.5773503,
                        "g1-r2": -0.5773503,
                        "g1-r3": 1.7320508})]),
        case("zero-variance-trained", True,
             group(0, "g1", [0.5, 0.5, 0.5, 0.5])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("reward-out-of-bounds", True, [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1.4)]),
        case("truncated-share", True,
             group(0, "g1", [0, 0, 1, 1], truncated=(0, 1))
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("mixed-policy-group", True, [
            rec(0, "begin_rollout_group", group_id="g1",
                policy_version=0),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1, policy_version=0),
            rec(2, "record_rollout", group_id="g1",
                rollout_id="r2", reward=0, policy_version=1)]),
        case("completion-too-long", True, [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1, tokens=900)]),
        case("rollout-token-budget", True,
             group(0, "g1", [0, 0, 1, 1], tokens=400)
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("duplicate-group-in-update", True,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1", "g1"], kl=0.01)]),
        case("policy-version-regression", True, [
            rec(0, "advance_policy_version", policy_version=2),
            rec(1, "advance_policy_version", policy_version=1)]),
        case("future-policy-group", True, [
            rec(0, "begin_rollout_group", group_id="g1",
                policy_version=5)]),
        case("group-size-exceeded", True,
             group(0, "g1", [0, 0, 1, 1])[:-1]
             + [rec(5, "record_rollout", group_id="g1",
                    rollout_id="extra", reward=1)]),
        case("fresh-group-trained", False,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01,
                    claimed_advantages={
                        "g1-r0": -1.0, "g1-r1": -1.0,
                        "g1-r2": 1.0, "g1-r3": 1.0},
                    new_policy_version=1)]),
        case("lag-at-bound", False,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "advance_policy_version",
                    policy_version=1),
                rec(7, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("kl-at-cap", False,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.02)]),
        case("zero-variance-skipped", False,
             group(0, "flat", [0.5, 0.5, 0.5, 0.5])
             + group(6, "g1", [0, 0, 1, 1])
             + [rec(12, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("truncated-at-share", False,
             group(0, "g1", [0, 0, 1, 1], truncated=(0,))
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("advantage-clipped-exactly", False,
             group(0, "g1", [0, 0, 0, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01,
                    claimed_advantages={
                        "g1-r0": -0.5773503,
                        "g1-r1": -0.5773503,
                        "g1-r2": -0.5773503,
                        "g1-r3": 1.5})]),
        case("rewards-at-bounds", False,
             group(0, "g1", [0, 1, 0, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
        case("second-epoch-declared", False,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01),
                rec(7, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)],
             case_policy=RolloutPolicy(
                 group_size=4, max_kl_per_update=0.02,
                 max_epochs_per_group=2)),
        case("mean-centered-advantages", False,
             group(0, "g1", [0, 0, 1, 1])
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01,
                    claimed_advantages={
                        "g1-r0": -0.5, "g1-r1": -0.5,
                        "g1-r2": 0.5, "g1-r3": 0.5})],
             case_policy=RolloutPolicy(
                 group_size=4, max_kl_per_update=0.02,
                 advantage_mode="mean_centered")),
        case("tokens-at-budget", False,
             group(0, "g1", [0, 0, 1, 1], tokens=375)
             + [rec(6, "apply_policy_update",
                    group_ids=["g1"], kl=0.01)]),
    ]
    return cases


def evaluate_rollouts(cases: Optional[list] = None) -> dict:
    cases = seeded_rollout_cases() if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_rollouts(entry["records"],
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
