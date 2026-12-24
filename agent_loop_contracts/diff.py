"""Trajectory diffing: compare two agent runs step by step.

Final-answer comparison hides where behaviour changed. A trajectory diff
reports the first step where two runs diverge, which tools were added or
removed, how the final state differs, and what the change cost.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from .runtime import RunResult


def _records_of(trajectory: Any) -> list:
    if isinstance(trajectory, RunResult):
        return [r.to_dict() for r in trajectory.records]
    if isinstance(trajectory, dict):
        if "records" in trajectory:
            return list(trajectory["records"])
        return [trajectory]
    if isinstance(trajectory, (list, tuple)):
        out = []
        for item in trajectory:
            if hasattr(item, "to_dict"):
                out.append(item.to_dict())
            elif isinstance(item, dict):
                out.append(item)
            else:
                raise TypeError("trajectory items must be records or dicts")
        return out
    raise TypeError("unsupported trajectory type: %s" % type(trajectory).__name__)


def _lcs_length(a: list, b: list) -> int:
    if not a or not b:
        return 0
    previous = [0] * (len(b) + 1)
    for item_a in a:
        current = [0]
        for j, item_b in enumerate(b, start=1):
            if item_a == item_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


@dataclass
class TrajectoryDiff:
    first_divergence: Optional[int]
    tools_a: list = field(default_factory=list)
    tools_b: list = field(default_factory=list)
    added_tools: dict = field(default_factory=dict)
    removed_tools: dict = field(default_factory=dict)
    changed_steps: list = field(default_factory=list)
    final_state_diff: dict = field(default_factory=dict)
    token_delta: int = 0
    cost_delta_usd: float = 0.0
    step_delta: int = 0
    violations_only_a: list = field(default_factory=list)
    violations_only_b: list = field(default_factory=list)
    similarity: float = 1.0

    @property
    def identical(self) -> bool:
        return self.first_divergence is None and not self.final_state_diff

    def to_dict(self) -> dict:
        return {
            "first_divergence": self.first_divergence,
            "tools_a": list(self.tools_a),
            "tools_b": list(self.tools_b),
            "added_tools": dict(self.added_tools),
            "removed_tools": dict(self.removed_tools),
            "changed_steps": list(self.changed_steps),
            "final_state_diff": dict(self.final_state_diff),
            "token_delta": self.token_delta,
            "cost_delta_usd": round(self.cost_delta_usd, 6),
            "step_delta": self.step_delta,
            "violations_only_a": list(self.violations_only_a),
            "violations_only_b": list(self.violations_only_b),
            "similarity": round(self.similarity, 6),
            "identical": self.identical,
        }

    def summary(self) -> str:
        if self.identical:
            return "trajectories are identical (%d steps)" % len(self.tools_a)
        lines = [
            "first divergence at step: %s" % self.first_divergence,
            "tools a: %s" % (", ".join(self.tools_a) or "(none)"),
            "tools b: %s" % (", ".join(self.tools_b) or "(none)"),
            "added tools: %s" % (self.added_tools or "none"),
            "removed tools: %s" % (self.removed_tools or "none"),
            "step delta: %+d, token delta: %+d, cost delta: %+.6f USD"
            % (self.step_delta, self.token_delta, self.cost_delta_usd),
            "tool sequence similarity: %.3f" % self.similarity,
        ]
        if self.final_state_diff:
            lines.append("final state diff: %s" % self.final_state_diff)
        if self.violations_only_a:
            lines.append("violations only in a: %s" % ", ".join(self.violations_only_a))
        if self.violations_only_b:
            lines.append("violations only in b: %s" % ", ".join(self.violations_only_b))
        return "\n".join(lines)


def diff_trajectories(a: Any, b: Any) -> TrajectoryDiff:
    """Diff run ``b`` against run ``a``. Deltas are b minus a."""
    records_a = _records_of(a)
    records_b = _records_of(b)
    tools_a = [r.get("tool", "step") for r in records_a]
    tools_b = [r.get("tool", "step") for r in records_b]

    first_divergence = None
    changed_steps = []
    for index in range(max(len(records_a), len(records_b))):
        if index >= len(records_a) or index >= len(records_b):
            if first_divergence is None:
                first_divergence = index
            changed_steps.append(
                {"index": index, "change": "added" if index < len(records_b) else "removed"}
            )
            continue
        ra, rb = records_a[index], records_b[index]
        fields = []
        for name in ("tool", "args", "state_after", "status"):
            if ra.get(name) != rb.get(name):
                fields.append(name)
        if fields:
            if first_divergence is None:
                first_divergence = index
            changed_steps.append({"index": index, "fields": fields})

    counter_a, counter_b = Counter(tools_a), Counter(tools_b)
    added = {t: counter_b[t] - counter_a[t] for t in counter_b if counter_b[t] > counter_a[t]}
    removed = {t: counter_a[t] - counter_b[t] for t in counter_a if counter_a[t] > counter_b[t]}

    final_a = records_a[-1].get("state_after") or {} if records_a else {}
    final_b = records_b[-1].get("state_after") or {} if records_b else {}
    # For a rolled back run the last record may be the violated step; the
    # caller can diff traces, whose final_state is authoritative.
    if isinstance(a, dict) and "final_state" in a:
        final_a = a["final_state"] or {}
    if isinstance(b, dict) and "final_state" in b:
        final_b = b["final_state"] or {}
    if isinstance(a, RunResult):
        final_a = a.final_state
    if isinstance(b, RunResult):
        final_b = b.final_state

    final_diff = {}
    for key in sorted(set(final_a) | set(final_b)):
        if final_a.get(key) != final_b.get(key):
            final_diff[key] = {"a": final_a.get(key), "b": final_b.get(key)}

    def violation_names(records):
        names = set()
        for record in records:
            for violation in record.get("violations", []):
                if isinstance(violation, dict):
                    names.add(violation.get("contract", ""))
                else:
                    names.add(getattr(violation, "contract", ""))
        return names

    names_a, names_b = violation_names(records_a), violation_names(records_b)
    longest = max(len(tools_a), len(tools_b))
    similarity = (_lcs_length(tools_a, tools_b) / longest) if longest else 1.0

    return TrajectoryDiff(
        first_divergence=first_divergence,
        tools_a=tools_a,
        tools_b=tools_b,
        added_tools=added,
        removed_tools=removed,
        changed_steps=changed_steps,
        final_state_diff=final_diff,
        token_delta=sum(r.get("tokens", 0) or 0 for r in records_b)
        - sum(r.get("tokens", 0) or 0 for r in records_a),
        cost_delta_usd=sum(r.get("cost_usd", 0.0) or 0.0 for r in records_b)
        - sum(r.get("cost_usd", 0.0) or 0.0 for r in records_a),
        step_delta=len(records_b) - len(records_a),
        violations_only_a=sorted(names_a - names_b),
        violations_only_b=sorted(names_b - names_a),
        similarity=similarity,
    )
