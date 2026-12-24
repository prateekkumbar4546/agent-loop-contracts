"""Loop budget governor.

The governor decides, before a step is accepted, whether its spend fits
the remaining budget. Decisions are ``allow``, ``warn`` (allowed, but a
limit is nearly reached), or ``deny`` (the step must not be charged).
Denying before charging is the point: a cost dashboard reports damage,
a governor prevents it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass(frozen=True)
class BudgetLimits:
    max_steps: Optional[int] = None
    max_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_wall_seconds: Optional[float] = None
    per_tool_caps: dict = field(default_factory=dict)
    warn_at: float = 0.8

    def __post_init__(self) -> None:
        for name in ("max_steps", "max_tokens", "max_cost_usd", "max_wall_seconds"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError("%s must be >= 0" % name)
        if not 0 < self.warn_at <= 1:
            raise ValueError("warn_at must be in (0, 1]")
        for tool, cap in self.per_tool_caps.items():
            if cap < 0:
                raise ValueError("cap for tool %r must be >= 0" % tool)


@dataclass(frozen=True)
class BudgetDecision:
    level: str  # "allow", "warn", or "deny"
    reason: str = ""
    remaining: dict = field(default_factory=dict)

    @property
    def allowed(self) -> bool:
        return self.level != "deny"

    def to_dict(self) -> dict:
        return {"level": self.level, "reason": self.reason, "remaining": dict(self.remaining)}


class BudgetGovernor:
    """Tracks spend and approves or denies each prospective step."""

    def __init__(
        self,
        limits: Optional[BudgetLimits] = None,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limits = limits or BudgetLimits()
        self._time_fn = time_fn
        self._started = time_fn()
        self.steps = 0
        self.tokens = 0
        self.cost_usd = 0.0
        self.tool_calls: dict = {}
        self.denied = 0
        self.warned = 0

    # -- introspection ----------------------------------------------------

    def elapsed(self) -> float:
        return max(0.0, self._time_fn() - self._started)

    def usage(self) -> dict:
        return {
            "steps": self.steps,
            "tokens": self.tokens,
            "cost_usd": round(self.cost_usd, 6),
            "wall_seconds": round(self.elapsed(), 6),
            "tool_calls": dict(self.tool_calls),
            "denied": self.denied,
            "warned": self.warned,
        }

    def remaining(self) -> dict:
        limits = self.limits
        out = {}
        if limits.max_steps is not None:
            out["steps"] = limits.max_steps - self.steps
        if limits.max_tokens is not None:
            out["tokens"] = limits.max_tokens - self.tokens
        if limits.max_cost_usd is not None:
            out["cost_usd"] = round(limits.max_cost_usd - self.cost_usd, 6)
        if limits.max_wall_seconds is not None:
            out["wall_seconds"] = round(limits.max_wall_seconds - self.elapsed(), 6)
        return out

    def utilization(self) -> dict:
        """Fraction of each configured limit already used, 0 to 1 or more."""
        limits = self.limits
        out = {}
        if limits.max_steps:
            out["steps"] = self.steps / limits.max_steps
        if limits.max_tokens:
            out["tokens"] = self.tokens / limits.max_tokens
        if limits.max_cost_usd:
            out["cost_usd"] = self.cost_usd / limits.max_cost_usd
        if limits.max_wall_seconds:
            out["wall_seconds"] = self.elapsed() / limits.max_wall_seconds
        return out

    # -- decisions --------------------------------------------------------

    def check(self, tokens: int = 0, cost_usd: float = 0.0, tool: Optional[str] = None) -> BudgetDecision:
        """Decide whether a prospective step fits, without charging it."""
        if tokens < 0 or cost_usd < 0:
            raise ValueError("tokens and cost_usd must be >= 0")
        limits = self.limits
        reasons = []

        if limits.max_steps is not None and self.steps + 1 > limits.max_steps:
            reasons.append(
                "step budget exhausted: %d of %d used" % (self.steps, limits.max_steps)
            )
        if limits.max_tokens is not None and self.tokens + tokens > limits.max_tokens:
            reasons.append(
                "token budget exceeded: %d + %d > %d"
                % (self.tokens, tokens, limits.max_tokens)
            )
        if limits.max_cost_usd is not None and self.cost_usd + cost_usd > limits.max_cost_usd:
            reasons.append(
                "cost budget exceeded: %.6f + %.6f > %.6f"
                % (self.cost_usd, cost_usd, limits.max_cost_usd)
            )
        if limits.max_wall_seconds is not None and self.elapsed() > limits.max_wall_seconds:
            reasons.append(
                "wall time budget exceeded: %.3fs > %.3fs"
                % (self.elapsed(), limits.max_wall_seconds)
            )
        if tool is not None and tool in limits.per_tool_caps:
            cap = limits.per_tool_caps[tool]
            used = self.tool_calls.get(tool, 0)
            if used + 1 > cap:
                reasons.append(
                    "tool %r cap reached: %d of %d used" % (tool, used, cap)
                )

        if reasons:
            return BudgetDecision(
                level="deny", reason="; ".join(reasons), remaining=self.remaining()
            )

        # Warn when the prospective spend crosses the warn threshold.
        warn_reasons = []
        prospective = {
            "steps": (self.steps + 1, limits.max_steps),
            "tokens": (self.tokens + tokens, limits.max_tokens),
            "cost_usd": (self.cost_usd + cost_usd, limits.max_cost_usd),
        }
        for name, (used, limit) in prospective.items():
            if limit and used / limit >= limits.warn_at:
                warn_reasons.append(
                    "%s at %.0f%% of budget" % (name, 100.0 * used / limit)
                )
        if warn_reasons:
            return BudgetDecision(
                level="warn", reason="; ".join(warn_reasons), remaining=self.remaining()
            )
        return BudgetDecision(level="allow", remaining=self.remaining())

    def charge(self, tokens: int = 0, cost_usd: float = 0.0, tool: Optional[str] = None) -> BudgetDecision:
        """Check, then record the spend if allowed. Denied steps cost nothing."""
        decision = self.check(tokens=tokens, cost_usd=cost_usd, tool=tool)
        if decision.level == "deny":
            self.denied += 1
            return decision
        if decision.level == "warn":
            self.warned += 1
        self.steps += 1
        self.tokens += tokens
        self.cost_usd += cost_usd
        if tool is not None:
            self.tool_calls[tool] = self.tool_calls.get(tool, 0) + 1
        return BudgetDecision(
            level=decision.level, reason=decision.reason, remaining=self.remaining()
        )

    def reset(self) -> None:
        self._started = self._time_fn()
        self.steps = 0
        self.tokens = 0
        self.cost_usd = 0.0
        self.tool_calls = {}
        self.denied = 0
        self.warned = 0
