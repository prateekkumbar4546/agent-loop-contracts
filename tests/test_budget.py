import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_loop_contracts.budget import BudgetGovernor, BudgetLimits  # noqa: E402


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TestBudgetLimits(unittest.TestCase):
    def test_negative_limit_rejected(self):
        with self.assertRaises(ValueError):
            BudgetLimits(max_tokens=-1)

    def test_bad_warn_at_rejected(self):
        with self.assertRaises(ValueError):
            BudgetLimits(warn_at=0)
        with self.assertRaises(ValueError):
            BudgetLimits(warn_at=1.5)

    def test_negative_tool_cap_rejected(self):
        with self.assertRaises(ValueError):
            BudgetLimits(per_tool_caps={"search": -1})


class TestGovernor(unittest.TestCase):
    def test_unlimited_allows(self):
        governor = BudgetGovernor()
        decision = governor.charge(tokens=10**6, cost_usd=999.0, tool="search")
        self.assertEqual(decision.level, "allow")
        self.assertTrue(decision.allowed)

    def test_token_budget_denies_before_charging(self):
        governor = BudgetGovernor(BudgetLimits(max_tokens=100))
        self.assertEqual(governor.charge(tokens=60).level, "allow")
        decision = governor.charge(tokens=50)
        self.assertEqual(decision.level, "deny")
        self.assertFalse(decision.allowed)
        self.assertEqual(governor.tokens, 60)
        self.assertEqual(governor.denied, 1)

    def test_exact_fit_allowed(self):
        governor = BudgetGovernor(BudgetLimits(max_tokens=100, warn_at=1.0))
        self.assertTrue(governor.charge(tokens=100).allowed)
        self.assertEqual(governor.charge(tokens=1).level, "deny")

    def test_cost_budget(self):
        governor = BudgetGovernor(BudgetLimits(max_cost_usd=1.0))
        governor.charge(cost_usd=0.75)
        self.assertEqual(governor.charge(cost_usd=0.50).level, "deny")
        self.assertAlmostEqual(governor.cost_usd, 0.75)

    def test_step_budget(self):
        governor = BudgetGovernor(BudgetLimits(max_steps=2, warn_at=1.0))
        governor.charge()
        governor.charge()
        self.assertEqual(governor.charge().level, "deny")
        self.assertEqual(governor.steps, 2)

    def test_per_tool_cap(self):
        governor = BudgetGovernor(BudgetLimits(per_tool_caps={"send_email": 2}))
        governor.charge(tool="send_email")
        governor.charge(tool="send_email")
        self.assertEqual(governor.charge(tool="send_email").level, "deny")
        self.assertEqual(governor.charge(tool="search").level, "allow")

    def test_warn_threshold(self):
        governor = BudgetGovernor(BudgetLimits(max_tokens=100, warn_at=0.8))
        self.assertEqual(governor.charge(tokens=50).level, "allow")
        self.assertEqual(governor.charge(tokens=30).level, "warn")
        self.assertEqual(governor.warned, 1)
        self.assertEqual(governor.tokens, 80)

    def test_check_does_not_charge(self):
        governor = BudgetGovernor(BudgetLimits(max_tokens=100))
        governor.check(tokens=90)
        self.assertEqual(governor.tokens, 0)
        self.assertEqual(governor.steps, 0)

    def test_wall_time_budget(self):
        clock = FakeClock()
        governor = BudgetGovernor(BudgetLimits(max_wall_seconds=10), time_fn=clock)
        self.assertEqual(governor.charge().level, "allow")
        clock.now += 11
        decision = governor.charge()
        self.assertEqual(decision.level, "deny")
        self.assertIn("wall time", decision.reason)

    def test_remaining_and_utilization(self):
        governor = BudgetGovernor(
            BudgetLimits(max_steps=10, max_tokens=200, max_cost_usd=2.0)
        )
        governor.charge(tokens=50, cost_usd=0.5)
        remaining = governor.remaining()
        self.assertEqual(remaining["steps"], 9)
        self.assertEqual(remaining["tokens"], 150)
        self.assertAlmostEqual(remaining["cost_usd"], 1.5)
        utilization = governor.utilization()
        self.assertAlmostEqual(utilization["tokens"], 0.25)

    def test_negative_spend_rejected(self):
        governor = BudgetGovernor()
        with self.assertRaises(ValueError):
            governor.charge(tokens=-1)

    def test_reset(self):
        governor = BudgetGovernor(BudgetLimits(max_tokens=100))
        governor.charge(tokens=90)
        governor.reset()
        self.assertEqual(governor.tokens, 0)
        self.assertEqual(governor.charge(tokens=90).level, "warn")

    def test_denied_reason_names_limit(self):
        governor = BudgetGovernor(BudgetLimits(max_tokens=10))
        decision = governor.check(tokens=11)
        self.assertIn("token budget", decision.reason)

    def test_usage_shape(self):
        governor = BudgetGovernor()
        governor.charge(tokens=5, cost_usd=0.01, tool="search")
        usage = governor.usage()
        self.assertEqual(usage["tool_calls"], {"search": 1})
        self.assertEqual(usage["steps"], 1)


if __name__ == "__main__":
    unittest.main()
