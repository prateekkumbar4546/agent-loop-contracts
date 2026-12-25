import copy
import unittest

from agent_loop_contracts import (
    BudgetLimits,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    compile_suite,
    compile_trace,
    contract_coverage,
    invariant,
    max_steps,
    monotonic,
    non_negative,
    post,
    pre,
    suite_coverage,
    tool_before,
    total_tokens_at_most,
    unchanged,
)

INITIAL = {"balance": 100, "paid": False, "account_id": "a1"}


def seeded_contracts():
    contracts = [
        non_negative("balance"),
        unchanged("account_id"),
        invariant("always_ok", lambda s: True),
        post(
            "receipt",
            lambda before, after: (not after.get("charged"))
            or bool(after.get("receipt_id"))
            or "charged without a receipt",
        ),
    ]
    trajectory = [tool_before("pay", "ship"), max_steps(50)]
    return contracts, trajectory


def refund_agent(state, i):
    if i == 0:
        state["paid"] = True
        return StepOutcome(state, tool="pay", tokens=10)
    state["balance"] -= 150
    return StepOutcome(state, tool="refund", tokens=10, done=True)


def pay_agent(state, i):
    state["paid"] = True
    return StepOutcome(state, tool="pay", tokens=10, done=True)


def seeded_runs():
    contracts, trajectory = seeded_contracts()
    config = LoopConfig(contracts=contracts, trajectory_contracts=trajectory)
    broken = LoopRunner(config).run(refund_agent, dict(INITIAL))
    clean = LoopRunner(config).run(pay_agent, dict(INITIAL))
    return contracts, trajectory, [broken, clean]


def entry(report, name):
    for item in report.entries:
        if item.name == name:
            return item
    raise AssertionError("no entry for %r" % name)


class SeededCoverageTest(unittest.TestCase):
    """One labelled scenario: every status appears for a known reason."""

    def setUp(self):
        contracts, trajectory, runs = seeded_runs()
        self.report = contract_coverage(contracts, runs, trajectory)

    def test_fired_contract_is_violated(self):
        item = entry(self.report, "non_negative(balance)")
        self.assertEqual(item.status, "violated")
        self.assertEqual(item.failures, 1)
        self.assertEqual(item.first_failure, {"trace": 0, "step_index": 1})

    def test_held_contract_that_can_bite_is_exercised(self):
        item = entry(self.report, "unchanged(account_id)")
        self.assertEqual(item.status, "exercised")
        self.assertEqual(item.failures, 0)
        self.assertGreaterEqual(item.probe_failures, 1)

    def test_tautology_is_vacuous(self):
        self.assertEqual(entry(self.report, "always_ok").status, "vacuous")

    def test_absent_guard_key_is_vacuous(self):
        # No state ever carries "charged", so the receipt rule has
        # nothing to guard and no perturbation can engage it.
        self.assertEqual(entry(self.report, "receipt").status, "vacuous")

    def test_tool_that_never_runs_is_vacuous(self):
        item = entry(self.report, "tool_before(pay,ship)")
        self.assertEqual(item.status, "vacuous")
        self.assertGreater(item.checks, 0)

    def test_loose_step_limit_is_vacuous(self):
        self.assertEqual(entry(self.report, "max_steps(50)").status, "vacuous")

    def test_report_totals(self):
        self.assertEqual(self.report.traces, 2)
        self.assertEqual(self.report.records, 3)
        self.assertEqual(self.report.checked, 6)
        self.assertEqual(self.report.checked_rate, 1.0)
        self.assertAlmostEqual(self.report.coverage_rate, 2 / 6)
        self.assertEqual(
            sorted(self.report.vacuous),
            ["always_ok", "max_steps(50)", "receipt", "tool_before(pay,ship)"],
        )
        self.assertEqual(self.report.never_checked, [])

    def test_summary_and_dict(self):
        summary = self.report.summary()
        self.assertIn("2 of 6 contracts exercised or violated", summary)
        self.assertIn("vacuous", summary)
        data = self.report.to_dict()
        self.assertEqual(data["contracts"], 6)
        self.assertEqual(len(data["entries"]), 6)
        self.assertEqual(data["violated"], ["non_negative(balance)"])


class NeverCheckedTest(unittest.TestCase):
    def test_budget_denied_run_never_grades_post_or_trajectory(self):
        contracts, trajectory = seeded_contracts()
        config = LoopConfig(
            contracts=contracts,
            trajectory_contracts=trajectory,
            budget=BudgetLimits(max_tokens=5),
        )
        result = LoopRunner(config).run(pay_agent, dict(INITIAL))
        self.assertEqual(result.status, "budget_denied")
        report = contract_coverage(contracts, result, trajectory)
        self.assertEqual(
            sorted(report.never_checked),
            ["max_steps(50)", "receipt", "tool_before(pay,ship)",
             "unchanged(account_id)"],
        )
        # Preconditions and invariants were graded before the step.
        self.assertGreater(entry(report, "non_negative(balance)").checks, 0)

    def test_zero_traces_checks_nothing(self):
        contracts, trajectory = seeded_contracts()
        report = contract_coverage(contracts, [], trajectory)
        self.assertEqual(len(report.never_checked), 6)
        self.assertEqual(report.coverage_rate, 0.0)
        self.assertEqual(report.checked_rate, 0.0)

    def test_empty_contract_set(self):
        report = contract_coverage([], [])
        self.assertEqual(report.entries, [])
        self.assertEqual(report.coverage_rate, 1.0)


class ProbingTest(unittest.TestCase):
    def test_probing_disabled_reports_passed(self):
        contracts, trajectory, runs = seeded_runs()
        report = contract_coverage(contracts, runs, trajectory, probe=False)
        self.assertEqual(entry(report, "unchanged(account_id)").status, "passed")
        self.assertEqual(entry(report, "always_ok").status, "passed")
        self.assertEqual(entry(report, "non_negative(balance)").status, "violated")
        self.assertEqual(entry(report, "always_ok").probes, 0)

    def test_probe_budget_exhaustion_reports_passed_not_vacuous(self):
        contracts, trajectory, runs = seeded_runs()
        report = contract_coverage(
            contracts, runs, trajectory, max_probes_per_contract=1
        )
        item = entry(report, "always_ok")
        self.assertEqual(item.status, "passed")
        self.assertEqual(item.probe_state, "exhausted")

    def test_negative_probe_budget_raises(self):
        with self.assertRaises(ValueError):
            contract_coverage([], [], max_probes_per_contract=-1)

    def test_present_but_false_guard_probes_as_exercised(self):
        # Documented limit: flipping a present guard flag is a one-key
        # perturbation, so this reports exercised even though no run
        # ever charged anything.
        contracts = [
            post(
                "receipt",
                lambda before, after: (not after.get("charged"))
                or bool(after.get("receipt_id"))
                or "charged without a receipt",
            )
        ]
        config = LoopConfig(contracts=contracts)

        def agent(state, i):
            state["paid"] = True
            return StepOutcome(state, tool="pay", done=True)

        result = LoopRunner(config).run(
            agent, {"charged": False, "paid": False}
        )
        report = contract_coverage(contracts, result)
        self.assertEqual(entry(report, "receipt").status, "exercised")

    def test_trajectory_contracts_can_be_exercised(self):
        trajectory = [tool_before("pay", "ship"), monotonic("progress"),
                      total_tokens_at_most(1000)]
        config = LoopConfig(trajectory_contracts=trajectory)

        def agent(state, i):
            state["progress"] = i + 1
            tool = "pay" if i == 0 else "ship"
            return StepOutcome(state, tool=tool, tokens=10, done=i == 1)

        result = LoopRunner(config).run(agent, {"progress": 0})
        report = contract_coverage([], result, trajectory)
        self.assertEqual(
            entry(report, "tool_before(pay,ship)").status, "exercised"
        )
        self.assertEqual(
            entry(report, "monotonic_increasing(progress)").status, "exercised"
        )
        self.assertEqual(
            entry(report, "total_tokens_at_most(1000)").status, "exercised"
        )

    def test_predicate_cannot_mutate_the_trace(self):
        def mutating(state):
            state["balance"] = -999
            return True

        contracts = [invariant("mutator", mutating)]
        config = LoopConfig(contracts=[non_negative("balance")])
        result = LoopRunner(config).run(pay_agent, dict(INITIAL))
        trace = result.trace()
        snapshot = copy.deepcopy(trace)
        contract_coverage(contracts, trace)
        self.assertEqual(trace, snapshot)


class GradingFidelityTest(unittest.TestCase):
    def test_trace_dict_input_matches_run_result_input(self):
        contracts, trajectory, runs = seeded_runs()
        from_results = contract_coverage(contracts, runs, trajectory)
        from_dicts = contract_coverage(
            contracts, [r.trace() for r in runs], trajectory
        )
        self.assertEqual(from_results.to_dict(), from_dicts.to_dict())

    def test_warn_failure_counts_as_fired(self):
        contracts = [
            invariant(
                "low_balance",
                lambda s: s["balance"] > 50 or "balance is low",
                severity="warn",
            )
        ]
        config = LoopConfig(contracts=contracts)

        def agent(state, i):
            state["balance"] = 10
            return StepOutcome(state, tool="spend", done=True)

        result = LoopRunner(config).run(agent, {"balance": 100})
        self.assertEqual(result.status, "completed")
        report = contract_coverage(contracts, result)
        item = entry(report, "low_balance")
        self.assertEqual(item.status, "violated")
        self.assertEqual(item.severity, "warn")

    def test_precondition_failure_on_initial_state(self):
        contracts = [pre("approved", lambda s: bool(s.get("approved")))]
        config = LoopConfig(contracts=contracts)
        result = LoopRunner(config).run(pay_agent, {"approved": False})
        report = contract_coverage(contracts, result)
        item = entry(report, "approved")
        self.assertEqual(item.status, "violated")
        self.assertEqual(item.first_failure["step_index"], None)

    def test_unknown_record_status_raises(self):
        trace = {"initial_state": {}, "records": [{"status": "mystery"}]}
        with self.assertRaises(ValueError):
            contract_coverage([], trace)

    def test_bad_trace_type_raises(self):
        with self.assertRaises(TypeError):
            contract_coverage([], [42])

    def test_duplicate_contract_raises(self):
        with self.assertRaises(ValueError):
            contract_coverage(
                [non_negative("balance"), non_negative("balance")], []
            )
        with self.assertRaises(ValueError):
            contract_coverage([], [], [max_steps(3), max_steps(3)])

    def test_same_name_different_phase_is_allowed(self):
        contracts = [
            invariant("balance_ok", lambda s: s["balance"] >= 0),
            post("balance_ok", lambda before, after: after["balance"] >= 0),
        ]
        config = LoopConfig(contracts=contracts)
        result = LoopRunner(config).run(pay_agent, dict(INITIAL))
        report = contract_coverage(contracts, result)
        self.assertEqual(len(report.entries), 2)
        self.assertEqual(report.checked, 2)


class SuiteCoverageTest(unittest.TestCase):
    def test_targeted_and_untargeted(self):
        contracts, trajectory, runs = seeded_runs()
        cases = compile_trace(runs[0])
        report = suite_coverage(cases, contracts, trajectory)
        self.assertEqual(report.cases, 1)
        self.assertEqual(report.targeted, ["non_negative(balance)"])
        self.assertIn("receipt", report.untargeted)
        self.assertIn("tool_before(pay,ship)", report.untargeted)
        self.assertEqual(report.unknown, [])
        self.assertAlmostEqual(report.coverage_rate, 1 / 6)
        self.assertIn("1 of 6 contracts targeted", report.summary())

    def test_suite_dict_input(self):
        contracts, trajectory, runs = seeded_runs()
        suite = compile_suite(runs[0])
        report = suite_coverage(suite, contracts, trajectory)
        self.assertEqual(report.targeted, ["non_negative(balance)"])
        self.assertEqual(report.to_dict()["cases"], 1)

    def test_unknown_and_empty_cases_are_findings(self):
        contracts, trajectory, _runs = seeded_runs()
        cases = [
            {"violated_contracts": ["renamed_rule"]},
            {"violated_contracts": []},
        ]
        report = suite_coverage(cases, contracts, trajectory)
        self.assertEqual(report.unknown, ["renamed_rule"])
        self.assertEqual(report.empty_cases, 1)
        self.assertEqual(report.targeted, [])
        self.assertIn("unknown", report.summary())


if __name__ == "__main__":
    unittest.main()
