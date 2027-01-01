import json
import math
import os
import tempfile
import unittest

from agent_loop_contracts import (
    SearchLedger,
    SearchPolicy,
    check_search_tree,
    evaluate_search_tree,
    puct_score,
    search_tree_contract,
    seeded_search_tree_cases,
    ucb_score,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    kwargs = {
        "exploration_c": 1.0,
        "max_simulations": 20,
        "max_depth": 3,
        "max_nodes": 10,
        "max_branching": 3,
        "min_simulations_to_finish": 4,
    }
    kwargs.update(overrides)
    return SearchPolicy(**kwargs)


def opened(**overrides):
    ledger = SearchLedger(policy(**overrides))
    ledger.verify_open(0, "root", state_hash="state-root")
    ledger.verify_expand(1, "root", "a", "go-a",
                         prior=0.6, state_hash="state-a")
    ledger.verify_expand(2, "root", "b", "go-b",
                         prior=0.4, state_hash="state-b")
    return ledger


def searched(**overrides):
    ledger = opened(**overrides)
    ledger.verify_simulation(3, ["root", "a"], 1.0)
    ledger.verify_simulation(4, ["root", "b"], 0.0)
    ledger.verify_simulation(5, ["root", "a"], 1.0)
    ledger.verify_simulation(6, ["root", "a"], 0.0)
    return ledger


class TestPolicy(unittest.TestCase):
    def test_policy_requires_positive_exploration(self):
        with self.assertRaises(ValueError):
            SearchPolicy(exploration_c=0,
                         max_simulations=10)

    def test_policy_requires_budget(self):
        with self.assertRaises(ValueError):
            SearchPolicy(exploration_c=1.0,
                         max_simulations=0)

    def test_policy_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            policy(selection_mode="epsilon")

    def test_policy_rejects_inverted_rewards(self):
        with self.assertRaises(ValueError):
            policy(reward_min=2.0, reward_max=1.0)

    def test_policy_rejects_bad_discount(self):
        with self.assertRaises(ValueError):
            policy(discount=0)

    def test_policy_round_trips(self):
        original = policy(selection_mode="puct",
                          require_decisive=True)
        restored = SearchPolicy.from_dict(
            original.to_dict())
        self.assertEqual(restored, original)

    def test_policy_rejects_unknown_field(self):
        data = policy().to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            SearchPolicy.from_dict(data)

    def test_policy_fingerprint_checked(self):
        data = policy().to_dict()
        data["exploration_c"] = 2.0
        with self.assertRaises(ValueError):
            SearchPolicy.from_dict(data)


class TestScores(unittest.TestCase):
    def test_ucb_unvisited_is_infinite(self):
        self.assertEqual(ucb_score(0.0, 0, 5, 1.0),
                         math.inf)

    def test_ucb_recomputes(self):
        self.assertAlmostEqual(
            ucb_score(0.5, 2, 8, 1.5),
            0.5 + 1.5 * math.sqrt(math.log(8) / 2))

    def test_puct_recomputes(self):
        self.assertAlmostEqual(
            puct_score(0.5, 2, 9, 2.0, 0.25),
            0.5 + 2.0 * 0.25 * 3.0 / 3.0)

    def test_puct_unvisited_is_finite(self):
        self.assertAlmostEqual(
            puct_score(0.0, 0, 4, 1.0, 0.5), 1.0)


class TestLedger(unittest.TestCase):
    def test_happy_path_finishes_with_winner(self):
        decision = searched().verify_finish(
            7, "a", claimed_visits=3, claimed_margin=2)
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.chosen_child, "a")
        self.assertEqual(decision.margin, 2)
        self.assertAlmostEqual(decision.q_value, 2 / 3)

    def test_expand_before_open_refused(self):
        ledger = SearchLedger(policy())
        decision = ledger.verify_expand(
            0, "root", "a", "go-a")
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind,
                         "search_not_opened")

    def test_duplicate_action_refused(self):
        decision = opened().verify_expand(
            3, "root", "c", "go-a")
        self.assertEqual(decision.kind,
                         "duplicate_action")

    def test_terminal_parent_refused(self):
        ledger = SearchLedger(policy())
        ledger.verify_open(0, "root")
        ledger.verify_expand(1, "root", "a", "go-a",
                             terminal=True)
        decision = ledger.verify_expand(
            2, "a", "a1", "deeper")
        self.assertEqual(decision.kind,
                         "expand_terminal_node")

    def test_ancestor_state_refused(self):
        ledger = opened()
        decision = ledger.verify_expand(
            3, "a", "a1", "back",
            state_hash="state-root")
        self.assertEqual(decision.kind,
                         "ancestor_state_repeated")

    def test_prior_sum_refused(self):
        ledger = SearchLedger(policy())
        ledger.verify_open(0, "root")
        ledger.verify_expand(1, "root", "a", "go-a",
                             prior=0.7)
        decision = ledger.verify_expand(
            2, "root", "b", "go-b", prior=0.5)
        self.assertEqual(decision.kind,
                         "prior_sum_exceeded")

    def test_unvisited_child_must_be_tried(self):
        decision = opened().verify_simulation(
            3, ["root", "b"], 0.0)
        self.assertEqual(decision.kind,
                         "selection_not_argmax")

    def test_select_records_pending(self):
        ledger = opened()
        ledger.verify_simulation(3, ["root", "a"], 1.0)
        ledger.verify_simulation(4, ["root", "b"], 0.0)
        decision = ledger.verify_select(
            5, "root", "a", based_on_simulations=2)
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(
            decision.score, 1.0 + math.sqrt(math.log(2)))
        decision = ledger.verify_simulation(
            6, ["root", "b"], 0.0)
        self.assertEqual(
            decision.kind,
            "pending_selection_not_followed")

    def test_stale_selection_refused(self):
        ledger = opened()
        ledger.verify_simulation(3, ["root", "a"], 1.0)
        ledger.verify_simulation(4, ["root", "b"], 0.0)
        decision = ledger.verify_select(
            5, "root", "a", based_on_simulations=1)
        self.assertEqual(decision.kind, "stale_selection")

    def test_claimed_score_checked(self):
        ledger = searched()
        decision = ledger.verify_select(
            7, "root", "a", based_on_simulations=4,
            claimed_score=9.9)
        self.assertEqual(decision.kind,
                         "claimed_score_mismatch")

    def test_backup_writes_mean_not_max(self):
        ledger = opened()
        ledger.verify_simulation(3, ["root", "a"], 1.0)
        ledger.verify_simulation(4, ["root", "b"], 0.0)
        ledger.verify_simulation(5, ["root", "a"], 1.0)
        decision = ledger.verify_simulation(
            6, ["root", "a"], 0.0, claimed_q={"a": 1.0})
        self.assertEqual(decision.kind,
                         "claimed_q_mismatch")

    def test_discounted_backup(self):
        ledger = SearchLedger(policy(
            discount=0.5, enforce_selection=False))
        ledger.verify_open(0, "root")
        ledger.verify_expand(1, "root", "a", "go-a")
        ledger.verify_expand(2, "a", "a1", "deeper")
        decision = ledger.verify_simulation(
            3, ["root", "a", "a1"], 1.0,
            claimed_q={"a1": 1.0, "a": 0.5,
                       "root": 0.25})
        self.assertTrue(decision.allowed)

    def test_reward_bounds_enforced(self):
        decision = opened().verify_simulation(
            3, ["root", "a"], 1.5)
        self.assertEqual(decision.kind,
                         "reward_out_of_bounds")

    def test_simulation_budget_enforced(self):
        ledger = opened(max_simulations=1)
        ledger.verify_simulation(3, ["root", "a"], 1.0)
        decision = ledger.verify_simulation(
            4, ["root", "b"], 0.0)
        self.assertEqual(
            decision.kind, "simulation_budget_exceeded")

    def test_finish_choosing_loser_refused(self):
        decision = searched().verify_finish(7, "b")
        self.assertEqual(decision.kind,
                         "chosen_not_winner")

    def test_highest_q_rule(self):
        decision = searched(
            final_rule="highest_q").verify_finish(7, "a")
        self.assertTrue(decision.allowed)
        self.assertAlmostEqual(decision.margin, 2 / 3)

    def test_decisive_finish_refused_when_catchable(self):
        decision = searched(
            require_decisive=True).verify_finish(7, "a")
        self.assertEqual(decision.kind,
                         "finish_not_decisive")

    def test_decisive_finish_allowed_when_settled(self):
        decision = searched(
            require_decisive=True,
            max_simulations=5).verify_finish(7, "a")
        self.assertTrue(decision.allowed)

    def test_audit_does_not_mutate(self):
        ledger = searched()
        decision = ledger.audit_finish(7, "a")
        self.assertTrue(decision.allowed)
        decision = ledger.verify_finish(7, "a")
        self.assertTrue(decision.allowed)

    def test_audit_select_leaves_no_pending(self):
        ledger = opened()
        ledger.verify_simulation(3, ["root", "a"], 1.0)
        ledger.verify_simulation(4, ["root", "b"], 0.0)
        ledger.audit_select(5, "root", "a",
                            based_on_simulations=2)
        decision = ledger.verify_expand(
            5, "root", "c", "go-c", prior=0.0)
        self.assertTrue(decision.allowed)

    def test_step_regression_refused(self):
        ledger = opened()
        decision = ledger.verify_simulation(
            1, ["root", "a"], 1.0)
        self.assertEqual(decision.kind,
                         "step_regression")

    def test_record_after_finish_refused(self):
        ledger = searched()
        ledger.verify_finish(7, "a")
        decision = ledger.verify_expand(
            8, "root", "c", "go-c")
        self.assertEqual(decision.kind, "search_finished")

    def test_lowest_id_tie_break(self):
        ledger = SearchLedger(policy(
            tie_break="lowest_id"))
        ledger.verify_open(0, "root")
        ledger.verify_expand(1, "root", "b", "go-b")
        ledger.verify_expand(2, "root", "a", "go-a")
        decision = ledger.verify_simulation(
            3, ["root", "b"], 0.0)
        self.assertEqual(decision.kind,
                         "selection_not_argmax")
        decision = ledger.verify_simulation(
            3, ["root", "a"], 1.0)
        self.assertTrue(decision.allowed)


class TestRecordsAndSeeded(unittest.TestCase):
    def test_check_records_ok(self):
        cases = seeded_search_tree_cases()
        clean = [c for c in cases if not c["planted"]][0]
        report = check_search_tree(clean["records"],
                                   clean["policy"])
        self.assertTrue(report.ok)
        self.assertEqual(report.chosen_child, "a")

    def test_check_flat_action_records(self):
        records = [
            {"tool": "step", "args": {
                "action": "open", "at": 0,
                "root_id": "root"}},
            {"tool": "step", "args": {
                "action": "expand", "at": 1,
                "parent_id": "root", "node_id": "a",
                "action_name": "go-a"}},
            {"tool": "step", "args": {
                "action": "simulate", "at": 2,
                "path": ["root", "a"], "reward": 1.0}},
            {"tool": "step", "args": {
                "action": "finish", "at": 3,
                "child_id": "a"}},
        ]
        report = check_search_tree(
            records,
            policy(min_simulations_to_finish=1))
        self.assertTrue(report.ok, report.summary())

    def test_contract_names_the_break(self):
        contract = search_tree_contract(policy())
        records = [
            {"tool": "search_open",
             "args": {"at": 0, "root_id": "root"}},
            {"tool": "search_expand",
             "args": {"at": 1, "parent_id": "root",
                      "node_id": "a",
                      "action_name": "go-a"}},
            {"tool": "search_expand",
             "args": {"at": 2, "parent_id": "root",
                      "node_id": "b",
                      "action_name": "go-b"}},
            {"tool": "search_simulation",
             "args": {"at": 3, "path": ["root", "b"],
                      "reward": 0.0}},
        ]
        result = contract.predicate(records)
        self.assertIn("selection_not_argmax", result)

    def test_seeded_cases_all_caught(self):
        result = evaluate_search_tree()
        self.assertEqual(result["caught"], 33)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 10)

    def test_seeded_kinds_match(self):
        for case in seeded_search_tree_cases():
            if not case["planted"]:
                continue
            report = check_search_tree(case["records"],
                                       case["policy"])
            self.assertIn(case["kind"], report.kinds(),
                          case["name"])


class TestCli(unittest.TestCase):
    def test_cli_grades_trace(self):
        records = [
            {"tool": "search_open",
             "args": {"at": 0, "root_id": "root"}},
            {"tool": "search_expand",
             "args": {"at": 1, "parent_id": "root",
                      "node_id": "a",
                      "action_name": "go-a"}},
            {"tool": "search_simulation",
             "args": {"at": 2, "path": ["root", "a"],
                      "reward": 1.0}},
            {"tool": "search_finish",
             "args": {"at": 3, "child_id": "a"}},
        ]
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as fh:
            json.dump({"records": records}, fh)
            path = fh.name
        try:
            code = cli_main([
                "search-tree", path,
                "--exploration-c", "1.0",
                "--max-simulations", "20"])
        finally:
            os.unlink(path)
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
