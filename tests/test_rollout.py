import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    RolloutLedger,
    RolloutPolicy,
    check_rollouts,
    evaluate_rollouts,
    rollout_contract,
    seeded_rollout_cases,
)
from agent_loop_contracts.cli import main as cli_main


def policy(**overrides):
    values = {"group_size": 4, "max_policy_lag": 1,
              "max_kl_per_update": 0.02, "advantage_clip": 1.5,
              "reward_min": 0.0, "reward_max": 1.0,
              "max_completion_tokens": 512,
              "max_rollout_tokens_per_update": 1500,
              "max_truncated_share": 0.25}
    values.update(overrides)
    return RolloutPolicy(**values)


def rec(index, tool, **args):
    return {"index": index, "tool": tool, "args": args,
            "status": "accepted"}


def fill(ledger, group_id, start, rewards, tokens=100,
         truncated=()):
    ledger.begin_group(group_id, start)
    for offset, reward in enumerate(rewards):
        ledger.record_rollout(
            group_id, "%s-r%d" % (group_id, offset),
            start + 1 + offset, reward, tokens=tokens,
            truncated=offset in truncated)
    return ledger.seal_group(group_id, start + 1 + len(rewards))


class PolicyTests(unittest.TestCase):
    def test_invalid_policies_refused(self):
        for kwargs in ({"group_size": 1},
                       {"group_size": 4, "max_policy_lag": -1},
                       {"group_size": 4,
                        "max_kl_per_update": -0.1},
                       {"group_size": 4,
                        "advantage_mode": "sample_std"},
                       {"group_size": 4, "advantage_clip": 0},
                       {"group_size": 4, "std_floor": 0},
                       {"group_size": 4, "reward_min": 2,
                        "reward_max": 1},
                       {"group_size": 4,
                        "max_truncated_share": 1.5},
                       {"group_size": 4,
                        "max_epochs_per_group": 0}):
            with self.assertRaises(ValueError):
                RolloutPolicy(**kwargs)

    def test_policy_round_trip_and_fingerprint(self):
        p = policy()
        self.assertEqual(RolloutPolicy.from_dict(p.to_dict()), p)
        data = p.to_dict()
        data["group_size"] = 8
        with self.assertRaises(ValueError):
            RolloutPolicy.from_dict(data)
        data = p.to_dict()
        data["surprise"] = 1
        with self.assertRaises(ValueError):
            RolloutPolicy.from_dict(data)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.ledger = RolloutLedger(policy())

    def test_fresh_group_trains_and_advances(self):
        sealed = fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        self.assertTrue(sealed.allowed)
        self.assertEqual(sealed.mean_reward, 0.5)
        self.assertEqual(sealed.reward_std, 0.5)
        decision = self.ledger.apply_update(
            6, ["g1"], kl=0.01, new_policy_version=1)
        self.assertTrue(decision.allowed)
        self.assertEqual(self.ledger.current_policy_version, 1)
        self.assertEqual(self.ledger.updates, 1)
        self.assertEqual(self.ledger.trained_tokens, 400)
        self.assertAlmostEqual(self.ledger.cumulative_kl, 0.01)

    def test_advantages_centre_normalise_clip_last(self):
        sealed = fill(self.ledger, "g1", 0, (0, 0, 0, 1))
        self.assertEqual(sealed.advantages["g1-r3"], 1.5)
        self.assertAlmostEqual(sealed.advantages["g1-r0"],
                               -0.5773502691896258)
        self.assertEqual(self.ledger.advantages("g1"),
                         sealed.advantages)

    def test_mean_centered_mode_skips_normalising(self):
        ledger = RolloutLedger(policy(
            advantage_mode="mean_centered", advantage_clip=None))
        sealed = fill(ledger, "g1", 0, (0, 0, 1, 1))
        self.assertEqual(sealed.advantages["g1-r0"], -0.5)
        self.assertEqual(sealed.advantages["g1-r3"], 0.5)

    def test_degenerate_group_has_zero_advantages(self):
        sealed = fill(self.ledger, "flat", 0, (0.5,) * 4)
        self.assertTrue(sealed.allowed)
        self.assertEqual(set(sealed.advantages.values()), {0.0})
        self.assertTrue(self.ledger.get("flat").degenerate)

    def test_stale_group_refused_and_mutates_nothing(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        self.ledger.advance_policy(2, 6)
        decision = self.ledger.apply_update(7, ["g1"], kl=0.01)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.kind, "stale_policy_group")
        self.assertEqual(decision.lag, 2)
        self.assertEqual(self.ledger.updates, 0)
        self.assertEqual(
            self.ledger.get("g1").epochs_trained, 0)

    def test_lag_at_bound_trains(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        self.ledger.advance_policy(1, 6)
        decision = self.ledger.apply_update(7, ["g1"], kl=0.01)
        self.assertTrue(decision.allowed)

    def test_kl_cap_and_missing_kl_refused(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        decision = self.ledger.apply_update(6, ["g1"], kl=0.05)
        self.assertEqual(decision.kind, "kl_cap_exceeded")
        decision = self.ledger.apply_update(7, ["g1"])
        self.assertEqual(decision.kind, "kl_not_reported")
        decision = self.ledger.apply_update(8, ["g1"], kl=0.02)
        self.assertTrue(decision.allowed)

    def test_no_kl_cap_means_kl_optional(self):
        ledger = RolloutLedger(policy(max_kl_per_update=None))
        fill(ledger, "g1", 0, (0, 0, 1, 1))
        self.assertTrue(
            ledger.apply_update(6, ["g1"]).allowed)

    def test_group_replay_refused_second_epoch_declared(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        self.ledger.apply_update(6, ["g1"], kl=0.01)
        decision = self.ledger.apply_update(7, ["g1"], kl=0.01)
        self.assertEqual(decision.kind, "group_replayed")
        ledger = RolloutLedger(policy(max_epochs_per_group=2))
        fill(ledger, "g1", 0, (0, 0, 1, 1))
        ledger.apply_update(6, ["g1"], kl=0.01)
        self.assertTrue(
            ledger.apply_update(7, ["g1"], kl=0.01).allowed)

    def test_duplicate_rollout_refused_across_groups(self):
        self.ledger.begin_group("g1", 0)
        self.ledger.record_rollout("g1", "r1", 1, 1)
        decision = self.ledger.record_rollout("g1", "r1", 2, 0)
        self.assertEqual(decision.kind, "duplicate_rollout")
        self.ledger.begin_group("g2", 3)
        decision = self.ledger.record_rollout("g2", "r1", 4, 0)
        self.assertEqual(decision.kind, "duplicate_rollout")

    def test_mixed_policy_group_refused(self):
        self.ledger.begin_group("g1", 0, policy_version=0)
        decision = self.ledger.record_rollout(
            "g1", "r1", 1, 1, policy_version=1)
        self.assertEqual(decision.kind, "mixed_policy_group")

    def test_future_policy_group_refused(self):
        decision = self.ledger.begin_group(
            "g1", 0, policy_version=5)
        self.assertEqual(decision.kind, "future_policy_group")

    def test_group_conflict_and_rebegin(self):
        self.ledger.begin_group("g1", 0, prompt_id="p1")
        decision = self.ledger.begin_group(
            "g1", 1, prompt_id="p1")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.kind, "already_begun")
        decision = self.ledger.begin_group(
            "g1", 2, prompt_id="p2")
        self.assertEqual(decision.kind, "group_conflict")

    def test_incomplete_group_cannot_seal_or_train(self):
        self.ledger.begin_group("g1", 0)
        self.ledger.record_rollout("g1", "r1", 1, 1)
        decision = self.ledger.seal_group("g1", 2)
        self.assertEqual(decision.kind, "incomplete_group")
        decision = self.ledger.apply_update(3, ["g1"], kl=0.01)
        self.assertEqual(decision.kind, "group_not_sealed")

    def test_rollout_after_seal_and_group_full(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        decision = self.ledger.record_rollout(
            "g1", "extra", 6, 1)
        self.assertEqual(decision.kind, "rollout_after_seal")
        ledger = RolloutLedger(policy())
        ledger.begin_group("g1", 0)
        for offset in range(4):
            ledger.record_rollout(
                "g1", "r%d" % offset, 1 + offset, offset % 2)
        decision = ledger.record_rollout("g1", "r4", 5, 1)
        self.assertEqual(decision.kind, "group_size_exceeded")

    def test_reward_bounds_and_completion_cap(self):
        self.ledger.begin_group("g1", 0)
        decision = self.ledger.record_rollout("g1", "r1", 1, 1.4)
        self.assertEqual(decision.kind, "reward_out_of_bounds")
        decision = self.ledger.record_rollout(
            "g1", "r1", 2, 1, tokens=900)
        self.assertEqual(decision.kind, "completion_too_long")
        decision = self.ledger.record_rollout(
            "g1", "r1", 3, float("nan"))
        self.assertEqual(decision.kind, "invalid_request")

    def test_zero_variance_training_refused_unless_allowed(self):
        fill(self.ledger, "flat", 0, (0.5,) * 4)
        decision = self.ledger.apply_update(
            6, ["flat"], kl=0.01)
        self.assertEqual(
            decision.kind, "zero_variance_group_trained")
        ledger = RolloutLedger(policy(allow_zero_variance=True))
        fill(ledger, "flat", 0, (0.5,) * 4)
        self.assertTrue(
            ledger.apply_update(6, ["flat"], kl=0.01).allowed)

    def test_truncated_share_bound(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1),
             truncated=(0, 1))
        decision = self.ledger.apply_update(6, ["g1"], kl=0.01)
        self.assertEqual(
            decision.kind, "truncated_share_exceeded")
        ledger = RolloutLedger(policy())
        fill(ledger, "g1", 0, (0, 0, 1, 1), truncated=(0,))
        self.assertTrue(
            ledger.apply_update(6, ["g1"], kl=0.01).allowed)

    def test_rollout_token_budget(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1), tokens=400)
        decision = self.ledger.apply_update(6, ["g1"], kl=0.01)
        self.assertEqual(
            decision.kind, "rollout_token_budget_exceeded")
        ledger = RolloutLedger(policy())
        fill(ledger, "g1", 0, (0, 0, 1, 1), tokens=375)
        self.assertTrue(
            ledger.apply_update(6, ["g1"], kl=0.01).allowed)

    def test_claimed_advantages_checked(self):
        fill(self.ledger, "g1", 0, (0, 0, 0, 1))
        claimed = {"g1-r0": -0.5773503, "g1-r1": -0.5773503,
                   "g1-r2": -0.5773503, "g1-r3": 1.7320508}
        decision = self.ledger.apply_update(
            6, ["g1"], kl=0.01, claimed_advantages=claimed)
        self.assertEqual(decision.kind, "advantage_mismatch")
        claimed["g1-r3"] = 1.5
        decision = self.ledger.apply_update(
            7, ["g1"], kl=0.01, claimed_advantages=claimed)
        self.assertTrue(decision.allowed)

    def test_partial_and_unknown_advantage_claims(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        decision = self.ledger.apply_update(
            6, ["g1"], kl=0.01,
            claimed_advantages={"g1-r0": -1.0})
        self.assertEqual(
            decision.kind, "advantage_claim_incomplete")
        claimed = {"g1-r%d" % i: 0.0 for i in range(4)}
        claimed["ghost"] = 1.0
        decision = self.ledger.apply_update(
            7, ["g1"], kl=0.01, claimed_advantages=claimed)
        self.assertEqual(
            decision.kind, "unknown_rollout_advantage")

    def test_empty_and_duplicate_update_refused(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        decision = self.ledger.apply_update(6, [], kl=0.01)
        self.assertEqual(decision.kind, "empty_update")
        decision = self.ledger.apply_update(
            7, ["g1", "g1"], kl=0.01)
        self.assertEqual(
            decision.kind, "duplicate_group_in_update")
        decision = self.ledger.apply_update(
            8, ["ghost"], kl=0.01)
        self.assertEqual(decision.kind, "unknown_group")

    def test_policy_version_never_goes_back(self):
        self.ledger.advance_policy(2, 0)
        decision = self.ledger.advance_policy(1, 1)
        self.assertEqual(
            decision.kind, "policy_version_regression")
        decision = self.ledger.advance_policy(2, 2)
        self.assertTrue(decision.allowed)
        self.assertEqual(
            decision.kind, "policy_version_unchanged")

    def test_update_cannot_reuse_version(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        decision = self.ledger.apply_update(
            6, ["g1"], kl=0.01, new_policy_version=0)
        self.assertEqual(
            decision.kind, "policy_version_regression")
        self.assertEqual(self.ledger.updates, 0)

    def test_step_clock_only_moves_forward(self):
        self.ledger.begin_group("g1", 5)
        decision = self.ledger.record_rollout("g1", "r1", 4, 1)
        self.assertEqual(decision.kind, "step_regression")

    def test_refused_update_trains_on_nothing(self):
        fill(self.ledger, "good", 0, (0, 0, 1, 1))
        fill(self.ledger, "flat", 6, (0.5,) * 4)
        decision = self.ledger.apply_update(
            12, ["good", "flat"], kl=0.01)
        self.assertFalse(decision.allowed)
        self.assertEqual(
            self.ledger.get("good").epochs_trained, 0)
        self.assertEqual(self.ledger.updates, 0)

    def test_snapshot_and_decision_dicts(self):
        fill(self.ledger, "g1", 0, (0, 0, 1, 1))
        snapshot = self.ledger.snapshot()
        self.assertEqual(snapshot["groups"][0]["group_id"], "g1")
        decision = self.ledger.apply_update(6, ["g1"], kl=0.01)
        as_dict = decision.to_dict()
        self.assertTrue(as_dict["allowed"])
        self.assertEqual(as_dict["advantages"]["g1-r3"], 1.0)


class CheckTests(unittest.TestCase):
    def test_seeded_cases_all_caught_no_false_positives(self):
        result = evaluate_rollouts()
        self.assertEqual(result["caught"], 18)
        self.assertEqual(result["missed"], 0)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["clean"], 10)
        self.assertEqual(len(seeded_rollout_cases()), 28)

    def test_report_counts_and_summary(self):
        records = [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r0", reward=0, tokens=100),
            rec(2, "record_rollout", group_id="g1",
                rollout_id="r1", reward=0, tokens=100),
            rec(3, "record_rollout", group_id="g1",
                rollout_id="r2", reward=1, tokens=100),
            rec(4, "record_rollout", group_id="g1",
                rollout_id="r3", reward=1, tokens=100),
            rec(5, "seal_rollout_group", group_id="g1"),
            rec(6, "apply_policy_update", group_ids=["g1"],
                kl=0.01, new_policy_version=1),
        ]
        report = check_rollouts(records, policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.groups_trained, 1)
        self.assertEqual(report.trained_tokens, 400)
        self.assertEqual(report.current_policy_version, 1)
        self.assertIn("verdict: ok", report.summary())
        self.assertTrue(report.to_dict()["ok"])

    def test_action_field_and_nested_args(self):
        records = [
            {"index": 0, "tool": "trainer",
             "args": {"rollout": {"action": "begin_group",
                                  "group_id": "g1"}},
             "status": "accepted"},
            {"index": 1, "tool": "trainer",
             "args": {"action": "record", "group_id": "g1",
                      "rollout_id": "r0", "reward": 2},
             "status": "accepted"},
        ]
        report = check_rollouts(records, policy())
        self.assertFalse(report.ok)
        self.assertEqual(report.kinds(), ["reward_out_of_bounds"])

    def test_unrelated_and_rejected_records_skipped(self):
        records = [
            rec(0, "search", query="rollouts"),
            {"index": 1, "tool": "record_rollout",
             "args": {"group_id": "g1", "rollout_id": "r0",
                      "reward": 9},
             "status": "rejected"},
        ]
        report = check_rollouts(records, policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.actions_checked, 0)

    def test_invalid_record_named(self):
        records = [rec(0, "record_rollout", group_id="g1")]
        report = check_rollouts(records, policy())
        self.assertEqual(report.kinds(),
                         ["invalid_rollout_record"])

    def test_degenerate_and_untrained_groups_reported(self):
        ledger_records = []
        index = 0
        for gid, rewards in (("flat", (0.5,) * 4),
                             ("g1", (0, 0, 1, 1))):
            ledger_records.append(rec(
                index, "begin_rollout_group", group_id=gid))
            index += 1
            for offset, reward in enumerate(rewards):
                ledger_records.append(rec(
                    index, "record_rollout", group_id=gid,
                    rollout_id="%s-r%d" % (gid, offset),
                    reward=reward, tokens=100))
                index += 1
            ledger_records.append(rec(
                index, "seal_rollout_group", group_id=gid))
            index += 1
        report = check_rollouts(ledger_records, policy())
        self.assertTrue(report.ok)
        self.assertEqual(report.degenerate_groups, ("flat",))
        self.assertEqual(report.untrained_groups,
                         ("flat", "g1"))

    def test_contract_predicate(self):
        contract = rollout_contract(policy())
        clean = [rec(0, "begin_rollout_group", group_id="g1")]
        self.assertTrue(contract.predicate(clean))
        stale = clean + [
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r0", reward=0),
            rec(2, "record_rollout", group_id="g1",
                rollout_id="r1", reward=0),
            rec(3, "record_rollout", group_id="g1",
                rollout_id="r2", reward=1),
            rec(4, "record_rollout", group_id="g1",
                rollout_id="r3", reward=1),
            rec(5, "seal_rollout_group", group_id="g1"),
            rec(6, "advance_policy_version", policy_version=3),
            rec(7, "apply_policy_update", group_ids=["g1"],
                kl=0.01),
        ]
        result = contract.predicate(stale)
        self.assertIsInstance(result, str)
        self.assertIn("lag bound", result)


class CliTests(unittest.TestCase):
    def write_trace(self, records):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False)
        json.dump(records, handle)
        handle.close()
        self.addCleanup(os.unlink, handle.name)
        return handle.name

    def test_cli_clean_trace_exits_zero(self):
        records = [
            rec(0, "begin_rollout_group", group_id="g1"),
            rec(1, "record_rollout", group_id="g1",
                rollout_id="r0", reward=0, tokens=100),
            rec(2, "record_rollout", group_id="g1",
                rollout_id="r1", reward=1, tokens=100),
            rec(3, "record_rollout", group_id="g1",
                rollout_id="r2", reward=0, tokens=100),
            rec(4, "record_rollout", group_id="g1",
                rollout_id="r3", reward=1, tokens=100),
            rec(5, "seal_rollout_group", group_id="g1"),
            rec(6, "apply_policy_update", group_ids=["g1"],
                kl=0.01),
        ]
        path = self.write_trace(records)
        code = cli_main(["rollouts", path, "--group-size", "4",
                         "--max-policy-lag", "1",
                         "--max-kl-per-update", "0.02",
                         "--json"])
        self.assertEqual(code, 0)

    def test_cli_violated_trace_exits_one(self):
        records = [
            rec(0, "begin_rollout_group", group_id="g1",
                policy_version=5),
        ]
        path = self.write_trace(records)
        code = cli_main(["rollouts", path, "--group-size", "4"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
