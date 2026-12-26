import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from agent_loop_contracts import (
    DELETED,
    Branch,
    Checkpoint,
    ForkJoinContract,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    check_fork_join,
    evaluate_fork_join,
    fork_join_contract,
    join_branches,
    seeded_fork_join_cases,
)
from agent_loop_contracts.cli import main as cli_main

BASE = {"balance": 100, "paid": True, "note": "open", "clock": 100}


def checkpoint(**kw):
    values = {
        "run_id": "order-7",
        "next_step": 2,
        "state": dict(BASE),
        "tokens_spent": 800,
        "cost_spent_usd": 0.8,
        "effect_keys": ("charge-1",),
    }
    values.update(kw)
    return Checkpoint.capture(**values)


def rec(before=None, after=None, tool="step", args=None, tokens=100,
        cost=0.1, status="accepted", index=2):
    return {
        "index": index,
        "tool": tool,
        "args": args or {},
        "state_before": dict(BASE) if before is None else before,
        "state_after": dict(BASE) if after is None else after,
        "tokens": tokens,
        "cost_usd": cost,
        "status": status,
    }


class TestMergeVerdict(unittest.TestCase):
    def test_disjoint_writes_merge_clean(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 80}),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(verdict.status, "clean")
        self.assertTrue(verdict.ok)
        self.assertEqual(
            verdict.merged_state,
            {"balance": 80, "paid": True, "note": "done", "clock": 100},
        )
        self.assertEqual(verdict.errors, [])

    def test_write_write_conflict_names_branches_key_values(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 80}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertEqual(verdict.status, "conflict")
        self.assertIsNone(verdict.merged_state)
        finding = verdict.by_kind("write_write")[0]
        self.assertEqual(finding.branches, ("left", "right"))
        self.assertEqual(finding.key, "balance")
        self.assertEqual(
            dict(finding.values), {"left": 80, "right": 70}
        )
        self.assertIn("left=80", finding.message)
        self.assertIn("right=70", finding.message)

    def test_three_way_write_write(self):
        verdict = join_branches(BASE, [
            Branch("a", writes={"balance": 90}),
            Branch("b", writes={"balance": 80}),
            Branch("c", writes={"balance": 80}),
        ])
        finding = verdict.by_kind("write_write")[0]
        self.assertEqual(finding.branches, ("a", "b", "c"))

    def test_convergent_write_merges_once(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"note": "done"}),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["note"], "done")
        self.assertEqual(
            verdict.by_kind("convergent_write")[0].severity, "info"
        )

    def test_delete_against_rewrite_conflicts(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"note": DELETED}),
            Branch("right", writes={"note": "closed"}),
        ])
        self.assertEqual(verdict.status, "conflict")
        self.assertEqual(
            dict(verdict.by_kind("write_write")[0].values)["left"],
            DELETED,
        )

    def test_both_delete_converges(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"note": DELETED}),
            Branch("right", writes={"note": DELETED}),
        ])
        self.assertTrue(verdict.ok)
        self.assertNotIn("note", verdict.merged_state)

    def test_new_key_written_differently_conflicts(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"receipt": "a"}),
            Branch("right", writes={"receipt": "b"}),
        ])
        self.assertEqual(verdict.status, "conflict")

    def test_type_sensitive_values_conflict(self):
        verdict = join_branches({"flag": 0}, [
            Branch("left", writes={"flag": 1}),
            Branch("right", writes={"flag": True}),
        ])
        self.assertEqual(verdict.status, "conflict")

    def test_write_back_to_base_is_not_a_write(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 100}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 70)

    def test_volatile_keys_never_conflict_or_merge(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"clock": 110}),
                Branch("right", writes={"clock": 120}),
            ],
            volatile_keys=("clock",),
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["clock"], 100)

    def test_single_branch_merges_with_info(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 80}),
        ])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 80)
        self.assertEqual(len(verdict.by_kind("single_branch")), 1)

    def test_branch_order_does_not_change_verdict(self):
        branches = [
            Branch("right", writes={"balance": 70}, tokens=50),
            Branch("left", writes={"balance": 80}, tokens=100),
            Branch("mid", writes={"note": "done"}, tokens=25),
        ]
        forward = join_branches(BASE, branches)
        backward = join_branches(BASE, list(reversed(branches)))
        self.assertEqual(forward.status, backward.status)
        self.assertEqual(
            [f.to_dict() for f in forward.findings],
            [f.to_dict() for f in backward.findings],
        )
        self.assertEqual(forward.total_tokens, backward.total_tokens)

    def test_semantic_conflict_is_not_detected(self):
        # Documented limit: different keys whose values only make
        # sense together merge clean here.
        verdict = join_branches(
            {"discount": False, "total": 100},
            [
                Branch("left", writes={"discount": True}),
                Branch("right", writes={"total": 100, "note": "full"}),
            ],
        )
        self.assertTrue(verdict.ok)

    def test_empty_branches_raise(self):
        with self.assertRaises(ValueError):
            join_branches(BASE, [])

    def test_bad_base_raises(self):
        with self.assertRaises(TypeError):
            join_branches("base", [Branch("left")])

    def test_bad_read_write_mode_raises(self):
        with self.assertRaises(ValueError):
            join_branches(BASE, [Branch("left")], read_write="shout")

    def test_check_fork_join_alias(self):
        verdict = check_fork_join(BASE, [Branch("left")])
        self.assertTrue(verdict.ok)

    def test_verdict_to_dict_is_json_serialisable(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"note": DELETED}),
            Branch("right", writes={"note": "closed"}),
        ])
        payload = json.loads(json.dumps(verdict.to_dict()))
        self.assertEqual(payload["status"], "conflict")
        self.assertEqual(
            payload["findings"][0]["values"]["left"], "<deleted>"
        )

    def test_summary_names_verdict_and_totals(self):
        verdict = join_branches(checkpoint(), [
            Branch("left", writes={"balance": 80}, tokens=100),
            Branch("right", writes={"note": "done"}, tokens=50),
        ])
        summary = verdict.summary()
        self.assertIn("verdict: clean", summary)
        self.assertIn("950 total (800 base, counted once)", summary)


class TestResolutionPolicies(unittest.TestCase):
    def test_commutative_delta_merge(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"balance": 90}),
            ],
            commutative_keys=("balance",),
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 70)
        self.assertEqual(len(verdict.by_kind("commutative_merge")), 1)

    def test_commutative_identical_values_still_sum_deltas(self):
        # Declaring a key commutative means deltas sum, even when
        # both branches end at the same value.
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 110}),
                Branch("right", writes={"balance": 110}),
            ],
            commutative_keys=("balance",),
        )
        self.assertEqual(verdict.merged_state["balance"], 120)

    def test_commutative_non_numeric_falls_back_to_conflict(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"note": "a"}),
                Branch("right", writes={"note": "b"}),
            ],
            commutative_keys=("note",),
        )
        self.assertEqual(verdict.status, "conflict")
        self.assertEqual(len(verdict.by_kind("write_write")), 1)

    def test_commutative_delete_falls_back_to_conflict(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": DELETED}),
                Branch("right", writes={"balance": 90}),
            ],
            commutative_keys=("balance",),
        )
        self.assertEqual(verdict.status, "conflict")

    def test_prefer_resolves_and_records(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"balance": 70}),
            ],
            prefer={"balance": "right"},
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 70)
        finding = verdict.by_kind("resolved_write")[0]
        self.assertEqual(finding.detail, "right")
        self.assertEqual(finding.severity, "info")

    def test_prefer_unknown_branch_rejects(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"balance": 70}),
            ],
            prefer={"balance": "middle"},
        )
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("invalid_preference")), 1)

    def test_prefer_branch_that_did_not_write_rejects(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"balance": 70}),
                Branch("mid", writes={"note": "done"}),
            ],
            prefer={"balance": "mid"},
        )
        self.assertEqual(verdict.status, "reject")


class TestReadWrite(unittest.TestCase):
    def test_stale_read_conflicts(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"balance": 100},
                   writes={"note": "checked"}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertEqual(verdict.status, "conflict")
        finding = verdict.by_kind("read_write")[0]
        self.assertEqual(finding.branches, ("left", "right"))
        self.assertEqual(
            dict(finding.values), {"left": 100, "right": 70}
        )

    def test_read_write_warn_merges_with_warning(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", reads={"balance": 100},
                       writes={"note": "checked"}),
                Branch("right", writes={"balance": 70}),
            ],
            read_write="warn",
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 70)
        self.assertEqual(
            verdict.by_kind("read_write")[0].severity, "warn"
        )

    def test_read_write_ignore(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", reads={"balance": 100}),
                Branch("right", writes={"balance": 70}),
            ],
            read_write="ignore",
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.findings, [])

    def test_shared_read_key_exempt(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", reads={"balance": 100}),
                Branch("right", writes={"balance": 70}),
            ],
            shared_read_keys=("balance",),
        )
        self.assertTrue(verdict.ok)

    def test_reader_writing_same_key_is_write_write_only(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"balance": 100},
                   writes={"balance": 80}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertEqual(len(verdict.by_kind("write_write")), 1)
        self.assertEqual(verdict.by_kind("read_write"), [])

    def test_read_of_unchanged_value_is_clean(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"paid": True}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertTrue(verdict.ok)

    def test_read_absent_key_other_branch_adds(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"receipt": DELETED}),
            Branch("right", writes={"receipt": "r-1"}),
        ])
        self.assertEqual(len(verdict.by_kind("read_write")), 1)

    def test_cross_branch_read(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"balance": 70}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertEqual(verdict.status, "conflict")
        finding = verdict.by_kind("cross_branch_read")[0]
        self.assertEqual(finding.branches, ("left", "right"))

    def test_unexplained_read(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"balance": 55}),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(len(verdict.by_kind("unexplained_read")), 1)

    def test_read_own_write_is_clean(self):
        verdict = join_branches(BASE, [
            Branch("left", reads={"balance": 80},
                   writes={"balance": 80}),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertTrue(verdict.ok)

    def test_undeclared_read_is_invisible(self):
        # Documented limit: only declared reads are graded.
        verdict = join_branches(BASE, [
            Branch("left", writes={"note": "checked"}),
            Branch("right", writes={"balance": 70}),
        ])
        self.assertTrue(verdict.ok)


class TestEffects(unittest.TestCase):
    def test_duplicate_key_across_branches(self):
        verdict = join_branches(BASE, [
            Branch("left", effects=("refund-1",)),
            Branch("right", effects=("refund-1",)),
        ])
        self.assertEqual(verdict.status, "conflict")
        finding = verdict.by_kind("duplicate_effect")[0]
        self.assertEqual(finding.detail, "refund-1")
        self.assertEqual(finding.branches, ("left", "right"))

    def test_deduped_key_merges_as_safe_retry(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", effects=("refund-1",)),
                Branch("right", effects=("refund-1",)),
            ],
            deduped_effect_keys=("refund-1",),
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(
            verdict.by_kind("deduped_effect")[0].severity, "info"
        )

    def test_one_key_two_operations_conflicts_even_if_deduped(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", effects=(
                    {"tool": "refund", "args": {"amount": 20},
                     "idempotency_key": "refund-1"},)),
                Branch("right", effects=(
                    {"tool": "refund", "args": {"amount": 30},
                     "idempotency_key": "refund-1"},)),
            ],
            deduped_effect_keys=("refund-1",),
        )
        self.assertEqual(len(verdict.by_kind("effect_key_conflict")), 1)

    def test_checkpoint_effect_reissued(self):
        verdict = join_branches(checkpoint(), [
            Branch("left", effects=("charge-1",)),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(len(verdict.by_kind("duplicate_effect")), 1)

    def test_checkpoint_effect_declared_deduped_is_clean(self):
        verdict = join_branches(
            checkpoint(),
            [
                Branch("left", effects=("charge-1",)),
                Branch("right", writes={"note": "done"}),
            ],
            deduped_effect_keys=("charge-1",),
        )
        self.assertTrue(verdict.ok)

    def test_same_args_different_keys_are_two_effects(self):
        verdict = join_branches(BASE, [
            Branch("left", effects=(
                {"tool": "refund", "args": {"amount": 20},
                 "idempotency_key": "refund-1"},)),
            Branch("right", effects=(
                {"tool": "refund", "args": {"amount": 20},
                 "idempotency_key": "refund-2"},)),
        ])
        self.assertTrue(verdict.ok)

    def test_identical_unkeyed_effects_duplicate(self):
        effect = {"tool": "send_email", "args": {"to": "a@example.net"}}
        verdict = join_branches(BASE, [
            Branch("left", effects=(effect,)),
            Branch("right", effects=(dict(effect),)),
        ])
        self.assertEqual(len(verdict.by_kind("duplicate_effect")), 1)

    def test_duplicate_key_within_one_branch(self):
        verdict = join_branches(BASE, [
            Branch("left", effects=("refund-1", "refund-1")),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(len(verdict.by_kind("duplicate_effect")), 1)


class TestBudget(unittest.TestCase):
    def test_base_spend_counted_once(self):
        verdict = join_branches(checkpoint(), [
            Branch("left", tokens=100, cost_usd=0.1, steps=1),
            Branch("right", tokens=50, cost_usd=0.05, steps=2),
        ])
        self.assertEqual(verdict.total_tokens, 950)
        self.assertAlmostEqual(verdict.total_cost_usd, 0.95)
        self.assertEqual(verdict.total_steps, 5)
        self.assertEqual(verdict.branch_spend["left"]["tokens"], 100)

    def test_token_cap_overrun(self):
        verdict = join_branches(
            checkpoint(),
            [Branch("left", tokens=150), Branch("right", tokens=100)],
            max_total_tokens=1000,
        )
        self.assertEqual(verdict.status, "conflict")
        self.assertEqual(
            verdict.by_kind("budget_overrun")[0].detail, "tokens"
        )

    def test_cost_and_step_caps(self):
        verdict = join_branches(
            checkpoint(),
            [Branch("left", cost_usd=0.3, steps=4),
             Branch("right", steps=1)],
            max_total_cost_usd=1.0,
            max_total_steps=5,
        )
        details = {
            f.detail for f in verdict.by_kind("budget_overrun")
        }
        self.assertEqual(details, {"cost_usd", "steps"})

    def test_totals_exactly_on_cap_pass(self):
        verdict = join_branches(
            checkpoint(),
            [Branch("left", tokens=100), Branch("right", tokens=100)],
            max_total_tokens=1000,
        )
        self.assertTrue(verdict.ok)

    def test_claimed_total_double_counts_base(self):
        verdict = join_branches(
            checkpoint(),
            [
                Branch("left", tokens=100, cumulative_tokens=900),
                Branch("right", tokens=150, cumulative_tokens=950),
            ],
            claimed_total_tokens=1850,
        )
        self.assertEqual(verdict.status, "reject")
        finding = verdict.by_kind("budget_double_count")[0]
        self.assertIn("1850", finding.message)
        self.assertIn("1050", finding.message)

    def test_claimed_total_wrong_without_double_count_shape(self):
        verdict = join_branches(
            checkpoint(),
            [Branch("left", tokens=100), Branch("right", tokens=50)],
            claimed_total_tokens=999,
        )
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(
            len(verdict.by_kind("claimed_total_mismatch")), 1
        )

    def test_claimed_total_correct_is_clean(self):
        verdict = join_branches(
            checkpoint(),
            [Branch("left", tokens=100), Branch("right", tokens=50)],
            claimed_total_tokens=950,
        )
        self.assertTrue(verdict.ok)

    def test_cumulative_counters_converted(self):
        verdict = join_branches(
            checkpoint(),
            [
                Branch("left", cumulative_tokens=900),
                Branch("right", cumulative_tokens=950),
            ],
            claimed_total_tokens=1050,
        )
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.total_tokens, 1050)
        self.assertEqual(verdict.branch_spend["left"]["tokens"], 100)

    def test_cumulative_counter_reset_rejects(self):
        verdict = join_branches(checkpoint(), [
            Branch("left", tokens=100, cumulative_tokens=100),
            Branch("right", tokens=50),
        ])
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("budget_reset")), 1)

    def test_cumulative_mismatch_is_spend_mismatch(self):
        verdict = join_branches(checkpoint(), [
            Branch("left", tokens=100, cumulative_tokens=999),
            Branch("right", tokens=50),
        ])
        self.assertEqual(len(verdict.by_kind("spend_mismatch")), 1)

    def test_duplicate_step_id_rejects(self):
        verdict = join_branches(BASE, [
            Branch("left", step_ids=("step-1",)),
            Branch("right", step_ids=("step-1",)),
        ])
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("duplicate_step_id")), 1)


class TestBranchIntegrity(unittest.TestCase):
    def test_duplicate_branch_name_rejects(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 80}),
            Branch("left", writes={"note": "done"}),
        ])
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("duplicate_branch")), 1)

    def test_tampered_checkpoint_rejects(self):
        tampered = Checkpoint.from_dict(
            dict(checkpoint().to_dict(), state=dict(BASE, balance=60))
        )
        verdict = join_branches(tampered, [
            Branch("left", writes={"note": "done"}),
            Branch("right", writes={"balance": 80}),
        ])
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("checkpoint_tampered")), 1)

    def test_branch_forked_elsewhere_rejects(self):
        verdict = join_branches(BASE, [
            Branch.from_records("left", [
                rec(before=dict(BASE, balance=60),
                    after=dict(BASE, balance=20)),
            ]),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("fork_state_drift")), 1)

    def test_state_discontinuity_rejects(self):
        verdict = join_branches(BASE, [
            Branch.from_records("left", [
                rec(after=dict(BASE, balance=80)),
                rec(before=dict(BASE, balance=60),
                    after=dict(BASE, balance=20), index=3),
            ]),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(
            len(verdict.by_kind("state_discontinuity")), 1
        )

    def test_final_state_derives_writes(self):
        verdict = join_branches(BASE, [
            Branch.from_final_state(
                "left", {"balance": 80, "paid": True, "clock": 100}
            ),
            Branch("right", writes={"receipt": "r-1"}),
        ])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 80)
        self.assertNotIn("note", verdict.merged_state)

    def test_final_state_mismatch_rejects(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 80},
                   final_state=dict(BASE, balance=60)),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(
            len(verdict.by_kind("branch_state_mismatch")), 1
        )

    def test_explicit_write_disagreeing_with_records_rejects(self):
        verdict = join_branches(BASE, [
            Branch("left", writes={"balance": 60}, records=(
                rec(after=dict(BASE, balance=80)),
            )),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(
            len(verdict.by_kind("branch_write_mismatch")), 1
        )

    def test_explicit_spend_disagreeing_with_records(self):
        verdict = join_branches(BASE, [
            Branch("left", tokens=999, records=(
                rec(after=dict(BASE, balance=80), tokens=100),
            )),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertEqual(len(verdict.by_kind("spend_mismatch")), 1)

    def test_records_derive_writes_reads_effects_spend(self):
        verdict = join_branches(BASE, [
            Branch.from_records("left", [
                rec(tool="refund",
                    args={"idempotency_key": "refund-1",
                          "reads": ["paid"]},
                    after=dict(BASE, balance=80), tokens=100),
            ]),
            Branch.from_records("right", [
                rec(tool="refund",
                    args={"idempotency_key": "refund-1"},
                    after=dict(BASE, note="done"), tokens=50),
            ]),
        ])
        self.assertEqual(verdict.total_tokens, 150)
        self.assertEqual(len(verdict.by_kind("duplicate_effect")), 1)
        self.assertEqual(verdict.branch_writes["left"],
                         {"balance": 80})

    def test_declared_writes_in_record_args(self):
        verdict = join_branches(BASE, [
            Branch.from_records("left", [
                rec(args={"writes": {"balance": 80},
                          "reads": {"paid": True}}),
            ]),
            Branch("right", writes={"note": "done"}),
        ])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.merged_state["balance"], 80)

    def test_denied_records_do_not_write_or_spend(self):
        verdict = join_branches(BASE, [
            Branch.from_records("left", [
                rec(after=dict(BASE, balance=80), tokens=100,
                    status="denied"),
            ]),
            Branch("right", writes={"balance": 70}, tokens=50),
        ])
        self.assertTrue(verdict.ok)
        self.assertEqual(verdict.total_tokens, 50)

    def test_claimed_merged_state_correct(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"note": "done"}),
            ],
            claimed_merged_state=dict(BASE, balance=80, note="done"),
        )
        self.assertTrue(verdict.ok)

    def test_claimed_merged_state_wrong_rejects(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"note": "done"}),
            ],
            claimed_merged_state=dict(BASE, balance=80),
        )
        self.assertEqual(verdict.status, "reject")
        finding = verdict.by_kind("claimed_merge_mismatch")[0]
        self.assertEqual(finding.detail, "note")

    def test_claimed_merge_despite_conflict_rejects(self):
        verdict = join_branches(
            BASE,
            [
                Branch("left", writes={"balance": 80}),
                Branch("right", writes={"balance": 70}),
            ],
            claimed_merged_state=dict(BASE, balance=70),
        )
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("write_write")), 1)
        self.assertEqual(
            len(verdict.by_kind("claimed_merge_mismatch")), 1
        )

    def test_branch_validation(self):
        with self.assertRaises(ValueError):
            Branch("")
        with self.assertRaises(ValueError):
            Branch("left", tokens=-1)
        with self.assertRaises(ValueError):
            Branch("left", reads=["balance"])
        with self.assertRaises(ValueError):
            Branch.from_dict({"name": "left", "bogus": 1})

    def test_branch_dict_roundtrip_with_deletion(self):
        branch = Branch(
            "left",
            writes={"note": DELETED, "balance": 80},
            reads={"paid": True},
            effects=("refund-1",),
            tokens=100,
        )
        restored = Branch.from_dict(
            json.loads(json.dumps(branch.to_dict()))
        )
        self.assertEqual(restored.writes["note"], DELETED)
        self.assertEqual(restored.writes["balance"], 80)
        self.assertEqual(restored.reads, (("paid", True),))
        self.assertEqual(restored.tokens, 100)


def branch_step(writes_by_index, join_state=None):
    def step(state, i):
        if i in writes_by_index:
            branch, writes = writes_by_index[i]
            state.update(writes)
            return StepOutcome(
                state, tool="work",
                args={"branch": branch, "writes": writes},
                tokens=100,
            )
        state["merged"] = True
        return StepOutcome(
            state, tool="join",
            args={"merged_state": join_state},
            tokens=10, done=True,
        )

    return step


class TestTrajectoryContract(unittest.TestCase):
    BASE_STATE = {"balance": 100, "left_done": False,
                  "right_done": False, "merged": False}

    def test_conflicting_join_rolls_back(self):
        config = LoopConfig(trajectory_contracts=[
            fork_join_contract(dict(self.BASE_STATE)),
        ])
        step = branch_step(
            {0: ("left", {"balance": 80, "left_done": True}),
             1: ("right", {"balance": 70, "right_done": True})},
            join_state={"balance": 70, "left_done": True,
                        "right_done": True, "merged": False},
        )
        result = LoopRunner(config).run(step, dict(self.BASE_STATE))
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["merged"])
        self.assertIn("write key 'balance'",
                      result.violations[0].message)

    def test_disjoint_join_stands(self):
        config = LoopConfig(trajectory_contracts=[
            fork_join_contract(dict(self.BASE_STATE)),
        ])
        step = branch_step(
            {0: ("left", {"left_done": True}),
             1: ("right", {"right_done": True})},
            join_state={"balance": 100, "left_done": True,
                        "right_done": True, "merged": False},
        )
        result = LoopRunner(config).run(step, dict(self.BASE_STATE))
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.final_state["merged"])

    def test_write_write_can_converge_before_join(self):
        config = LoopConfig(trajectory_contracts=[
            fork_join_contract(dict(self.BASE_STATE)),
        ])
        step = branch_step(
            {0: ("left", {"balance": 80}),
             1: ("right", {"balance": 70}),
             2: ("right", {"balance": 80})},
            join_state={"balance": 80, "left_done": False,
                        "right_done": False, "merged": False},
        )
        result = LoopRunner(config).run(step, dict(self.BASE_STATE))
        self.assertEqual(result.status, "completed")

    def test_duplicate_effect_fails_before_join(self):
        def step(state, i):
            branch = "left" if i == 0 else "right"
            return StepOutcome(
                state, tool="refund",
                args={"branch": branch, "writes": {},
                      "idempotency_key": "refund-1"},
                tokens=100, done=i >= 1,
            )

        config = LoopConfig(trajectory_contracts=[
            fork_join_contract(dict(self.BASE_STATE)),
        ])
        result = LoopRunner(config).run(step, dict(self.BASE_STATE))
        self.assertEqual(result.status, "violation")
        self.assertIn("refund-1", result.violations[0].message)

    def test_stale_read_fails_before_join(self):
        def step(state, i):
            if i == 0:
                return StepOutcome(
                    state, tool="check",
                    args={"branch": "left",
                          "reads": {"balance": 100},
                          "writes": {"left_done": True}},
                    tokens=100,
                )
            state["balance"] = 70
            return StepOutcome(
                state, tool="refund",
                args={"branch": "right", "writes": {"balance": 70}},
                tokens=100, done=True,
            )

        config = LoopConfig(trajectory_contracts=[
            fork_join_contract(dict(self.BASE_STATE)),
        ])
        result = LoopRunner(config).run(step, dict(self.BASE_STATE))
        self.assertEqual(result.status, "violation")
        self.assertIn("decided from it", result.violations[0].message)

    def test_single_branch_prefix_is_pending(self):
        contract = fork_join_contract(dict(self.BASE_STATE))
        self.assertIsNone(contract.grade([
            rec(args={"branch": "left", "writes": {"balance": 80}}),
        ]))
        self.assertIsNone(contract.check([
            rec(args={"branch": "left", "writes": {"balance": 80}}),
        ]))

    def test_join_with_no_branches_rejects(self):
        contract = fork_join_contract(dict(self.BASE_STATE))
        verdict = contract.grade([
            rec(tool="join", args={"merged_state": dict(self.BASE_STATE)}),
        ])
        self.assertEqual(verdict.status, "reject")
        self.assertEqual(len(verdict.by_kind("empty_join")), 1)

    def test_steps_after_join_are_not_regraded(self):
        contract = fork_join_contract(dict(self.BASE_STATE))
        records = [
            rec(args={"branch": "left",
                      "writes": {"left_done": True}}),
            rec(args={"branch": "right",
                      "writes": {"right_done": True}}),
            rec(tool="join", args={"merged_state": {
                "balance": 100, "left_done": True,
                "right_done": True, "merged": False}}),
            rec(args={"branch": "left", "writes": {"balance": 1}}),
        ]
        self.assertTrue(contract.grade(records).ok)

    def test_contract_dict_roundtrip(self):
        contract = fork_join_contract(
            checkpoint(),
            max_total_tokens=1000,
            commutative_keys=("balance",),
            prefer={"note": "left"},
        )
        restored = ForkJoinContract.from_dict(
            json.loads(json.dumps(contract.to_dict()))
        )
        self.assertEqual(restored.name, "fork_join(order-7@2)")
        self.assertEqual(restored.max_total_tokens, 1000)
        self.assertEqual(restored.commutative_keys, ("balance",))
        self.assertEqual(dict(restored.prefer), {"note": "left"})


class TestSeededCases(unittest.TestCase):
    def test_seeded_cases_all_correct(self):
        result = evaluate_fork_join()
        self.assertEqual(result["planted_total"], 12)
        self.assertEqual(result["planted_detected"], 12)
        self.assertEqual(result["clean_total"], 12)
        self.assertEqual(result["clean_false_positives"], 0)

    def test_seeded_case_names_unique(self):
        names = [c["name"] for c in seeded_fork_join_cases()]
        self.assertEqual(len(names), len(set(names)))


class TestCli(unittest.TestCase):
    def _write(self, directory, name, payload):
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        return path

    def _run(self, argv):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = cli_main(argv)
        return code, out.getvalue()

    def test_fork_join_command_clean_and_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            clean = self._write(directory, "clean.json", {
                "base_state": dict(BASE),
                "branches": {
                    "left": {"writes": {"balance": 80}},
                    "right": {"writes": {"note": "done"}},
                },
            })
            conflict = self._write(directory, "conflict.json", {
                "checkpoint": checkpoint().to_dict(),
                "branches": [
                    {"name": "left", "writes": {"balance": 80},
                     "tokens": 100, "cumulative_tokens": 900},
                    {"name": "right", "writes": {"balance": 70},
                     "tokens": 150, "cumulative_tokens": 950},
                ],
                "claimed_total_tokens": 1850,
            })
            code, out = self._run(["fork-join", clean])
            self.assertEqual(code, 0)
            self.assertIn("verdict: clean", out)
            code, out = self._run(
                ["fork-join", conflict, "--max-total-tokens", "1000",
                 "--json"]
            )
            self.assertEqual(code, 1)
            payload = json.loads(out)
            self.assertEqual(payload["status"], "reject")
            kinds = {f["kind"] for f in payload["findings"]}
            self.assertIn("write_write", kinds)
            self.assertIn("budget_double_count", kinds)

    def test_fork_join_command_bad_file(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = self._write(directory, "bad.json", {"branches": {}})
            code, _ = self._run(["fork-join", bad])
            self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
