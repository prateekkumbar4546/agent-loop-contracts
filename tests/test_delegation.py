import json
import os
import tempfile
import unittest

from agent_loop_contracts import (
    DelegationContract,
    DelegationGrant,
    LoopConfig,
    LoopRunner,
    StepOutcome,
    check_delegation,
    delegation_contract,
    evaluate_delegation,
    seeded_delegation_cases,
)
from agent_loop_contracts.cli import main as cli_main


def rec(tool, args=None, tokens=0, cost=0.0, status="accepted"):
    return {
        "tool": tool,
        "args": args or {},
        "state_before": {},
        "state_after": {},
        "tokens": tokens,
        "cost_usd": cost,
        "status": status,
    }


def root_grant(**kw):
    values = {
        "name": "root",
        "tools": ["search", "summarize", "send_email"],
        "denied_tools": ["delete_record"],
        "max_tokens": 1000,
        "max_depth": 2,
    }
    values.update(kw)
    return DelegationGrant(**values)


def child_grant(name="researcher", **kw):
    values = {
        "name": name,
        "tools": ["search"],
        "denied_tools": ["delete_record"],
        "max_tokens": 400,
        "max_depth": 2,
    }
    values.update(kw)
    return DelegationGrant(**values)


def delegate(delegatee="researcher", grant=None, actor=None, tokens=0,
             status="accepted", **extra):
    args = {
        "delegatee": delegatee,
        "grant": (grant or child_grant(delegatee)).to_dict(),
    }
    if actor is not None:
        args["actor"] = actor
    args.update(extra)
    return rec("delegate", args, tokens=tokens, status=status)


def contract(**kw):
    return delegation_contract(root_grant(**kw))


def kinds(report):
    return [f.kind for f in report.findings]


class TestGrantConstruction(unittest.TestCase):
    def test_defaults_allow_one_level(self):
        grant = DelegationGrant()
        self.assertEqual(grant.name, "root")
        self.assertEqual(grant.max_depth, 1)
        self.assertIsNone(grant.tools)

    def test_single_tool_string_accepted(self):
        grant = DelegationGrant(tools="search", denied_tools="delete_record")
        self.assertEqual(grant.tools, frozenset({"search"}))
        self.assertEqual(grant.denied_tools, frozenset({"delete_record"}))

    def test_negative_cap_rejected(self):
        with self.assertRaises(ValueError):
            DelegationGrant(max_tokens=-1)

    def test_fractional_token_cap_rejected(self):
        with self.assertRaises(ValueError):
            DelegationGrant(max_tokens=10.5)

    def test_bool_cap_rejected(self):
        with self.assertRaises(ValueError):
            DelegationGrant(max_cost_usd=True)

    def test_negative_depth_rejected(self):
        with self.assertRaises(ValueError):
            DelegationGrant(max_depth=-1)

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            DelegationGrant(name="")

    def test_bad_tool_rejected(self):
        with self.assertRaises(ValueError):
            DelegationGrant(tools=["search", ""])

    def test_round_trip(self):
        grant = root_grant(max_steps=20, max_cost_usd=1.5,
                           expires_after_steps=30)
        self.assertEqual(DelegationGrant.from_dict(grant.to_dict()), grant)

    def test_from_dict_rejects_unknown_field(self):
        with self.assertRaises(ValueError):
            DelegationGrant.from_dict({"name": "x", "surprise": 1})

    def test_from_dict_rejects_non_dict(self):
        with self.assertRaises(ValueError):
            DelegationGrant.from_dict("root")


class TestAttenuate(unittest.TestCase):
    def test_narrowing_child_inherits_rest(self):
        child = root_grant().attenuate("researcher", tools=["search"],
                                       max_tokens=400)
        self.assertEqual(child.name, "researcher")
        self.assertEqual(child.denied_tools, frozenset({"delete_record"}))
        self.assertEqual(child.max_depth, 2)

    def test_denied_tools_union_not_replace(self):
        child = root_grant().attenuate(denied_tools=["charge"])
        self.assertEqual(
            child.denied_tools, frozenset({"delete_record", "charge"})
        )

    def test_widening_tools_raises(self):
        with self.assertRaises(ValueError):
            root_grant(tools=["search"]).attenuate(
                tools=["search", "send_email"]
            )

    def test_unrestricted_tools_raise(self):
        with self.assertRaises(ValueError):
            root_grant().attenuate(tools=None)

    def test_raising_cap_raises(self):
        with self.assertRaises(ValueError):
            root_grant().attenuate(max_tokens=2000)

    def test_uncapping_raises(self):
        with self.assertRaises(ValueError):
            root_grant().attenuate(max_tokens=None)

    def test_finite_cap_under_uncapped_parent_ok(self):
        child = DelegationGrant().attenuate(max_tokens=100)
        self.assertEqual(child.max_tokens, 100)

    def test_unknown_field_raises(self):
        with self.assertRaises(ValueError):
            root_grant().attenuate(surprise=1)


class TestContractConstruction(unittest.TestCase):
    def test_name_names_root_and_depth(self):
        self.assertEqual(contract().name, "delegation(root,depth<=2)")

    def test_custom_name(self):
        spec = delegation_contract(root_grant(), name="tree_rules")
        self.assertEqual(spec.name, "tree_rules")

    def test_round_trip(self):
        spec = contract()
        clone = DelegationContract.from_dict(spec.to_dict())
        self.assertEqual(clone.grant, spec.grant)
        self.assertEqual(clone.delegate_tools, spec.delegate_tools)
        self.assertEqual(clone.name, spec.name)

    def test_empty_delegate_tools_rejected(self):
        with self.assertRaises(ValueError):
            delegation_contract(root_grant(), delegate_tools=[])

    def test_check_rejects_plain_contracts(self):
        from agent_loop_contracts import tool_before

        with self.assertRaises(TypeError):
            check_delegation([], [tool_before("a", "b")])


class TestAttenuationFindings(unittest.TestCase):
    def test_tools_widened(self):
        report = check_delegation(
            [delegate(grant=child_grant(tools=["search", "charge"]))],
            [contract()],
        )
        self.assertIn("grant_widened", kinds(report))
        self.assertFalse(report.ok)

    def test_unrestricted_child_tools_widen(self):
        report = check_delegation(
            [delegate(grant=child_grant(tools=None))], [contract()]
        )
        self.assertIn("grant_widened", kinds(report))

    def test_cap_widened_and_overcommitted(self):
        report = check_delegation(
            [delegate(grant=child_grant(max_tokens=5000))], [contract()]
        )
        self.assertIn("grant_widened", kinds(report))
        self.assertIn("budget_overcommit", kinds(report))

    def test_uncapped_child_under_capped_parent_widens(self):
        report = check_delegation(
            [delegate(grant=child_grant(max_tokens=None))], [contract()]
        )
        self.assertIn("grant_widened", kinds(report))

    def test_dropped_denial_widens(self):
        report = check_delegation(
            [delegate(grant=child_grant(denied_tools=[]))], [contract()]
        )
        self.assertIn("grant_widened", kinds(report))

    def test_depth_cap_widened(self):
        report = check_delegation(
            [delegate(grant=child_grant(max_depth=5))], [contract()]
        )
        self.assertIn("grant_widened", kinds(report))

    def test_child_outliving_parent_widens(self):
        spec = delegation_contract(root_grant(expires_after_steps=3))
        report = check_delegation(
            [
                rec("search", tokens=1),
                rec("search", tokens=1),
                delegate(grant=child_grant(expires_after_steps=3)),
            ],
            [spec],
        )
        widened = report.by_kind("grant_widened")
        self.assertTrue(any(f.detail == "expiry" for f in widened))

    def test_child_expiring_with_parent_is_clean(self):
        spec = delegation_contract(root_grant(expires_after_steps=5))
        report = check_delegation(
            [delegate(grant=child_grant(expires_after_steps=4))], [spec]
        )
        self.assertTrue(report.ok, report.summary())


class TestReservation(unittest.TestCase):
    def test_sibling_overcommit(self):
        report = check_delegation(
            [
                delegate(grant=child_grant(max_tokens=700)),
                delegate("writer", child_grant("writer", max_tokens=700)),
            ],
            [contract()],
        )
        self.assertEqual(kinds(report), ["budget_overcommit"])
        self.assertEqual(report.findings[0].delegatee, "writer")

    def test_siblings_that_fit_are_clean(self):
        report = check_delegation(
            [
                delegate(grant=child_grant(max_tokens=500)),
                delegate("writer", child_grant("writer", max_tokens=500)),
            ],
            [contract()],
        )
        self.assertTrue(report.ok, report.summary())

    def test_parent_spending_reserved_budget(self):
        report = check_delegation(
            [
                delegate(grant=child_grant(max_tokens=800)),
                rec("search", tokens=300),
            ],
            [contract()],
        )
        self.assertEqual(kinds(report), ["budget_exceeded"])
        self.assertIn("reserved", report.findings[0].message)

    def test_parent_spending_unreserved_budget_is_clean(self):
        report = check_delegation(
            [
                delegate(grant=child_grant(max_tokens=800)),
                rec("search", tokens=200),
                rec("search", {"actor": "researcher"}, tokens=800),
            ],
            [contract()],
        )
        self.assertTrue(report.ok, report.summary())

    def test_child_spend_rolls_up_to_root(self):
        report = check_delegation(
            [
                delegate(grant=child_grant(max_tokens=400)),
                rec("search", {"actor": "researcher"}, tokens=250),
            ],
            [contract()],
        )
        self.assertEqual(report.actors["root"]["subtree_tokens"], 250)
        self.assertEqual(report.actors["root"]["own_tokens"], 0)
        self.assertEqual(report.actors["researcher"]["own_tokens"], 250)

    def test_cost_reservation(self):
        spec = delegation_contract(root_grant(max_cost_usd=1.0))
        report = check_delegation(
            [
                delegate(grant=child_grant(max_cost_usd=0.7)),
                delegate(
                    "writer", child_grant("writer", max_cost_usd=0.7)
                ),
            ],
            [spec],
        )
        self.assertIn("budget_overcommit", kinds(report))
        self.assertEqual(
            report.by_kind("budget_overcommit")[0].detail, "cost_usd"
        )

    def test_step_reservation(self):
        spec = delegation_contract(root_grant(max_steps=3))
        report = check_delegation(
            [delegate(grant=child_grant(max_steps=3))], [spec]
        )
        # The delegation step itself is one of the root steps, so
        # only two remain to promise.
        self.assertIn("budget_overcommit", kinds(report))


class TestRuntimeScope(unittest.TestCase):
    def test_tool_out_of_scope(self):
        report = check_delegation(
            [
                delegate(),
                rec("send_email", {"actor": "researcher"}, tokens=10),
            ],
            [contract()],
        )
        self.assertEqual(kinds(report), ["tool_out_of_scope"])

    def test_denied_tool_beats_allowed_list(self):
        spec = delegation_contract(root_grant(tools=None))
        report = check_delegation(
            [
                delegate(grant=child_grant(tools=None)),
                rec("delete_record", {"actor": "researcher"}),
            ],
            [spec],
        )
        self.assertEqual(kinds(report), ["denied_tool"])

    def test_delegate_tool_need_not_be_in_tool_list(self):
        spec = delegation_contract(root_grant(tools=["search"]))
        report = check_delegation(
            [delegate(), rec("search", {"actor": "researcher"})], [spec]
        )
        self.assertTrue(report.ok, report.summary())

    def test_denied_delegate_tool_blocks(self):
        spec = delegation_contract(
            root_grant(denied_tools=["delete_record", "delegate"])
        )
        report = check_delegation([delegate()], [spec])
        self.assertIn("denied_tool", kinds(report))

    def test_unknown_actor(self):
        report = check_delegation(
            [rec("search", {"actor": "ghost"})], [contract()]
        )
        self.assertEqual(kinds(report), ["unknown_actor"])

    def test_expired_grant_and_boundary(self):
        grant = child_grant(expires_after_steps=1)
        on_time = check_delegation(
            [delegate(grant=grant), rec("search", {"actor": "researcher"})],
            [contract()],
        )
        self.assertTrue(on_time.ok, on_time.summary())
        late = check_delegation(
            [
                delegate(grant=grant),
                rec("search"),
                rec("search", {"actor": "researcher"}),
            ],
            [contract()],
        )
        self.assertEqual(kinds(late), ["expired_grant"])

    def test_child_budget_exceeded(self):
        report = check_delegation(
            [
                delegate(),
                rec("search", {"actor": "researcher"}, tokens=401),
            ],
            [contract()],
        )
        self.assertIn("budget_exceeded", kinds(report))

    def test_exactly_at_cap_is_clean(self):
        report = check_delegation(
            [
                delegate(),
                rec("search", {"actor": "researcher"}, tokens=400),
            ],
            [contract()],
        )
        self.assertTrue(report.ok, report.summary())

    def test_depth_exceeded(self):
        spec = delegation_contract(root_grant(max_depth=1))
        report = check_delegation(
            [
                delegate(grant=child_grant(max_depth=1)),
                delegate(
                    "helper",
                    child_grant("helper", max_depth=1, max_tokens=100),
                    actor="researcher",
                ),
            ],
            [spec],
        )
        self.assertEqual(kinds(report), ["depth_exceeded"])

    def test_self_delegation(self):
        report = check_delegation(
            [delegate("root", root_grant())], [contract()]
        )
        self.assertIn("self_delegation", kinds(report))

    def test_actor_redefinition_keeps_original(self):
        report = check_delegation(
            [
                delegate(),
                delegate(grant=child_grant(tools=["search", "send_email"])),
                rec("send_email", {"actor": "researcher"}),
            ],
            [contract()],
        )
        self.assertIn("actor_redefinition", kinds(report))
        self.assertIn("tool_out_of_scope", kinds(report))

    def test_identical_redelegation_is_retry(self):
        report = check_delegation(
            [
                delegate(),
                delegate(),
                rec("search", {"actor": "researcher"}, tokens=10),
            ],
            [contract()],
        )
        self.assertTrue(report.ok, report.summary())

    def test_malformed_grant(self):
        bad = rec("delegate", {"delegatee": "researcher", "grant": "all"})
        report = check_delegation([bad], [contract()])
        self.assertEqual(kinds(report), ["malformed_delegation"])

    def test_missing_delegatee(self):
        bad = rec("delegate", {"grant": child_grant().to_dict()})
        report = check_delegation([bad], [contract()])
        self.assertEqual(kinds(report), ["malformed_delegation"])

    def test_recorded_depth_mismatch(self):
        report = check_delegation(
            [delegate(depth=3)], [contract()]
        )
        self.assertIn("malformed_delegation", kinds(report))

    def test_recorded_parent_mismatch(self):
        report = check_delegation(
            [
                delegate(),
                rec(
                    "search",
                    {"actor": "researcher", "parent": "somebody"},
                ),
            ],
            [contract()],
        )
        self.assertIn("malformed_delegation", kinds(report))

    def test_bad_spend_fails_closed(self):
        report = check_delegation(
            [rec("search", tokens=-5)], [contract()]
        )
        self.assertEqual(kinds(report), ["malformed_delegation"])

    def test_violated_steps_do_not_delegate_or_spend(self):
        records = [
            delegate(status="accepted"),
            rec("send_email", {"actor": "researcher"}, status="violated"),
        ]
        records[0]["status"] = "violated"
        report = check_delegation(records, [contract()])
        self.assertEqual(report.steps_checked, 0)
        self.assertTrue(report.ok)

    def test_warn_severity_reports_but_ok(self):
        spec = delegation_contract(root_grant(), severity="warn")
        report = check_delegation(
            [rec("search", {"actor": "ghost"})], [spec]
        )
        self.assertTrue(report.ok)
        self.assertEqual(len(report.findings), 1)
        self.assertIsNotNone(spec.check([rec("search", {"actor": "ghost"})]))


class TestRunnerAndCli(unittest.TestCase):
    def test_runner_rolls_back_out_of_scope_child(self):
        def agent(state, i):
            if i == 0:
                state["delegated"] = True
                return StepOutcome(
                    state,
                    tool="delegate",
                    args={
                        "delegatee": "researcher",
                        "grant": child_grant().to_dict(),
                    },
                    tokens=10,
                )
            state["sent"] = True
            return StepOutcome(
                state,
                tool="send_email",
                args={"actor": "researcher"},
                tokens=10,
                done=True,
            )

        config = LoopConfig(trajectory_contracts=[contract()])
        result = LoopRunner(config).run(
            agent, {"delegated": False, "sent": False}
        )
        self.assertEqual(result.status, "violation")
        self.assertFalse(result.final_state["sent"])
        self.assertTrue(result.rollback_verified)

    def test_runner_clean_child_completes(self):
        def agent(state, i):
            if i == 0:
                state["delegated"] = True
                return StepOutcome(
                    state,
                    tool="delegate",
                    args={
                        "delegatee": "researcher",
                        "grant": child_grant().to_dict(),
                    },
                    tokens=10,
                )
            state["found"] = True
            return StepOutcome(
                state,
                tool="search",
                args={"actor": "researcher"},
                tokens=100,
                done=True,
            )

        config = LoopConfig(trajectory_contracts=[contract()])
        result = LoopRunner(config).run(
            agent, {"delegated": False, "found": False}
        )
        self.assertEqual(result.status, "completed")

    def test_cli_delegation_exit_codes(self):
        trace = {
            "records": [
                delegate(),
                rec("send_email", {"actor": "researcher"}, tokens=10),
            ]
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as handle:
            json.dump(trace, handle)
            path = handle.name
        try:
            code = cli_main(
                [
                    "delegation",
                    path,
                    "--tools",
                    "search,summarize,send_email",
                    "--denied-tools",
                    "delete_record",
                    "--max-tokens",
                    "1000",
                    "--max-depth",
                    "2",
                ]
            )
            self.assertEqual(code, 1)
            clean = {"records": [rec("search", tokens=10)]}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(clean, handle)
            code = cli_main(
                ["delegation", path, "--tools", "search", "--json"]
            )
            self.assertEqual(code, 0)
        finally:
            os.unlink(path)


class TestSeededCases(unittest.TestCase):
    def test_seeded_cases_all_caught_no_false_positives(self):
        result = evaluate_delegation()
        self.assertEqual(result["planted_total"], 10)
        self.assertEqual(result["planted_detected"], 10)
        self.assertEqual(result["clean_total"], 10)
        self.assertEqual(result["clean_false_positives"], 0)

    def test_seeded_case_names_unique(self):
        names = [c["name"] for c in seeded_delegation_cases()]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
