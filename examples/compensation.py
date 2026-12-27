"""Compensation (saga) contract example.

A charge and a stock reservation commit, then the shipment step
fails. The ledger refuses an effect with no declared undo before
it applies, runs the compensations in strict reverse order, and
reports a failed refund distinctly instead of swallowing it. A
second, clean saga completes having run zero compensations. The
seeded cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    EffectPlan,
    SagaLedger,
    declare_effect,
    evaluate_compensations,
)


def main():
    charge = declare_effect(
        "charge", {"amount": 50, "account": "a1"},
        compensation_tool="refund",
        compensation_args={"amount": 50, "account": "a1",
                           "idempotency_key": "refund-1"},
        compensation_idempotent=True, effect_id="charge-1")
    reserve = declare_effect(
        "reserve_stock", {"sku": "s1", "qty": 2},
        compensation_tool="release_stock",
        compensation_args={"sku": "s1", "qty": 2,
                           "idempotency_key": "release-1"},
        compensation_idempotent=True, effect_id="reserve-1")

    attempts = {"refund": 0}

    def handler(plan):
        print("compensating %s via %s"
              % (plan.effect_id, plan.compensation_tool))
        if plan.compensation_tool == "refund":
            attempts["refund"] += 1
            if attempts["refund"] == 1:
                raise RuntimeError("refund gateway down")

    ledger = SagaLedger(handlers=handler)
    bare = EffectPlan(effect_id="ship-1", tool="ship",
                      args={"order": "o1"})
    refused = ledger.commit(bare)
    print("ship with no declared undo: allowed=%s [%s]"
          % (refused.allowed, refused.kind))
    for plan in (charge, reserve):
        decision = ledger.commit(plan)
        print("commit %s: allowed=%s [%s]"
              % (plan.effect_id, decision.allowed, decision.kind))
    print("shipment failed, rolling back")
    report = ledger.rollback(reason="shipment failed")
    print(report.summary())
    print("retrying only what is still owed:", ledger.pending_ids)
    print(ledger.rollback().summary())

    clean = SagaLedger(handlers=handler)
    clean.commit(charge)
    clean.commit(reserve)
    done = clean.complete()
    print("clean run verdict: %s, compensations run: %d"
          % (done.verdict, len(done.compensation_order)))
    print("seeded:", evaluate_compensations())


if __name__ == "__main__":
    main()
