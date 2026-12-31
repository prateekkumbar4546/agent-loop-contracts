"""Continuous batching contract example.

Three requests arrive for a scheduler running two
sequences and sixteen batched tokens per step, with
strict first come first served admission, a starvation
bound, and work conservation declared. Admitting the
second and third arrivals ahead of the first is refused
by name, admitting the head of the queue is accepted, a
preempted request decoding before its context is rebuilt
is refused, and a faithful resume is accepted. The
seeded cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    BatchingLedger,
    BatchingPolicy,
    evaluate_batching,
)


def build():
    return BatchingLedger(BatchingPolicy(
        max_running=2,
        max_batched_tokens=16,
        max_wait_steps=4,
        max_bypass=0,
        require_work_conserving=True,
        chunked_prefill=True,
        preemption_mode="recompute",
        require_preempted_first=True,
        max_preemptions_per_request=2,
        model_version="model-v3"))


def prefill(rid, tokens):
    return {"request_id": rid, "phase": "prefill",
            "tokens": tokens}


def decode(rid):
    return {"request_id": rid, "phase": "decode",
            "tokens": 1}


def main():
    ledger = build()
    for rid in ("req-a", "req-b", "req-c"):
        ledger.verify_arrival(
            rid, 0, 4, model_version="model-v3")

    decision = ledger.verify_step(
        0, [prefill("req-b", 4), prefill("req-c", 4)],
        model_version="model-v3")
    print("queue jumped: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_step(
        0, [prefill("req-a", 4), prefill("req-b", 4)],
        model_version="model-v3")
    print("head of queue first: allowed=%s [%s] "
          "%d running, %d waiting"
          % (decision.allowed, decision.kind,
             decision.running, decision.waiting))

    ledger.verify_step(
        1, [decode("req-a"), decode("req-b")],
        finished=[{"request_id": "req-a",
                   "output_tokens": 1}],
        model_version="model-v3")
    decision = ledger.verify_step(
        2, [prefill("req-c", 4), decode("req-b")],
        model_version="model-v3")
    print("slot refilled in order: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    ledger.verify_step(
        3, [decode("req-b"), decode("req-c")],
        model_version="model-v3")
    decision = ledger.verify_step(
        4, [decode("req-c")],
        preempted=[{"request_id": "req-b"}],
        model_version="model-v3")
    print("preempted for capacity: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_step(
        5, [decode("req-b"), decode("req-c")],
        model_version="model-v3")
    print("resume without rebuild: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_step(
        5, [prefill("req-b", 7), decode("req-c")],
        model_version="model-v3")
    print("context rebuilt: allowed=%s [%s] "
          "%d batched tokens"
          % (decision.allowed, decision.kind,
             decision.batched_tokens))

    result = evaluate_batching()
    print("seeded cases: caught %d, missed %d, false "
          "positives %d on %d clean"
          % (result["caught"], result["missed"],
             result["false_positives"], result["clean"]))


if __name__ == "__main__":
    main()
