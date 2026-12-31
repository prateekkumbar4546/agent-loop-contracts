"""Speculative decoding contract example.

A draft model proposes four tokens and the target model
accepts two. Emitting a token from after the rejection,
keeping rejected KV entries, and inflating the claimed
acceptance rate are each refused by name. A faithful
round is accepted with its measured rate. The seeded
cases then grade the planted breaks.
"""

from agent_loop_contracts import (
    SpeculativeLedger,
    SpeculativePolicy,
    evaluate_speculative,
)


def build():
    return SpeculativeLedger(SpeculativePolicy(
        max_draft_tokens=5,
        draft_version="draft-v2",
        target_version="target-v7",
        temperature=0.0,
        vocab_size=1000,
        eos_token=2))


def main():
    ledger = build()
    common = {
        "sequence_id": "seq-1",
        "draft_tokens": [11, 12, 13, 14],
        "accepted_count": 2,
        "kv_length_before": 40,
        "draft_version": "draft-v2",
        "target_version": "target-v7",
        "temperature": 0.0,
    }
    decision = ledger.verify_round(
        "round-1", 0, emitted_tokens=[11, 12, 99, 14],
        kv_retained_length=42, kv_rolled_back=2, **common)
    print("token after rejection: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_round(
        "round-2", 1, emitted_tokens=[11, 12, 99],
        kv_retained_length=44, kv_rolled_back=2, **common)
    print("rejected KV kept: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_round(
        "round-3", 2, emitted_tokens=[11, 12, 99],
        kv_retained_length=42, kv_rolled_back=2,
        claimed_acceptance_rate=0.9, **common)
    print("acceptance inflated: allowed=%s [%s]"
          % (decision.allowed, decision.kind))

    decision = ledger.verify_round(
        "round-4", 3, emitted_tokens=[11, 12, 99],
        kv_retained_length=42, kv_rolled_back=2,
        claimed_acceptance_rate=0.5,
        claimed_tokens_per_target_forward=3.0, **common)
    print("faithful round: allowed=%s [%s] accepted %d of "
          "%d, emitted %d, rate %.2f"
          % (decision.allowed, decision.kind,
             decision.accepted, decision.proposed,
             decision.emitted, decision.acceptance_rate))
    print("seeded:", evaluate_speculative())


if __name__ == "__main__":
    main()
