# agent-loop-contracts

Contracts for agent loops: check every step against stated rules,
stop spend before it happens, and roll back to a verified checkpoint
when a rule breaks. Standard library only, Python 3.10 or newer.

## Try it in 60 seconds

This project is not on PyPI yet, so install from the repository:

```bash
pip install git+https://github.com/prateekkumbar4546/agent-loop-contracts.git
python3 -m agent_loop_contracts demo
```

Real output from the first demo, where a refund larger than the
balance is refused and the state rolls back:

```text
Demo 1: a refund agent breaks an invariant and rolls back
------------------------------------------------------------
status: violation
accepted steps: 0 of 1 recorded
violations: 1
rollbacks: 1 (verified: True)
final state: {'balance': 100, 'refunded': False}
  violation step 0 [invariant] non_negative(balance): balance must be >= 0, got -50
```

The full catalogue of contract families is below. Each family checks
declared records against stated rules and names the specific mistake
it finds. It does not run your model or your training job, so a pass
means the records are consistent with the rules, not that the system
behind them behaved.

Contracts for agent loops. Grade every step, govern the budget before
spend happens, roll back to a verified checkpoint when a contract fails,
compile failure traces into regression evals, shrink a failing trace
to a minimal counterexample, report which contracts a suite actually
exercised, grade side effects for exactly-once behaviour, fuzz seed
states and trajectories for contract gaps, detect stalled loops
cycling through legal states, hold temporal deadlines pending
until their bound passes, compose contracts into alternatives,
quorums, exclusions, and guarded rules, track provenance so
untrusted values cannot reach privileged tools without a clearing
step, hold delegation to grants that only narrow as work is handed
down, hold a resumed run to its checkpoint so state, step, budget,
and effect history carry across a restart, hold parallel branches
forked from one checkpoint to a deterministic join verdict, hold a
loop to a termination certificate, bind approval to one exact
action so consent cannot drift or be spent twice, hold every
committed effect to a declared compensating action run in strict
reverse order on rollback, fence shared resources with lease tokens
that only increase so a paused worker cannot overwrite the worker
that took over, hold a failing dependency to a circuit breaker so
calls stop after a declared run of consecutive failures and a probe
after the cooldown decides recovery, reserve shared budget with an
expiry so units earmarked for a stalled holder are reclaimed into
the pool instead of stranding siblings, hold a model call to an
inference budget so prefill, decode, estimated KV cache footprint,
latency, and prefix cache reuse are capped as separate shapes of
spend instead of hiding inside a token total, hold a shared KV
prefix cache to fairness contracts so per-tenant quotas, pinned
and in-flight eviction protection, a guaranteed residency floor,
reuse credit accounting, and a starvation bound stop one tenant
from taxing every other tenant, hold mixture-of-experts routing
to MoE contracts so expert capacity, load balance, dropped
token accounting, and router determinism under replay are
checked instead of assumed, hold data-parallel training to
gradient synchronisation contracts so a partial all-reduce,
a stale gradient, an uneven shard silently reweighted by
its own average, or replicas that diverge after the sync
are named instead of averaged in, hold post-training to
reward drift contracts so frozen anchor completions
re-scored every window expose a moving scorer and a proxy
gain the held-out reference does not corroborate is named
as a Goodhart gap instead of reported as progress, hold a
train and eval split to contamination contracts so an eval
item copied, embedded, or excerpted into training data, an
answer key or canary travelling without the question, or a
split leaking through a shared source group is refused
before the item joins the training set, hold context
compaction to fidelity contracts so a summary that drops
a pinned constraint, flips a negated commitment, alters
an identifier, invents a commitment, carries a stale
value over its replacement, closes an unresolved item
without a resolution, or strips provenance is refused
before the loop continues from it, hold a training resume
to its checkpoint manifest so optimiser, learning rate
schedule, data cursor, partial gradient accumulation,
scaler, and RNG state match the recorded step exactly
instead of silently resetting, hold speculative
decoding to verification contracts so tokens after the
first rejection cannot leak into the output, rejected
KV entries are rolled back instead of attended to, and
claimed acceptance rates match the recorded counts, hold
beam search to pruning contracts so kept beams are the
top recorded candidates by cumulative score, the length
normalised winner is the best finished hypothesis, and a
search cannot finish while a live beam could still beat
it, hold a continuous batching scheduler to fairness
contracts so capacity and token budget caps hold every
step, later arrivals cannot bypass a waiting request
past the declared bound, no request waits past the
starvation bound, and a preempted request rebuilds its
context before decoding resumes, hold a quantized artifact to
calibration drift contracts so live saturation past the calibrated clip
range, a scale refit with no recalibration on record, a layer dropped
from the drift report, and a promotion after a breach are refused
instead of shipped, hold a LoRA adapter to adapter contracts so an
adapter trained on one base cannot be served on another, scaling and
trainable share recompute from rank and alpha, a merged adapter still
in the serving stack is refused as a double counted delta, and stacked
adapters are held to combined rank and delta norm bounds, hold tree
search to search tree contracts so selection scores recompute from visits
and value sums, a pending selection is the branch the rollout follows,
backup writes the mean instead of the best reward seen, and the finished
child is the winner under the declared rule, hold a paged
KV cache to block table contracts so a shared partly filled
block is copied on write instead of rewritten in place,
reference counts match the tables naming each block,
admission leaves the declared reserve free, and a pool
cannot close with blocks still referenced, hold
sampling to sampling contracts so the kept set
recomputes from the recorded logits and settings in one
declared filter order, a chosen token outside the kept
set or a greedy draw that picks the second token is
refused, and a recorded uniform variate falls in the
chosen token's interval, hold gradient clipping to
clipping contracts so the total norm recomputes from
the recorded group norms after unscaling, one shared
coefficient scales every group instead of each group
clipping to the cap on its own, and a non-finite
gradient skips the step instead of being clipped into
the weights, hold rotary position embeddings to rotary
contracts so the rotation recomputes from the absolute
position, cache offset plus local index, under the
declared theta, layout, and scaling, and a decode token
rotated by its local index instead of its position in
the sequence is refused by name, hold tensor parallel
sequence parallelism to collective contracts so a
reduce-scatter leaves each rank the sum over ranks of
its own sequence shard instead of an all-reduce result
replicated everywhere, and an all-gather rebuilds the
sequence in rank order instead of permuting it, and
diff trajectories before you ship a change.

Standard library only. No model calls, no network, no framework lock-in.
If you can write your agent step as a Python function, you can put
contracts around it.

## Why

Most agent tooling logs what happened. Logging is necessary and not
sufficient. The expensive failures are state failures: a refund larger
than the balance, an order shipped before it was paid for, a delete with
no approval, the same paid tool called in a loop until the budget is
gone. By the time a dashboard shows it, the bad state has compounded
into downstream steps.

Design by contract solved a version of this problem in ordinary software
decades ago: preconditions, postconditions, and invariants, checked at
every boundary. This library applies the same idea to agent loops, with
three additions that agent loops specifically need:

1. Trajectory contracts over the whole run, such as tool ordering,
   repetition limits, and monotonic progress.
2. A budget governor that denies a step before its spend is charged,
   instead of reporting the overrun afterwards.
3. Verified rollback. When a step breaks a contract, the runner restores
   the last checkpoint that passed and re-checks it before reporting.
   An optional repair callback can propose a fixed state, and the repair
   is accepted only if it passes the contracts. A model cannot talk its
   way past the gate.

And one loop-closer: every failure trace compiles into a regression eval
case. The contract that caught the failure becomes the assertion, so the
eval cannot drift away from the runtime rule.

## Quickstart

```python
from agent_loop_contracts import (
    BudgetLimits, LoopConfig, LoopRunner, StepOutcome,
    non_negative, tool_before,
)

def order_agent(state, i):
    if i == 0:
        state["paid"] = True
        return StepOutcome(state, tool="pay", tokens=80)
    state["balance"] -= 150          # bug: balance is only 100
    state["refunded"] = True
    return StepOutcome(state, tool="refund", tokens=120, done=True)

config = LoopConfig(
    contracts=[non_negative("balance")],
    trajectory_contracts=[tool_before("pay", "ship")],
    budget=BudgetLimits(max_tokens=1000, max_cost_usd=1.0),
)

result = LoopRunner(config).run(
    order_agent,
    {"balance": 100, "paid": False, "refunded": False, "shipped": False},
)
print(result.summary())
```

Output:

```text
status: violation
accepted steps: 1 of 2 recorded
violations: 1
rollbacks: 1 (verified: True)
repairs: 0 succeeded of 0 attempted
budget: {'steps': 2, 'tokens': 200, 'cost_usd': 0.0, ...}
final state: {'balance': 100, 'paid': True, 'refunded': False, 'shipped': False}
  violation step 1 [invariant] non_negative(balance): balance must be >= 0, got -50
```

The refund never stood. The final state is the last verified checkpoint:
paid, not refunded, balance intact.

## Install

```bash
pip install git+https://github.com/prateekkumbar4546/agent-loop-contracts.git
```

Not on PyPI yet. The command above installs the current release
straight from this repository.

Or run it straight from a checkout, since there are no dependencies:

```bash
python3 -m agent_loop_contracts demo
python3 -m agent_loop_contracts bench
python3 examples/demo.py
python3 examples/coverage.py
python3 examples/idempotency.py
python3 examples/fuzz.py
python3 examples/stall.py
python3 examples/deadline.py
python3 examples/compose.py
python3 examples/provenance.py
python3 examples/delegation.py
python3 examples/resume.py
python3 examples/fork_join.py
python3 examples/termination.py
python3 examples/approval.py
python3 examples/compensation.py
python3 examples/lease.py
python3 examples/circuit_breaker.py
python3 examples/reservation.py
python3 examples/inference.py
python3 examples/prefix_cache.py
python3 examples/rollout.py
python3 examples/moe.py
python3 examples/gradsync.py
python3 examples/reward_drift.py
python3 examples/contamination.py
python3 examples/compaction.py
python3 examples/training_checkpoint.py
python3 examples/speculative.py
python3 examples/beam.py
python3 examples/batching.py
python3 examples/quantization.py
python3 examples/adapter.py
python3 examples/search_tree.py
python3 examples/paged_kv.py
python3 examples/sampling.py
python3 examples/gradclip.py
python3 examples/rope.py
python3 examples/tensor_parallel.py
```

Requires Python 3.10 or newer.

## Concepts

### Step contracts

Three phases, checked by the runner, which owns the state. Your step
function receives a copy and proposes the next state; the runner decides
whether it stands.

```python
from agent_loop_contracts import pre, post, invariant, only_changes, unchanged

contracts = [
    pre("approved", lambda s: s.get("approved") or "not approved yet"),
    post("receipt", lambda before, after:
         bool(after.get("receipt_id")) or "charged without a receipt"),
    invariant("balance", lambda s: s["balance"] >= 0),
    only_changes("balance", "refunded"),
    unchanged("account_id"),
]
```

A predicate returns `True` to pass, `False` to fail, or a string to fail
with that explanation. A predicate that raises counts as a failure.
Failing closed is deliberate: a broken check must never approve a step.
Use `severity="warn"` for contracts that should be recorded but not block.

Factories included: `requires_keys`, `non_negative`, `value_in_range`,
`value_in`, `matches`, `unchanged`, `only_changes`.

### Trajectory contracts

Predicates over the steps so far, for rules a single state cannot express:

```python
from agent_loop_contracts import (
    tool_before, no_repeated_tool, monotonic, tool_at_most, never_tool_after,
)

trajectory_contracts = [
    tool_before("pay", "ship"),       # ship only after pay
    no_repeated_tool(2),              # no tool three times in a row
    monotonic("progress"),            # progress never goes backwards
    tool_at_most("send_email", 2),    # hard cap per run
    never_tool_after("edit", "publish"),
]
```

### Budget governor

```python
from agent_loop_contracts import BudgetLimits

budget = BudgetLimits(
    max_steps=25,
    max_tokens=50_000,
    max_cost_usd=2.00,
    max_wall_seconds=120,
    per_tool_caps={"send_email": 2, "deep_research": 3},
    warn_at=0.8,   # warn decisions start at 80 percent of a limit
)
```

Each step is checked before it is charged. A denied step costs nothing
and ends the run with status `budget_denied` and the last verified state
intact.

### Verified rollback and repair

Default behaviour on a violation is `rollback_stop`. With
`on_violation="repair_or_rollback"` and a repair callback, the harness
asks for a fixed state and verifies it against the contracts before
accepting:

```python
def repair(checkpoint, violations):
    fixed = dict(checkpoint)
    fixed["balance"] = max(0, checkpoint["balance"] - 40)
    fixed["refunded"] = True
    return fixed
```

A repair that still breaks a contract is rejected and the run rolls back.
Repairs are capped by `max_repairs`, so a repair loop cannot spin.

### Eval compiler

```python
from agent_loop_contracts import compile_trace, run_suite

cases = compile_trace(result)                 # one case per failed step
report = run_suite(cases, fixed_agent, contracts)
print(report["passed"], "of", report["total"], "passed")
```

Each case carries the state before the bad step, the tool that ran, and
the contracts that were violated. Suites save and load as JSON
(`save_suite`, `load_suite`), so compiled cases can live in your repo
next to hand-written evals.

### Trajectory diff

```python
from agent_loop_contracts import diff_trajectories

print(diff_trajectories(old_run, new_run).summary())
```

Reports first divergence, added and removed tools, final state changes,
step, token, and cost deltas, violation changes, and tool sequence
similarity. Use it to review a prompt or model change the way you would
review a code diff.

### Counterexample minimisation

A long failing trace is hard to debug and makes a bloated eval. The
minimiser shrinks one to the smallest reproducer it can find:

```python
from agent_loop_contracts import (
    compile_minimized, minimize_counterexample,
)

small = minimize_counterexample(result, contracts, trajectory_contracts)
print(small.summary())
case = compile_minimized(small)   # one small regression eval case
```

Two passes. Step removal (delta debugging style chunk removal, then
greedy single step removal) drops every step the failure does not
need. State shrinking then removes keys from the violating step and
simplifies values, whenever the failure still reproduces.

Reproduction means the same failure, not just the same contract name:
contract, phase, and message template must match, with numbers in the
message normalised so a shrunk value still counts. Deleting the
balance key does not count as reproducing a negative balance failure.

The result is verified 1-minimal for step removal and state key
removal: removing any single surviving step or key makes the failure
stop reproducing. That is a local minimum, not a proof that no
smaller reproducer exists. Minimisation grades the recorded states
and never re-runs your step function, so it is deterministic and
cannot repeat a side effect. The trade-off is that a shrunk state is
a grading reproducer, not a claim that the loop would reach that
state from the initial state. Pass `contract_name` to minimise for
one rule when a trace broke several, and `max_evaluations` to cap the
grading work; a result that ran out of budget says so through
`one_minimal` being false instead of claiming a proof it did not
finish. `evaluate_minimizer` runs the minimiser over labelled cases
and reports totals, counting failures instead of dropping them.

In the test suite scenario, a 21 step trace with one bad refund
shrinks to the single violating step, with the state cut down to the
negative balance. Your traces will differ; the summary line reports
what actually happened on yours.

### Contract coverage

A contract that never fires is not evidence of safety. It may guard a
path the suite never reaches, it may be a tautology, or the runs may
never have checked it at all. Coverage reporting grades recorded
traces against your contract set and separates those cases:

```python
from agent_loop_contracts import contract_coverage, suite_coverage

report = contract_coverage(contracts, [run_a, run_b], trajectory_contracts)
print(report.summary())
print(suite_coverage(cases, contracts, trajectory_contracts).summary())
```

Each contract gets one status:

- `violated`: checked, and failed at least once. It fired.
- `exercised`: checked, never failed, but a one-step perturbation of a
  checked input makes it fail. The suite reached states where the
  contract could bite, and it held.
- `vacuous`: checked, never failed, and no one-step perturbation of
  any checked input makes it fail. A ship-before-pay rule in a suite
  where nothing ships, a step limit of 50 on three step runs, a
  receipt rule keyed on a flag the state never carries, a tautology.
- `passed`: checked and never failed, sensitivity unknown because
  probing was disabled or the probe budget ran out.
- `never_checked`: the predicate was never invoked, for example a
  postcondition in runs where the budget governor denied every step
  before grading.

Perturbation probing is the vacuity test. Checked states are varied
one key at a time (key removed, boolean flipped, number pushed
negative or very large, container emptied or grown, unexpected key
added) and checked trajectory prefixes one record at a time (record
dropped, duplicated, renamed to another tool the run used, charged a
huge token count, state perturbed). Grading mirrors the runner and
never re-runs your step function, so it is deterministic and repeats
no side effects. Denied and errored steps were never graded past
their preconditions, so their postconditions do not count as checked.

Read it honestly. Probing shows a contract can fail near the checked
inputs; it does not prove a guarded rule engaged. A receipt rule
guarded by a `charged` flag that is present but always false probes
as exercised, because flipping the flag is a one-key perturbation,
even though no run ever charged anything. A guard key absent from
every checked state cannot be flipped, so that case does report
vacuous. Treat vacuous and never_checked as findings and exercised
as a floor, not a guarantee. `suite_coverage` covers the other side:
which contracts an eval suite targets, which it never targets, and
case names that match no current contract, which means the suite was
compiled against a rule that has since been renamed or removed.

Seeded example, `python3 examples/coverage.py`: six contracts over a
broken and a clean run report 2 of 6 exercised or violated (33%),
with four vacuous for four different reasons (tautology, absent guard
key, tool that never runs, loose step limit). Over one budget-denied
run, four of the six are never checked at all. The eval suite
compiled from the broken run targets 1 of 6 contracts. Those numbers
are from the seeded scenario in the example, not from a real
workload; run it on your own traces for numbers that mean anything.

### Exactly-once effects

Rollback restores local state. It cannot uncharge a card. The other
expensive failure is the same good effect applied twice: a retry after
a timeout, a loop that re-issues a charge, a replayed trace that sends
every email again. Exactly-once contracts grade the effect ledger:

```python
from agent_loop_contracts import exactly_once, idempotent_effects

trajectory_contracts = [
    exactly_once("charge"),                    # key required, no repeats
    exactly_once("send_email", key_aware=True),# server dedupes by key
    idempotent_effects(["ship", "refund"], require_key=True),
]
```

Put the idempotency key in the step arguments, as
`args={"amount": 50, "idempotency_key": "pay-1"}`. Findings:

- `duplicate_effect`: same key and arguments again, on a tool that
  does not dedupe by key. The effect applied twice.
- `key_reuse_conflict`: one key reused with different arguments. A key
  names one logical operation, so this is always an error, key-aware
  or not.
- `duplicate_args`: same tool and arguments again with no key to tell
  a retry from a second intended effect. Set `duplicate_args="warn"`
  or `"ignore"` when identical unkeyed calls are legitimate.
- `missing_key`: a tool that requires a key ran without one.
- `safe_retry`: same key and arguments on a key-aware tool. Recorded
  for visibility, never an error.

Same arguments under different keys are two intended effects and pass.
That distinction is the point of the key. Effects are fingerprinted
from tool and arguments with dict order ignored and types kept
distinct, so `1`, `1.0`, `True`, and `"1"` fingerprint differently.
Name volatile argument fields in `ignore_fields` (timestamps, attempt
counters) so a retry that only differs there still matches.

Grade a recorded run without re-running anything, and ask the
stricter replay question:

```python
from agent_loop_contracts import effect_ledger, replay_safety

print(effect_ledger(result, tools=["charge"]).summary())
print(replay_safety(result, tools=["charge"],
                    key_aware_tools=["charge"]).summary())
```

Replay safety needs every effect keyed and every tool key-aware,
because replaying an unkeyed effect repeats it even when it ran once.
Denied, violated, and errored steps are excluded by default since
their state never stood; pass `include_statuses` when a violated step
may still have fired its external effect. The CLI grades trace files
the same way: `agent-loop-contracts effects trace.json --tools charge
--require-key`, with `--replay` and `--json` options and exit code 1
on error findings.

Read the limits honestly. The ledger grades recorded calls, so a call
your step made but did not record in `args` is invisible to it.
Declaring a tool key-aware trusts that the server really dedupes by
key; if it does not, a duplicate becomes a safe retry on paper only.

Seeded example, `python3 examples/idempotency.py`: a double charge
rolls back, the same retry passes when the tool is declared
key-aware, and the seeded ledger cases detect 8 of 8 planted faults
with 0 false positives on 8 clean cases. Synthetic records, planted
faults. They show the checker catches the classes it was built for,
not how often real runs duplicate an effect.

### Contract gap fuzzing

Coverage asks whether a contract can fail near the inputs a suite
produced. Fuzzing asks the harder question: is there an input that
should never be accepted, and that every contract accepts anyway?
You supply the missing half, an oracle naming the bad states:

```python
from agent_loop_contracts import fuzz_contracts, non_negative

report = fuzz_contracts(
    [non_negative("balance")],
    [{"balance": 50, "paid": True, "shipped": True}],
    forbidden=lambda s: bool(s.get("shipped")) and not s.get("paid"),
    iterations=2000,
)
print(report.summary())
```

Two deterministic phases. Systematic: every single mutation of every
seed (key removed, boolean flipped, number pushed to a boundary,
string emptied, container emptied or grown, value replaced by None
or another type, unexpected key added). Random: seeded
multi-mutations, one to three chained, until the candidate budget
runs out, which reaches gaps that need two changes at once. Each gap
is shrunk before it is reported, keys removed and values simplified
while the smaller state is still forbidden and still passes, so the
reproducer is 1-minimal for key removal. `fuzz_trajectory` does the
same over record lists, mutating tool order, duplication, names,
arguments, resulting states, and token counts, so a repeated refund
or a ship moved before its payment is reachable in one step.

Grading mirrors the runner and never re-runs your step function.
Preconditions and invariants grade the candidate state,
postconditions grade the transition from the seed, and a gap means
no error-severity violation: warn contracts do not close a gap. An
oracle that raises counts as an oracle error, never as a finding.

Read the result honestly. The oracle is yours, so the fuzzer finds
gaps relative to the bad states you named; it cannot name a bad
state you did not think of, and no gap in a bounded run is evidence,
not proof. The report separates forbidden candidates the contracts
blocked from gaps they waved through, and says when the budget or
the candidate space ran out first.

Seeded example, `python3 examples/fuzz.py`: a balance-only contract
set lets shipped-but-unpaid through, shrunk to a two-key reproducer;
adding the missing invariant blocks all 86 forbidden candidates in
that run. The seeded cases detect 7 of 7 planted gaps with 0 false
positives on 6 clean contract sets. Synthetic by construction; they
show the fuzzer catches the classes it was built for, not how often
real contract sets have gaps.

### Stall and cycle detection

The expensive loop failure is often not a bad state. Every state is
legal, every tool call is allowed, and the loop still goes nowhere:
search, summarise, search, summarise, until the budget governor ends
the run. The other contracts each miss a piece of that shape.
`no_repeated_tool` only sees one tool in a row, so alternating tools
evade it. `monotonic` watches one key. The budget governor caps the
damage, but only after the spend it was meant to prevent.

```python
from agent_loop_contracts import detect_stalls, no_state_cycle, no_tool_cycle

trajectory_contracts = [
    no_state_cycle(),                          # same state 3rd time fails
    no_state_cycle(ignore_keys=["ts"]),        # timestamps hide cycles
    no_tool_cycle(progress_key="score"),       # draft/critique, score stuck
]
print(detect_stalls(result).summary())         # grade a recorded run
```

Each accepted state is fingerprinted with dict order ignored and
types kept distinct, so `1`, `1.0`, `True`, and `"1"` are different
states. Two finding kinds. A `state_cycle` is one fingerprint
standing more times than the allowance (default 2, so one revisit
for a retry or backtrack is tolerated and the third standing
fails), whatever tools produced it. A `tool_cycle` is a tool
sequence of period 2 to 4 repeating consecutively at least 3 times,
even when the state keeps changing, for example a scratchpad that
grows while draft and critique alternate. A tool cycle alone is a
warning, because iterative refinement is legitimate. Name a
`progress_key` and it becomes an error when that key does not move
across the cycle, and info when it does. Period 1 is excluded by
default: one tool in a row is what `no_repeated_tool` covers, and
polling and batch work do it legitimately.

`detect_stalls` grades a run, trace, or record list without
re-running anything. The report carries distinct states, novelty
rate, the longest run with no new state, and the spend that landed
on steps returning to a state the run had already stood in. Denied,
violated, and errored steps are excluded by default since their
state never stood. The CLI grades trace files the same way:
`agent-loop-contracts stall trace.json --ignore-keys ts
--progress-key score`, with `--max-repeats` and `--json` options
and exit code 1 when the run is stalled.

Read the limits honestly. A repeated state is evidence of a stall,
not proof. Polling until a job finishes, retrying after a timeout,
and backtracking in a search all revisit states on purpose, which
is why the allowance, `ignore_keys`, and `progress_key` exist: name
what progress means for your loop, or read warnings as findings to
review. A cycle hidden in state kept outside the contracted dict is
invisible here, and a tool cycle with no progress key named is only
a warning, by design.

Seeded example, `python3 examples/stall.py`: an alternating loop
with only a repetition contract burns its full 10,000 token budget
over 20 steps, 9,000 of those tokens on steps returning to a state
already stood in. Adding `no_state_cycle()` stops the same loop at
step 4, after 2,500 tokens charged. The seeded cases detect 7 of 7
planted stalls with 0 false positives on 8 clean trajectories,
including polling with an attempt counter, a single backtrack, and
a refinement loop whose progress key moves. Synthetic records,
planted stalls. They show the detector catches the classes it was
built for, not how often real loops stall.

### Temporal deadline contracts

Most contracts here are safety rules: a bad state must never stand.
Deadlines are the other half, liveness with a bound. Something good
must happen, and it must happen soon: a receipt after a charge,
approval before the research budget is gone, a plan inside the
first few steps instead of after ten searches.

```python
from agent_loop_contracts import (
    check_deadlines, responds_within, state_within,
    tool_by_tokens, tool_within,
)

trajectory_contracts = [
    responds_within("charge", "receipt", 2),  # receipt due in 2 steps
    tool_within("plan", 3),                    # plan in first 3 steps
    state_within("approved", True, 5),         # approval state by step 5
    tool_by_tokens("approve", 20_000),         # approve before spend
]
print(check_deadlines(result, trajectory_contracts, finished=True).summary())
```

A deadline has three states, and keeping them apart is the point.
Pending means the bound has not passed, and pending is not a
violation. The runner grades after every step, so a rule that
failed while merely pending would stop every loop at step zero.
Satisfied means the required tool ran, or the required state
stood, inside the bound, with a response landing exactly on its
due step counting as on time. Violated means the bound passed
with the obligation still open, and the contract fails at the
first step that proves the miss, so the runner stops there
instead of at the budget limit.

Each `responds_within` trigger opens its own obligation. One
response may satisfy several open obligations, the way one batch
receipt can cover two charges, and a response before the trigger
counts for nothing. A run where the trigger never fires satisfies
the rule vacuously, and the report says vacuous instead of
pretending the rule was exercised. `state_within` keeps types
distinct, so `1` does not satisfy a deadline for `True`.
`tool_by_tokens` counts the satisfying step itself, and landing
exactly on the bound passes.

Grade a recorded run, trace, or record list with `check_deadlines`,
which reports pending obligations as pending. Denied, violated,
and errored steps are excluded by default since their state never
stood, which includes the step that confirmed a miss, so grade a
completed run with `finished=True`: once nothing more can arrive,
an open obligation is a missed one. The CLI grades trace files
the same way: `agent-loop-contracts deadlines trace.json
--responds charge:receipt:2 --finished`, with `--tool-within`,
`--state-within`, `--tool-by-tokens`, and `--json` options and
exit code 1 on a violated deadline.

Read the limits honestly. Deadlines count graded steps, not wall
time, so a slow step and a fast step age a deadline equally unless
you use the token bound. A loop that ends before its deadline
with the obligation open has not violated anything the runner can
see mid-run, because pending is not violated. That is the
`finished=True` reading, and it is yours to apply. A shared
response satisfying two triggers is a modelling choice, stated
above, not a fact about your receipt tool. If each charge needs
its own receipt, that is an exactly-once question, and the effect
ledger is the tool for it.

Seeded example, `python3 examples/deadline.py`: a charge with no
receipt stops at step 3, the step after the due step, after 2,000
tokens charged, instead of searching until the step cap. The
seeded cases detect 8 of 8 planted misses with 0 false positives
on 8 clean trajectories, including a response on its due step, a
deadline still pending, a trigger that never fires, and spend
landing exactly on the token bound. Synthetic records, planted
misses. They show the checker catches the classes it was built
for, not how often real loops miss deadlines.

### Contract composition

A plain contract list is a conjunction: every contract must pass.
Real policies have other shapes. A refund is allowed with customer
approval or with a manager override, and listing both rules as
plain contracts demands both and blocks the legitimate override
path. Composition factories build one contract out of others:

```python
from agent_loop_contracts import (
    all_of, any_of, at_least, exactly_one, implies, invariant, none_of,
)

def path(key, label):
    return invariant(
        label,
        lambda s: not s.get("refunded") or bool(s.get(key))
        or "refunded without %s" % label,
    )

contracts = [
    any_of(path("approved", "approval"), path("override", "override"),
           name="refund_path"),
    at_least(2, identity_ok, standing_ok, no_dispute),  # quorum
    exactly_one(card_charged, wallet_charged),          # one method
    none_of(account_deleted),                           # forbidden
    implies(shipped, paid),                             # guarded rule
]
```

- `all_of` is the grouped conjunction, one name and one combined
  failure message naming every child that failed.
- `any_of` needs at least one child to pass, for alternative
  legitimate paths. The failure message names every alternative.
- `none_of` forbids every child from passing.
- `at_least(k, ...)` is a quorum: at least `k` children pass.
- `exactly_one` needs one child to pass, no more and no fewer.
- `implies(guard, requirement)` bites only when the guard passes.
  When the guard fails, the composite passes vacuously, because
  the rule does not apply.

The factories dispatch on what they are given. Compose step
contracts and the result is a step contract in the same phase.
Compose trajectory contracts, such as
`any_of(tool_before("pay", "ship"), tool_before("approve", "ship"))`,
and the result is a trajectory contract. Either way the composite
drops into the runner, coverage, fuzzing, and minimisation like
any other contract, and composites nest:
`any_of(all_of(paid, packed), override)` is a contract.

Rules that keep composition honest. Step children must share one
phase, and mixing step with trajectory contracts raises at
construction time, because grading one child against the wrong
input would fail quietly. Every child is evaluated with no short
circuit, so messages are complete. Child severity is ignored
inside a composite; the composite severity decides whether the
runner blocks, so set severity on the composite. A child
predicate that raises counts as that child failing, and for the
negative forms that is not enough: `none_of`, `exactly_one`, and
an `implies` guard must prove something did not happen, and a
crashed predicate proves nothing, so those composites fail
instead of passing on unknown ground. A broken guard never
waives its requirement. `explain(state)` on a step composite, or
`explain(records)` on a trajectory composite, returns the pass
and fail tree, so a rejected alternative path can be read
instead of guessed at.

Read the limits honestly. Composition is boolean structure, not
priority or fallback. `any_of` does not say which alternative
should be preferred, and it cannot run a repair when the first
alternative fails. A vacuous `implies` pass is a pass, so a guard
that never holds makes the composite as vacuous as any other
contract that never fires. Contract coverage is the tool that
reports that.

Seeded example, `python3 examples/compose.py`: a refund with
neither approval path rolls back with both paths named, the same
refund on the manager override alone stands, and the seeded
cases fail 8 of 8 planted composites with 0 false positives on
8 clean near misses, including a quorum met exactly and a guard
that does not hold. Synthetic by construction; they show the
composition rules behave as stated, not how often real policies
need them.

### Provenance contracts

Some failures are not bad states. They are bad flows. A loop reads
a web page, an email, or a customer note, and text from that
untrusted source steers a privileged tool: send the mail, charge
the card, delete the record. Every state along the way is legal,
so a balance invariant sees nothing. A provenance contract names
where values come from and where they must not go:

```python
from agent_loop_contracts import no_untrusted_flow

contracts = [
    no_untrusted_flow(
        sources=["fetch_page", "read_email"],
        sinks=["send_email", "charge", "delete_record"],
        sanitizers=["summarize_page"],
        approvals=["human_approve"],
    )
]
```

Four tool roles. Sources introduce the label: when a source runs,
the values it writes into state are fingerprinted and the label
goes live. Sinks are privileged tools: a sink that runs while the
label is live fails, whether or not the payload is visible in its
arguments, because a model can act on text it read without copying
it. Sanitizers transform: one clears the label only when the
fingerprinted values no longer stand verbatim in state. A
sanitizer that leaves the payload byte-identical has not sanitized
it, and the label stays live. That no-op case is a real fault
class, a loop that looks defended and is not. Approvals
declassify outright, label and value memory both, for validators
and human sign-off where the exact value is meant to pass through
unchanged. A later source step re-taints, so one approval does not
bless the rest of the run. A tool cannot sanitize or approve its
own privileged call in the same step, and a tool that is both
source and sink is not condemned by its own output.

Two flows are checked. Label flow is the state machine above.
Value flow is copy detection: if a fingerprinted source value
turns up in a sink step's arguments, or in a state key the sink
step writes, that fails even after a sanitizer cleared the label,
because the original text was reintroduced from wherever the
model kept it. Only an approval drops value memory. Matching is
exact after whitespace normalisation, including a payload embedded
in a larger string, so renaming the state key or wrapping the text
in a greeting does not hide the copy. `source_keys` and
`sink_arg_keys` narrow what is fingerprinted and what is matched.
Findings never echo the payload: a matched value is reported as a
short hash fingerprint and the argument path it was found at, so a
report about an injection does not itself spread the injection.
`check_provenance` grades a recorded run or trace without
re-running it, and every sink firing is reported as violated,
cleared, or clean.

Read the limits honestly. This is provenance over recorded steps,
not semantic understanding. A paraphrase, a translation, or a
value split across arguments will not match a fingerprint, which
is why label flow stands beside value flow: the sink is blocked
while untrusted input is live regardless of copying. Short or
common values are not fingerprinted, because matching on a flag or
a small counter would condemn coincidence; the report counts how
many values were ignored that way, and `min_length` moves the
threshold. What counts as a source, a sink, a sanitizer, or an
approval is your policy to name. The contract enforces the flow
once named.

Seeded example, `python3 examples/provenance.py`: page text
steering the mail tool rolls back, a summarize step that removes
the text lets the send stand, a no-op summarizer does not clear,
and the seeded cases catch 8 of 8 planted flows with 0 false
positives on 8 clean near misses. Synthetic by construction; they
show the flow rules behave as stated, not how often real loops
leak.

### Delegation contracts

A single loop has one toolset and one budget. Delegation breaks
that shape. A root loop hands a subtask to a child loop, the child
hands part of it to a grandchild, and unless somebody checks, each
handoff quietly inherits the full toolset and the full budget of
its parent. The research child that was only ever meant to search
can send mail. Two children are each promised most of the parent
token budget, and both spend it. Every state along the way is
legal, so a balance invariant sees nothing. The harm is that
authority grew, or was promised twice, as it moved down the tree:

```python
from agent_loop_contracts import DelegationGrant, delegation_contract

root = DelegationGrant(
    name="root",
    tools=["search", "summarize", "send_email"],
    denied_tools=["delete_record"],
    max_tokens=1000,
    max_depth=2,
)
child = root.attenuate("researcher", tools=["search"], max_tokens=400)

trajectory_contracts = [delegation_contract(root)]
# delegation step: tool="delegate",
#   args={"delegatee": "researcher", "grant": child.to_dict()}
# child steps:     args={"actor": "researcher", ...}
```

Three checks. Attenuation: a child grant may only narrow its
parent. Tools must be a subset, denied tools a superset, step,
token, and cost caps must not rise, the depth cap must not rise,
and a child grant must not outlive its parent. Dropping a denial
is widening, and so is replacing a finite cap with no cap.
`attenuate` builds child grants that are narrower by construction
and raises at construction time on anything wider; the contract
checks grants that arrive in a trace, where construction-time
checks never ran.

Reservation: a child cap is a promise against the parent envelope,
not just a number smaller than the parent cap. Sibling grants are
checked against what is left after earlier siblings reserved their
share, so two children cannot each be promised most of one budget,
and the second promise fails at the delegation step, before either
child spends anything. The parent cannot spend budget it reserved
for a child. Child spend rolls up into every ancestor, so the
envelope is the whole subtree. Unspent reservation is not released
back mid-run, because the child may still act. That is the
conservative reading, stated rather than hidden.

Scope at runtime: every step is attributed to an actor. A step by
an actor nobody delegated to, a tool outside the actor grant, a
denied tool, an expired grant, a grandchild past the depth cap,
and spend past a cap are findings, whoever in the tree committed
them. Delegating is a capability governed by the depth cap, so a
delegate tool does not need to appear in `tools`; naming it in
`denied_tools` blocks it. Recorded `depth` and `parent` fields must
match the reconstructed tree. An identical re-delegation is a retry
and keeps the original issue step, so a retry cannot extend
expiry; redefining an actor under a different grant is a finding
and the original grant stands. `check_delegation` grades a
recorded run or trace without re-running it and reports per-actor
own and subtree spend. The CLI grades trace files the same way:
`agent-loop-contracts delegation trace.json --tools
search,summarize,send_email --max-tokens 1000 --max-depth 2`, with
`--denied-tools`, `--max-cost-usd`, `--expires-after-steps`, and
`--json` options and exit code 1 on an error finding.

Read the limits honestly. This grades recorded steps, so a child
loop whose steps never reach the parent trajectory is invisible,
the same way an unrecorded tool call is invisible to the effect
ledger. Actor names are claims in the trace, not authenticated
identities, so wire the actor field to your framework identity and
not to model output. Caps are only as honest as the token and cost
numbers each step reports.

Seeded example, `python3 examples/delegation.py`: a research child
reaching for the mail tool rolls back, the same child searching
inside its grant stands, and two siblings each promised 700 of
1,000 tokens fail at the second delegation. The seeded cases catch
10 of 10 planted authority faults with 0 false positives on 10
clean near misses. Synthetic by construction; they show the rules
behave as stated, not how often real delegation widens.

### Checkpoint and resume contracts

Loops crash, deploy, and restart, and the resume path is where
quiet damage happens. The checkpoint restores a state that is
almost the state the run left, so a refund is computed against a
balance that was already reserved. The step counter restarts, so
steps replay or skip. The budget starts fresh, so a run that had
spent most of its envelope gets a second full envelope. The effect
ledger is empty, so a charge that already stood is issued again
under the same idempotency key. Every resumed state can be legal on
its own. The harm is that the resumed run is not the run that was
checkpointed:

```python
from agent_loop_contracts import Checkpoint, resume_contract

checkpoint = Checkpoint.capture(
    run_id="order-7",
    next_step=2,
    state={"balance": 60, "paid": True, "refunded": False},
    tokens_spent=800,
    cost_spent_usd=0.8,
    effect_keys=("charge-1",),
)
trajectory_contracts = [
    resume_contract(checkpoint, max_total_tokens=1000)
]
# resume from the checkpoint state; caps are whole-run totals,
# checkpoint spend included, not a fresh envelope
```

A checkpoint is a claim: run id, next step, state, tokens and cost
already spent, and the idempotency keys that already stood. The
claim carries a fingerprint over all of it, chained to the previous
checkpoint when there is one, so editing the stored state or
counters after capture breaks verification instead of quietly
redefining where the run left off. `Checkpoint.from_run` captures
where a recorded run ended, `checkpoint.advance(segment)` captures
the next checkpoint in the chain, and `verify_checkpoint_chain`
grades a chain for rewrites, forgotten effects, and counters going
backwards.

The resumed segment is held to the claim. The first step must start
from the checkpoint state, key for key and type for type, apart
from volatile keys you name such as a clock, and each later step
must start where the previous ended. In global index mode the
first resumed index must be exactly the checkpoint next step: lower
is a replay, higher is a skip. Token, cost, and step caps are
whole-run totals, and cumulative counters recorded in step
arguments must agree with checkpoint plus segment, so a counter
that restarted is a finding. A step must not re-issue an
idempotency key the checkpoint says already stood, unless you
declare that key safe to replay because the server dedupes it.
`check_resume` grades a recorded resumed segment, and
`check_resume_equivalence` grades the whole split: the checkpoint
must match where the first segment ended, in state, counters,
effect keys, and next step, and the resumed segment must continue
it. That is the statement worth making: the split run is
equivalent to the uninterrupted run at every recorded seam. The
CLI captures and grades the same way:
`agent-loop-contracts checkpoint trace.json --run-id order-7 --out
checkpoint.json`, then `agent-loop-contracts resume checkpoint.json
resumed.json --max-total-tokens 1000`, with `--volatile-keys`,
`--allow-replay`, `--index-mode`, and `--json` options and exit
code 1 on an error finding.

Read the limits honestly. The fingerprint is tamper evidence, not
a signature: anyone who can edit the checkpoint can recompute it,
so store checkpoints where the loop cannot rewrite its own history,
or sign the fingerprint outside this library. Equivalence is over
recorded steps, counters, and keys; an effect fired without a
recorded key is invisible, as in the effect ledger. State
comparison is exact apart from named volatile keys, so a state that
legitimately changes shape across a deploy needs those keys named
or a migration recorded as a step.

Seeded example, `python3 examples/resume.py`: a restart restoring
balance 100 instead of the checkpointed 60 rolls back, the exact
resume stands, the split run grades equivalent, and the seeded
cases catch 12 of 12 planted resume faults with 0 false positives
on 12 clean near misses. Synthetic by construction; they show the
rules behave as stated, not how often real resumes drift.

### Fork-join branch contracts

A loop forks from a checkpoint, two or more branches work in
parallel, and then somebody joins the results. Each branch state
can be legal on its own and the join can still be wrong. Both
branches rewrote the balance from the same starting value, so
whichever write lands last silently discards the other. One branch
decided from a value the other branch was busy replacing. Both
branches issued the same charge under one idempotency key. Or the
join added up branch budget counters that each already included
the shared pre-fork spend, counting that spend once per branch:

```python
from agent_loop_contracts import Branch, join_branches

verdict = join_branches(
    checkpoint,
    [
        Branch("left", writes={"balance": 80}, tokens=100,
               cumulative_tokens=900),
        Branch("right", writes={"balance": 70}, tokens=150,
               cumulative_tokens=950),
    ],
    max_total_tokens=1000,
    claimed_total_tokens=1850,
)
print(verdict.summary())
# verdict: reject
#   [error/write_write] branches left, right write key 'balance'
#   from base 100 to different values: left=80, right=70 ...
#   [error/budget_double_count] claimed joined tokens total 1850
#   double counts the shared base spend 800 across 2 branches;
#   the correct total, base counted once, is 1050
```

A `Branch` records what one branch did: its final writes against
the fork point (`DELETED` for a removed key), the keys it read and
the values it observed, its side effects, and its branch-local
spend. Build branches explicitly, from a final state, or from
recorded steps, where writes, declared reads, effect keys, and
spend are derived from the records. The base is a state dict or a
`Checkpoint`, whose state, spend, and already-standing effect
keys carry into the join. The verdict is deterministic, branch
order does not change it, and it has three outcomes. `clean`
carries the merged state and whole-run spend with the base
counted once. `conflict` means the branches cannot all stand,
with findings naming the branches, the key, and the values each
side holds. `reject` means the join itself is not well formed: a
branch did not fork from the claimed base, a checkpoint
fingerprint does not verify, a claimed total double counts, or a
claimed merged state is not the merge of these branches.

The checks. Write-write: two branches writing one key to
different final values conflict, the same value converges and
merges once, and deleting a key another branch rewrites
conflicts. A key declared in `commutative_keys` merges by delta
instead, base 100 with branches ending at 80 and 90 merging to
70, and a `prefer` map names the branch whose write wins a key,
with the resolution recorded rather than silent. Read-write: a
branch that read a key at its base value while another branch
rewrote it decided from a state the join replaces, an error by
default, a warning or ignored under policy, exempt for
`shared_read_keys`. A branch that observed a value that never
stood in the base or its own writes read across the fork, or read
a state nobody recorded. Effects: one idempotency key issued by
two branches is a duplicate, one key naming two operations is a
key conflict even when deduped, a key the checkpoint says
already stood must not be re-issued, and identical unkeyed
declared effects across branches are duplicates with no key to
tell a retry from a second intended effect. Keys declared in
`deduped_effect_keys` merge as a recorded safe retry. Budget:
caps are whole-run totals with base spend counted once, branch
counters reporting whole-run cumulative spend are converted by
subtracting the base once, a cumulative counter below the base
spend is a budget reset, a claimed join total that adds the
cumulative counters together is named as double counting with
both totals in the finding, and a step id recorded by two
branches is one step counted twice.

`fork_join_contract(base)` packages the check as a trajectory
contract over an interleaved trace, where each step names its
branch and declares its writes and reads in its arguments.
Irreversible findings, a duplicate effect, a stale read, spend
past the cap, fail as soon as they are provable. A write-write
conflict is only final at the join step, because a branch may
still overwrite its value to converge, so that verdict lands when
a join tool runs; the join step may declare the merged state and
claimed totals it stands behind, and both are graded. The CLI
grades the same join from a JSON file: `agent-loop-contracts
fork-join join.json --max-total-tokens 1000`, with
`--commutative-keys`, `--shared-read-keys`,
`--deduped-effect-keys`, `--volatile-keys`, `--read-write`, and
`--json` options and exit code 1 on a conflict or reject verdict.
The file carries `base_state` or `checkpoint`, `branches` as a
name-to-spec mapping or a list, and optional claimed totals and
claimed merged state.

Read the limits honestly. This grades recorded writes, reads,
effects, and spend. A read a branch does not declare is
invisible, so a branch that silently depended on a key another
branch rewrote merges clean on paper. Semantic conflicts are not
detected: two branches writing different keys whose values only
make sense together, a discount flag in one and a full price
total in the other, merge clean here and wrong in the world.
Only final writes merge, so a branch that wrote a key and later
restored the base value leaves no write to conflict, though its
effects and spend still count. Commutative delta merging and
preferred-branch resolution are policies the caller declares;
whether a delta merge is correct for a balance, or a preferred
write is the right one, is the caller's claim to defend.

Seeded example, `python3 examples/fork_join.py`: both branches
refund from the same balance and the claimed total double counts
the base, disjoint branches merge with the base counted once,
and the seeded cases catch 12 of 12 planted join faults with 0
false positives on 12 clean near misses. Synthetic by
construction; they show the rules behave as stated, not how
often real joins conflict.

### Termination certificates

A budget cap stops a loop when the money runs out. A termination
certificate says the loop must finish. Name a ranking measure, an
ordered tuple of numeric state keys with floors, and issue the
certificate against the initial state. Every accepted step must
make the measure strictly smaller in lexicographic order, so
`(1, 9)` counts as progress from `(2, 0)`. A bounded number of
grace steps may hold the measure equal for polling or retries,
but grace never permits growth.

```python
from agent_loop_contracts import check_termination, issue_certificate

cert = issue_certificate({"items_left": 3}, ["items_left"])
report = check_termination(
    [{"items_left": n} for n in (3, 2, 2)], cert)
report.verdict   # "violated", step 2 made no progress
cert.bound_steps # 3, exact for a single integer key
```

Findings name the breaking step: equal measure, growth, below
floor, missing or non-numeric key, initial mismatch. Certificates
serialise with a fingerprint, and tampered contents are rejected.
Float and multi-key measures are graded for decrease and floor
only, with no invented step bound. The certificate proves
termination for the measure named, not that the work was useful.
See `examples/termination.py`. Seeded cases catch 5 planted
breaks with 0 false positives on 4 clean near misses.

### Approval contracts

Rollback cannot uncharge a card. An irreversible tool needs consent
checked before dispatch, and a boolean `approved` flag is not
consent: approval for a charge of 50 drifts to 500, one approval
gets spent twice, approval granted against one balance is used
after the balance changed, and the requester approves their own
request. An approval grant binds consent to one exact action:

```python
from agent_loop_contracts import ApprovalLedger, issue_approval

grant = issue_approval(
    "manager", "charge", {"amount": 50, "account": "a1"},
    requester="loop", state={"balance": 100},
    bound_keys=["balance"], ttl_steps=5)
ledger = ApprovalLedger([grant], protected_tools=["charge"])

decision = ledger.authorize(
    "charge", {"amount": 500, "account": "a1"},
    state={"balance": 100}, step_index=0)
decision.allowed  # False, action_mismatch, differing key: amount
```

The grant fingerprints tool and arguments with types kept distinct,
so `50`, `50.0`, and `"50"` are different actions, while dict order
does not matter. Name volatile fields in `ignore_fields` when they
are not part of what was approved; the idempotency key is part of
the action unless ignored. `bound_keys` snapshots state values at
issue time and the action is authorised only while they still
stand. Grants carry an issue step, an expiry step that is itself
still valid, and a use limit that defaults to one. Approver and
requester must differ. `authorize` is the pre-dispatch gate and
consumes a use only when it allows the action, so a refused attempt
does not burn the grant. `check_approvals` grades a recorded run or
trace, `approval_contract` packages the grading for the runner, and
the CLI grades trace and grant files:
`agent-loop-contracts approvals trace.json approvals.json`.

Findings name the exact failure: `unapproved_tool`,
`action_mismatch` with the differing keys, `approval_reuse`,
`expired_approval`, `approval_not_yet_valid`, `state_drift`,
`self_approval`, `tampered_approval`, and
`duplicate_approval_id`. An unspent grant reports as
`unused_approval` at info severity.

Read the limits honestly. This grades recorded arguments and
state, so an unrecorded argument is invisible and a tool nobody
named as protected is not gated. The fingerprint proves the action
matches the grant, not that the named approver really consented;
identity and signing belong to the issuing system. Step indexes
are the expiry clock. The runner form is a backstop that refuses
to let an unapproved state stand; when the step function fires the
external effect itself, gate with `authorize` before dispatch.

Seeded example, `python3 examples/approval.py`: a charge of 500 is
refused without burning the grant, a drifted balance is refused,
the approved charge stands once, and the second spend is refused
as reuse. The seeded cases catch 8 of 8 planted breaks with 0
false positives on 8 clean near misses, including the expiry
boundary step and a two-use grant spent twice. Synthetic by
construction; they show the rules behave as stated, not how often
real approvals drift.

### Compensation (saga) contracts

Approval gates one irreversible tool and rollback restores local
state, but a run that commits several external effects and then
fails halfway strands the early ones: the card is charged, the
stock is reserved, and the shipment step errors. The saga pattern
answers with one declared compensating action per committed
effect, run in strict reverse order when the run fails. The
bookkeeping is where it breaks: an effect commits with no undo
declared, compensations run in commit order, a compensation is
not safe to retry, a failed compensation is swallowed, or
compensations run on a clean run and undo work that should have
stood.

```python
from agent_loop_contracts import SagaLedger, declare_effect

charge = declare_effect(
    "charge", {"amount": 50, "account": "a1"},
    compensation_tool="refund",
    compensation_args={"amount": 50, "account": "a1",
                       "idempotency_key": "refund-1"},
    compensation_idempotent=True, effect_id="charge-1")
ledger = SagaLedger(handlers={"refund": run_refund})

decision = ledger.commit(charge, apply=run_charge)
decision.allowed  # False, missing_compensation, if no undo declared
report = ledger.rollback(reason="shipment failed")
report.verdict    # "compensated", or "compensation_failed"
```

`declare_effect` refuses an irreversible effect with no
compensation, and a compensation not declared idempotent, at
declaration time. `SagaLedger.commit` is the pre-commit gate for
plans built or deserialised any other way: it fails closed before
`apply` runs, so a missing compensation is caught while refusing
is still free. A compensation idempotency key may name only one
effect, since a shared key lets a deduping server swallow the
second undo. `rollback` runs compensations in strict reverse
commit order, keeps going past a failure, and reports each
failure as its own `compensation_failed` finding, never
swallowed; a later `rollback` retries only the effects still
owed, which is why the idempotent declaration is required.
`complete` seals a clean run having run zero compensations, and
a rollback after that is refused by name. `check_compensations`
grades a recorded run or trace against the declared plans for a
stated outcome, `compensation_contract` packages the checks that
are provable mid-run for the runner, and the CLI grades trace and
plan files:
`agent-loop-contracts compensations trace.json plans.json --outcome rolled_back`.

Findings name the exact failure: `missing_compensation`,
`compensation_not_idempotent`, `undeclared_effect`,
`duplicate_effect_commit`, `missing_compensation_run`,
`compensation_out_of_order`, `duplicate_compensation`,
`compensation_on_clean_run`, `compensation_failed`,
`compensation_for_uncommitted`, and `undeclared_compensation`. A
compensation that failed and later succeeded reports as
`compensation_recovered` at info severity, so the failure stays
visible without failing a run that did recover.

Read the limits honestly. This grades declared plans and recorded
calls, so an unrecorded effect is invisible, and a compensation
declared idempotent is trusted to be idempotent: the contract
checks the declaration, not the server. It proves the undo was
declared, ordered, and attempted, not that the undo restored the
world, since a refund is not an uncharge and some effects have no
true inverse. Handlers are your code; the ledger orders and
reports them, it does not invent them. The runner form cannot
know a run has ended, so a compensation that never ran is graded
on the finished trace with its outcome.

Seeded example, `python3 examples/compensation.py`: a shipment
with no declared undo is refused before it applies, a charge and
a reservation commit, the rollback undoes them in reverse order,
a failed refund is reported distinctly and retried on its own,
and a clean saga completes with zero compensations. The seeded
cases catch 8 of 8 planted breaks with 0 false positives on 8
clean near misses, including a recovered compensation and a
reversible effect that owes no undo. Synthetic by construction;
they show the rules behave as stated, not how often real sagas
strand an effect.

### Lease and fencing contracts

Delegation narrows who may act and fork-join merges branches that
split on purpose, but neither stops a worker that pauses past its
lease expiry, loses the record to a takeover, then wakes up still
believing it owns the record and writes over the new holder. Every
step is locally legal, and a lock check at acquire time cannot see
it, because the stale worker really did hold the lock when it
checked. Fencing tokens answer by arithmetic: every lease on a
resource carries a token, tokens for one resource only ever
increase across takeover, release, and expiry, and a write is
authorised only under the highest token issued, from the holder it
was issued to, while the lease is still live.

```python
from agent_loop_contracts import LeaseLedger

ledger = LeaseLedger()
ledger.acquire("record-1", "worker-a", 0, ttl_steps=2)
ledger.acquire("record-1", "worker-b", 2, ttl_steps=5)  # token 2
decision = ledger.authorize_write(
    "record-1", "worker-a", 1, 3, apply=write_record)
decision.allowed  # False, stale_write; write_record never ran
```

`LeaseLedger.acquire` mints the next token or refuses while another
holder's lease is live, and the same holder acquiring again renews
instead of fencing itself. `authorize_write` is the pre-write gate:
holder, token, release, and expiry are checked before `apply`
runs, so a fenced write never happens. Renewal keeps the token,
because authority never lapsed, but renewal after expiry is
refused: lapsed authority must be re-acquired at a higher token, so
writes from the lapsed period stay fenced. The step clock only
moves forward per resource, since a stale clock is how an expired
lease looks live again. `check_leases` grades a recorded run or
trace after the fact from `acquire_lease`, `renew_lease`, and
`release_lease` records plus write records presenting a resource
and token, `lease_contract` packages the grading for the runner,
and the CLI grades trace files:
`agent-loop-contracts leases trace.json --write-tools write_record`.

Findings name the exact failure: `overlapping_lease`,
`token_regression`, `stale_write`, `unknown_token_write`,
`write_without_lease`, `write_without_token`,
`wrong_holder_write`, `lease_id_mismatch`, `expired_write`,
`write_after_release`, `release_by_non_holder`,
`release_without_lease`, `stale_renew`, `unknown_token_renew`,
`wrong_holder_renew`, `renew_after_expiry`, `renew_after_release`,
`renew_without_lease`, and `invalid_lease_record`. An identical
re-acquire by the live holder is a retry and extends the lease, a
duplicate release reports at info severity, and token gaps are
allowed, since tokens must increase but need not be consecutive.

Read the limits honestly. Fencing only works when every writer
presents its token to a gate that checks it, here
`authorize_write` or the resource storing the highest token seen.
A write that bypasses the gate is invisible to the ledger and
visible to `check_leases` only if the trace recorded it with its
token. Holder names are trusted as recorded, so wire them to
framework identity, not model output. Step indexes are the expiry
clock, so a step ttl says nothing about wall time. This proves
authority was current when checked, not that the write was wise.

Seeded example, `python3 examples/lease.py`: worker A leases and
pauses past expiry, worker B takes over at a higher token and
writes, A wakes and is fenced out before its write runs, and
renewal after expiry is refused. The seeded cases catch 9 of 9
planted breaks with 0 false positives on 9 clean near misses,
including takeover after expiry, renewal before expiry, an
identical re-acquire retry, and independent tokens on two
resources. Synthetic by construction; they show the rules behave
as stated, not how often real workers pause past a lease.

### Circuit breaker contracts

Budget caps total spend and stall detection catches a loop cycling
through legal states, but neither stops the retry storm: a
dependency starts failing and the loop keeps calling it every step,
paying full price for each failure and hammering a service that is
already down. Every call is locally legal. The circuit breaker
states the stop rule as a contract. After a declared number of
consecutive failures the breaker opens and calls are refused before
they run, for a declared cooldown in steps. Then the breaker is
half-open: a small number of probe calls are admitted, enough probe
successes close it, and one probe failure reopens it at once with
the cooldown grown by a backoff factor up to a declared cap, so a
dependency that keeps failing is probed less and less often. A
success while closed resets the consecutive failure count, so a
dependency that fails twice, recovers, and fails twice more never
trips a threshold of three.

```python
from agent_loop_contracts import BreakerPolicy, CircuitBreaker

breaker = CircuitBreaker(
    "payments",
    BreakerPolicy(failure_threshold=3, cooldown_steps=5))
decision = breaker.call(step, apply=charge_card)
decision.allowed  # False once open; charge_card never ran
decision.retry_step  # first step a probe may test recovery
```

`admit` reserves a slot and every admission must be settled with
`record_success` or `record_failure`; an outcome with no admission
behind it is refused, so successes cannot be invented to close a
breaker and failures cannot be invented to trip one. `call` runs a
callable through the gate and settles it from the outcome. A late
outcome from a call admitted before the breaker tripped is named
and ignored: it neither closes the breaker nor extends the
cooldown, since only a probe admitted after the cooldown is
evidence the dependency recovered. `BreakerLedger` holds one
breaker per dependency and fails closed on a dependency nobody
registered. The step clock only moves forward per breaker, so a
stale clock cannot make a cooldown look finished. `check_breakers`
grades a recorded run or trace after the fact from records naming a
dependency and an outcome in `args`, `breaker_contract` packages
the grading for the runner, and the CLI grades trace files:
`agent-loop-contracts breakers trace.json --failure-threshold 3`.

Findings name the exact failure: `call_while_open`,
`probe_limit_exceeded`, `unknown_dependency`,
`invalid_breaker_record`, and `step_regression`. A success recorded
while the breaker is open is still a call that should have been
refused, and it does not close the breaker in the grading either.

Read the limits honestly. The breaker only governs calls that pass
through the gate, and grading only sees calls the trace recorded
with a dependency and an outcome. Outcomes are trusted as recorded,
so wire them to the real result of the call, not model output.
Step indexes are the cooldown clock, so a cooldown in steps says
nothing about wall time. An admitted probe that is never settled
holds its slot and the breaker stays half-open. Consecutive
failures are the trip signal; a dependency failing half its calls
forever without three in a row never trips. This proves calls
stopped when the contract said stop, not that the fallback path
was wise.

Seeded example, `python3 examples/circuit_breaker.py`: payments
fails three times and the breaker opens, the next call is refused
before it runs, a probe after the cooldown fails and reopens the
breaker with the cooldown doubled, and a later probe succeeds and
closes it. The seeded cases catch 9 of 9 planted breaks with 0
false positives on 9 clean near misses, including a success
resetting the count below the threshold, the escalated cooldown
respected, a two-probe close, and independent breakers on two
dependencies. Synthetic by construction; they show the rules behave
as stated, not how often real dependencies fail in runs.

### Budget reservation expiry and reclamation

A shared budget envelope has a failure a total cap cannot see. One
child reserves most of the envelope, stalls, and never spends it.
Sibling work is refused for budget nobody is using, or the parent
quietly promises the same units twice. Delegation contracts check
that sibling reservations fit the parent envelope, but a
reservation there is never released mid-run, because the child may
still act. Safe, and it strands budget behind a child that has
stopped acting. A reservation with a lifetime fixes that:

```python
from agent_loop_contracts import ReservationLedger

pool = ReservationLedger(1000, max_holder_share=0.8)
pool.reserve("researcher", 700, 0, ttl_steps=2,
             reservation_id="r1")
decision = pool.reserve("writer", 700, 1, ttl_steps=5,
                        reservation_id="r2")
decision.allowed   # False, insufficient_capacity, 300 available
decision = pool.reserve("writer", 700, 2, ttl_steps=5,
                        reservation_id="r2")
decision.allowed   # True, expiry reclaimed the stalled 700
decision = pool.spend("r1", 100, 3, holder="researcher")
decision.allowed   # False, spend_after_expiry
```

`ReservationLedger` holds one pool of integer units, tokens by
default. A reservation earmarks units for one holder, spendable
from its issue step up to but not including its expiry step.
Partial spends commit units and leave the remainder reserved; a
spend past the remainder is refused whole, never partially
applied. Release returns the remainder at once and is idempotent,
so cleanup can run twice. When the step clock reaches the expiry
step, the unspent remainder is reclaimed into the pool
automatically, and a later spend against the expired reservation
is refused by name instead of spending units that may already
belong to a sibling. Committed spend is never reclaimed. Renewal
extends a live reservation, but renewal after expiry is refused:
lapsed authority must be reserved again under a new id, so the
reclaimed period stays reclaimed. Reservation ids are never
reused, even after expiry or release, so a late spend naming an
old id cannot land on a new reservation that shares it, while an
identical re-reserve under a live id is a retry that earmarks
nothing twice. The step clock only moves forward, so a stale
clock cannot make an expired reservation look live.

Three optional policy caps guard against one holder starving the
pool. `max_ttl_steps` bounds any single reservation or renewal,
`max_lifetime_steps` bounds the whole life from issue so renewals
cannot hold units forever, and `max_holder_share` bounds the
fraction of the pool one holder may hold live at once. The pool
invariant is stated in every decision: committed plus live
reserved plus available equals capacity. `check_reservations`
grades a recorded run or trace from `reserve_budget`,
`spend_reservation`, `release_reservation`, and
`renew_reservation` records, `reservation_contract` packages the
grading for the runner, and the CLI grades trace files:
`agent-loop-contracts reservations trace.json --capacity 1000`.
Reservations serialise with a fingerprint, so edited contents are
rejected.

Findings name the exact failure: `over_reservation`,
`holder_share_exceeded`, `ttl_exceeds_policy`,
`reservation_id_reuse`, `reservation_id_conflict`,
`spend_after_expiry`, `spend_after_release`,
`spend_exceeds_reservation`, `spend_unknown_reservation`,
`wrong_holder`, `renew_after_expiry`, `renewal_not_extension`,
`invalid_reservation_record`, and `step_regression`. A duplicate
release reports at info severity.

Read the limits honestly. Units are integers, so reserve tokens
or minor currency units, not fractional dollars. Step indexes are
the expiry clock, so a ttl in steps says nothing about wall time.
Only reservations and spends through the ledger, or recorded in
the trace, are governed; a child spending outside the pool is
invisible here. Holder names are trusted as recorded. Expiry
reclaims unspent units, never spent ones; undoing committed spend
is a compensation question. A holder share cap trades utilisation
for fairness, since a lone holder is still capped while the pool
sits idle.

Seeded example, `python3 examples/reservation.py`: a researcher
reserves 700 of 1,000 and stalls, the writer sibling is refused
while the reservation is live, expiry reclaims the 700 at step 2
and the sibling reservation stands, and the stalled holder
spending against its expired reservation is refused. The seeded
cases catch 10 of 10 planted breaks with 0 false positives on 10
clean near misses, including expiry reclamation for a sibling, an
identical retry, a spend on the last valid step, and a share
exactly at the cap. Synthetic by construction; they show the
rules behave as stated, not how often real reservations strand a
pool.

### Inference budget contracts

A total token cap cannot see how a model call actually spends.
Prefill work is the uncached part of the prompt, decode work is
the output, the KV cache holds the whole context whether it was
cached or not, and latency is paid per step either way. A loop
that resends a long prompt with no prefix cache reuse, lets one
step decode without bound, or grows context until the KV
footprint crowds out sibling sequences stays inside a plain
token total for a long time. An inference budget caps the shape:

```python
from agent_loop_contracts import (
    InferenceBudget, InferenceGate, ModelShape,
)

shape = ModelShape(layers=32, kv_heads=8, head_dim=128)
budget = InferenceBudget(
    max_prefill_tokens_per_step=4000,
    max_output_tokens_per_step=1000,
    max_kv_bytes_per_step=shape.kv_bytes(8000),
    max_latency_ms_per_step=5000,
    max_total_prefill_tokens=10000,
    max_total_latency_ms=20000)
gate = InferenceGate(budget, shape)
decision = gate.plan(0, 9000, max_output_tokens=100,
                     latency_budget_ms=900)
decision.allowed   # False, prefill_tokens_exceeded
decision = gate.plan(0, 7000, cached_tokens=6500,
                     max_output_tokens=500,
                     latency_budget_ms=2000)
decision.allowed   # True, prefill is only 500 tokens
decision = gate.settle(0, 320, latency_ms=1400)
decision.allowed   # True, unused reservation released
```

`ModelShape` turns context length into a KV byte estimate with
the standard arithmetic: two tensors (keys and values) times
layers times KV heads times head dimension times bytes per
element, so the shape above estimates 131,072 bytes per context
token. `bytes_per_element` covers fp8 or packed storage, and
`kv_window_tokens` caps the estimate for sliding-window
attention. `InferenceBudget` declares per-step caps on prefill
(prompt minus cached), output, context (prompt plus output,
cached part included), estimated KV bytes, and latency, plus
cumulative caps on prefill, output, and latency across the run,
a cap on average latency per output token, and an optional
floor on the cumulative prefix cache hit rate after a warmup,
so a cold first prompt is not a violation. A budget with no cap
at all is refused at declaration time.

`InferenceGate.plan` checks a call before it runs and reserves
the worst case, full planned output and latency, against the
cumulative caps, so two live plans cannot promise the same
headroom twice. `settle` records the actual output and latency
and releases the rest of the reservation, so a short answer
does not strand budget. Output or latency past the plan is
refused by name and recorded anyway, because the spend already
happened; the refusal is the signal to fix the caller.
`cancel` releases a plan whose call never ran. Plans warn when
they bring a cumulative cap near its limit, following the
budget governor.

`check_inference` grades a recorded run or trace after the
fact. A graded record carries `prompt_tokens`, `cached_tokens`,
`output_tokens`, and `latency_ms` in `args`, nested under
`args["inference"]` or flat, with `input_tokens`,
`completion_tokens`, and `duration_ms` accepted as aliases.
Cumulative caps report at the step that crosses them, not on
every later step. `inference_contract` packages the grading
for the runner, and the CLI grades trace files:
`agent-loop-contracts inference trace.json
--max-prefill-tokens-per-step 4000`. A violating trace compiles
into regression cases with `compile_inference_regressions`:
each case carries the budget, the model shape, the cumulative
totals before the bad step, and the recorded usage, so
`check_inference_regression` replays a candidate usage in the
same cumulative context instead of in isolation. Budgets and
shapes serialise with a fingerprint, so edited contents are
rejected.

Findings name the exact failure: `prefill_tokens_exceeded`,
`output_tokens_exceeded`, `context_tokens_exceeded`,
`kv_cache_exceeded`, `latency_exceeded`,
`decode_latency_exceeded`, `total_prefill_tokens_exceeded`,
`total_output_tokens_exceeded`, `total_latency_exceeded`,
`cache_hit_rate_below_floor`, `cached_tokens_exceed_prompt`,
`missing_latency`, `invalid_inference_record`, and
`step_regression`.

Read the limits honestly. The KV number is an estimate from the
declared shape, not a measurement: allocator overhead,
fragmentation, paged block rounding, and quantization metadata
are not counted, and a shape that does not match the served
model estimates the wrong footprint with complete confidence.
Cached tokens are trusted as recorded; wire them to provider or
server usage data, not to model output. Latency is one number
per step, so time to first token and per-token decode time
cannot be separated from it; the per-output-token cap is an
average over the step, queueing included. One record is one
sequence, so batching shows up only as the totals you record. A
cache hit floor punishes a workload whose prompts genuinely
never repeat, and the cumulative rate includes the warmup
prompts, so set the floor only where reuse is expected. This
governs spend shape, not answer quality.

Seeded example, `python3 examples/inference.py`: an uncached
9,000 token prompt is refused before the call runs, a 7,000
token prompt with 6,500 cached plans and settles cleanly, and
a trace crossing the run prefill cap compiles into a regression
case whose recorded usage replays as a violation while a cached
fix passes. The seeded cases catch 13 of 13 planted breaks with
0 false positives on 9 clean near misses, including a long
prompt carried by prefix cache, caps met exactly, and a
sliding window bounding the KV estimate. Synthetic by
construction; they show the rules behave as stated, not how
often real loops waste prefill.

### KV prefix cache fairness contracts

A shared prefix cache is where one tenant quietly taxes every
other tenant. A tenant that admits prefixes without a quota
fills the cache, a naive eviction policy then throws out a
prefix another tenant has pinned or is actively decoding
from, reuse credit gets claimed for hits that never happened,
and a small tenant whose admission was refused once waits
forever while larger tenants keep arriving. A fairness policy
declares the shape in cache blocks, the unit paged KV
allocators already count in:

```python
from agent_loop_contracts import (
    PrefixCacheLedger, PrefixCachePolicy,
)

policy = PrefixCachePolicy(
    capacity_blocks=100, tenant_quota_blocks=60,
    guaranteed_blocks=20, max_pinned_share=0.3,
    max_wait_steps=2, tokens_per_block=16)
cache = PrefixCacheLedger(policy)
cache.admit("tenant-a", "sys", 20, 0, pinned=True)
cache.admit("tenant-b", "big", 60, 1)
decision = cache.evict("sys", 2, tenant="tenant-b")
decision.allowed   # False, evict_pinned_prefix
decision = cache.reuse("tenant-b", "sys", 3, 320,
                       claimed_credit=320)
decision.allowed   # True, tenant-a earns 320 credit tokens
```

`PrefixCachePolicy` caps total capacity, one tenant's resident
blocks (absolute quota, share of capacity, or the tighter of
both), and the pinned share of capacity, so pinning cannot
become a land grab. `guaranteed_blocks` is a residency floor
no other tenant may evict a tenant below. `admit` refuses a
prefix that breaks quota, the pinned cap, or capacity, and
with `evict=True` it first applies a fair eviction plan: the
admitting tenant's own least recently used prefixes go first,
then prefixes from the tenant furthest above its floor, least
recently used first within a tenant. `plan_eviction` shows
that plan without applying it. Pinned prefixes and prefixes
with in-flight uses, held by `begin_use` and `end_use`
reference counts, are never eviction candidates, and a refused
plan evicts nothing. Re-admitting a resident prefix is a
touch, not a second copy, and the same id under another
tenant or size is a conflict.

`reuse` records a cache hit and settles the books: the
reusing tenant saves the tokens, the owner earns credit for
exactly those tokens when the tenants differ, and self reuse
earns none, so credit cannot be farmed from your own prefix.
A claimed credit that does not match the computed credit is
refused whole, a reuse claim larger than the prefix itself is
refused when `tokens_per_block` is declared, and reuse of an
evicted prefix is named as a miss, not a hit. An admission
refused for capacity starts a wait; once the wait passes
`max_wait_steps`, admissions by other tenants that would
consume the space the waiter needs are refused until the
waiter is admitted or cancels with `cancel_wait`.

`check_prefix_cache` grades a recorded run or trace after the
fact from `admit_prefix`, `evict_prefix`, `pin_prefix`,
`unpin_prefix`, `begin_prefix_use`, `end_prefix_use`,
`reuse_prefix`, `remove_prefix`, and `cancel_prefix_wait`
records, or an `action` field in `args`, nested under
`args["prefix_cache"]` or flat. `prefix_cache_contract`
packages the grading for the runner, the CLI grades trace
files with `agent-loop-contracts prefix-cache trace.json
--capacity-blocks 100`, and policies serialise with a
fingerprint, so edited contents are rejected.

Findings name the exact failure: `tenant_quota_exceeded`,
`capacity_exceeded`, `pinned_cap_exceeded`,
`evict_pinned_prefix`, `evict_in_flight_prefix`,
`evict_below_guarantee`, `reuse_of_evicted_prefix`,
`reuse_credit_mismatch`, `reuse_exceeds_prefix`,
`starvation_bound_exceeded`, `prefix_conflict`,
`tenant_mismatch`, `use_underflow`, `unknown_prefix`,
`invalid_prefix_cache_record`, and `step_regression`.

Read the limits honestly. Blocks are counted as declared;
allocator fragmentation, block sharing between prefixes with
a common ancestor, copy-on-write splits, and quantization
metadata are not seen, so a declared block count that does
not match the server misstates residency. Tenant names, pin
state, and in-flight counts are trusted as recorded; wire
them to server state, not to tenant claims. Reuse credit is
accounting, not payment: it proves the books balance, not
that a hit saved the latency the tokens imply. The starvation
bound counts steps, not wall time, and it cannot make a
waiter retry. Fair eviction here is max-min over declared
floors, not optimal hit rate; a workload where one tenant's
prefixes are genuinely hotter will lose hits to the floor,
and that trade is the policy working as declared.

Seeded example, `python3 examples/prefix_cache.py`: tenant-b
cannot evict tenant-a's pinned system prefix, an overclaimed
reuse credit is refused, an honest cross-tenant hit credits
the owner exactly, and a third tenant admits through a fair
eviction that takes the tenant furthest above its floor down
to that floor. The seeded cases catch 15 of 15 planted breaks
with 0 false positives on 10 clean near misses, including a
quota met exactly, eviction down to the floor exactly, and a
pinned cap met exactly. Synthetic by construction; they show
the rules behave as stated, not how often real caches are
unfair.

### Rollout contracts for group-relative post-training

Group-relative post-training trains on groups of sampled
completions for one prompt: the group mean is the baseline,
the spread sets the scale, and each completion is pushed up
or down by its advantage. The failure modes are quiet. A
group sampled from a policy several versions old is trained
as if it were fresh. A group where every reward is identical
carries no signal and still consumes an update. Advantages
get clipped before they are normalised instead of after, so
the bound the run claims is not the bound it applies. The
same group is replayed into a second update and counted
twice, a truncated completion is scored as if it had
finished, and the KL drift of an update goes unreported.

```python
from agent_loop_contracts import RolloutLedger, RolloutPolicy

policy = RolloutPolicy(
    group_size=4, max_policy_lag=1,
    max_kl_per_update=0.02, advantage_clip=1.5,
    reward_min=0.0, reward_max=1.0,
    max_truncated_share=0.25)
trainer = RolloutLedger(policy)
trainer.begin_group("g1", 0, policy_version=0)
for offset, reward in enumerate((0, 0, 1, 1)):
    trainer.record_rollout(
        "g1", "g1-r%d" % offset, 1 + offset, reward, tokens=100)
sealed = trainer.seal_group("g1", 5)
sealed.advantages   # -1, -1, 1, 1 against the group baseline
trainer.advance_policy(3, 6)
decision = trainer.apply_update(7, ["g1"], kl=0.01)
decision.allowed    # False, stale_policy_group
```

`RolloutPolicy` declares the exact group size, the oldest
behaviour policy a trained group may come from, the KL cap
one update may not pass (setting it makes the KL figure
mandatory), how advantages are computed, the reward range a
grader may legitimately return, completion and per-update
rollout token caps, the share of truncated completions an
update may contain, and how many epochs one group may be
trained for. `begin_group` opens a group under one behaviour
policy version, `record_rollout` adds completions (one policy
version per group, each rollout id exactly once),
`seal_group` freezes a full group and computes its baseline,
and `apply_update` trains on sealed groups only after
checking policy lag, KL, degenerate groups, truncation
share, token budget, epoch count, and any claimed advantages
against a recomputation in the declared order: centre on the
group mean, divide by the population standard deviation when
the mode says so, clip last. A refused update trains on
nothing, not on the groups that happened to pass.
`check_rollouts` grades a recorded run from
`begin_rollout_group`, `record_rollout`,
`seal_rollout_group`, `apply_policy_update`, and
`advance_policy_version` records, `rollout_contract` packages
the grading as a trajectory contract, and the CLI gains
`rollouts trace.json --group-size N` with lag, KL, clip,
reward bound, token, truncation, and epoch options.

Honest limits. Rewards, token counts, truncation flags,
policy versions, and the KL figure are trusted as recorded;
this checks the arithmetic and the bookkeeping around them,
not whether the grader rewarded the right thing or the KL
estimate matches the true divergence. The standard deviation
is the population form over the group, so a trainer using the
sample form will see its claimed advantages refused, which is
the point of declaring the order, but the declaration has to
match the trainer. A lag bound counts policy versions, not
wall time or gradient steps inside a version, and it cannot
make a stale group fresh, only refuse to train on it. Nothing
here judges whether the reward itself is hackable; a bounded,
exactly-once, fresh group can still teach the wrong lesson.

Seeded example, `python3 examples/rollout.py`: a fresh group
trains, a group left three versions behind is refused, and a
flat group with identical rewards is sealed with zero
advantages and refused as a training input. The seeded cases
catch 18 of 18 planted breaks with 0 false positives on 10
clean near misses, including a lag met exactly, a KL figure
at the cap, and advantages clipped exactly at the bound.
Synthetic by construction; they show the rules behave as
stated, not how often real training runs break them.

### MoE routing contracts

A mixture-of-experts layer sends each token to a few of many
experts, and the router is where the quiet failures live. One
expert attracts far more than its share while others starve.
An expert buffer fills and the overflow tokens are dropped,
but the drop count goes unreported, so a run that discarded
a tenth of its tokens reads exactly like a run that
discarded none. A capacity factor is configured and then not
enforced. The same batch, routed again under the same
router, lands on different experts, so a replay or a resumed
run is not reproducing the computation it claims to.

```python
from agent_loop_contracts import MoeLedger, MoePolicy

policy = MoePolicy(
    num_experts=4, top_k=2, capacity_factor=1.25,
    max_expert_share=0.6, min_expert_share=0.1,
    max_load_imbalance=2.5, max_dropped_share=0.125)
router = MoeLedger(policy)
router.begin_batch("b1", 0, 8, input_fingerprint="input-1")
step = 1
for offset in range(8):
    for expert in ((0, 1) if offset % 2 == 0 else (2, 3)):
        router.route("b1", "t%d" % offset, expert, step)
        step += 1
sealed = router.seal_batch(
    "b1", step, claimed_dropped=0, claimed_accepted=16)
sealed.allowed   # True, 16 accepted, 0 dropped, loads 4/4/4/4
```

`MoePolicy` declares how many experts, how many each token
selects, the capacity factor that sizes each expert buffer
(`ceil(capacity_factor * tokens * top_k / num_experts)`
accepted assignments, the usual Switch-style sizing
generalised to top-k), load balance bounds on the hottest
and coldest expert share of selected assignments and on the
hottest load over the mean, the share of assignments and of
fully dropped tokens a batch may lose, and whether gate
weights must be present and normalised per token.
`begin_batch` opens a batch with a declared token count, an
optional input fingerprint, and a router version, `route`
records one token-to-expert assignment and refuses an
accepted assignment past expert capacity, so overflow must
be recorded as dropped rather than accepted past the
buffer, and `seal_batch` freezes a complete batch only
after checking that every token selected exactly `top_k`
experts, that claimed accepted, dropped, fully dropped, and
per-expert load counts match the recorded assignments
exactly, that no assignment was dropped while its expert
still had room, that dropped shares and load balance sit
inside the declared bounds, and that a batch with the same
input fingerprint under the same router version routed
identically before. Accepted plus dropped therefore equals
tokens times top_k, and a token that lost every expert is
counted separately from one that lost a single assignment.
`replay_batch` re-checks a claimed re-routing of a sealed
batch assignment by assignment. `check_moe_routing` grades
a recorded run from `begin_moe_batch`, `route_to_expert`,
`seal_moe_batch`, and `replay_moe_batch` records,
`moe_contract` packages the grading as a trajectory
contract, and the CLI gains `moe trace.json --num-experts N`
with top-k, capacity factor, balance, dropped share, and
gate weight options.

Honest limits. Token ids, expert choices, gate weights,
dropped flags, input fingerprints, and router versions are
trusted as recorded; this checks the arithmetic and the
bookkeeping around them, not whether the router chose well
or whether a fingerprint really identifies the input.
Determinism is judged on recorded assignments for the same
fingerprint and router version, so nondeterminism the
record does not show is invisible here. Load balance bounds
are shares of selected assignments in one batch; they say
nothing about balance across layers, across devices, or
over a training run. Capacity is counted in assignments,
not bytes or time. Nothing here judges whether dropping
tokens was a good trade, only that every drop was counted
and inside the declared share.

Seeded example, `python3 examples/moe.py`: a balanced batch
seals with exact accounting, a seal that undercounts a
dropped token is refused by name and then seals with honest
counts, and the same input routed again under the same
router lands on the same experts. The seeded cases catch 19
of 19 planted breaks with 0 false positives on 11 clean
near misses, including a capacity buffer filled exactly,
drops accounted at the share bound, and a router version
change that may legitimately route differently. Synthetic
by construction; they show the rules behave as stated, not
how often real routers break them.

### Gradient synchronisation contracts

Data-parallel training replicates the weights on every rank,
computes a gradient on each rank's shard, and synchronises
the gradients before the optimiser step. The failures are
quiet because every rank still produces a plausible
gradient. One rank is missing from the all-reduce, so the
update is computed from a subset of the batch while the
logs claim the full batch. A rank contributes a gradient
computed at an old weight version, so the update mixes
gradients from different models. Shards are uneven and each
rank averages over its own shard before a mean all-reduce,
so a sample on a small shard counts more than a sample on
a large shard, and the loss the run reports is not the
loss it optimised. After the sync the replicas hold
different checksums, so the next step starts from different
weights on different ranks.

```python
from agent_loop_contracts import (
    GradientSyncLedger, GradientSyncPolicy)

policy = GradientSyncPolicy(world_size=4)
sync = GradientSyncLedger(policy)
sync.begin_step(0, 0)
counts = (30, 10, 10, 10)
for rank, count in enumerate(counts):
    sync.contribute(0, rank, 1 + rank, 0, count,
                    scale=4.0 * count / 60)
sealed = sync.seal_step(0, 5, claimed_total_samples=60)
sealed.allowed   # True, every sample counts alike
```

`GradientSyncPolicy` declares how many ranks, how stale a
contributed gradient may be in weight versions and how
wide the version spread inside one step may be, the
weighting the synchronised gradient must realise
(`sample_weighted`, so every sample counts alike, `equal`,
so every participating rank counts alike, or `sum`, so
local mean gradients are summed), whether a partial
all-reduce may stand and with how many participants at
minimum, whether post-sync replica checksums and dynamic
loss scales must agree, and optional bounds on the recorded
gradient norm and shard size imbalance. Weighting is
checked as arithmetic, not as a named mode: a rank whose
local mean gradient is multiplied by `scale` before a
reduction that divides by `divisor` has effective weight
`scale / divisor`, and that must equal the declared target
weight, so a mean all-reduce with corrected scales and a
sum all-reduce with fractional scales both pass, and an
uncorrected uneven shard fails under either spelling.
`begin_step` opens an optimiser step, `contribute` records
one rank's gradient with the weight version it was computed
at, its shard size, and its scale, and `seal_step` freezes
the step only after checking that the participant set is
complete or a declared partial set, that claimed
participants, missing ranks, and total samples match the
recorded contributions exactly, that every gradient sits
inside the staleness and spread bounds, that effective
weights match the declared weighting, and that the claimed
new weight version is exactly one past the version the
update applied to. Steps seal in the order they began and
a sealed step cannot be replayed. `check_gradient_sync`
grades a recorded run from `begin_grad_step`,
`contribute_gradient`, and `seal_grad_step` records,
`gradient_sync_contract` packages the grading as a
trajectory contract, and the CLI gains
`gradsync trace.json --world-size N` with staleness,
weighting, partial, checksum, and loss scale options.

Honest limits. Ranks, weight versions, shard sizes,
scales, norms, loss scales, and checksums are trusted as
recorded; this checks the arithmetic and bookkeeping
around them, not whether a gradient points the right way
or whether a checksum really hashes the weights. Two ranks
can agree on a checksum and both be wrong. The norm of the
synchronised gradient cannot be derived from per-rank
norms, so only a declared per-rank bound is checked. What
the policy does not declare is not judged: a step with no
checksum policy passes with no checksums recorded, and
differing loss scales pass when agreement is not declared.
Staleness counts weight versions, not wall time.

Seeded example, `python3 examples/gradsync.py`: uneven
shards with uncorrected scales are refused by name,
corrected scales seal with every sample counting alike, a
step missing one rank cannot seal as a full batch, and a
stale gradient from the missing rank is refused. The
seeded cases catch 24 of 24 planted breaks with 0 false
positives on 14 clean near misses, including staleness and
version spread met exactly at the bound, a declared partial
all-reduce at its minimum, and the same update spelled
with fractional scales over a sum reduction. Synthetic by
construction; they show the rules behave as stated, not
how often real training runs break them.

### Reward drift contracts

Post-training optimises a proxy. The reward model, verifier,
or judge that scores completions is not the thing anyone
actually wants, and the gap between the two is where reward
hacking lives. The proxy mean climbs window after window
while a held-out reference, human labels or a verifier the
policy never trains against, stays flat, so the gain is the
policy learning the scorer rather than the task. The scorer
itself moves: a checkpoint is swapped, a judge prompt is
edited, and scores before and after are compared as if they
were one scale. Completions get longer and the proxy pays
for length. Scores pile up at the top of the scale, where
the proxy can no longer tell good completions from better
ones. A single window mean, the number training logs
report, shows none of this.

The mechanism is anchor calibration. Register frozen anchor
completions with the scores they received at calibration,
then re-score every anchor in every window. Anchors do not
change, so movement in their scores is movement in the
scorer, measured as mean drift, largest single anchor drift
(a mean can hide two anchors moving in opposite
directions), and preference order flips between anchor
pairs.

```python
from agent_loop_contracts import (
    RewardDriftLedger, RewardDriftPolicy)

policy = RewardDriftPolicy(
    max_anchor_mean_drift=0.1, min_policy_samples=2,
    min_heldout_samples=1, max_goodhart_gap=0.2,
    reward_min=0.0, reward_max=1.0)
ledger = RewardDriftLedger(policy)
ledger.register_anchor("a-low", 0, 0.2,
                       reward_model_version="rm-1")
ledger.register_anchor("a-high", 1, 0.8,
                       reward_model_version="rm-1")
# window 0 seals as the baseline; window 1 proxy gains on
# held-out samples while the reference stays flat, and the
# seal is refused as goodhart_gap_exceeded
```

`RewardDriftPolicy` requires the anchor mean drift bound,
because a drift bound is meaningless without the scale it
was chosen for, and defaults the per-anchor bound to three
times it. The rest is opt-in: an order flip share bound
over anchor pairs whose baseline gap clears
`min_anchor_gap`, the Goodhart gap (how much more the proxy
gained than the reference on held-out samples, against the
first sealed window of the epoch), a reference drop bound,
a per-window proxy gain jump bound, mean completion length
growth against the baseline window, saturation share at
the top of a declared scale, and a policy score variance
floor. Bounds that would be vacuous without their inputs
are refused at construction: a Goodhart bound needs
held-out samples required, a saturation bound needs the
scale top declared. The anchor set freezes at the first
window, scores from a different reward model version than
the calibration are refused by name, and a deliberate
scorer change goes through `rebaseline_anchors`, which
re-scores the whole anchor set and starts a new baseline
epoch so gains across the change are incomparable instead
of silently comparable. Claimed window statistics must
match the recorded scores exactly. `check_reward_drift`
grades a recorded run from `register_reward_anchor`,
`begin_reward_window`, `record_reward_score`,
`seal_reward_window`, and `rebaseline_reward_anchors`
records, `reward_drift_contract` packages the grading as a
trajectory contract, and the CLI gains
`reward-drift trace.json --max-anchor-mean-drift X` with
drift, Goodhart, length, and saturation options.

Honest limits. Scores, token counts, sample kinds, and
reward model versions are trusted as recorded. This checks
the arithmetic around them, not whether a reference score
is really held out or whether the anchor set covers the
behaviours that matter. A scorer can drift on inputs the
anchors do not resemble and pass here. The Goodhart gap
compares mean gains, so a collapse on a few held-out
samples can hide inside a good mean. The first sealed
window of an epoch is the baseline, so a run whose first
window is already hacked measures later gains against a
hacked baseline; anchors guard scorer movement, not a
policy that was already gaming a stable scorer before
recording started. What the policy does not declare is not
judged: with no Goodhart bound declared, a proxy gain with
a flat reference seals, and the decision still reports the
gap.

Seeded example, `python3 examples/reward_drift.py`: a
baseline window seals, a window where the proxy gains and
the reference does not is refused by name with the gap
measured, and anchors drifting together refuse the seal as
scorer movement. The seeded cases catch 26 of 26 planted
breaks with 0 false positives on 12 clean near misses,
including drift and Goodhart gap met exactly at the bound,
a re-baseline starting a new epoch, and undeclared bounds
passing unjudged. Synthetic by construction; they show the
rules behave as stated, not how often real post-training
runs hack their reward.

### Eval contamination contracts

An eval only measures generalisation if the model has not
already seen it. The failures are quiet because the score
still looks like a score. An eval question is copied into a
fine-tuning file with the punctuation changed. A long
training document embeds one eval item verbatim, so the
overlap is tiny as a share of the document and total as a
share of the eval item. The prompt is clean but the answer
key travelled with it. A canary string planted in the eval
suite shows up in training data, which proves the suite
itself leaked. Train and eval rows are split by row instead
of by source, so two rows from one document land on
opposite sides and the split leaks through the shared
source even when no text matches.

The mechanism is a declared overlap shape, checked before
an item is admitted. Text is normalised (Unicode NFKC,
case folded, punctuation treated as a separator), then
compared as sets of word shingles under two bounds:
Jaccard similarity, which catches near-duplicates of
similar length, and containment, shared shingles over the
smaller set, which catches an eval item embedded in a long
document and a short excerpt admitted on its own. Items
shorter than the shingle size fall back to token sets, so
a short eval item is still compared instead of skipped.

```python
from agent_loop_contracts import (
    ContaminationLedger, ContaminationPolicy)

policy = ContaminationPolicy(
    max_jaccard=0.5, max_containment=0.8, shingle_size=3)
ledger = ContaminationLedger(policy)
ledger.register_eval(
    "eval-1", 0,
    "a train leaves the station at dawn and travels "
    "toward the river crossing near the old mill",
    answer="forty two kilometres per hour")
ledger.freeze_eval_suite(1, "suite-1")
# a clean item is admitted; a long document embedding the
# eval item is refused as containment_exceeded, and an
# item carrying only the answer as answer_leak
```

`ContaminationPolicy` requires the Jaccard bound, because
an overlap bound is meaningless without the value its
owner chose for their data, and defaults containment to
0.8. An exact normalised match is refused at any
thresholds. Registered answers of at least
`min_answer_tokens` tokens and a registered canary are
searched as token sequences inside training text, a shared
source group across the split is refused even with no
textual overlap, and `require_source_group` refuses items
that declare no group. An optional `max_eval_overlap`
bound keeps near-duplicate eval items from inflating the
effective sample size, and exact eval duplicates are
refused regardless. Registering an eval item after
training items were admitted checks it against them in
reverse, so a late eval set cannot launder a leak.
Freezing pins the suite version, sealing freezes both
sides, and claimed decontamination statistics must match
the recorded checks exactly, so a report cannot claim a
maximum similarity the checked items do not support.
Sealing also refuses a declared answer check that never
ran because no answer was registered. Candidate pairs
come from a shingle inverted index, so the check stays
fast as the suite grows. `check_contamination` grades a
recorded run from `register_eval_item`, `register_canary`,
`freeze_eval_suite`, `admit_training_item`, and
`seal_dataset` records, `contamination_contract` packages
the grading as a trajectory contract, and the CLI gains
`contamination trace.json --max-jaccard X` with
containment, shingle, answer, and source group options.

Honest limits. This is lexical overlap, not semantic
overlap. A paraphrase, a translation, or a reworded
question with the same answer and different words can pass
every bound here; the answer and canary checks catch only
the leaks that carry those exact token sequences.
Normalisation folds case, punctuation, and compatibility
characters, but not number formats, synonyms, or code
reformatting that renames identifiers. Thresholds are
declared shapes, not findings about what overlap is safe
for a given benchmark: boilerplate shared by every item in
a domain can trip a tight bound, and a loose bound admits
real near-duplicates. Answers shorter than
`min_answer_tokens` are not searched, because a two word
answer matches everywhere. Ids, source groups, and the
text itself are trusted as recorded; this checks the
overlap arithmetic around them, not whether the registered
suite is the suite that was actually run or whether
training data the ledger never saw contained the eval set.

Seeded example, `python3 examples/contamination.py`: a
clean item is admitted, a long document embedding the eval
item is refused on containment with Jaccard inside its
bound, and an item carrying only the answer is refused as
an answer leak. The seeded cases catch 12 of 12 planted
breaks with 0 false positives on 6 clean near misses,
including a paraphrase passing the lexical bounds and
near-duplicate eval items passing when no eval overlap
bound is declared. Synthetic by construction; they show
the rules behave as stated, not how often real datasets
are contaminated.

### Context compaction fidelity contracts

A long-running loop eventually compacts its history: the
transcript is replaced by a summary and the run continues
from the summary. The failures are quiet because the
summary still reads like a summary. A constraint stated
once is dropped. A negated commitment is carried as an
affirmed one, so "do not book the refund yet" becomes
"book the refund". An identifier is paraphrased into a
different identifier. A commitment nobody made is
invented. A value superseded hours ago is carried instead
of its replacement, so the stale value silently wins. An
unresolved item is written up as settled, and provenance
is stripped until a user instruction and a tool result
look the same.

The mechanism is a pinned-fact ledger checked at
compaction time. Facts that must survive are declared as
they arise, each with a kind (commitment, constraint,
identifier, unresolved, or value), a key naming the slot
it fills, its exact value, its polarity, and its source.
Declaring a new fact for a slot supersedes the old one,
so the ledger knows which values are stale. An unresolved
fact stops being pinned only against a recorded
resolution. A proposed compaction declares what it
carries, fact by fact, and is refused when a pinned fact
is dropped, carried with flipped polarity, an altered
value, or a superseded version, closed without a
resolution, or stripped of provenance, and when the
summary invents a fact or grows past the declared share
of the source it replaces. An accepted compaction is the
new baseline, so drift across repeated compactions is
caught at each step instead of compounding.

```python
from agent_loop_contracts import (
    CompactionLedger, CompactionPolicy)

ledger = CompactionLedger(
    CompactionPolicy(max_summary_ratio=0.5))
ledger.declare_fact(
    "c1", 0, "constraint", "refund-approval",
    "manager approval", polarity="negated", source="user")
ledger.declare_fact(
    "id1", 1, "identifier", "order", "ORD-1042",
    source="tool:lookup")
# a summary carrying only the identifier is refused as
# dropped_pinned_fact; carrying the constraint as affirmed
# is refused as polarity_flipped
```

`CompactionPolicy` requires the maximum summary ratio,
because a compaction bound is meaningless without the
share of the source its owner chose to keep. Which kinds
are pinned, whether provenance must be carried, and
whether undeclared facts may appear are declared
switches, and what the policy does not pin is not judged:
a dropped unpinned fact retires at an accepted compaction
and cannot return later. Claimed preserved and dropped
counts must match the carry list exactly. `check_compaction`
grades a recorded run from `declare_fact`, `resolve_fact`,
and `propose_compaction` records, `compaction_contract`
packages the grading as a trajectory contract, and the
CLI gains `compaction trace.json --max-summary-ratio X`
with pinned kind, provenance, and invented fact options.

Honest limits. This checks declared facts against a
declared carry list, not the summary prose itself. A
summary that lists every pinned fact faithfully and then
contradicts one in its free text passes here; binding the
prose to the carry list is the caller's extraction
problem, and a fact nobody declared cannot be protected.
Values compare exactly, so a faithful paraphrase of a
value is refused as altered unless the declared value is
already canonical. Polarity is binary, so hedged
commitments flatten and the hedge is invisible.
Provenance is a label compared for equality, not a proof
of origin. The ratio bound measures characters, not
information, so a short summary can still be a wrong
summary; the fact checks carry the fidelity claim.

Seeded example, `python3 examples/compaction.py`: a
dropped constraint, a flipped polarity, and a stale
budget are each refused by name, and a faithful summary
is accepted with its preserved count and ratio measured.
The seeded cases catch 14 of 14 planted breaks with 0
false positives on 7 clean near misses, including a
summary ratio met exactly at the bound, a resolved item
dropping cleanly, and undeclared bounds passing unjudged.
Synthetic by construction; they show the rules behave as
stated, not how often real summaries lose facts.

### Training checkpoint fidelity contracts

A training run that restarts from a checkpoint can look
resumed while quietly being a different run. The model
weights load and the optimiser state does not, so
momentum restarts from zero. The learning rate schedule
restarts or skips, so the run trains at a rate nobody
chose for that step. The data cursor rewinds or jumps,
so samples are replayed or never seen. A checkpoint
taken partway through gradient accumulation loses the
partial gradients, so the next optimiser step is
computed from fewer micro batches than the accumulation
count claims. The gradient scaler state is dropped
under mixed precision, and an RNG stream is reseeded
instead of restored. Training continues through all of
it, and the loss still moves.

The mechanism is a checkpoint manifest checked at resume
time. A policy declares the state parts a resume must
present, the gradient accumulation count, the RNG
streams that must be restored, whether mixed precision
makes scaler state required, and how the data cursor
and schedule step relate to the global step. A manifest
records the global step, every part with its checksum
and format version, the schedule step, the data cursor,
and the partial accumulation micro step. A resume must
present every required part matching the manifest
exactly, keep the micro step inside the accumulation
window and present the partial gradients when it is
above zero, keep schedule step and data cursor
consistent with the global step, and claim the step
the manifest records. A part claiming fresh initial
state at a step above zero is refused as a silent reset.

```python
from agent_loop_contracts import (
    TrainingCheckpointLedger, TrainingCheckpointPolicy)

ledger = TrainingCheckpointLedger(
    TrainingCheckpointPolicy(
        grad_accumulation_steps=4,
        rng_streams=("data", "dropout"),
        mixed_precision=True,
        data_samples_per_micro_step=32))
ledger.record_checkpoint(
    "ckpt-100", 0, 100, parts, 100, (100 * 4 + 2) * 32,
    micro_step=2)
# a resume presenting the optimiser as fresh state is
# refused as silent_reset; dropping the partial gradients
# at micro step 2 is refused as missing_partial_gradients
```

`TrainingCheckpointPolicy` requires the gradient
accumulation count, because a micro step bound is
meaningless without the count its owner chose. Required
parts default to model, optimiser, schedule, and data
cursor; RNG streams, mixed precision, samples per micro
step, schedule steps per global step, and whether extra
parts may appear are declared switches, and what the
policy does not declare is not judged: with no RNG
streams declared, no RNG part is required, and with no
samples per micro step declared, the data cursor is
checked against the manifest only. Manifests are
checked for internal consistency when recorded, so a
manifest whose schedule step already disagrees with its
global step never becomes a resume target.
`check_training_checkpoint` grades a recorded run from
`record_training_checkpoint` and
`propose_training_resume` records,
`training_checkpoint_contract` packages the grading as a
trajectory contract, and the CLI gains
`training-checkpoint trace.json
--grad-accumulation-steps N` with required part, RNG
stream, mixed precision, and data cursor options.

Honest limits. Checksums prove identity to the
manifest, not that the manifest itself was correct. A
manifest recorded with the wrong optimiser checksum, or
a schedule step consistently recorded and presented at
the wrong value, passes here, because the resume
faithfully matches a consistently wrong manifest. The
arithmetic checks catch only the inconsistencies the
policy declares. Part names, checksums, versions, and
the fresh flag are trusted as recorded; a reset part
that does not declare itself fresh and carries a copied
checksum is invisible here. Binding checksums to the
actual state bytes, and the manifest to the run that
produced it, is the caller's storage problem.

Seeded example, `python3 examples/training_checkpoint.py`:
a dropped optimiser, a reset optimiser, and a rewound
data cursor are each refused by name, and a faithful
resume is accepted with its matched part count measured.
The seeded cases catch 18 of 18 planted breaks with 0
false positives on 7 clean near misses, including fresh
parts at step zero, a micro step of zero with no partial
gradients, and undeclared bounds passing unjudged.
Synthetic by construction; they show the rules behave
as stated, not how often real resumes silently reset.

### Speculative decoding contracts

Speculative decoding lets a small draft model propose a
run of tokens that a larger target model verifies in one
forward pass. The target accepts a prefix of the draft,
rejects the first token it disagrees with, and emits one
correction token in its place, or one bonus token when
the whole draft is accepted. Done correctly the output
matches what the target would have produced alone, only
faster. Done incorrectly it quietly becomes a different
sampler: tokens after the first rejection leak into the
output, the accepted prefix is altered on its way out,
the KV cache keeps entries for rejected tokens so later
positions attend to text that was never emitted, a bonus
token is claimed on a partly rejected round, or the
acceptance rate in the serving report is computed from
the draft length instead of the accepted count. A draft
or target model swapped mid deployment, or a temperature
that drifts from the declared settings, changes the
output distribution while the speedup claim stays put.

The mechanism is a per round verification record checked
against a declared policy. The emitted run must start
with exactly the accepted draft prefix and carry exactly
one further token, the correction after a rejection or
the bonus after a full accept, unless the sequence
finished on the accepted prefix itself. Under greedy
decoding the correction cannot equal the rejected draft
token, because a target whose top choice matched the
draft would have accepted it; under sampling it may, and
the rule follows the declared temperature. The retained
KV length after verification must be the length before
plus the accepted count, and the next round on the same
sequence must start from the length before plus the
emitted count, once the correction or bonus token has
been processed. Claimed acceptance rates and tokens per
target forward are recomputed from the recorded counts.

```python
from agent_loop_contracts import (
    SpeculativeLedger, SpeculativePolicy)

ledger = SpeculativeLedger(SpeculativePolicy(
    max_draft_tokens=5, temperature=0.0))
decision = ledger.verify_round(
    "round-1", 0, "seq-1", [11, 12, 13, 14], 2,
    [11, 12, 99, 14], 40, kv_retained_length=42,
    kv_rolled_back=2, temperature=0.0)
# refused as tokens_after_rejection: token 14 sat after
# the rejection at position 2 and cannot be emitted
```

`SpeculativePolicy` requires the maximum draft length,
because an acceptance rate is meaningless without the run
length its owner chose. Draft and target version pins,
temperature and top p pins, vocabulary size, end of
sequence token, and a cumulative acceptance rate floor
are declared switches, and what the policy does not
declare is not judged. `check_speculative` grades a
recorded run from `speculative_round` records,
`speculative_contract` packages the grading as a
trajectory contract, and the CLI gains
`speculative trace.json --max-draft-tokens N` with
version, sampling, vocabulary, and floor options.

Honest limits. These contracts grade recorded token ids
and counts, not logits. A round whose prefix, emitted
run, and KV lengths are internally consistent passes
even if the target never actually verified the draft,
because nothing here can see the verification itself.
The acceptance floor is a serving health bound, not a
correctness proof. Tree shaped drafts are out of scope;
one linear draft run per round is the shape checked.
Nothing here measures wall clock speedup, which depends
on hardware, batching, and draft cost. Tokens per target
forward is the derivable part of a speedup claim, and it
is checked as arithmetic, not as latency.

Seeded example, `python3 examples/speculative.py`: a
token after the rejection, rejected KV entries kept, and
an inflated acceptance claim are each refused by name,
and a faithful round is accepted with its rate measured
at 0.50. The seeded cases catch 20 of 20 planted breaks
with 0 false positives on 8 clean near misses, including
an empty draft, a sampling correction that repeats the
rejected token, and a sequence finishing on the accepted
end of sequence token. Synthetic by construction; they
show the rules behave as stated, not how often real
serving stacks leak rejected tokens.


### Beam search contracts

Beam search keeps a fixed number of partial hypotheses
alive, expands each by one token, and prunes the
expansions back to the beam width by cumulative log
probability. Finished hypotheses are set aside and the
winner is picked at the end, usually after a length
penalty normalises the cumulative score so short
hypotheses do not win by saying less. Every step is
arithmetic on recorded scores, and every step has a
quiet failure mode. A kept beam whose cumulative score
is not its parent score plus the token log probability
was scored by something other than the model. A beam
kept over a higher scoring recorded expansion means
the pruning did not rank what it claims to rank. A
beam that shrinks below the declared width while
recorded expansions remain throws away search the
owner paid for. An end of sequence token kept before
the declared minimum length, or a repeated ngram kept
under a no repeat rule, means the masks were not
applied. A winner selected over a better length
normalised score, or a search declared finished while
a live beam could still beat the winner, reports a
winner the search never proved.

The mechanism is a per step expansion record checked
against a declared policy. A step records the parent
beams, the candidate expansions considered, and the
beams kept. Kept beams must be the top beam width
candidates by cumulative score, ties broken by parent
index then token id, in that order, with cumulative
scores that recompute from parent plus token. End of
sequence selections move to the finished pool and do
not refill the beam that step, and the next step must
expand exactly the live beams the last accepted step
kept. A finish record names the finished hypotheses,
any live beams left, and the selection. Claimed
normalised scores are recomputed as cumulative score
over length to the declared exponent, and the
selection must be the best normalised score. With
optimal finish required, which needs a maximum
length, the finish is refused while a live beam could
still beat the winner: future log probabilities are
at most zero, so a live beam's best possible
normalised score is its current cumulative score over
the maximum length to the exponent, and if that
optimistic bound beats the winner, stopping was
premature.

```python
from agent_loop_contracts import BeamLedger, BeamPolicy

ledger = BeamLedger(BeamPolicy(
    beam_width=2, length_penalty_alpha=1.0,
    eos_token=2, max_length=10,
    require_optimal_finish=True))
decision = ledger.verify_step(
    "search-1", 0,
    parents=[{"tokens": [10], "cum_logprob": -0.2},
             {"tokens": [20], "cum_logprob": -0.5}],
    candidates=[
        {"parent": 0, "token": 11, "logprob": -0.1},
        {"parent": 1, "token": 21, "logprob": -0.1},
        {"parent": 1, "token": 22, "logprob": -0.2}],
    kept=[{"parent": 0, "token": 11,
           "cum_logprob": -0.3},
          {"parent": 1, "token": 22,
           "cum_logprob": -0.7}])
# refused as kept_not_top_k: the expansion scoring -0.6
# was recorded, dropped, and a beam scoring -0.7 kept
```

`BeamPolicy` requires the beam width, because pruning
is meaningless without the width its owner chose.
Length penalty exponent, end of sequence token,
vocabulary size, minimum and maximum length, no
repeat ngram size, model version pin, and optimal
finish are declared switches, and what the policy does
not declare is not judged. `check_beam` grades a
recorded run from `beam_step` and `beam_finish`
records, `beam_contract` packages the grading as a
trajectory contract, and the CLI gains
`beam trace.json --beam-width N` with length penalty,
length, ngram, version, and optimal finish options.

Honest limits. These contracts grade recorded token
ids and scores, not logits. A step whose parents,
candidates, and kept beams are internally consistent
passes even if the candidate pool was truncated before
recording, because an expansion nobody recorded cannot
be ranked; the top beam width rule is judged over the
recorded pool. The declared selection semantics are
one coherent variant, not every serving stack: stacks
that refill the beam after an end of sequence
selection, rank finished hypotheses into the same top
k, or prune by a score threshold will not match this
shape. The length penalty is cumulative score over
length to the exponent; other normalisations are
different formulas. The premature finish bound is
optimistic, so it can refuse a finish that would in
fact have kept its winner; it proves stopping was
safe, not that stopping was wrong about the eventual
text.

Seeded example, `python3 examples/beam.py`: a worse
beam kept over a better expansion and a premature
finish are each refused by name, and a faithful top
two and a proved finish are accepted with the winner
at normalised score -0.40. The seeded cases catch 21
of 21 planted breaks with 0 false positives on 8 clean
near misses, including a length penalty picking the
longer hypothesis, raw scores picking the shorter, an
optimal finish bound that clears, and a tie broken by
parent then token. Synthetic by construction; they
show the rules behave as stated, not how often real
decoding stacks prune wrong.

### Continuous batching contracts

A continuous batching scheduler admits requests into a
running batch, prefills their prompts, decodes one token
per request per step, and frees slots as requests finish,
so new work joins without waiting for a whole batch to
drain. The scheduler is where serving fairness lives, and
it fails quietly. A batch scheduled past the declared
sequence cap or token budget oversubscribes the step the
capacity plan was priced on. A later arrival admitted
again and again ahead of an earlier one starves the
earlier request while aggregate throughput looks healthy.
A slot left idle while a request waits that would have
fit burns the capacity the queue is waiting for. A
running request dropped from the next step without a
finish or a preemption record stops making progress and
nobody is told. A preempted request resumed by decoding
before its context is rebuilt under recompute preemption
attends over cache that no longer exists, and a finish
claiming more output tokens than decode steps produced
publishes tokens the model never emitted.

The mechanism is an arrival, step, and abort record
stream checked against a declared policy. The policy
requires the maximum running sequences and the maximum
batched tokens per step, because capacity is meaningless
without the caps its owner chose. The fairness switches
are declared or not judged: a starvation bound on steps
spent waiting, a bypass bound on how many later arrivals
may be admitted ahead of a waiting request, work
conservation so an idle slot the head of the queue would
fit is refused, preempted requests resumed before new
admissions, and a per request preemption bound. Chunked
prefill may be declared, in which case a prompt may be
prefilled over several steps; without it a prefill must
complete the prompt in one step, and a prompt longer
than the whole token budget is refused at arrival
because it could never be admitted. Preemption mode is
recompute by default, where prompt plus generated tokens
must be prefilled again before decoding resumes, or
swap, where decoding resumes directly. Output tokens are
counted from decode steps across preemptions, so a
finish claim must match the tokens actually generated.

```python
from agent_loop_contracts import (
    BatchingLedger, BatchingPolicy)

ledger = BatchingLedger(BatchingPolicy(
    max_running=2, max_batched_tokens=16,
    max_wait_steps=4, max_bypass=0,
    require_work_conserving=True,
    chunked_prefill=True))
for rid in ("req-a", "req-b", "req-c"):
    ledger.verify_arrival(rid, 0, 4)
decision = ledger.verify_step(0, [
    {"request_id": "req-b", "phase": "prefill",
     "tokens": 4},
    {"request_id": "req-c", "phase": "prefill",
     "tokens": 4}])
# refused as admission_bypass_exceeded: req-b and req-c
# were admitted ahead of earlier waiting req-a under
# strict first come first served admission
```

`BatchingPolicy` requires the two caps, because fairness
is meaningless without the capacity its owner chose.
Starvation and bypass bounds, work conservation, chunked
prefill, preemption mode and bound, resume order, and
model version pin are declared switches, and what the
policy does not declare is not judged. `check_batching`
grades a recorded run from `batch_arrival`, `batch_step`,
and `batch_abort` records, `batching_contract` packages
the grading as a trajectory contract, and the CLI gains
`batching trace.json --max-running N
--max-batched-tokens N` with fairness, chunked prefill,
preemption, and version options.

Honest limits. These contracts grade recorded scheduling
decisions, not the scheduler: a request nobody recorded
arriving cannot be starved in the record, and a step
whose scheduled list omits a request the hardware ran
passes capacity checks it should have failed. Admission
is first come first served with a declared bypass
allowance, so priority, shortest job, or tenant weighted
schedulers will not match this shape. Decode is one
token per scheduled request per step and prefill
produces no output token, so speculative decoding and
stacks that count the prefill token as the first output
token need their counts stated on that basis. Running
continuity is judged between consecutive step indices;
a trace that samples steps cannot prove a request was
not dropped between samples. Work conservation judges
the head of the waiting queue only, so a head that does
not fit may block later requests that would, within the
declared bypass bound. Preemption is judged on its
recorded consequences, not its cause: key value cache
pressure and memory headroom are not modelled here.

Seeded example, `python3 examples/batching.py`: a queue
jump and a resume without a context rebuild are each
refused by name, and head of queue admission, in order
slot refill, preemption, and a rebuilt resume are
accepted. The seeded cases catch 27 of 27 planted
breaks with 0 false positives on 10 clean near misses,
including a bypass inside its allowance, a recompute
resume that reprefills prompt plus generated tokens, a
swap resume that decodes directly, and a wait exactly at
the starvation bound. Synthetic by construction; they
show the rules behave as stated, not how often real
schedulers starve a request.

### Quantization calibration drift contracts

Post-training quantization picks a scale and zero point per layer from a
calibration set, then serves traffic whose activations were never in that
set. The failure is quiet. Live activations grow past the calibrated clip
range, so a rising share of values saturates at the clip bounds and the
model answers with clipped arithmetic while latency and throughput look
better than ever. A scale refit on live traffic changes the arithmetic
under a version string that never moved. A layer dropped from the drift
report hides exactly the layer that drifted. And an artifact promoted
after one lucky window, or after a window that already breached, ships
the drift to every caller.

The mechanism is a calibration, observation window, recalibration, and
promotion record stream checked against a declared policy. The policy
requires the bit width and the maximum saturation share, because a drift
gate is meaningless without the scheme and the clipping budget its owner
chose. Calibration records the per layer scale, zero point, clip range,
and sample count as the baseline of an epoch, and the clip range must fit
inside the representable range the scale, zero point, and bit width can
express. Each window must report every calibrated layer, no more and no
fewer, with observed range, saturated and total counts, and whichever
error metrics the policy declares bounds for: relative error, cosine
similarity, output mean shift, and perplexity delta. A bound whose metric
the window omits is refused. The scale is pinned to calibration unless a
drift allowance is declared, and the zero point never moves inside an
epoch. Changing either honestly means an explicit recalibration with a
recorded reason, which starts a new epoch and resets the evidence.
Promotion requires a declared run of consecutive passing windows, no
unresolved drift breach, and a calibration that has not gone stale. A
refused window blocks promotion until a later window passes, so a breach
cannot be averaged away by earlier clean windows. Claimed saturation
shares, relative errors, and perplexity deltas are recomputed from the
recorded counts and metrics.

```python
from agent_loop_contracts import (
    QuantizationLedger, QuantizationPolicy)

ledger = QuantizationLedger(QuantizationPolicy(
    bits=8, max_saturation_share=0.01,
    min_passing_windows=2,
    expected_layers=("layer-a", "layer-b")))
ledger.verify_calibration(0, [
    {"layer": "layer-a", "scale": 0.01, "zero_point": 128,
     "clip_min": -1.28, "clip_max": 1.27},
    {"layer": "layer-b", "scale": 0.02, "zero_point": 100,
     "clip_min": -2.0, "clip_max": 3.1}])
decision = ledger.verify_window(1, [
    {"layer": "layer-a", "observed_min": -1.2,
     "observed_max": 1.2, "saturated": 40, "total": 1000},
    {"layer": "layer-b", "observed_min": -1.9,
     "observed_max": 3.0, "saturated": 8, "total": 1000}])
# refused as saturation_share_exceeded: layer-a saturates
# 0.04 of window values against the cap 0.01, and promotion
# stays blocked until faithful windows clear the breach
```

`QuantizationPolicy` requires the bit width and saturation cap. Group
size, symmetric scheme, calibration sample floor, scale drift allowance,
range expansion, error metric bounds, staleness limits, passing window
requirement, recalibration permission, expected layers, and version pins
are declared switches, and what the policy does not declare is not
judged, except the scale and zero point, which stay pinned to the epoch
baseline. `check_quantization` grades a recorded run from
`quantization_calibration`, `quantization_window`,
`quantization_recalibration`, and `quantization_promotion` records,
`quantization_contract` packages the grading as a trajectory contract,
and the CLI gains `quantization trace.json --bits N
--max-saturation-share X` with scheme, drift, error metric, staleness,
and version options.

Honest limits. These contracts grade recorded scales, ranges, counts,
and error metrics, not activations: a layer whose saturation nobody
counted and a calibration set that never resembled live traffic pass if
the record is internally consistent. The representable range check
assumes unsigned affine quantization, so signed schemes must state their
zero point on that basis. Saturation share counts values at the clip
bounds as recorded, so a stack that clips before counting reports a
different number than the gate assumes. Error metrics are compared
against declared bounds, not judged for statistical significance, and
the sample floor binds calibration, not windows. Promotion means the
recorded evidence met the declared gate, not that the artifact is safe
to serve.

Seeded example, `python3 examples/quantization.py`: a saturation breach
and a promotion after it are each refused by name, and two faithful
windows clear the block and the artifact promotes. The seeded cases
catch 30 of 30 planted breaks with 0 false positives on 10 clean near
misses, including drift inside its allowance, saturation exactly at the
cap, a recalibration with a reason, and a clip narrower than the
representable range. Synthetic by construction; they show the rules
behave as stated, not how often real serving stacks drift.

### LoRA adapter contracts

A low rank adapter is a small set of matrices trained against a frozen
base model, then either served beside the base or merged into it. The
failures are quiet and they compound. An adapter trained against one
base checkpoint gets served on another with the same shape, so every
matrix loads and the arithmetic is still wrong. The scaling factor is
recomputed from alpha and rank at load time, so a config that quietly
changes either one rescales the update the model actually receives. A
merged adapter stays in the serving stack, so its delta is applied
twice, once folded into the weights and once again at inference. Two
adapters that were each evaluated alone get stacked on the same
modules, and their combined rank and delta norm were never checked
against anything. And the trainable parameter share in the run summary
is whatever the training script claimed, not what the declared modules
add up to.

The mechanism is a declare, training, evaluation, merge, and serve
record stream checked against a declared policy. The policy requires
the base model and the maximum trainable share, because an adapter
gate is meaningless without the base it was trained against and the
parameter budget its owner chose. Declaration records the target
modules with their shapes, rank, and alpha. Trainable parameters are
recomputed as rank times in plus out features per module, the share
is recomputed against the base parameter count, and the scaling is
recomputed from alpha and rank under the declared scaling mode. A
claimed delta norm must fit under the factor bound, scaling times the
A norm times the B norm, because no product of those two matrices can
have a larger Frobenius norm. Training records must name the same
frozen base checksum, and new training resets earlier evaluation
evidence because the weights moved. Evaluation records carry the
adapter score and the base score on the same set, the delta is
recomputed, and a regression past the declared bound blocks merge and
serve until a later evaluation passes. Merge requires the declared
run of consecutive passing evaluations and folds the adapter into an
artifact with exactly the base parameter count. Serving a merged
adapter again is refused as a double counted delta. Serving several
adapters at once is a stack: the count, the combined rank on any one
module, each serving weight, and the combined delta norm under the
triangle bound are all held to declared bounds, and a claimed
combined norm above the triangle bound is refused as impossible.

```python
from agent_loop_contracts import AdapterLedger, AdapterPolicy

ledger = AdapterLedger(AdapterPolicy(
    base_model="base-v3", max_trainable_share=0.02,
    base_checksum="sha-base-v3", base_params=1000000,
    rank=8, alpha=16, min_passing_evals=2))
ledger.verify_declare(0, "adapter-a", [
    {"module": "q_proj", "in_features": 512,
     "out_features": 512, "a_norm": 0.3, "b_norm": 0.4,
     "claimed_delta_norm": 0.2},
    {"module": "v_proj", "in_features": 512,
     "out_features": 512, "a_norm": 0.3, "b_norm": 0.4,
     "claimed_delta_norm": 0.2}],
    rank=8, alpha=16, base_model="base-v3",
    base_checksum="sha-base-v3")
# after training and two passing evaluations, merging
# and then serving the same adapter is refused as
# merged_adapter_served_again: its delta would apply
# twice
```

`AdapterPolicy` requires the base model and trainable share cap. Base
checksum and parameter count, rank, alpha, scaling mode, expected
modules, delta norm caps, grad norm cap, evaluation regression bound,
passing evaluation requirement, eval set pin, stack size, combined
rank, serving weight cap, and merge permission are declared switches,
and what the policy does not declare is not judged, except the base
model, which every record must name, and the arithmetic, which always
recomputes. `check_adapter` grades a recorded run from
`adapter_declare`, `adapter_training`, `adapter_evaluation`,
`adapter_merge`, and `adapter_serve` records, `adapter_contract`
packages the grading as a trajectory contract, and the CLI gains
`adapter trace.json --base-model V --max-trainable-share X` with base,
rank, alpha, delta norm, evaluation, and stacking options.

Honest limits. These contracts grade recorded shapes, ranks, norms,
checksums, and scores, not weights: an adapter whose matrices are
garbage passes if the record is internally consistent, and a checksum
only proves the record named the same string. The delta norm bound is
an upper bound, so a claimed norm under it can still be wrong. The
stack bound is the triangle inequality, loose when adapters partly
cancel, so a stack inside the bound can still interfere in ways the
record does not show. Evaluation scores are compared against a
declared regression bound, not judged for significance. Merge and
serve mean the recorded evidence met the declared gate, not that the
artifact is safe to ship.

Seeded example, `python3 examples/adapter.py`: a merged adapter
served again is refused by name, serving beside the base is accepted,
and the seeded cases catch 30 of 30 planted breaks with 0 false
positives on 10 clean near misses, including a share exactly at the
cap, a regression exactly at the bound, sqrt rank scaling, and two
adapters stacked inside their caps. Synthetic by construction; they
show the rules behave as stated, not how often real serving stacks
double count a delta.

### Search tree contracts

Tree search over model proposals, the Monte Carlo tree search family
behind a large share of reasoning-time compute, fails quietly. The
exploration bonus is recomputed from visit counts at every selection, so
an off-by-one in the parent count changes which branch gets explored and
nothing downstream notices. A backup that writes the maximum reward
instead of the mean inflates a branch every time it is visited. A child
expanded under a terminal node, a second child carrying the same action,
or a state that repeats an ancestor turns the tree into a graph with a
cycle in it. And the final choice is often read off by a different rule
than the one the run declared, most visits in the write-up and highest
mean in the code.

The mechanism is an open, expand, select, simulate, and finish record
stream checked against a declared policy. The policy requires the
exploration constant and the simulation budget. Selection scores
recompute from recorded visits and value sums under the declared mode:
UCB, where an unvisited child scores infinity and must be taken before
any visited sibling, or PUCT, where a declared prior weights the bonus
and sibling priors must sum to at most one. A select record must name
the argmax child under the declared tie break, must be based on the
current simulation count, and stays pending until a simulation through
that parent follows it. A simulation record carries the path from the
root and one reward; the path must follow parent links, take the argmax
child at every expanded node, stop at a leaf or a terminal node, and the
reward backs up with the declared discount, so claimed visits, value
sums, and mean values recompute. Expansion refuses a terminal parent, a
duplicate action, a state hash that repeats an ancestor, and any node
past the depth, branching, or node caps. Finish must name the winner
under the declared final rule, most visits or highest mean, after the
minimum simulations and with every root child visited, and a decisive
finish must put the winner out of reach of the remaining budget.

```python
from agent_loop_contracts import SearchLedger, SearchPolicy

ledger = SearchLedger(SearchPolicy(
    exploration_c=1.0, max_simulations=20,
    min_simulations_to_finish=4))
ledger.verify_open(0, "root")
ledger.verify_expand(1, "root", "a", "go-a", prior=0.6)
ledger.verify_expand(2, "root", "b", "go-b", prior=0.4)
ledger.verify_simulation(3, ["root", "a"], 1.0)
ledger.verify_simulation(4, ["root", "b"], 0.0)
ledger.verify_simulation(5, ["root", "a"], 1.0)
ledger.verify_simulation(6, ["root", "a"], 0.0)
# finishing with "b" is refused as chosen_not_winner:
# "a" won three visits to one under the declared rule
ledger.verify_finish(7, "a", claimed_margin=2)
```

`SearchPolicy` requires the exploration constant and simulation budget.
Selection mode, reward bounds, discount, tree shape caps, final rule, tie
break, finish minimum, decisive finish, and selection enforcement are
declared switches. `check_search_tree` grades a recorded run from
`search_open`, `search_expand`, `search_select`, `search_simulation`, and
`search_finish` records, with the move name in `action_name` on expand
records, `search_tree_contract` packages the grading as a trajectory
contract, and the CLI gains `search-tree trace.json --exploration-c X
--max-simulations N` with selection, reward, shape, and finish options.

Honest limits. These contracts grade recorded node ids, actions, priors,
paths, and rewards, not the states or the model behind them: a reward
inside the bounds can still be wrong and a state hash only proves the
record named the same string. The selection rule is one declared variant,
so virtual loss for parallel rollouts, progressive widening, and
transposition tables will not match, and the argmax rule refuses schemes
that deliberately sample a non-argmax child. The decisive bound is
optimistic for the runner-up, so it can refuse a finish whose winner
would have held. Finish means the recorded evidence met the declared
gate, not that the chosen branch is right.

Seeded example, `python3 examples/search_tree.py`: finishing with the
losing branch is refused by name, finishing with the winner is accepted
with its margin recomputed, and the seeded cases catch 33 of 33 planted
breaks with 0 false positives on 10 clean near misses, including priors
summing to exactly one, a terminal leaf, discounted backup claims, and a
budget exactly spent. Synthetic by construction; they show the rules
behave as stated, not how often real searches pick the wrong branch.

### Paged KV contracts

Paged attention stores each sequence's key and value state in fixed
size physical blocks named by a per sequence block table, so a fork
shares blocks instead of copying memory. The failures are accounting
failures. A block handed to two sequences that did not fork from each
other aliases two unrelated contexts into one piece of memory. A
forked sequence that appends into a shared, partly filled last block
without a copy-on-write split rewrites the other sequence's prefix in
place. A reference count that drifts from the number of tables naming
a block frees memory still in use or leaks it until the pool runs dry
mid batch. A table one block short for the recorded token count
writes past the allocation, and one block long strands capacity the
scheduler thinks is free.

The mechanism is an open, append, fork, truncate, finish, snapshot,
and close record stream checked against a declared policy. The policy
requires the block size in tokens and the number of physical blocks.
Opening a sequence must name exactly the blocks its token count
needs, each inside the pool and currently free, and admission must
leave the declared reserve of free blocks untouched. Appending must
name exactly the new blocks the grown token count needs. When the
last block is shared and partly filled, the record must name a
copy-on-write replacement; appending past a shared full block needs
no copy, because the write lands in a fresh block. Forking shares
the whole table and raises every reference count by one. Truncating
frees exactly the suffix blocks the shorter token count no longer
needs. Finishing releases the table, a block returns to the free
pool only when its last reference goes, and a finished sequence id
cannot be reused. A snapshot's claimed free blocks, utilisation,
fragmentation, and reference counts recompute from the tables, and
closing refuses while any sequence is live.

```python
from agent_loop_contracts import PagedKvLedger, PagedKvPolicy

ledger = PagedKvLedger(PagedKvPolicy(
    block_size_tokens=16, num_blocks=8, reserve_blocks=1))
ledger.verify_open(0, "a", 20, [0, 1])
ledger.verify_fork(1, "a", "b")
# appending to "b" in place is refused as shared_block_written:
# both tables name partly filled block 1
ledger.verify_append(2, "b", 1, [], copy_block_id=2)
ledger.verify_finish(3, "a")
ledger.verify_finish(4, "b")
ledger.verify_close(5)
```

`PagedKvPolicy` requires the block size and pool size. Reserve,
append into reserve, live sequence and per sequence caps, allocation
mode (`any` or `lowest_first`), and copy-on-write enforcement are
declared switches. `check_paged_kv` grades a recorded run from
`kv_open`, `kv_append`, `kv_fork`, `kv_truncate`, `kv_finish`,
`kv_snapshot`, and `kv_close` records, `paged_kv_contract` packages
the grading as a trajectory contract, and the CLI gains
`paged-kv trace.json --block-size-tokens N --num-blocks N` with
reserve, cap, and allocation options. `blocks_for_tokens` and
`internal_fragmentation` expose the paging arithmetic.

Honest limits. These contracts grade recorded block ids, token
counts, and tables, not the tensors behind them: a consistent table
can still point at bytes belonging to another sequence, and nothing
here sees eviction, swapping, prefix hashing, or the attention
kernel. Reference counts are derived from the tables the ledger has
seen, so a sequence that never records its table is invisible. The
reserve is a declared admission rule, not a claim about what reserve
a real pool needs. Close means the recorded pool drained, not that
device memory was returned.

Seeded example, `python3 examples/paged_kv.py`: appending to a fork
in place is refused by name, the copy-on-write append is accepted
with its table recomputed, and the seeded cases catch 33 of 33
planted breaks with 0 false positives on 10 clean near misses,
including admission exactly at the reserve, an append past a shared
full block with no copy, and a shared block surviving one finish.
Synthetic by construction; they show the rules behave as stated,
not how often real pools alias a block.

### Sampling contracts

A sampler turns one row of logits into one chosen token, and almost
every failure is silent. A top-p filter applied before temperature
instead of after keeps a different nucleus than the settings name. A
nucleus that keeps one token past the cumulative mass bound admits a
tail token the caller believed was excluded, and one that stops a
token early truncates the distribution the caller asked for. A min-p
threshold taken against the renormalised top probability instead of
the original one keeps tokens that should have been cut. Penalties
applied with the wrong sign, or a logit bias dropped on the floor,
shift the distribution while the recorded settings still claim the
old one.

The mechanism is a draw and finish record stream checked against a
declared policy. Each draw records the candidate logits, the sampling
settings, and the chosen token. The gate recomputes the distribution
in one declared order: repetition penalty first (a positive logit
divided by the penalty, a negative one multiplied), then presence and
frequency penalties subtracted by count, then logit bias added, then
banned tokens removed, then temperature scaling and softmax, then
top-k, then the top-p nucleus as the smallest prefix whose cumulative
mass reaches the bound, then min-p against the original top
probability, then renormalisation over the kept set. Temperature
zero is greedy: the kept set is the single highest adjusted logit,
ties to the lowest token id. Claimed kept tokens, claimed
renormalised probabilities, claimed adjusted logits, claimed kept
mass, and claimed entropy all recompute. A recorded uniform variate
in [0, 1) must fall in the chosen token's cumulative interval over
the kept set, so a replay either reproduces the draw or is named.
Draws for one sequence carry consecutive positions from zero, the
settings and model id pinned by the first draw hold for the whole
sequence unless the policy allows a change, and an end of sequence
token closes the sequence to further draws.

```python
from agent_loop_contracts import SamplingLedger, SamplingPolicy

ledger = SamplingLedger(SamplingPolicy())
logits = {0: 2.0, 1: 1.0, 2: 0.0, 3: -1.0}
# token 0 holds about 0.644 of the mass, so top-p 0.64
# keeps only token 0 and choosing token 1 is refused
# as chosen_not_in_kept
ledger.verify_draw(0, "a", 0, logits, 0, top_p=0.64,
                   claimed_kept=[0], uniform=0.5)
ledger.verify_finish(1, "a", claimed_draws=1)
```

`SamplingPolicy` declares the vocabulary size and whether the full
vocabulary must be recorded, banned tokens, whether greedy draws
are allowed, temperature bounds, candidate and draw caps, an
entropy cap, the end of sequence token, whether a uniform variate
and claimed kept set and probabilities are required, whether
settings pin per sequence, and a pinned model id. `check_sampling`
grades a recorded run from `sample_draw` and `sample_finish`
records, `sampling_contract` packages the grading as a trajectory
contract, and the CLI gains `sampling trace.json` with vocabulary,
ban, temperature, cap, and requirement options. `adjusted_logits`,
`softmax_probabilities`, `kept_tokens`, `renormalised`, `entropy`,
and `inverse_cdf_choice` expose the distribution arithmetic.

Honest limits. These contracts grade recorded logits, settings, and
chosen tokens, not the model that produced the logits. A consistent
draw can still come from the wrong prompt or checkpoint, and unless
the policy requires the full vocabulary, tokens missing from the
record are invisible, so the recomputed probabilities are over the
recorded candidates, not the vocabulary. The filter order is the
declared one above; a stack that filters in a different order will
be refused even when its own order is internally consistent. A
uniform variate proves the chosen token matches that variate, not
that the variate came from the recorded seed.

Seeded example, `python3 examples/sampling.py`: choosing a tail
token outside the declared nucleus is refused by name, choosing the
nucleus token is accepted with its kept mass recomputed, and the
seeded cases catch 44 of 44 planted breaks with 0 false positives
on 14 clean near misses, including a nucleus exactly at the mass
bound, a min-p threshold exactly at the ratio, a greedy tie, and a
uniform variate exactly on an interval boundary. Synthetic by
construction; they show the rules behave as stated, not how often
real samplers drift from their settings.


### Gradient clipping contracts

Global norm clipping is one line in most training loops and almost
every way to get it wrong is silent. Clipping each parameter group
to the cap on its own instead of scaling every group by one shared
coefficient changes the direction of the update, not just its
length, and the run still trains. Computing the total norm as the
sum or the mean of the group norms clips steps that did not need
clipping or lets oversized steps through. Clipping the loss scaled
gradients before unscaling them divides the effective cap by the
loss scale. A group dropped from the norm computation is never
clipped at all, and a non-finite gradient that is clipped instead
of skipping the step writes NaNs into the weights.

The mechanism is a step and finish record stream checked against a
declared policy. Each step records the gradient norm of every
parameter group, the loss scale those norms were recorded under,
and whatever the loop claims it did. The gate unscales the group
norms by the loss scale, recomputes the total as the declared
p-norm over groups (quadrature for p of 2, the sum for p of 1, the
largest group for p of infinity), and recomputes the coefficient
as `min(1, max_norm / (total + eps))`. Claimed total norm,
coefficient, post clip norm, and clipped flag all recompute, and
per group post clip norms must all carry the same scale factor,
which is what makes the clipping global. A claimed total that
matches the loss scaled total or the previous step's total is
named as scaled or stale. A step with a non-finite group norm
must be recorded as skipped, with no clip claims attached. Steps
for one run carry consecutive indices from zero, the declared
group set and any settings override are pinned, and finishing
checks the claimed step, clipped, and skipped counts, the clip
rate, and a declared clip rate cap.

```python
from agent_loop_contracts import GradClipLedger, GradClipPolicy

ledger = GradClipLedger(GradClipPolicy())
groups = {"embed": 3.0, "blocks": 4.0}
# total norm 5 against a cap of 1 means one shared
# coefficient of about 0.2, so the groups land at 0.6
# and 0.8; landing both at 1.0 is per group clipping
# and is refused as nonuniform_group_scaling
ledger.verify_step(0, "run", 0, groups,
                   claimed_total_norm=5.0,
                   claimed_coefficient=0.2,
                   claimed_post_norm=1.0,
                   claimed_clipped=True,
                   claimed_group_post_norms={
                       "embed": 0.6, "blocks": 0.8})
ledger.verify_finish(1, "run", claimed_steps=1,
                     claimed_clipped_steps=1)
```

`GradClipPolicy` declares the cap, the norm type, epsilon, the
expected group set, group and step caps, whether claimed total,
coefficient, post norm, and per group post norms are required,
whether non-finite steps may be skipped, whether records may
override the cap or norm type, whether settings pin per run, and a
clip rate cap. `check_gradclip` grades a recorded run from
`gradclip_step` and `gradclip_finish` records, `gradclip_contract`
packages the grading as a trajectory contract, and the CLI gains
`gradclip trace.json` with cap, norm type, group, requirement, and
clip rate options. `total_norm`, `clip_coefficient`,
`post_clip_norm`, and `scaled_group_norms` expose the arithmetic.

Honest limits. These contracts grade recorded group norms and
claims, not tensors. A consistent record can still come from
gradients computed on the wrong batch or loss, and a group missing
from both the record and the declared group set is invisible,
which is why the declared set matters. The coefficient convention
is the declared one above; a stack that clips by value or per
group on purpose will be refused even when its own arithmetic is
internally consistent. Nothing here runs a trainer or a backward
pass, and whether the optimiser then applied the clipped
gradients is outside the record.

Seeded example, `python3 examples/gradclip.py`: clipping each
group to the cap on its own is refused by name, the shared
coefficient is accepted with its arithmetic recomputed, and the
seeded cases catch 42 of 42 planted breaks with 0 false positives
on 12 clean near misses, including a total exactly at the cap, zero
gradients, loss scale unscaling, a skipped non-finite step, and a
clip rate exactly at its cap. Synthetic by construction; they show
the rules behave as stated, not how often real training loops
misclip.

### Rotary position embedding contracts

Rotary position embeddings rotate each query and key pair by an
angle set by the token position, and almost every way to get that
wrong is silent. The classic serving bug is a decode step that
rotates by the local index inside the new chunk instead of the
absolute position, so the first decoded token after a prefill is
rotated as if it were position zero and attends to the cached keys
at the wrong relative angles. Rotating by the previous token's
position, reversing the rotation direction, pairing dimensions
interleaved when the checkpoint was trained half split, forgetting
the position scaling a long context configuration declares, or
rotating the pass through dimensions of a partial rotary model all
produce plausible looking vectors with the right norm and the wrong
geometry, so a norm check alone cannot see any of it.

The mechanism is a token and finish record stream checked against a
declared policy. Each token records its sequence, its local index
inside the recorded chunk, its absolute position, the cache offset
the chunk starts at, the vector before rotation, and whatever the
loop claims it produced. The gate recomputes the per pair
frequencies `theta ** (-2i / rotary_dim)`, the angles as effective
position times frequency under the declared scaling (none, linear
position interpolation, or NTK aware base growth), and the rotated
vector under the declared layout. A claimed rotation that matches
the local index, the previous or next position, the reversed
direction, the other layout, or the unscaled position is named as
that specific mistake. Positions must run consecutively from the
declared cache offset, settings pin per sequence, and finishing
checks the claimed token count and the last and next positions,
which is the cache length the next chunk must start from.

```python
from agent_loop_contracts import RopeLedger, RopePolicy, apply_rope

ledger = RopeLedger(RopePolicy())
vector = [1.0, 0.5, -0.25, 2.0, 0.75, -1.5, 0.125, 3.0]
# a decode chunk after a five token prefill sits at
# absolute position 5; claiming the unrotated vector is
# rotation at local index 0 and is refused as
# local_index_rotation
ledger.verify_token(0, "seq", 0, 5, vector, cache_offset=5,
                    claimed_rotated=apply_rope(vector, 5))
ledger.verify_finish(1, "seq", claimed_tokens=1,
                     claimed_next_position=6)
```

`RopePolicy` declares the head and rotary dimensions, theta, the
layout, the scaling mode and factor, a position cap, a per sequence
token cap, whether the cache offset and the claimed rotated vector,
cosines and sines, and angles are required, whether records may
override theta, layout, or scaling, and whether settings pin per
sequence. `check_rope` grades a recorded run from `rope_token` and
`rope_finish` records, `rope_contract` packages the grading as a
trajectory contract, and the CLI gains `rope trace.json` with
geometry, scaling, cap, and requirement options. `rope_frequencies`,
`rope_angles`, `rope_cos_sin`, `apply_rope`, `effective_position`,
and `relative_angles` expose the arithmetic.

Honest limits. These contracts grade recorded vectors and claims,
not tensors inside a model. A consistent record can still come from
a projection that was wrong before rotation, from the wrong layer
or head, or from a cache whose stored keys were rotated under
different settings than the ones declared here. The rotation
convention is the declared one, so a stack using a different sign
convention or a scaling rule this policy does not declare will be
refused even when its own arithmetic is internally consistent.
Nothing here runs a model, an attention kernel, or a KV cache.

Seeded example, `python3 examples/rope.py`: rotating a decode token
by its local index is refused by name, rotating at the absolute
position is accepted with its arithmetic recomputed, and the seeded
cases catch 45 of 45 planted breaks with 0 false positives on 12
clean near misses, including a position exactly at the context cap,
partial rotary pass through, linear and NTK scaling, and a zero
vector. Synthetic by construction; they show the rules behave as
stated, not how often real serving stacks misplace a position.

### Tensor parallel sequence parallel contracts

In a tensor parallel block with sequence parallelism, the row
parallel projection ends in a reduce-scatter instead of an
all-reduce: each rank keeps the sum over ranks of one sequence
shard, runs the norm and dropout on that shard alone, and an
all-gather rebuilds the full sequence in rank order before the
next column parallel projection. Running an all-reduce where the
reduce-scatter belongs leaves every rank holding the full
sequence, so the norm runs once per rank on the same tokens and
the memory saving quietly disappears. Keeping only the local
partial, dropping one rank from the sum, counting one rank
twice, or averaging instead of summing changes every token value
without changing any shape, and taking a neighbouring rank's
shard or gathering in reversed or rotated rank order permutes
the sequence itself.

The mechanism is a reduce-scatter, all-gather, and finish record
stream checked against a declared policy. Each reduce-scatter
records the run, step, layer, and block, the per rank partial
matrices, the contributing ranks, and whatever the loop claims
it produced. The gate recomputes each shard as the sum over
ranks of that rank's sequence slice, so a claimed shard matching
the full all-reduce result, the local partial alone, a sum
missing one rank or counting one rank twice, the mean instead of
the sum, another rank's slice, or the previous block's shard is
named as that specific mistake. Each all-gather recomputes the
concatenation in rank order and names a reversed or rotated
rank order, a duplicated shard standing in for a missing one, or
one shard replicated across the whole sequence. A block must
reduce-scatter before it all-gathers, each collective runs
exactly once per block, claimed bytes recompute from the ring
formula so all-reduce traffic claimed for a reduce-scatter is
named, and finishing checks the claimed block, collective, and
byte totals with no block left open.

```python
from agent_loop_contracts import (
    TensorParallelLedger, TensorParallelPolicy,
    all_gather_sequence, reduce_scatter_shards)

ledger = TensorParallelLedger(TensorParallelPolicy())
partials = [
    [[(rank + 1) * 100 + token * 10 + dim + 0.5
      for dim in range(2)]
     for token in range(8)]
    for rank in range(4)]
shards = reduce_scatter_shards(partials)
# claiming the full summed sequence per rank is an
# all-reduce result, refused as
# all_reduce_instead_of_reduce_scatter
ledger.verify_reduce_scatter(
    0, "run", 0, 0, "attn", partials,
    contributors=[0, 1, 2, 3], claimed_shards=shards,
    claimed_bytes=24)
ledger.verify_all_gather(
    1, "run", 0, 0, "attn", shards,
    claimed_gathered=all_gather_sequence(shards))
ledger.verify_finish(2, "run", claimed_blocks=1,
                     claimed_collectives=2,
                     claimed_bytes_total=48)
```

`TensorParallelPolicy` declares the rank count, sequence length,
hidden dimension, and element size, a sequence cap, whether
records may override the sequence length, whether contributors
and claimed shards and gathered sequences are required, whether
shard continuity holds across the region between the
collectives, and whether a standalone all-gather or an open
block at finish is permitted. `check_tensor_parallel` grades a
recorded run from `tp_reduce_scatter`, `tp_all_gather`, and
`tp_finish` records, `tensor_parallel_contract` packages the
grading as a trajectory contract, and the CLI gains
`tensor-parallel trace.json` with geometry and requirement
options. `shard_tokens`, `shard_bounds`,
`reduce_scatter_shards`, `all_gather_sequence`, and
`collective_bytes_per_rank` expose the arithmetic.

Honest limits. These contracts grade recorded matrices and
claims, not tensors inside a model or traffic on a real
interconnect. A consistent record can still come from partials
that were wrong before the collective, or from ranks that never
actually communicated. A real block transforms its shard
between the collectives, so shard continuity is only checked
when the policy declares an identity region; without it, a shard
swapped inside the region is visible only if the gathered claim
exposes it. Byte counts are the declared ring formula, not
measured wire traffic, and the sequence must divide evenly
across ranks. Nothing here runs a model, a collective library,
or a GPU.

Seeded example, `python3 examples/tensor_parallel.py`: an
all-reduce result claimed as a reduce-scatter is refused by
name, the correct shards and gather are accepted with their
arithmetic recomputed, and the seeded cases catch 48 of 48
planted breaks, each by its expected name, with 0 false
positives on 12 clean near misses, including transformed shards
without continuity, a sequence length override, two ranks, zero
and negative partials, and interleaved runs. Synthetic by
construction; they show the rules behave as stated, not how
often real training stacks permute a sequence.

## CLI

```bash
agent-loop-contracts demo
agent-loop-contracts bench [--json]
agent-loop-contracts compile trace.json --out suite.json
agent-loop-contracts diff before.json after.json [--json]
agent-loop-contracts effects trace.json [--tools a,b] [--key-aware a,b]
                            [--require-key] [--replay] [--json]
agent-loop-contracts stall trace.json [--ignore-keys a,b]
                            [--progress-key key] [--max-repeats N] [--json]
agent-loop-contracts deadlines trace.json [--tool-within tool:steps]
                            [--responds trigger:response:steps]
                            [--state-within key=value:steps]
                            [--tool-by-tokens tool:tokens]
                            [--finished] [--json]
agent-loop-contracts provenance trace.json --sources a,b --sinks c,d
                            [--sanitizers e,f] [--approvals g,h]
                            [--label untrusted] [--min-length 8] [--json]
agent-loop-contracts delegation trace.json [--tools a,b,c]
                            [--denied-tools d,e] [--max-tokens N]
                            [--max-cost-usd X] [--max-depth N]
                            [--expires-after-steps N] [--json]
agent-loop-contracts checkpoint trace.json --run-id ID [--out file]
agent-loop-contracts resume checkpoint.json trace.json
                            [--max-total-tokens N]
                            [--max-total-cost-usd X]
                            [--max-total-steps N]
                            [--volatile-keys a,b]
                            [--allow-replay key,...]
                            [--index-mode global|local] [--json]
agent-loop-contracts fork-join join.json [--max-total-tokens N]
                            [--max-total-cost-usd X]
                            [--max-total-steps N]
                            [--volatile-keys a,b]
                            [--commutative-keys a,b]
                            [--shared-read-keys a,b]
                            [--deduped-effect-keys a,b]
                            [--read-write error|warn|ignore] [--json]
agent-loop-contracts approvals trace.json approvals.json
                            [--tools a,b] [--json]
agent-loop-contracts compensations trace.json plans.json
                            [--outcome committed|rolled_back] [--json]
agent-loop-contracts leases trace.json [--write-tools a,b] [--json]
agent-loop-contracts breakers trace.json [--tools a,b]
                            [--failure-threshold N]
                            [--cooldown-steps N]
                            [--half-open-probes N]
                            [--success-threshold N]
                            [--backoff-factor X]
                            [--max-cooldown-steps N] [--json]
agent-loop-contracts reservations trace.json --capacity N
                            [--max-ttl-steps N]
                            [--max-lifetime-steps N]
                            [--max-holder-share X] [--json]
agent-loop-contracts inference trace.json [--tools a,b]
                            [--max-prefill-tokens-per-step N]
                            [--max-output-tokens-per-step N]
                            [--max-context-tokens-per-step N]
                            [--max-kv-bytes-per-step N]
                            [--max-latency-ms-per-step X]
                            [--max-ms-per-output-token X]
                            [--max-total-prefill-tokens N]
                            [--max-total-output-tokens N]
                            [--max-total-latency-ms X]
                            [--min-cache-hit-rate X]
                            [--cache-warmup-steps N]
                            [--layers N --kv-heads N --head-dim N]
                            [--bytes-per-element X]
                            [--kv-window-tokens N] [--json]
agent-loop-contracts prefix-cache trace.json --capacity-blocks N
                            [--tenant-quota-blocks N]
                            [--max-tenant-share X]
                            [--guaranteed-blocks N]
                            [--max-pinned-share X]
                            [--max-wait-steps N]
                            [--tokens-per-block N] [--json]
agent-loop-contracts rollouts trace.json --group-size N
                            [--max-policy-lag N]
                            [--max-kl-per-update X]
                            [--advantage-mode mean_std|mean_centered]
                            [--advantage-clip X]
                            [--reward-min X] [--reward-max X]
                            [--max-completion-tokens N]
                            [--max-rollout-tokens-per-update N]
                            [--max-truncated-share X]
                            [--max-epochs-per-group N]
                            [--allow-zero-variance] [--json]
agent-loop-contracts moe trace.json --num-experts N
                            [--top-k N] [--capacity-factor X]
                            [--max-expert-share X]
                            [--min-expert-share X]
                            [--max-load-imbalance X]
                            [--max-dropped-share X]
                            [--max-fully-dropped-share X]
                            [--require-gate-weights]
                            [--normalize-gate-weights]
                            [--allow-unnecessary-drops] [--json]
agent-loop-contracts gradsync trace.json --world-size N
                            [--max-staleness N]
                            [--max-version-spread N]
                            [--weighting sample_weighted|equal|sum]
                            [--allow-partial]
                            [--min-participants N]
                            [--require-checksum-agreement]
                            [--require-loss-scale-agreement]
                            [--max-grad-norm X]
                            [--max-sample-imbalance X]
                            [--initial-weight-version N] [--json]
agent-loop-contracts reward-drift trace.json
                            --max-anchor-mean-drift X
                            [--max-anchor-item-drift X]
                            [--max-anchor-order-flip-share X]
                            [--min-anchor-gap X]
                            [--min-policy-samples N]
                            [--min-heldout-samples N]
                            [--max-goodhart-gap X]
                            [--max-reference-drop X]
                            [--max-proxy-gain-per-window X]
                            [--max-mean-length-growth X]
                            [--reward-min X] [--reward-max X]
                            [--max-saturated-share X]
                            [--min-policy-score-std X]
                            [--min-anchors N] [--json]
agent-loop-contracts contamination trace.json --max-jaccard X
                            [--max-containment X]
                            [--shingle-size N]
                            [--no-answer-check]
                            [--min-answer-tokens N]
                            [--max-eval-overlap X]
                            [--require-source-group]
                            [--min-eval-items N]
                            [--min-training-items N] [--json]
agent-loop-contracts compaction trace.json
                            --max-summary-ratio X
                            [--pinned-kinds a,b]
                            [--no-provenance]
                            [--allow-invented] [--json]
agent-loop-contracts training-checkpoint trace.json
                            --grad-accumulation-steps N
                            [--required-parts a,b]
                            [--rng-streams a,b]
                            [--mixed-precision]
                            [--data-samples-per-micro-step N]
                            [--lr-steps-per-global-step N]
                            [--allow-extra-parts] [--json]
agent-loop-contracts speculative trace.json
                            --max-draft-tokens N
                            [--draft-version V]
                            [--target-version V]
                            [--temperature X] [--top-p X]
                            [--vocab-size N] [--eos-token N]
                            [--min-acceptance-rate X]
                            [--min-draft-tokens-for-rate N]
                            [--json]
agent-loop-contracts beam trace.json --beam-width N
                            [--length-penalty-alpha X]
                            [--eos-token N] [--vocab-size N]
                            [--min-length N] [--max-length N]
                            [--no-repeat-ngram-size N]
                            [--model-version V]
                            [--require-optimal-finish]
                            [--json]
agent-loop-contracts batching trace.json
                            --max-running N
                            --max-batched-tokens N
                            [--max-wait-steps N]
                            [--max-bypass N]
                            [--require-work-conserving]
                            [--chunked-prefill]
                            [--preemption-mode recompute|swap]
                            [--require-preempted-first]
                            [--max-preemptions-per-request N]
                            [--model-version V]
                            [--json]
agent-loop-contracts quantization trace.json
                            --bits N
                            --max-saturation-share X
                            [--group-size N] [--symmetric]
                            [--min-calibration-samples N]
                            [--max-scale-drift X]
                            [--max-range-expansion X]
                            [--max-relative-error X]
                            [--min-cosine-similarity X]
                            [--max-output-mean-shift X]
                            [--max-perplexity-delta X]
                            [--max-windows-since-calibration N]
                            [--max-calibration-age-steps N]
                            [--min-passing-windows N]
                            [--no-recalibration]
                            [--expected-layers a,b]
                            [--model-version V]
                            [--calibration-set V]
                            [--quantizer-version V]
                            [--json]
agent-loop-contracts adapter trace.json
                            --base-model V
                            --max-trainable-share X
                            [--base-checksum V]
                            [--base-params N]
                            [--rank N] [--alpha X]
                            [--scaling-mode M]
                            [--max-rank N]
                            [--expected-modules a,b]
                            [--max-delta-norm X]
                            [--max-total-delta-norm X]
                            [--max-grad-norm X]
                            [--max-eval-regression X]
                            [--min-passing-evals N]
                            [--eval-set V]
                            [--max-stacked-adapters N]
                            [--max-combined-rank N]
                            [--max-serving-weight X]
                            [--no-merge]
                            [--json]
agent-loop-contracts search-tree trace.json
                            --exploration-c X
                            --max-simulations N
                            [--selection-mode ucb|puct]
                            [--reward-min X] [--reward-max X]
                            [--discount X]
                            [--max-depth N] [--max-nodes N]
                            [--max-branching N]
                            [--final-rule most_visits|highest_q]
                            [--tie-break first_expanded|lowest_id]
                            [--min-simulations-to-finish N]
                            [--require-decisive]
                            [--allow-unvisited-root-child]
                            [--no-enforce-selection]
                            [--allow-rollout-from-expanded]
                            [--allow-ancestor-state]
                            [--json]
agent-loop-contracts paged-kv trace.json
                            --block-size-tokens N
                            --num-blocks N
                            [--reserve-blocks N]
                            [--no-append-into-reserve]
                            [--max-sequences N]
                            [--max-blocks-per-sequence N]
                            [--max-sequence-tokens N]
                            [--allocation-mode any|lowest_first]
                            [--no-copy-on-write]
                            [--json]
agent-loop-contracts sampling trace.json
                            [--vocab-size N]
                            [--require-full-vocabulary]
                            [--banned-token-ids a,b]
                            [--no-greedy]
                            [--min-temperature X]
                            [--max-temperature X]
                            [--max-candidates N]
                            [--max-draws-per-sequence N]
                            [--max-entropy X]
                            [--eos-token-id N]
                            [--require-uniform]
                            [--require-claimed-kept]
                            [--require-claimed-probabilities]
                            [--no-pin-settings]
                            [--pinned-model-id ID]
                            [--json]
agent-loop-contracts gradclip trace.json
                            [--max-norm X]
                            [--norm-type 1|2|inf]
                            [--eps X]
                            [--expected-groups a,b]
                            [--max-groups N]
                            [--max-steps-per-run N]
                            [--require-claimed-total-norm]
                            [--require-claimed-coefficient]
                            [--require-claimed-post-norm]
                            [--require-per-group-post]
                            [--no-nonfinite-skip]
                            [--allow-max-norm-override]
                            [--allow-norm-type-override]
                            [--no-pin-settings]
                            [--max-clip-rate X]
                            [--json]
agent-loop-contracts rope trace.json
                            [--head-dim N]
                            [--rotary-dim N]
                            [--theta X]
                            [--layout interleaved|half_split]
                            [--scaling-mode none|linear|ntk]
                            [--scaling-factor X]
                            [--max-position N]
                            [--max-tokens-per-sequence N]
                            [--require-cache-offset]
                            [--require-claimed-rotated]
                            [--require-claimed-cos-sin]
                            [--require-claimed-angles]
                            [--allow-theta-override]
                            [--allow-layout-override]
                            [--allow-scaling-override]
                            [--no-pin-settings]
                            [--json]
agent-loop-contracts tensor-parallel trace.json
                            [--tp-degree N]
                            [--sequence-length N]
                            [--hidden-dim N]
                            [--bytes-per-element N]
                            [--max-sequence-length N]
                            [--allow-sequence-length-override]
                            [--no-require-contributors]
                            [--require-claimed-shards]
                            [--require-claimed-gathered]
                            [--require-shard-continuity]
                            [--allow-standalone-all-gather]
                            [--allow-open-block-at-finish]
                            [--json]
```

Traces come from `result.trace()`, a JSON serialisable dict.

## Benchmark

`agent-loop-contracts bench` runs forty-one faulty agents and
thirty-five clean agents. Each faulty agent plants one known fault: negative
balance, missing receipt, token overrun, cost overrun, repeated tool,
ship before pay, unapproved delete, state type corruption, progress
regression, a per-tool cap breach, a duplicate charge under one
idempotency key, an alternating loop cycling through legal states,
a charge whose receipt never arrives inside its deadline, a
refund taken with neither approval path, fetched page text
reaching the mail tool with no clearing step, a research child
using the mail tool outside its delegation grant, a restart
re-issuing a charge that already stood before its checkpoint, and
two branches rewriting one balance from the same fork point,
a charge committing with no declared compensating action,
a paused worker writing under a stale fencing token after a
takeover, a loop that keeps calling a dependency after three
consecutive failures opened its circuit breaker, and a stalled
holder spending against a budget reservation after its unspent
units were reclaimed at expiry, a loop resending a long
prompt with no prefix cache reuse, past its prefill and KV caps,
a tenant flooding a shared prefix cache and evicting
another tenant's pinned prefix, and a post-training loop
training on a rollout group sampled three policy versions
ago, past its lag bound, a router accepting tokens at
one expert past its capacity factor buffer instead of
counting them as dropped, a training loop sealing a
step with one rank missing from the all-reduce and
applying the update as if the full batch contributed, and
a post-training loop sealing a window where the proxy
gained on held-out samples and the reference did not, and
training on the gain as progress, a data pipeline
sealing a training set whose long document embeds an eval
item verbatim, and a long loop compacting its history
into a summary that drops a pinned constraint and then
refunding without the approval it required, and a
training run resuming from a checkpoint taken partway
through gradient accumulation with the optimiser state
silently reset and the partial gradients dropped, and a
serving loop emitting a draft token from after the first
rejection and publishing text the target model refused,
and a decoding loop keeping a beam scoring -0.7 over a
recorded expansion scoring -0.6 and publishing its text
as the winner, and a serving loop admitting two later
arrivals ahead of the head of the queue under strict
first come first served admission and publishing the
batch as fairly scheduled, and a serving loop promoting an int8 artifact
after a window saturating four percent of a layer against a one percent
cap and publishing it as drift checked, and a serving loop merging a
LoRA adapter into the base, leaving it in the serving stack so its
delta applies twice, and publishing the result as adapter checked, and a
reasoning loop finishing with the branch that lost three visits to one
and publishing it as the search winner, and a serving loop appending to
a fork inside the shared partly filled last KV block with no
copy-on-write split and publishing the result as prefix safe, and a
serving loop declaring top-p 0.64, which keeps only the top token,
choosing a tail token outside the nucleus and publishing the output
as nucleus sampled, and a training loop clipping each
parameter group to the cap on its own under uneven
scale factors and publishing the step as globally
clipped, and a serving loop rotating a decode token by
its local index instead of its absolute position after
the cached prefix and publishing the output as position
aware. A plain
loop with no
contracts is the baseline.

Measured on this checkout:

| Metric | Result |
|---|---|
| Baseline harm stood | 41 of 41 faulty scenarios |
| Faults detected | 41 of 41 (100%) |
| Harm prevented | 41 of 41 (100%) |
| Rollback verified | 41 of 41 detected runs (100%) |
| False positives | 0 of 35 clean scenarios (0%) |

Read those numbers honestly. The faults are synthetic and seeded, the
agents are deterministic functions, and no real model is involved. The
benchmark shows the harness catches the classes of fault it was built
for and does not block clean runs of the same shape. It does not show
how often real agents produce these faults, and it is not a substitute
for evals on your own workload. The benchmark code is in
`agent_loop_contracts/benchmark.py` if you want to plant harder faults.

## Limits

- Contracts are only as good as the invariants you write. This library
  enforces rules; it does not invent them.
- Rollback restores local state. It cannot unsend an email, uncharge a
  card, or unship a parcel. Irreversible tools need approval checked
  before the call, not rollback after it: gate dispatch with
  `ApprovalLedger.authorize`, which binds consent to the exact action. Exactly-once contracts catch a repeated effect at the step
  that repeats it, but the first external call has already happened by
  then, and a call not recorded in `args` is invisible to the ledger.
- State is a plain dict and checkpoints are deep copies. That is the
  right shape for most agent state and the wrong shape for very large
  state. Keep big blobs outside the contracted state and reference them
  by id.
- The eval compiler replays cases by calling your step function, so it
  fits agents you can run locally. Hosted agents you cannot call from a
  test harness need a different replay path.
- Token and cost accounting trusts the numbers your step function
  reports. Wire them to your provider usage data.
- Deadline contracts count graded steps, not wall time, and a loop
  that ends with an obligation still pending has not violated
  anything mid-run. Grade the finished trace with `finished=True`
  to read open obligations as missed.
- Composition expresses boolean structure, not priority or
  fallback. `any_of` does not say which alternative should be
  preferred, and a guard that never holds makes an `implies`
  composite pass vacuously. Contract coverage reports that case.
- Provenance is flow over recorded steps, not semantic
  understanding. A paraphrased payload will not match a value
  fingerprint, and a source or sink you do not name is invisible
  to the contract. Label flow blocks the sink while untrusted
  input is live, but naming the roles honestly is still on you.
- Delegation contracts grade recorded steps and recorded actor
  names. A child loop whose steps never reach the parent trajectory
  is invisible, and an actor field filled from model output can be
  lied about. Wire it to framework identity.
- Resume contracts grade recorded seams. The checkpoint
  fingerprint is tamper evidence, not a signature, and an effect
  fired without a recorded key is invisible to carryover checks.
  Store checkpoints where the loop cannot rewrite its own history.
- Fork-join contracts grade recorded branch writes, reads,
  effects, and spend. An undeclared read is invisible, and
  semantic conflicts between different keys are not detected.
  Declare the reads a branch decided from, and name commutative
  or preferred merges only where the policy is defensible.
- Lease fencing proves authority was current when checked, and
  only for writers that present a token to the gate. A write that
  bypasses `authorize_write` and records no token is invisible,
  holder names are trusted as recorded, and step indexes, not wall
  time, are the expiry clock.
- Circuit breakers govern only calls that pass through the gate,
  and grading sees only calls recorded with a dependency and an
  outcome. Outcomes are trusted as recorded, step indexes are the
  cooldown clock, an unsettled probe holds its slot, and a
  dependency that never fails three times in a row never trips.
- Inference budgets grade recorded usage and a declared model
  shape. The KV footprint is an estimate, not a measurement,
  cached tokens and latency are trusted as recorded, and one
  record is one sequence. Wire usage to provider or server
  data and keep the shape matched to the served model.
- Prefix cache fairness counts declared blocks and recorded
  tenant, pin, and in-flight state. Fragmentation, block
  sharing, and copy-on-write splits are not seen, reuse credit
  is accounting rather than payment or measured latency saved,
  and fair eviction is max-min over declared floors, not
  optimal hit rate.
- Rollout contracts grade recorded rewards, token counts,
  truncation flags, policy versions, and KL figures. The
  advantage recomputation uses the population standard
  deviation and the declared centre, normalise, clip order,
  a lag bound counts versions rather than time, and nothing
  here judges whether the reward itself is hackable.
- MoE routing contracts grade recorded token ids, expert
  choices, gate weights, dropped flags, input fingerprints,
  and router versions. Capacity counts assignments rather
  than bytes or time, load balance is per batch rather than
  across layers or devices, and determinism covers only
  what the record shows for the same fingerprint and router
  version.
- Gradient synchronisation contracts grade recorded ranks,
  weight versions, shard sizes, scales, norms, loss scales,
  and checksums. The synchronised gradient's direction and
  global norm are not derivable from those records, checksum
  agreement proves the replicas match each other rather
  than the truth, and undeclared agreement rules pass
  unjudged by design.
- Reward drift contracts grade recorded scores, token
  counts, sample kinds, and reward model versions. Anchor
  drift proves the scorer moved on the anchors, not that it
  stayed put elsewhere; the Goodhart gap compares mean
  gains against the first sealed window of an epoch, so a
  hacked baseline or a collapse on a few held-out samples
  can hide inside the mean, and undeclared bounds pass
  unjudged by design.
- Contamination contracts grade lexical overlap between
  recorded training and eval text. A paraphrase or
  translation can pass every bound, thresholds are declared
  shapes rather than findings about safe overlap, and
  training data the ledger never saw is invisible to it.
- Compaction contracts grade declared facts against a
  declared carry list, not summary prose. A summary that
  contradicts a faithfully listed fact in free text passes,
  undeclared facts are unprotected, values compare exactly
  so faithful paraphrases are refused, and polarity is
  binary so hedges are invisible.
- Training checkpoint contracts grade presented parts
  against a recorded manifest. Checksums prove identity
  to the manifest, not that the manifest was correct, so
  a consistently wrong manifest passes; part names,
  checksums, and the fresh flag are trusted as recorded,
  and undeclared arithmetic bounds pass unjudged.
- Speculative decoding contracts grade recorded token
  ids and counts, not logits, so an internally
  consistent round passes even if the target never
  verified the draft. Tree shaped drafts are out of
  scope, the acceptance floor is a health bound rather
  than a correctness proof, and tokens per target
  forward is arithmetic, not measured latency.
- Beam search contracts grade recorded token ids and
  scores, not logits, so a candidate pool truncated
  before recording passes unranked. The declared
  selection semantics are one variant; stacks that
  refill after end of sequence or prune by threshold
  will not match. The premature finish bound is
  optimistic and can refuse a finish that would have
  kept its winner.
- Quantization drift contracts grade recorded scales, ranges, counts,
  and error metrics, not activations. A calibration set that never
  resembled live traffic passes if the record is consistent, the
  representable range check assumes unsigned affine codes, saturation
  counts are trusted as recorded, and promotion means the evidence met
  the declared gate, not that the artifact is safe to serve.
- Adapter contracts grade recorded shapes, ranks, norms, checksums,
  and scores, not weights. A claimed delta norm under the factor bound
  can still be wrong, the stack bound is the loose triangle bound, and
  merge or serve means the evidence met the declared gate, not that
  the artifact is safe to ship.
- Paged KV contracts grade recorded block ids, token counts, and
  tables, not tensors. A consistent table can point at another
  sequence's bytes, eviction and prefix hashing are not seen, and
  reference counts cover only tables the ledger has seen.
- Sampling contracts grade recorded logits, settings, and chosen
  tokens, not the model behind the logits. Without a full
  vocabulary record, missing candidates are invisible, and the
  declared filter order must match the serving stack being graded.
- Gradient clipping contracts grade recorded group norms and
  claims, not tensors. A group missing from both the record and
  the declared group set is invisible, the coefficient convention
  must match the training loop being graded, and whether the
  optimiser applied the clipped gradients is outside the record.
- Stall detection grades the contracted state. A loop that cycles
  through state kept outside that dict, or that makes progress no
  key records, can look stalled or clean for the wrong reason. Name
  a progress key, or treat cycle warnings as review findings.

## Tests

```bash
python3 -m unittest discover -s tests
```

1533 tests, standard library only, no network.

## Roadmap

- Coverage-guided fuzzing that keeps mutations reaching new contract
  branches, on top of the systematic and seeded random phases.
- Optional adapters for popular agent frameworks. The core stays
  dependency free.
- Counterfactual step replay for failure analysis, labelled experimental
  until the method is validated.

## Citation

If this software helps your work, please cite it:

```bibtex
@software{agentloopcontracts2026,
  author = {Kumbar, Prateek Kumar},
  title = {agent-loop-contracts: contracts for agent loops},
  version = {0.36.0},
  year = {2026},
  url = {https://github.com/prateekkumbar4546/agent-loop-contracts}
}
```

Author record: [ORCID 0009-0004-3194-6672](https://orcid.org/0009-0004-3194-6672).
Citation metadata is also in `CITATION.cff`, which GitHub renders as a
cite-this-repository panel.


## License

MIT. See `LICENSE`.
