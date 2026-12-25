# agent-loop-contracts

Contracts for agent loops. Grade every step, govern the budget before
spend happens, roll back to a verified checkpoint when a contract fails,
compile failure traces into regression evals, shrink a failing trace
to a minimal counterexample, report which contracts a suite actually
exercised, and diff trajectories before you ship a change.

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
pip install agent-loop-contracts
```

Or run it straight from a checkout, since there are no dependencies:

```bash
python3 -m agent_loop_contracts demo
python3 -m agent_loop_contracts bench
python3 examples/demo.py
python3 examples/coverage.py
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

## CLI

```bash
agent-loop-contracts demo
agent-loop-contracts bench [--json]
agent-loop-contracts compile trace.json --out suite.json
agent-loop-contracts diff before.json after.json [--json]
```

Traces come from `result.trace()`, a JSON serialisable dict.

## Benchmark

`agent-loop-contracts bench` runs ten faulty agents and four clean
agents. Each faulty agent plants one known fault: negative balance,
missing receipt, token overrun, cost overrun, repeated tool, ship before
pay, unapproved delete, state type corruption, progress regression, and
a per-tool cap breach. A plain loop with no contracts is the baseline.

Measured on this checkout:

| Metric | Result |
|---|---|
| Baseline harm stood | 10 of 10 faulty scenarios |
| Faults detected | 10 of 10 (100%) |
| Harm prevented | 10 of 10 (100%) |
| Rollback verified | 10 of 10 detected runs (100%) |
| False positives | 0 of 4 clean scenarios (0%) |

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
  card, or unship a parcel. Irreversible tools need an approval contract
  that runs before the call, not rollback after it. Put the approval
  flag in state and gate the tool with a precondition or trajectory
  contract.
- State is a plain dict and checkpoints are deep copies. That is the
  right shape for most agent state and the wrong shape for very large
  state. Keep big blobs outside the contracted state and reference them
  by id.
- The eval compiler replays cases by calling your step function, so it
  fits agents you can run locally. Hosted agents you cannot call from a
  test harness need a different replay path.
- Token and cost accounting trusts the numbers your step function
  reports. Wire them to your provider usage data.

## Tests

```bash
python3 -m unittest discover -s tests
```

156 tests, standard library only, no network.

## Roadmap

- A fuzzer that mutates tool arguments and state to find contract gaps.
- Optional adapters for popular agent frameworks. The core stays
  dependency free.
- Counterfactual step replay for failure analysis, labelled experimental
  until the method is validated.

## Citation

If this library helps your work, please cite it. See `CITATION.cff`.

## License

MIT. See `LICENSE`.
