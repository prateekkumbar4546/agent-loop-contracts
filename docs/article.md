# Your agent does not need more logging. It needs contracts.

Most agent failures that cost money are not mysterious. A refund larger
than the balance. An order shipped before it was paid for. A record
deleted without approval. The same paid search tool called forty times
because the loop never noticed it was stuck. None of these need a better
model to catch. They need a rule, checked at the moment the step tries
to land.

The usual answer is observability: log every step, build a dashboard,
alert on anomalies. Logging is necessary. It is also, on its own, a
record of damage. By the time an alert fires, the bad state has fed into
the next five steps, and unwinding it is manual work.

Ordinary software engineering solved a version of this problem decades
ago with design by contract. Every function states its preconditions,
postconditions, and invariants, and the runtime checks them at the
boundary. A violation is caught where it happens, with the offending
values attached, instead of surfacing three calls later as corrupted
data.

Agent loops are boundaries all the way down. Each step takes a state and
proposes the next one. That makes them a natural fit for contracts, and
that is the idea behind agent-loop-contracts, a small dependency free
Python library: grade every step, and do not let a failing step stand.

## How it works

The runner owns the state. Your agent step receives a copy and returns a
proposed next state, the tool it used, and what it cost. The runner then
grades the proposal before accepting it:

1. Preconditions and invariants are checked on the current state.
2. The budget governor approves or denies the step spend. Denial happens
   before charging, so a denied step costs nothing.
3. Postconditions and invariants grade the transition.
4. Trajectory contracts grade the whole run so far: tool ordering,
   repetition limits, monotonic progress, per-tool caps.
5. A passing step becomes the new checkpoint. A failing step is rolled
   back to the last verified checkpoint, and the restored state is
   re-checked before the result is reported.

That last detail matters. Rollback without verification is time travel
to a state that might also be broken. Here, the checkpoint only exists
because it passed, and the restore is proved against the contracts
before anyone trusts it.

There is also an optional repair path. When a step fails, a repair
callback can propose a fixed state. The harness accepts the repair only
if it passes the same contracts the original step failed. A model can
suggest the fix, but it cannot talk its way past the gate. That is the
difference between self-healing as a slogan and self-healing as a
mechanism.

## The budget governor

Cost dashboards report overruns. A governor prevents them. The governor
tracks steps, tokens, dollars, wall time, and per-tool call counts, and
decides allow, warn, or deny before each step is charged. Per-tool caps
are the part teams ask for first in practice, because the runaway loop
is usually one expensive tool, not the whole agent. Warn thresholds give
the loop a chance to wrap up gracefully instead of hitting a wall.

## Failure traces become evals

Every team has the same scar: an incident happens, someone writes an
eval case by hand, and the case slowly drifts away from the rule that
would have caught the incident. The eval compiler removes the hand
writing. A failure trace already contains the state before the bad step,
the tool that ran, and the contract that was violated. The compiler
extracts those into a regression case, and the assertion is the contract
itself. A fixed agent must pass it. A still-broken agent fails it in CI,
not in production.

## Diff the trajectory, not just the answer

Prompt and model changes are usually judged by final output. Two runs
can reach the same answer by very different paths, one of them three
times the cost, or reach different answers for reasons nobody can see.
Trajectory diffing treats a run like a version of a file: first
divergence, added and removed tools, final state changes, budget
deltas, and which violations appeared or disappeared. Reviewing an agent
change starts to feel like reviewing a code diff, which is exactly the
habit teams already have.

## What the benchmark shows, and what it does not

The repo ships a seeded fault benchmark: ten faulty agents, each
planting one known fault, and four clean agents. The faults cover a
negative balance, a missing receipt, token and cost overruns, a repeated
tool, shipping before payment, an unapproved delete, state type
corruption, progress going backwards, and a per-tool cap breach. A plain
loop with no contracts lets the harm stand in all ten cases. The
contracted loop detects all ten, prevents the harm in all ten, verifies
every rollback, and raises no false positives on the clean agents.

Those numbers need honest framing. The faults are synthetic and seeded.
The agents are deterministic functions. No real model is involved, and
the contracts were written knowing the faults. So the benchmark shows
the harness catches the classes of fault it was built for, and does not
block clean runs of the same shape. It does not show how often real
agents produce these faults, how well a team will write contracts for a
messy production workflow, or anything about model quality. Anyone
quoting 100 percent without that context is overselling, including me if
I ever do it.

The useful next step for a real deployment is to plant faults in your
own agent, or replay your own incident traces through the compiler, and
measure detection there. The library is built so that is an afternoon of
work, not a research project.

## Limits worth stating plainly

Contracts are only as good as the invariants you write. The library
enforces rules; it does not invent them. Writing the five invariants
that actually protect your workflow is the real work, and it is domain
work, not library work.

Rollback restores local state. It cannot unsend an email, uncharge a
card, or unship a parcel. Irreversible tools need an approval contract
that runs before the call. Put the approval flag in state, gate the tool
on it, and let rollback handle everything reversible.

State is a plain dict with deep-copied checkpoints. That fits most agent
state and fits very large state badly. Keep big blobs outside the
contracted state and reference them by id.

The eval compiler replays cases by calling your step function, so it
fits agents you can run locally. A hosted agent you cannot call from a
test harness needs a different replay path.

Token and cost accounting trusts the numbers your step reports. Wire
them to provider usage data, or the governor is governing fiction.

## Why build it this small

The whole library is standard library Python, with no dependencies, no
network calls, and no framework lock-in. That is a deliberate trade. A
reliability layer that requires adopting a framework will be adopted by
nobody who already has a framework. A layer that wraps a function can be
tried in an afternoon and removed in an hour. For infrastructure that
asks to sit between an agent and production state, easy removal is a
feature: it is how trust gets earned.

If you run agents that touch money, records, or customers, the question
is not whether a step will eventually propose a bad state. It will. The
question is whether anything in your stack is authorised to say no, at
that moment, with evidence. Contracts are a simple, old, proven way to
give something that authority.

The code, the benchmark, and 104 tests are in the repo. Plant a fault in
your own agent and see if your current stack catches it before the state
stands. That experiment is worth more than any claim in this article.
