"""agent-loop-contracts: contracts for agent loops.

Grade every step against preconditions, postconditions, and invariants.
Govern the budget before spend happens. Roll back to a verified
checkpoint when a contract fails. Compile failure traces into regression
eval cases. Shrink a failing trace to a 1-minimal counterexample.
Report which contracts a suite actually exercised, and which only
passed vacuously. Grade side effects for exactly-once behaviour and
replay safety. Fuzz seed states and trajectories against a
forbidden-state oracle to find contract gaps. Hold liveness
deadlines pending until their bound passes, then fail the step
that confirms the miss. Compose contracts into alternatives,
quorums, exclusions, and guarded rules. Track provenance so
untrusted values cannot reach privileged tools without a clearing
step. Hold delegation to grants that only narrow, with sibling
budget reservations checked against the parent envelope. Hold a
resumed run to its checkpoint, so state, step, budget, and effect
history carry across a restart instead of resetting. Hold
parallel branches forked from one checkpoint to a deterministic
join verdict, so write-write and read-write conflicts, duplicate
effects, and double-counted budget are named instead of merged
silently. Hold a loop to a termination certificate, a ranking measure
that must strictly decrease to its floor, so finishing is a
checked proof obligation instead of a budget running out. Bind
approval to one exact action, its arguments, bound state, expiry,
and use limit, so consent cannot drift to a different charge or be
spent twice. Hold every committed effect to a declared
compensating action, run in strict reverse order on rollback, so
a half-finished saga undoes itself instead of stranding a charge.
Fence shared resources with lease tokens that only increase, so a
worker that pauses past its lease expiry and wakes up after a
takeover is refused by arithmetic instead of overwriting the new
holder. Hold a failing dependency to a circuit breaker, so after a
declared run of consecutive failures calls are refused before they
run, a probe after the cooldown decides recovery, and a failed
probe reopens the breaker with a grown cooldown instead of a fixed
retry drumbeat. Reserve shared budget with an expiry, so units
earmarked for a stalled holder are reclaimed into the pool at the
expiry step instead of stranding siblings, and a late spend
against the expired reservation is refused by name. Hold a model
call to an inference budget, so prefill, decode, estimated KV
cache footprint, latency, and prefix cache reuse are capped per
step and per run instead of hiding inside a token total, and a
violating trace compiles into regression cases that replay the
bad step in its cumulative context. Hold a shared KV prefix
cache to fairness contracts, so per-tenant quotas, pinned and
in-flight eviction protection, a guaranteed residency floor,
reuse credit accounting, and a starvation bound stop one
tenant from taxing every other tenant. Hold group-relative
post-training to rollout contracts, so a stale behaviour
policy, an unreported KL drift, a degenerate group, or a
replayed group cannot pass as a fresh update, and claimed
advantages must match the declared centre, normalise, clip
order. Hold mixture-of-experts routing to MoE contracts, so
expert capacity, load balance bounds, dropped token
accounting, and router determinism under replay are checked
instead of assumed. Hold data-parallel training to gradient
synchronisation contracts, so a partial all-reduce, a stale
gradient, an uneven shard silently reweighted by its own
average, or replicas that diverge after the sync are named
instead of averaged in. Hold post-training to reward drift
contracts, so frozen anchor completions re-scored every
window expose a moving scorer, and a proxy gain the held-out
reference does not corroborate is named as a Goodhart gap
instead of reported as progress. Hold a train and eval
split to contamination contracts, so an eval item copied,
embedded, or excerpted into training data, an answer key
or canary travelling without the question, or a split
leaking through a shared source group is refused before
the item joins the training set. Hold context
compaction to fidelity contracts, so a summary that drops
a pinned constraint or flips a negated commitment cannot
become the context the loop continues from. Hold a
training resume
to its checkpoint manifest, so optimiser, schedule, data
cursor, partial accumulation, scaler, and RNG state match
the recorded step exactly instead of silently resetting. Hold speculative
decoding to verification contracts, so tokens after the
first rejection cannot leak into the output, rejected KV
entries are rolled back, and claimed acceptance rates
match the recorded counts. Hold beam search to pruning
contracts, so kept beams are the top recorded candidates
by cumulative score, the length normalised winner is the
best finished hypothesis, and a search cannot finish
while a live beam could still beat it. Hold a continuous
batching scheduler to fairness contracts, so capacity and
token budget caps hold every step, later arrivals cannot
bypass a waiting request past the declared bound, no
request waits past the starvation bound, an idle slot the
head of the queue would fit is refused, and a preempted
request rebuilds its context before decoding resumes.
Hold a quantized artifact to calibration drift contracts,
so live saturation past the calibrated clip range, a
scale refit with no recalibration on record, a layer
dropped from the drift report, and a promotion after a
breach are refused instead of shipped. Hold a LoRA
adapter to adapter contracts, so an adapter trained on
one base cannot be served on another, scaling and
trainable share recompute from rank and alpha, a merged
adapter still in the serving stack is refused as a
double counted delta, and stacked adapters are held to
combined rank and delta norm bounds. Hold tree search
to search tree contracts, so selection scores recompute
from visits and value sums, a pending selection is the
branch the rollout follows, backup writes the mean, and
the finished child is the winner under the declared
rule. Hold a paged KV cache to block table contracts,
so a shared partly filled block is copied on write
instead of rewritten in place, reference counts match
the tables naming each block, admission leaves the
declared reserve free, and a pool cannot close with
blocks still referenced. Hold sampling to sampling
contracts, so the kept set recomputes from the recorded
logits and settings in one declared filter order, a
chosen token outside the kept set or a greedy draw that
picks the second token is refused, and a recorded
uniform variate falls in the chosen token's interval.
Diff trajectories before shipping a change.

Standard library only. No model calls, no network, no framework lock-in.
"""

from .approval import (
    ApprovalDecision,
    ApprovalFinding,
    ApprovalGrant,
    ApprovalLedger,
    ApprovalReport,
    action_fingerprint,
    approval_contract,
    check_approvals,
    evaluate_approvals,
    issue_approval,
    seeded_approval_cases,
)
from .budget import BudgetDecision, BudgetGovernor, BudgetLimits
from .circuit_breaker import (
    BreakerDecision,
    BreakerFinding,
    BreakerLedger,
    BreakerPolicy,
    BreakerReport,
    CircuitBreaker,
    breaker_contract,
    check_breakers,
    evaluate_breakers,
    seeded_breaker_cases,
)
from .compensation import (
    CompensationFinding,
    CompensationReport,
    EffectPlan,
    SagaDecision,
    SagaLedger,
    check_compensations,
    compensation_contract,
    declare_effect,
    evaluate_compensations,
    seeded_compensation_cases,
)
from .compiler import (
    EvalCase,
    EvalResult,
    compile_suite,
    compile_trace,
    load_suite,
    run_eval_case,
    run_suite,
    save_suite,
)
from .contracts import (
    Contract,
    TrajectoryContract,
    Violation,
    check_contracts,
    check_trajectory,
    final_state_has,
    invariant,
    matches,
    max_steps,
    monotonic,
    never_tool_after,
    no_repeated_tool,
    non_negative,
    only_changes,
    post,
    pre,
    requires_keys,
    tool_at_most,
    tool_before,
    total_tokens_at_most,
    unchanged,
    value_in,
    value_in_range,
)
from .compose import (
    CompositeContract,
    CompositeTrajectoryContract,
    all_of,
    any_of,
    at_least,
    evaluate_composition,
    exactly_one,
    implies,
    none_of,
    seeded_composition_cases,
)
from .coverage import (
    ContractCoverage,
    CoverageReport,
    SuiteCoverageReport,
    contract_coverage,
    suite_coverage,
)
from .delegation import (
    DelegationContract,
    DelegationFinding,
    DelegationGrant,
    DelegationReport,
    check_delegation,
    delegation_contract,
    evaluate_delegation,
    seeded_delegation_cases,
)
from .deadline import (
    Deadline,
    DeadlineFinding,
    DeadlineReport,
    check_deadlines,
    evaluate_deadlines,
    responds_within,
    seeded_deadline_cases,
    state_within,
    tool_by_tokens,
    tool_within,
)
from .diff import TrajectoryDiff, diff_trajectories
from .fork_join import (
    DELETED,
    Branch,
    ForkJoinContract,
    MergeFinding,
    MergeVerdict,
    check_fork_join,
    evaluate_fork_join,
    fork_join_contract,
    join_branches,
    seeded_fork_join_cases,
)
from .fuzz import (
    FuzzFinding,
    FuzzReport,
    evaluate_fuzzer,
    fuzz_contracts,
    fuzz_trajectory,
    mutate_records,
    mutate_state,
    seeded_fuzz_cases,
)
from .inference import (
    InferenceBudget,
    InferenceDecision,
    InferenceFinding,
    InferenceGate,
    InferenceReport,
    ModelShape,
    check_inference,
    check_inference_regression,
    compile_inference_regressions,
    evaluate_inference,
    inference_contract,
    seeded_inference_cases,
)
from .idempotency import (
    EffectFinding,
    EffectLedger,
    effect_fingerprint,
    effect_ledger,
    evaluate_idempotency,
    exactly_once,
    idempotent_effects,
    replay_safety,
    seeded_idempotency_cases,
)
from .provenance import (
    ProvenanceContract,
    ProvenanceFinding,
    ProvenanceReport,
    check_provenance,
    evaluate_provenance,
    no_untrusted_flow,
    seeded_provenance_cases,
)
from .lease import (
    LeaseDecision,
    LeaseFinding,
    LeaseGrant,
    LeaseLedger,
    LeaseReport,
    check_leases,
    evaluate_leases,
    issue_lease,
    lease_contract,
    seeded_lease_cases,
)
from .minimize import (
    MinimizationResult,
    compile_minimized,
    evaluate_minimizer,
    minimize_counterexample,
)
from .stall import (
    StallFinding,
    StallReport,
    detect_stalls,
    evaluate_stall_detector,
    no_state_cycle,
    no_tool_cycle,
    seeded_stall_cases,
    state_fingerprint,
)
from .resume import (
    Checkpoint,
    ResumeContract,
    ResumeFinding,
    ResumeReport,
    check_resume,
    check_resume_equivalence,
    evaluate_resume,
    resume_contract,
    seeded_resume_cases,
    checkpoint_state_fingerprint,
    verify_checkpoint_chain,
)
from .termination import (
    TerminationCertificate,
    TerminationFinding,
    TerminationReport,
    check_termination,
    evaluate_termination,
    issue_certificate,
    seeded_termination_cases,
    termination_contract,
)
from .prefix_cache import (
    CachePrefix,
    PrefixCacheDecision,
    PrefixCacheFinding,
    PrefixCacheLedger,
    PrefixCachePolicy,
    PrefixCacheReport,
    check_prefix_cache,
    evaluate_prefix_cache,
    prefix_cache_contract,
    seeded_prefix_cache_cases,
)
from .rollout import (
    Rollout,
    RolloutDecision,
    RolloutFinding,
    RolloutGroup,
    RolloutLedger,
    RolloutPolicy,
    RolloutReport,
    check_rollouts,
    evaluate_rollouts,
    rollout_contract,
    seeded_rollout_cases,
)
from .moe import (
    MoeAssignment,
    MoeBatch,
    MoeDecision,
    MoeFinding,
    MoeLedger,
    MoePolicy,
    MoeReport,
    check_moe_routing,
    evaluate_moe,
    moe_contract,
    seeded_moe_cases,
)
from .gradsync import (
    GradientContribution,
    GradientSyncDecision,
    GradientSyncFinding,
    GradientSyncLedger,
    GradientSyncPolicy,
    GradientSyncReport,
    GradientSyncStep,
    check_gradient_sync,
    evaluate_gradient_sync,
    gradient_sync_contract,
    seeded_gradient_sync_cases,
)
from .reward_drift import (
    RewardDriftDecision,
    RewardDriftFinding,
    RewardDriftLedger,
    RewardDriftPolicy,
    RewardDriftReport,
    RewardScore,
    RewardWindow,
    check_reward_drift,
    evaluate_reward_drift,
    reward_drift_contract,
    seeded_reward_drift_cases,
)
from .contamination import (
    ContaminationDecision,
    ContaminationFinding,
    ContaminationLedger,
    ContaminationPolicy,
    ContaminationReport,
    EvalItem,
    check_contamination,
    contamination_contract,
    contamination_tokens,
    evaluate_contamination,
    seeded_contamination_cases,
)
from .compaction import (
    CarriedFact,
    CompactionDecision,
    CompactionFinding,
    CompactionLedger,
    CompactionPolicy,
    CompactionReport,
    PinnedFact,
    check_compaction,
    compaction_contract,
    evaluate_compaction,
    seeded_compaction_cases,
)
from .training_checkpoint import (
    CheckpointManifest,
    CheckpointPart,
    TrainingCheckpointDecision,
    TrainingCheckpointFinding,
    TrainingCheckpointLedger,
    TrainingCheckpointPolicy,
    TrainingCheckpointReport,
    check_training_checkpoint,
    evaluate_training_checkpoint,
    seeded_training_checkpoint_cases,
    training_checkpoint_contract,
)
from .beam import (
    BeamDecision,
    BeamFinding,
    BeamLedger,
    BeamPolicy,
    BeamReport,
    beam_contract,
    check_beam,
    evaluate_beam,
    seeded_beam_cases,
)
from .batching import (
    BatchingDecision,
    BatchingFinding,
    BatchingLedger,
    BatchingPolicy,
    BatchingReport,
    batching_contract,
    check_batching,
    evaluate_batching,
    seeded_batching_cases,
)
from .quantization import (
    QuantizationDecision,
    QuantizationFinding,
    QuantizationLedger,
    QuantizationPolicy,
    QuantizationReport,
    check_quantization,
    evaluate_quantization,
    quantization_contract,
    seeded_quantization_cases,
)
from .adapter import (
    AdapterDecision,
    AdapterFinding,
    AdapterLedger,
    AdapterPolicy,
    AdapterReport,
    adapter_contract,
    adapter_scaling,
    check_adapter,
    evaluate_adapter,
    seeded_adapter_cases,
)
from .search_tree import (
    SearchDecision,
    SearchFinding,
    SearchLedger,
    SearchPolicy,
    SearchReport,
    check_search_tree,
    evaluate_search_tree,
    puct_score,
    search_tree_contract,
    seeded_search_tree_cases,
    ucb_score,
)
from .paged_kv import (
    PagedKvDecision,
    PagedKvFinding,
    PagedKvLedger,
    PagedKvPolicy,
    PagedKvReport,
    blocks_for_tokens,
    check_paged_kv,
    evaluate_paged_kv,
    internal_fragmentation,
    paged_kv_contract,
    seeded_paged_kv_cases,
)
from .sampling import (
    SamplingDecision,
    SamplingFinding,
    SamplingLedger,
    SamplingPolicy,
    SamplingReport,
    adjusted_logits,
    check_sampling,
    entropy,
    evaluate_sampling,
    inverse_cdf_choice,
    kept_tokens,
    renormalised,
    sampling_contract,
    seeded_sampling_cases,
    softmax_probabilities,
)
from .gradclip import (
    GradClipDecision,
    GradClipFinding,
    GradClipLedger,
    GradClipPolicy,
    GradClipReport,
    check_gradclip,
    clip_coefficient,
    evaluate_gradclip,
    gradclip_contract,
    post_clip_norm,
    scaled_group_norms,
    seeded_gradclip_cases,
    total_norm,
)
from .rope import (
    RopeDecision,
    RopeFinding,
    RopeLedger,
    RopePolicy,
    RopeReport,
    apply_rope,
    check_rope,
    effective_position,
    evaluate_rope,
    relative_angles,
    rope_angles,
    rope_contract,
    rope_cos_sin,
    rope_frequencies,
    seeded_rope_cases,
)
from .speculative import (
    SpeculativeDecision,
    SpeculativeFinding,
    SpeculativeLedger,
    SpeculativePolicy,
    SpeculativeReport,
    check_speculative,
    evaluate_speculative,
    seeded_speculative_cases,
    speculative_contract,
)
from .reservation import (
    Reservation,
    ReservationDecision,
    ReservationFinding,
    ReservationLedger,
    ReservationReport,
    check_reservations,
    evaluate_reservations,
    reservation_contract,
    seeded_reservation_cases,
)
from .runtime import (
    LoopConfig,
    LoopRunner,
    RunResult,
    StepOutcome,
    StepRecord,
    run_loop,
)

__version__ = "0.37.0"

__all__ = [
    "__version__",
    "ApprovalDecision",
    "ApprovalFinding",
    "ApprovalGrant",
    "ApprovalLedger",
    "ApprovalReport",
    "BudgetDecision",
    "BreakerDecision",
    "CompensationFinding",
    "CompensationReport",
    "EffectPlan",
    "SagaDecision",
    "SagaLedger",
    "BudgetGovernor",
    "BreakerFinding",
    "BreakerLedger",
    "BreakerPolicy",
    "BreakerReport",
    "CircuitBreaker",
    "Branch",
    "BudgetLimits",
    "Checkpoint",
    "CompositeContract",
    "CompositeTrajectoryContract",
    "Contract",
    "ContractCoverage",
    "DELETED",
    "Deadline",
    "DelegationContract",
    "DelegationFinding",
    "DelegationGrant",
    "DelegationReport",
    "LeaseDecision",
    "LeaseFinding",
    "LeaseGrant",
    "LeaseLedger",
    "LeaseReport",
    "DeadlineFinding",
    "DeadlineReport",
    "CoverageReport",
    "EffectFinding",
    "EffectLedger",
    "EvalCase",
    "EvalResult",
    "ForkJoinContract",
    "InferenceBudget",
    "InferenceDecision",
    "InferenceFinding",
    "InferenceGate",
    "InferenceReport",
    "ModelShape",
    "CachePrefix",
    "PrefixCacheDecision",
    "PrefixCacheFinding",
    "PrefixCacheLedger",
    "PrefixCachePolicy",
    "PrefixCacheReport",
    "Rollout",
    "RolloutDecision",
    "RolloutFinding",
    "RolloutGroup",
    "RolloutLedger",
    "RolloutPolicy",
    "RolloutReport",
    "MoeAssignment",
    "MoeBatch",
    "MoeDecision",
    "MoeFinding",
    "MoeLedger",
    "MoePolicy",
    "MoeReport",
    "GradientContribution",
    "GradientSyncDecision",
    "GradientSyncFinding",
    "GradientSyncLedger",
    "GradientSyncPolicy",
    "GradientSyncReport",
    "GradientSyncStep",
    "RewardDriftDecision",
    "RewardDriftFinding",
    "RewardDriftLedger",
    "RewardDriftPolicy",
    "RewardDriftReport",
    "CarriedFact",
    "CompactionDecision",
    "CompactionFinding",
    "CompactionLedger",
    "CompactionPolicy",
    "CompactionReport",
    "ContaminationDecision",
    "ContaminationFinding",
    "ContaminationLedger",
    "ContaminationPolicy",
    "ContaminationReport",
    "EvalItem",
    "PinnedFact",
    "CheckpointManifest",
    "CheckpointPart",
    "TrainingCheckpointDecision",
    "TrainingCheckpointFinding",
    "TrainingCheckpointLedger",
    "TrainingCheckpointPolicy",
    "TrainingCheckpointReport",
    "SpeculativeDecision",
    "SpeculativeFinding",
    "SpeculativeLedger",
    "SpeculativePolicy",
    "SpeculativeReport",
    "RewardScore",
    "RewardWindow",
    "FuzzFinding",
    "FuzzReport",
    "LoopConfig",
    "MergeFinding",
    "MergeVerdict",
    "LoopRunner",
    "MinimizationResult",
    "ProvenanceContract",
    "ProvenanceFinding",
    "ProvenanceReport",
    "ResumeContract",
    "Reservation",
    "ReservationDecision",
    "ReservationFinding",
    "ReservationLedger",
    "ReservationReport",
    "ResumeFinding",
    "ResumeReport",
    "RunResult",
    "StepOutcome",
    "StallFinding",
    "StallReport",
    "StepRecord",
    "SuiteCoverageReport",
    "TrajectoryContract",
    "TrajectoryDiff",
    "TerminationCertificate",
    "TerminationFinding",
    "TerminationReport",
    "Violation",
    "action_fingerprint",
    "approval_contract",
    "breaker_contract",
    "check_breakers",
    "evaluate_breakers",
    "seeded_breaker_cases",
    "check_approvals",
    "evaluate_approvals",
    "issue_approval",
    "seeded_approval_cases",
    "all_of",
    "any_of",
    "at_least",
    "check_compensations",
    "check_contracts",
    "compensation_contract",
    "declare_effect",
    "evaluate_compensations",
    "seeded_compensation_cases",
    "checkpoint_state_fingerprint",
    "check_deadlines",
    "check_delegation",
    "check_fork_join",
    "check_inference",
    "check_inference_regression",
    "compile_inference_regressions",
    "evaluate_inference",
    "inference_contract",
    "seeded_inference_cases",
    "check_prefix_cache",
    "evaluate_prefix_cache",
    "prefix_cache_contract",
    "seeded_prefix_cache_cases",
    "check_rollouts",
    "evaluate_rollouts",
    "rollout_contract",
    "seeded_rollout_cases",
    "check_moe_routing",
    "evaluate_moe",
    "moe_contract",
    "seeded_moe_cases",
    "check_gradient_sync",
    "evaluate_gradient_sync",
    "gradient_sync_contract",
    "seeded_gradient_sync_cases",
    "check_reward_drift",
    "evaluate_reward_drift",
    "reward_drift_contract",
    "seeded_reward_drift_cases",
    "check_contamination",
    "check_compaction",
    "compaction_contract",
    "contamination_contract",
    "contamination_tokens",
    "evaluate_compaction",
    "evaluate_contamination",
    "seeded_compaction_cases",
    "seeded_contamination_cases",
    "check_beam",
    "evaluate_beam",
    "seeded_beam_cases",
    "beam_contract",
    "BatchingDecision",
    "BatchingFinding",
    "BatchingLedger",
    "BatchingPolicy",
    "BatchingReport",
    "check_batching",
    "evaluate_batching",
    "seeded_batching_cases",
    "batching_contract",
    "AdapterDecision",
    "AdapterFinding",
    "AdapterLedger",
    "AdapterPolicy",
    "AdapterReport",
    "QuantizationDecision",
    "QuantizationFinding",
    "QuantizationLedger",
    "QuantizationPolicy",
    "QuantizationReport",
    "adapter_contract",
    "adapter_scaling",
    "check_adapter",
    "evaluate_adapter",
    "seeded_adapter_cases",
    "PagedKvDecision",
    "PagedKvFinding",
    "PagedKvLedger",
    "PagedKvPolicy",
    "PagedKvReport",
    "blocks_for_tokens",
    "check_paged_kv",
    "evaluate_paged_kv",
    "internal_fragmentation",
    "paged_kv_contract",
    "seeded_paged_kv_cases",
    "SamplingDecision",
    "SamplingFinding",
    "SamplingLedger",
    "SamplingPolicy",
    "SamplingReport",
    "adjusted_logits",
    "check_sampling",
    "entropy",
    "evaluate_sampling",
    "inverse_cdf_choice",
    "kept_tokens",
    "renormalised",
    "sampling_contract",
    "seeded_sampling_cases",
    "softmax_probabilities",
    "GradClipDecision",
    "GradClipFinding",
    "GradClipLedger",
    "GradClipPolicy",
    "GradClipReport",
    "check_gradclip",
    "clip_coefficient",
    "evaluate_gradclip",
    "gradclip_contract",
    "post_clip_norm",
    "scaled_group_norms",
    "seeded_gradclip_cases",
    "total_norm",
    "RopeDecision",
    "RopeFinding",
    "RopeLedger",
    "RopePolicy",
    "RopeReport",
    "apply_rope",
    "check_rope",
    "effective_position",
    "evaluate_rope",
    "relative_angles",
    "rope_angles",
    "rope_contract",
    "rope_cos_sin",
    "rope_frequencies",
    "seeded_rope_cases",
    "SearchDecision",
    "SearchFinding",
    "SearchLedger",
    "SearchPolicy",
    "SearchReport",
    "check_search_tree",
    "evaluate_search_tree",
    "puct_score",
    "search_tree_contract",
    "seeded_search_tree_cases",
    "ucb_score",
    "check_quantization",
    "evaluate_quantization",
    "seeded_quantization_cases",
    "quantization_contract",
    "check_speculative",
    "evaluate_speculative",
    "seeded_speculative_cases",
    "speculative_contract",
    "check_training_checkpoint",
    "evaluate_training_checkpoint",
    "seeded_training_checkpoint_cases",
    "training_checkpoint_contract",
    "check_leases",
    "check_provenance",
    "check_reservations",
    "check_resume",
    "check_resume_equivalence",
    "check_trajectory",
    "termination_contract",
    "seeded_termination_cases",
    "issue_certificate",
    "evaluate_termination",
    "check_termination",
    "compile_minimized",
    "compile_suite",
    "compile_trace",
    "contract_coverage",
    "detect_stalls",
    "delegation_contract",
    "diff_trajectories",
    "effect_fingerprint",
    "effect_ledger",
    "evaluate_composition",
    "evaluate_delegation",
    "evaluate_deadlines",
    "evaluate_fork_join",
    "evaluate_fuzzer",
    "evaluate_idempotency",
    "evaluate_leases",
    "evaluate_minimizer",
    "evaluate_provenance",
    "evaluate_reservations",
    "evaluate_resume",
    "evaluate_stall_detector",
    "exactly_once",
    "exactly_one",
    "final_state_has",
    "fork_join_contract",
    "fuzz_contracts",
    "fuzz_trajectory",
    "idempotent_effects",
    "implies",
    "join_branches",
    "invariant",
    "issue_lease",
    "lease_contract",
    "load_suite",
    "matches",
    "mutate_records",
    "mutate_state",
    "minimize_counterexample",
    "max_steps",
    "monotonic",
    "never_tool_after",
    "none_of",
    "no_state_cycle",
    "no_untrusted_flow",
    "no_tool_cycle",
    "no_repeated_tool",
    "non_negative",
    "only_changes",
    "post",
    "pre",
    "replay_safety",
    "reservation_contract",
    "requires_keys",
    "responds_within",
    "resume_contract",
    "run_eval_case",
    "run_loop",
    "run_suite",
    "save_suite",
    "state_fingerprint",
    "state_within",
    "seeded_composition_cases",
    "seeded_deadline_cases",
    "seeded_delegation_cases",
    "seeded_fork_join_cases",
    "seeded_fuzz_cases",
    "seeded_idempotency_cases",
    "seeded_lease_cases",
    "seeded_provenance_cases",
    "seeded_reservation_cases",
    "seeded_resume_cases",
    "seeded_stall_cases",
    "suite_coverage",
    "tool_at_most",
    "tool_before",
    "tool_by_tokens",
    "tool_within",
    "verify_checkpoint_chain",
    "total_tokens_at_most",
    "unchanged",
    "value_in",
    "value_in_range",
]
