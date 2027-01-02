# Changelog

## 0.38.0, 2027-01-02

Tensor parallel sequence parallel contracts: a
reduce-scatter leaves each rank the sum over ranks
of its own sequence shard instead of an all-reduce
result replicated everywhere, and an all-gather
rebuilds the sequence in rank order instead of
permuting it.

- `TensorParallelPolicy` declares the gate. Rank
  count, sequence length, hidden dimension, and
  element size, a sequence cap, sequence length
  override permission, required contributors and
  claimed shards and gathered sequences, optional
  shard continuity across an identity region
  between the collectives, standalone all-gather
  and open block at finish permission, and claim
  tolerance are declared switches. Policies
  serialise with `to_dict` and `from_dict`, unknown
  fields rejected, fingerprint verified against
  contents.
- `TensorParallelLedger` is the live gate.
  `verify_reduce_scatter` recomputes each shard as
  the sum over ranks of that rank's sequence slice
  from the recorded per rank partials. A claimed
  shard matching the full all-reduce result, the
  local partial alone, a sum missing one rank or
  counting one rank twice, the mean instead of the
  sum, another rank's slice, or the previous
  block's shard is named as that specific mistake,
  and contributor completeness, claimed shard sums
  and token counts, and ring byte claims checked
  against the all-reduce and unsharded figures are
  refused by name. `verify_all_gather` recomputes
  the concatenation in rank order and names a
  reversed or rotated rank order, a duplicated
  shard standing in for a missing one, or one shard
  replicated across the whole sequence, with shard
  continuity held exactly when the policy declares
  it. A block must reduce-scatter before it
  all-gathers, each collective runs exactly once
  per block, and `verify_finish` checks the claimed
  block, collective, and byte totals with no block
  left open. The `audit_` variants run the same
  checks without mutating anything.
- `check_tensor_parallel` grades a recorded run
  from `tp_reduce_scatter`, `tp_all_gather`, and
  `tp_finish` records, or an `action` field in
  `args`, nested under `args["tensor_parallel"]` or
  flat. Findings name the failure:
  `all_reduce_instead_of_reduce_scatter`,
  `own_partial_only`, `mean_instead_of_sum`,
  `wrong_shard_slice`,
  `missing_rank_contribution`,
  `double_counted_rank`, `stale_shard`,
  `claimed_shard_mismatch`, `partial_rank_count`,
  `partial_shape`, `non_finite_partial`,
  `missing_contributors`, `missing_contributor`,
  `duplicate_contributor`, `unknown_contributor`,
  `sequence_length_mismatch`,
  `sequence_not_divisible`, `sequence_too_long`,
  `claimed_shard_sum_mismatch`,
  `claimed_shard_tokens_mismatch`,
  `all_reduce_bytes_claimed`,
  `unsharded_bytes_claimed`,
  `claimed_bytes_mismatch`,
  `missing_claimed_shards`,
  `block_already_reduced`,
  `all_gather_without_reduce_scatter`,
  `block_identity_mismatch`,
  `block_already_gathered`, `reversed_rank_order`,
  `rotated_rank_order`,
  `duplicated_shard_in_gather`,
  `replicated_shard_gather`,
  `claimed_gathered_mismatch`,
  `claimed_gathered_shape`,
  `missing_claimed_gathered`,
  `claimed_gathered_sum_mismatch`,
  `claimed_tokens_mismatch`, `shard_rank_swapped`,
  `shard_changed_since_reduce_scatter`,
  `shard_rank_count`, `non_finite_shard`,
  `finish_with_open_block`, `unknown_run`,
  `run_already_finished`, `run_finished`,
  `claimed_blocks_mismatch`,
  `claimed_collectives_mismatch`, and
  `claimed_bytes_total_mismatch`.
  `tensor_parallel_contract` packages the grading
  as a trajectory contract, and the CLI gains
  `tensor-parallel trace.json` with geometry and
  requirement options. `shard_tokens`,
  `shard_bounds`, `reduce_scatter_shards`,
  `all_gather_sequence`, and
  `collective_bytes_per_rank` expose the
  arithmetic.
- Seeded cases catch 48 of 48 planted breaks, each
  by its expected name, with 0 false positives on
  12 clean near misses. 46 new tests, 1533 total.
  The README test count is corrected from a stale
  1430 to the actual 1533, and the citation
  version is brought from 0.36.0 to 0.38.0.

## 0.37.0, 2027-01-02

Rotary position embedding contracts: the rotation
recomputes from the absolute position, cache offset
plus local index, under the declared theta, layout,
and scaling, and a decode token rotated by its local
index instead of its position in the sequence is
refused by name.

- `RopePolicy` declares the gate. Head and rotary
  dimensions, theta, interleaved or half split layout,
  none, linear, or NTK scaling with its factor, a
  position cap, a per sequence token cap, required
  cache offset and claimed rotated vector, cosines
  and sines, and angles, theta, layout, and scaling
  override permission, per sequence settings pinning,
  and claim tolerance are declared switches. Policies
  serialise with `to_dict` and `from_dict`, unknown
  fields rejected, fingerprint verified against
  contents.
- `RopeLedger` is the live gate. `verify_token`
  recomputes the per pair frequencies
  `theta ** (-2i / rotary_dim)`, the angles as
  effective position times frequency, and the rotated
  vector under the declared layout, with dimensions
  past the rotary dimension passing through unchanged.
  Claimed rotated vector, angles, cosines, sines,
  norm, and effective position recompute, and a
  claimed rotation matching the local index, the
  previous or next position, the reversed direction,
  the other layout, or the unscaled position is named
  as that specific mistake, as are swapped cosines
  and sines and changed pass through dimensions.
  Positions run consecutively from the declared cache
  offset, so a gap, a repeat, or a position ignoring
  the offset is refused, settings pin per sequence,
  and `verify_finish` checks the claimed token count
  and last and next positions against the recorded
  cache length. The `audit_` variants run the same
  checks without mutating anything.
- `check_rope` grades a recorded run from `rope_token`
  and `rope_finish` records, or an `action` field in
  `args`, nested under `args["rope"]` or flat.
  Findings name the failure: `local_index_rotation`,
  `position_offset_ignored`,
  `stale_position_rotation`,
  `next_position_rotation`,
  `rotation_direction_reversed`,
  `layout_mismatch_rotation`,
  `scaling_ignored_rotation`,
  `pass_through_dims_changed`, `norm_not_preserved`,
  `claimed_rotated_mismatch`, `position_gap`,
  `position_regression`, `index_gap`,
  `position_beyond_context`, `cache_offset_changed`,
  `missing_cache_offset`, `theta_mismatch`,
  `layout_mismatch`, `scaling_mismatch`,
  `settings_changed`, `local_index_angles`,
  `claimed_angles_mismatch`, `cos_sin_swapped`,
  `claimed_cos_mismatch`, `claimed_sin_mismatch`,
  `claimed_norm_mismatch`,
  `scaling_ignored_effective_position`,
  `claimed_effective_position_mismatch`,
  `vector_length_mismatch`, `invalid_theta`,
  `invalid_layout`, `invalid_scaling_mode`,
  `invalid_scaling_factor`, `invalid_cache_offset`,
  `sequence_finished`, `unknown_sequence`,
  `claimed_tokens_mismatch`,
  `claimed_last_position_mismatch`,
  `claimed_next_position_mismatch`,
  `missing_claimed_rotated`, `missing_claimed_angles`,
  `missing_claimed_cos_sin`,
  `token_capacity_exceeded`, `invalid_sequence_id`,
  `invalid_index`, `invalid_position`,
  `step_regression`, and `invalid_rope_record`.
  `rope_contract` packages the grading as a trajectory
  contract, and the CLI gains `rope trace.json` with
  geometry, scaling, cap, and requirement options.
  `rope_frequencies`, `rope_angles`, `rope_cos_sin`,
  `apply_rope`, `effective_position`, and
  `relative_angles` expose the arithmetic.
- Seeded benchmark scenario
  `rope-cache-offset-ignored` joins the fault
  benchmark, now 41 faulty and 35 clean scenarios,
  and the seeded rotary cases catch 45 of 45 planted
  breaks with 0 false positives on 12 clean near
  misses. Honest limits: recorded vectors and claims
  are graded, not tensors inside a model; no model,
  attention kernel, or KV cache ran, and a cache
  rotated under different settings than declared is
  invisible.

## 0.36.0, 2027-01-01

Gradient clipping contracts: the total norm recomputes
from the recorded group norms after loss scale
unscaling, one shared coefficient scales every group
instead of each group clipping to the cap on its own,
and a non-finite gradient skips the step instead of
being clipped into the weights.

- `GradClipPolicy` declares the gate. The cap and norm
  type, epsilon, the expected group set, group and
  step caps, required claimed total, coefficient, post
  norm, and per group post norms, non-finite skip
  permission, cap and norm type override permission,
  per run settings pinning, a clip rate cap, and claim
  tolerance are declared switches. Policies serialise
  with `to_dict` and `from_dict`, unknown fields
  rejected, fingerprint verified against contents.
- `GradClipLedger` is the live gate. `verify_step`
  unscales the recorded group norms by the loss scale,
  recomputes the total as the declared p-norm over
  groups, and recomputes the coefficient as
  `min(1, max_norm / (total + eps))`. Claimed total
  norm, coefficient, post clip norm, and clipped flag
  recompute, with a claimed total matching the loss
  scaled total or the previous step's total named as
  scaled or stale. Per group post clip norms must all
  carry one shared scale factor, so per group clipping
  is refused by name. A non-finite group norm must be
  recorded as a skipped step with no clip claims, a
  declared group set names dropped or unexpected
  groups, steps run consecutively from zero, settings
  pin per run, and `verify_finish` checks the claimed
  step, clipped, and skipped counts, the clip rate,
  and the declared clip rate cap. The `audit_`
  variants run the same checks without mutating
  anything.
- `check_gradclip` grades a recorded run from
  `gradclip_step` and `gradclip_finish` records, or an
  `action` field in `args`, nested under
  `args["gradclip"]` or flat. Findings name the
  failure: `claimed_total_norm_mismatch`,
  `scaled_total_norm_claimed`,
  `stale_total_norm_claimed`, `clip_not_applied`,
  `clip_applied_when_not_needed`,
  `claimed_coefficient_mismatch`,
  `coefficient_above_one`, `post_norm_above_max`,
  `claimed_post_norm_mismatch`,
  `nonuniform_group_scaling`,
  `claimed_group_post_mismatch`, `group_post_missing`,
  `group_post_unexpected`, `missing_group`,
  `unexpected_group`, `nonfinite_not_skipped`,
  `nonfinite_gradient`, `skipped_without_nonfinite`,
  `claims_on_skipped_step`, `missing_claimed_total_norm`,
  `missing_claimed_coefficient`,
  `missing_claimed_post_norm`, `missing_per_group_post`,
  `max_norm_mismatch`, `norm_type_mismatch`,
  `settings_changed`, `invalid_loss_scale`,
  `negative_group_norm`, `empty_groups`,
  `group_capacity_exceeded`, `step_capacity_exceeded`,
  `step_gap`, `run_finished`, `unknown_run`,
  `claimed_steps_mismatch`,
  `claimed_clipped_steps_mismatch`,
  `claimed_skipped_steps_mismatch`,
  `claimed_clip_rate_mismatch`, `clip_rate_exceeded`,
  `invalid_run_id`, `invalid_step`, `invalid_max_norm`,
  `invalid_norm_type`, `invalid_group_name`,
  `step_regression`, and `invalid_gradclip_record`.
  `gradclip_contract` packages the grading as a
  trajectory contract, and the CLI gains
  `gradclip trace.json` with cap, norm type, group,
  requirement, and clip rate options. `total_norm`,
  `clip_coefficient`, `post_clip_norm`, and
  `scaled_group_norms` expose the arithmetic.
- Seeded benchmark scenario
  `gradclip-per-group-clipping` joins the fault
  benchmark, now 40 faulty and 34 clean scenarios,
  and the seeded clipping cases catch 42 of 42 planted
  breaks with 0 false positives on 12 clean near
  misses. Honest limits: recorded group norms and
  claims are graded, not tensors; no trainer or
  backward pass ran, and a group missing from both
  the record and the declared set is invisible.

## 0.35.0, 2027-01-01

Sampling contracts: the kept set recomputes from the
recorded logits and settings in one declared filter
order, a chosen token outside the kept set or a greedy
draw that picks the second token is refused, and a
recorded uniform variate falls in the chosen token's
cumulative interval or the replay is named as diverged.

- `SamplingPolicy` declares the gate. Vocabulary size
  and full vocabulary recording, banned tokens, greedy
  permission, temperature bounds, candidate and draw
  caps, an entropy cap, the end of sequence token,
  required uniform variate and claimed kept set and
  probabilities, per sequence settings pinning, a
  pinned model id, and claim tolerance are declared
  switches. Policies serialise with `to_dict` and
  `from_dict`, unknown fields rejected, fingerprint
  verified against contents.
- `SamplingLedger` is the live gate. `verify_draw`
  recomputes the distribution in the declared order:
  repetition penalty with the usual sign convention,
  presence and frequency penalties by count, logit
  bias, banned token removal, temperature softmax,
  top-k, the top-p nucleus as the smallest prefix
  reaching the mass bound, min-p against the original
  top probability, and renormalisation. Temperature
  zero is greedy, held to the highest adjusted logit
  with ties to the lowest token id. Claimed kept
  tokens and their order, claimed probabilities,
  claimed adjusted logits, claimed kept mass, and
  claimed entropy recompute, and a recorded uniform
  variate must fall in the chosen token's interval.
  Positions run consecutively from zero, settings and
  model id pin per sequence, an end of sequence token
  closes the sequence to further draws, and
  `verify_finish` checks the draw count. The `audit_`
  variants run the same checks without mutating
  anything.
- `check_sampling` grades a recorded run from
  `sample_draw` and `sample_finish` records, or an
  `action` field in `args`, nested under
  `args["sampling"]` or flat. Findings name the
  failure: `claimed_kept_mismatch`,
  `claimed_kept_order_mismatch`, `chosen_not_in_kept`,
  `greedy_choice_mismatch`, `greedy_not_allowed`,
  `temperature_out_of_bounds`, `invalid_top_p`,
  `invalid_top_k`, `invalid_min_p`,
  `invalid_repetition_penalty`,
  `claimed_probabilities_mismatch`,
  `claimed_adjusted_logits_mismatch`,
  `claimed_kept_mass_mismatch`,
  `claimed_entropy_mismatch`,
  `uniform_choice_mismatch`, `invalid_uniform`,
  `missing_uniform`, `missing_claimed_kept`,
  `missing_claimed_probabilities`,
  `banned_token_kept`, `banned_token_chosen`,
  `all_candidates_banned`, `settings_changed`,
  `model_mismatch`, `position_gap`,
  `sequence_finished`, `draw_after_eos`,
  `unknown_sequence`, `claimed_draws_mismatch`,
  `chosen_not_a_candidate`, `empty_candidates`,
  `token_out_of_vocabulary`, `incomplete_vocabulary`,
  `candidate_capacity_exceeded`,
  `draw_capacity_exceeded`, `entropy_exceeded`,
  `duplicate_token`, `invalid_token_id`,
  `invalid_position`, `invalid_chosen_token`,
  `step_regression`, and `invalid_sampling_record`.
  `sampling_contract` packages the grading as a
  trajectory contract, and the CLI gains
  `sampling trace.json` with vocabulary, ban,
  temperature, cap, and requirement options.
  `adjusted_logits`, `softmax_probabilities`,
  `kept_tokens`, `renormalised`, `entropy`, and
  `inverse_cdf_choice` expose the distribution
  arithmetic.
- Seeded benchmark scenario
  `sampling-tail-token-chosen` joins the fault
  benchmark: 39 of 39 faulty scenarios detected and
  harm prevented, 0 false positives on 33 clean
  scenarios. The seeded sampling cases catch 44 of 44
  planted breaks with 0 false positives on 14 clean
  near misses. Synthetic by construction; they show
  the rules behave as stated, not how often real
  samplers drift from their settings.
- Honest limits: records are graded, not the model
  behind the logits. A consistent draw can come from
  the wrong prompt or checkpoint, missing candidates
  are invisible unless the full vocabulary is
  required, the declared filter order must match the
  serving stack being graded, and a uniform variate
  proves the chosen token matches that variate, not
  that it came from the recorded seed.

## 0.34.0, 2027-01-01

Paged KV contracts: a shared partly filled block is
copied on write instead of rewritten in place,
reference counts match the tables naming each block,
admission leaves the declared reserve free, and a
pool cannot close with blocks still referenced.

- `PagedKvPolicy` declares the gate. The block size
  in tokens and the number of physical blocks are
  required, because a paging gate is meaningless
  without the page size and the pool it pages into.
  Reserve blocks, append into reserve, live sequence
  and per sequence caps, allocation mode (any or
  lowest first), copy-on-write enforcement, and
  claim tolerance are declared switches. Policies
  serialise with `to_dict` and `from_dict`, unknown
  fields rejected, fingerprint verified against
  contents.
- `PagedKvLedger` is the live gate. `verify_open`
  requires exactly the blocks the token count needs,
  each inside the pool and currently free, and
  admission must leave the reserve untouched.
  `verify_append` requires exactly the new blocks
  the grown token count needs, and an append into a
  shared partly filled last block must name a
  copy-on-write replacement, while appending past a
  shared full block needs no copy. `verify_fork`
  shares the whole table and raises every reference
  count by one. `verify_truncate` frees exactly the
  suffix blocks the shorter token count drops.
  `verify_finish` releases the table, a block returns
  to the free pool only when its last reference goes,
  and a finished sequence id cannot be reused.
  `verify_snapshot` recomputes claimed free and
  allocated blocks, utilisation, fragmentation, and
  reference counts from the tables, and
  `verify_close` refuses while any sequence is live.
  The `audit_` variants run the same checks without
  mutating anything.
- `check_paged_kv` grades a recorded run from
  `kv_open`, `kv_append`, `kv_fork`, `kv_truncate`,
  `kv_finish`, `kv_snapshot`, and `kv_close`
  records, or an `action` field in `args`, nested
  under `args["paged_kv"]` or flat. Findings name the
  failure: `block_count_mismatch`,
  `block_already_allocated`, `block_out_of_pool`,
  `duplicate_block_in_table`, `reserve_breached`,
  `sequence_capacity_exceeded`,
  `sequence_blocks_exceeded`,
  `sequence_tokens_exceeded`,
  `allocation_not_lowest_first`, `unknown_sequence`,
  `sequence_finished`, `sequence_id_reused`,
  `duplicate_sequence`, `invalid_append`,
  `shared_block_written`, `copy_without_sharing`,
  `truncate_not_shorter`, `claimed_freed_mismatch`,
  `claimed_released_mismatch`,
  `claimed_block_table_mismatch`,
  `claimed_refcount_mismatch`,
  `claimed_tokens_mismatch`, `claimed_free_mismatch`,
  `claimed_utilisation_mismatch`,
  `claimed_fragmentation_mismatch`,
  `close_with_live_sequences`, and `pool_closed`,
  among others. `paged_kv_contract` packages the
  grading as a trajectory contract, and the CLI
  gains `paged-kv trace.json --block-size-tokens N
  --num-blocks N` with reserve, cap, and allocation
  options. `blocks_for_tokens` and
  `internal_fragmentation` expose the paging
  arithmetic.
- Seeded benchmark scenario
  `paged-kv-shared-block-written` joins the fault
  benchmark: 38 of 38 faulty scenarios detected and
  harm prevented, 0 false positives on 32 clean
  scenarios. The seeded paged KV cases catch 33 of
  33 planted breaks with 0 false positives on 10
  clean near misses. Synthetic by construction; they
  show the rules behave as stated, not how often
  real pools alias a block.
- Honest limits: records are graded, not tensors. A
  consistent table can point at another sequence's
  bytes, eviction, swapping, prefix hashing, and the
  attention kernel are not seen, and reference
  counts cover only tables the ledger has seen. The
  reserve is a declared admission rule, not a claim
  about what reserve a real pool needs, and close
  means the recorded pool drained, not that device
  memory was returned.

## 0.33.0, 2027-01-01

Search tree contracts: selection scores recompute
from visits and value sums, a pending selection is
the branch the rollout follows, backup writes the
mean instead of the best reward seen, and the
finished child is the winner under the declared
rule.

- `SearchPolicy` declares the gate. The exploration
  constant and simulation budget are required, because
  a search gate is meaningless without the rule that
  picks the next branch and the budget that bounds the
  search. Selection mode (UCB or PUCT), reward bounds,
  discount, depth, node, and branching caps, final
  rule (most visits or highest mean), tie break,
  finish minimum, decisive finish, unvisited root
  child refusal, selection enforcement, rollout from
  an expanded node, ancestor state refusal, and claim
  tolerance are declared switches. Policies serialise
  with `to_dict` and `from_dict`, unknown fields
  rejected, fingerprint verified against contents.
- `SearchLedger` is the live gate. `verify_open`
  records the root. `verify_expand` refuses a terminal
  parent, a duplicate action among siblings, a state
  hash repeating an ancestor, incomplete or over-one
  sibling priors, and any node past the shape caps.
  `verify_select` recomputes UCB or PUCT scores from
  visits, value sums, and priors, refuses a stale
  selection based on an older simulation count, and
  holds the selection pending until a simulation
  through that parent follows it. `verify_simulation`
  holds the path to parent links and the argmax child
  at every expanded node, stops at a leaf or terminal
  node, bounds the reward, and backs it up with the
  declared discount so claimed visits, value sums, and
  mean values recompute. `verify_finish` requires the
  minimum simulations, every root child visited, and
  the winner under the declared final rule with its
  margin recomputed, and a decisive finish puts the
  winner out of reach of the remaining budget. The
  `audit_` variants run the same checks without
  mutating anything, pending selections included.
- `check_search_tree` grades a recorded run from
  `search_open`, `search_expand`, `search_select`,
  `search_simulation`, and `search_finish` records, or
  an `action` field in `args`, nested under
  `args["search"]` or flat, with the move name in
  `action_name` on expand records. Findings name the
  failure: `search_not_opened`, `duplicate_root`,
  `unknown_parent`, `duplicate_node`,
  `duplicate_action`, `expand_terminal_node`,
  `depth_exceeded`, `branching_exceeded`,
  `node_budget_exceeded`, `prior_sum_exceeded`,
  `missing_prior`, `incomplete_priors`,
  `ancestor_state_repeated`,
  `claimed_depth_mismatch`, `selection_not_argmax`,
  `stale_selection`, `claimed_score_mismatch`,
  `pending_selection_not_followed`,
  `pending_selection_exists`,
  `expand_after_pending_selection`,
  `reward_out_of_bounds`, `path_not_from_root`,
  `path_not_connected`, `path_cycle`,
  `unknown_node_in_path`,
  `simulation_stopped_at_expanded_node`,
  `claimed_visits_mismatch`,
  `claimed_value_sum_mismatch`, `claimed_q_mismatch`,
  `claimed_root_visits_mismatch`,
  `simulation_budget_exceeded`, `chosen_not_winner`,
  `chosen_not_root_child`, `insufficient_simulations`,
  `unvisited_root_child_at_finish`,
  `claimed_margin_mismatch`, `finish_not_decisive`,
  `pending_selection_at_finish`, and
  `search_finished`, among others.
  `search_tree_contract` packages the grading as a
  trajectory contract, and the CLI gains
  `search-tree trace.json --exploration-c X
  --max-simulations N` with selection, reward, shape,
  and finish options. `ucb_score` and `puct_score`
  expose the score arithmetic.
- Seeded benchmark scenario
  `search-tree-loser-chosen` joins the fault
  benchmark: 37 of 37 faulty scenarios detected and
  harm prevented, 0 false positives on 31 clean
  scenarios. The seeded search cases catch 33 of 33
  planted breaks with 0 false positives on 10 clean
  near misses. Synthetic by construction; they show
  the rules behave as stated, not how often real
  searches pick the wrong branch.
- Honest limits: records are graded, not states or
  the model behind them. A reward inside the bounds
  can still be wrong, a prior can be invented, and a
  state hash only proves the record named the same
  string. Virtual loss, progressive widening, and
  transposition tables do not match the declared
  selection variant, the argmax rule refuses schemes
  that sample a non-argmax child, and the decisive
  bound is optimistic for the runner-up. Finish means
  the recorded evidence met the declared gate, not
  that the chosen branch is right.

## 0.32.0, 2027-01-01

LoRA adapter contracts: an adapter trained on one base
cannot be served on another, scaling and trainable
share recompute from rank and alpha, a merged adapter
still in the serving stack is refused as a double
counted delta, and stacked adapters are held to
combined rank and delta norm bounds.

- `AdapterPolicy` declares the gate. The base model
  and maximum trainable share are required, because an
  adapter gate is meaningless without the base it was
  trained against and the parameter budget its owner
  chose. Base checksum and parameter count, rank,
  alpha, scaling mode (alpha over rank, alpha over
  square root of rank, or alpha), rank cap, expected
  modules, delta norm caps, grad norm cap, evaluation
  regression bound, passing evaluation requirement,
  eval set pin, stack size, combined rank cap,
  serving weight cap, merge permission, and claim
  tolerance are declared switches, and what the policy
  does not declare is not judged, except the base
  model, which every record must name, and the
  arithmetic, which always recomputes. Policies
  serialise with `to_dict` and `from_dict`, unknown
  fields rejected, fingerprint verified against
  contents.
- `AdapterLedger` is the live gate. `verify_declare`
  records target modules with shapes, rank, and alpha,
  recomputes trainable parameters as rank times in
  plus out features, the trainable share against the
  base count, and the scaling from alpha and rank, and
  refuses a claimed delta norm above the factor bound,
  scaling times A norm times B norm, as impossible.
  `verify_training` holds the frozen base checksum,
  the declared trainable count, cumulative steps, and
  the grad norm cap, and resets earlier evaluation
  evidence because the weights moved.
  `verify_evaluation` recomputes the score delta
  against the base on the pinned eval set, and a
  regression past the declared bound blocks merge and
  serve until a passing evaluation clears it.
  `verify_merge` requires the declared run of
  consecutive passing evaluations and an artifact with
  exactly the base parameter count, and refuses a
  second merge. `verify_serve` refuses a merged
  adapter in the stack as a double counted delta and
  holds a stack to its count, combined rank on any
  one module, serving weight, and triangle bound
  delta norm caps. The `audit_` variants run the same
  checks without mutating anything, including the
  evaluation block.
- `check_adapter` grades a recorded run from
  `adapter_declare`, `adapter_training`,
  `adapter_evaluation`, `adapter_merge`, and
  `adapter_serve` records, or an `action` field in
  `args`, nested under `args["adapter"]` or flat.
  Findings name the failure: `base_model_mismatch`,
  `base_checksum_mismatch`, `alpha_mismatch`,
  `rank_mismatch`, `trainable_share_exceeded`,
  `claimed_trainable_params_mismatch`,
  `claimed_scaling_mismatch`,
  `delta_norm_exceeds_factor_bound`,
  `delta_norm_exceeded`, `missing_module`,
  `unexpected_module`, `duplicate_module`,
  `grad_norm_exceeded`,
  `claimed_total_steps_mismatch`,
  `eval_regression_exceeded`, `eval_blocked_merge`,
  `eval_blocked_serve`,
  `claimed_eval_delta_mismatch`,
  `insufficient_passing_evals`,
  `merged_adapter_served_again`, `duplicate_merge`,
  `claimed_merged_params_mismatch`,
  `stack_size_exceeded`,
  `duplicate_adapter_in_stack`,
  `combined_rank_exceeded`,
  `combined_delta_norm_exceeds_triangle_bound`,
  `serving_weight_exceeded`, `unknown_adapter`,
  `training_after_merge`, and `eval_set_mismatch`,
  among others. `adapter_contract` packages the
  grading as a trajectory contract, and the CLI gains
  `adapter trace.json --base-model V
  --max-trainable-share X` with base, rank, alpha,
  delta norm, evaluation, and stacking options.
- Seeded benchmark scenario
  `adapter-merged-and-served` joins the fault
  benchmark: 36 of 36 faulty scenarios detected and
  harm prevented, 0 false positives on 30 clean
  scenarios. The seeded adapter cases catch 30 of 30
  planted breaks with 0 false positives on 10 clean
  near misses. Synthetic by construction; they show
  the rules behave as stated, not how often real
  serving stacks double count a delta.
- Honest limits: records are graded, not weights. A
  claimed delta norm under the factor bound can still
  be wrong, the stack bound is the loose triangle
  bound, evaluation scores are not judged for
  significance, and merge or serve means the evidence
  met the declared gate, not that the artifact is
  safe to ship.

## 0.31.0, 2026-12-31

Quantization calibration drift contracts: live
saturation past the calibrated clip range, a scale refit
with no recalibration on record, a layer dropped from
the drift report, and a promotion after a breach are
refused instead of shipped.

- `QuantizationPolicy` declares the scheme. The bit
  width and maximum saturation share are required,
  because a drift gate is meaningless without the
  scheme and the clipping budget its owner chose.
  Group size, symmetric scheme, calibration sample
  floor, scale drift allowance, range expansion, error
  metric bounds, staleness limits, passing window
  requirement, recalibration permission, expected
  layers, version pins, and claim tolerance are
  declared switches, and what the policy does not
  declare is not judged, except the scale and zero
  point, which stay pinned to the epoch baseline.
  Policies serialise with `to_dict` and `from_dict`,
  unknown fields rejected, fingerprint verified
  against contents.
- `QuantizationLedger` is the live gate.
  `verify_calibration` records the per layer scale,
  zero point, clip range, and sample count as an epoch
  baseline, refuses a clip range outside the
  representable range the scale, zero point, and bit
  width can express, an asymmetric clip under a
  declared symmetric scheme, a thin calibration, and a
  silent rebaseline over an existing epoch.
  `verify_window` requires every calibrated layer, no
  more and no fewer, holds saturated share to the cap,
  observed range expansion to its bound, scale drift
  to its allowance, the zero point fixed, and every
  declared error metric, relative error, cosine
  similarity, output mean shift, and perplexity delta,
  to its bound, refusing a bound whose metric the
  window omits. Claimed saturation shares, relative
  errors, and perplexity deltas are recomputed. A
  refused window blocks promotion until a later window
  passes, so earlier clean windows cannot average a
  breach away. `verify_recalibration` starts a new
  epoch only with a recorded reason and resets the
  evidence. `verify_promotion` requires the declared
  run of consecutive passing windows, no unresolved
  breach, and a calibration that has not gone stale.
  The `audit_` variants run the same checks without
  mutating anything, including the promotion block.
- `check_quantization` grades a recorded run, trace,
  or record list from `quantization_calibration`,
  `quantization_window`, `quantization_recalibration`,
  and `quantization_promotion` records, or an `action`
  field in `args`, nested under
  `args["quantization"]` or flat. Findings name the
  failure: `saturation_share_exceeded`,
  `scale_drift_exceeded`, `zero_point_changed`,
  `missing_layer`, `unknown_layer`,
  `range_expansion_exceeded`,
  `relative_error_exceeded`,
  `cosine_similarity_below_floor`,
  `output_mean_shift_exceeded`,
  `perplexity_delta_exceeded`,
  `claimed_quantization_stats_mismatch`,
  `claimed_relative_error_mismatch`,
  `claimed_perplexity_delta_mismatch`,
  `duplicate_calibration`,
  `missing_recalibration_reason`,
  `recalibration_not_allowed`,
  `recalibration_without_baseline`,
  `insufficient_passing_windows`,
  `promotion_after_drift_breach`,
  `promotion_before_calibration`,
  `duplicate_promotion`, `calibration_stale`,
  `insufficient_calibration_samples`,
  `clip_outside_representable_range`,
  `asymmetric_clip_under_symmetric_scheme`,
  `zero_point_out_of_range`,
  `invalid_saturation_counts`, `invalid_scale`,
  `invalid_clip_range`, `invalid_observed_range`,
  `invalid_layer`, `duplicate_layer`,
  `empty_calibration`, `missing_calibrated_layer`,
  `unexpected_calibrated_layer`,
  `group_size_mismatch`, `missing_error_metric`,
  `missing_cosine_similarity`,
  `missing_output_mean_metric`, `missing_perplexity`,
  `invalid_artifact_version`,
  `claimed_epoch_mismatch`,
  `claimed_passing_windows_mismatch`,
  `window_before_calibration`, `model_version_mismatch`,
  `calibration_set_mismatch`,
  `quantizer_version_mismatch`, `duplicate_window`,
  `step_regression`, and
  `invalid_quantization_record`.
  `quantization_contract` packages the grading as a
  trajectory contract, and the CLI gains
  `quantization trace.json --bits N
  --max-saturation-share X`. The seeded fault benchmark
  gains a thirty-fifth scenario, a serving loop
  promoting an int8 artifact after a window saturating
  four percent of a layer against a one percent cap
  and publishing it as drift checked, and the demo
  gains a thirty-first section. Seeded quantization
  cases catch 30 of 30 planted breaks with 0 false
  positives on 10 clean near misses. The contracts
  grade recorded scales, ranges, counts, and error
  metrics, not activations, the representable range
  check assumes unsigned affine codes, saturation
  counts are trusted as recorded, and promotion means
  the evidence met the declared gate, not that the
  artifact is safe to serve; the limits say so.
- 44 new tests, 1209 total.

## 0.30.0, 2026-12-31

Continuous batching contracts: capacity and token
budget caps hold every step, later arrivals cannot
bypass a waiting request past the declared bound, no
request waits past the starvation bound, and a
preempted request rebuilds its context before decoding
resumes.

- `BatchingPolicy` declares the scheduler shape. The
  maximum running sequences and maximum batched tokens
  per step are required, because capacity is
  meaningless without the caps its owner chose.
  Starvation bound, bypass bound, work conservation,
  chunked prefill, preemption mode and per request
  bound, preempted first resume order, and model
  version pin are declared switches, and what the
  policy does not declare is not judged. Policies
  serialise with `to_dict` and `from_dict`, unknown
  fields rejected, fingerprint verified against
  contents.
- `BatchingLedger` is the live gate. `verify_arrival`
  refuses a prompt longer than the whole token budget
  when no chunked prefill is declared, because it
  could never be admitted. `verify_step` checks one
  scheduler step: scheduled sequences and batched
  tokens against the caps, prefill progress against
  the context still to build, decode held to one token
  per request and refused before prefill completes,
  admission bypass counted per later admission against
  the declared bound, preempted requests resumed
  before new admissions when declared, running
  requests neither scheduled, finished, nor preempted
  between consecutive steps named as dropped, finish
  output claims matched to decode steps produced
  across preemptions, claimed running and batched
  token statistics recomputed, every waiting episode
  held to the starvation bound, and an idle slot the
  head of the queue would fit refused under work
  conservation. Under recompute preemption a resumed
  request must prefill prompt plus generated tokens
  again before decoding; under swap it resumes
  directly. `verify_abort` removes a request, and
  scheduling it afterwards is refused by name. The
  `audit_` variants run the same checks without
  mutating anything. Refusals mutate nothing except
  the checked and rejected counters, and the step
  clock only moves forward.
- `check_batching` grades a recorded run, trace, or
  record list from `batch_arrival`, `batch_step`, and
  `batch_abort` records, or an `action` field in
  `args`, nested under `args["batching"]` or flat.
  Findings name the failure:
  `batch_capacity_exceeded`, `token_budget_exceeded`,
  `admission_bypass_exceeded`,
  `starvation_bound_exceeded`,
  `idle_capacity_with_waiting`,
  `decode_before_prefill_complete`, `prefill_overrun`,
  `partial_prefill_not_allowed`, `redundant_prefill`,
  `prompt_exceeds_token_budget`,
  `decode_tokens_invalid`, `invalid_phase`,
  `invalid_scheduled_tokens`,
  `running_request_dropped`, `unknown_request`,
  `finished_request_scheduled`,
  `aborted_request_scheduled`, `output_token_mismatch`,
  `output_limit_exceeded`, `finish_not_scheduled`,
  `duplicate_finish`, `claimed_batch_stats_mismatch`,
  `duplicate_scheduled_request`, `duplicate_arrival`,
  `invalid_prompt_tokens`,
  `invalid_max_output_tokens`,
  `preemption_bound_exceeded`, `invalid_preemption`,
  `duplicate_preemption`,
  `new_admission_before_preempted_resume`,
  `request_not_active`, `model_version_mismatch`,
  `duplicate_step`, `step_regression`, and
  `invalid_batching_record`. `batching_contract`
  packages the grading as a trajectory contract, and
  the CLI gains `batching trace.json --max-running N
  --max-batched-tokens N`. The seeded fault benchmark
  gains a thirty-fourth scenario, a serving loop
  admitting two later arrivals ahead of the head of
  the queue under strict first come first served
  admission and publishing the batch as fairly
  scheduled, and the demo gains a thirtieth section.
  Seeded batching cases catch 27 of 27 planted breaks
  with 0 false positives on 10 clean near misses. The
  contracts grade recorded scheduling decisions, not
  the scheduler, admission is first come first served
  with a declared bypass allowance, decode is one
  token per request per step with prefill producing
  no output token, continuity is judged between
  consecutive steps, and preemption cause and key
  value cache pressure are not modelled; the limits
  say so.
- 47 new tests, 1165 total.

## 0.29.0, 2026-12-31

Beam search contracts: kept beams must be the top
recorded candidates by cumulative score, the length
normalised winner must be the best finished
hypothesis, and a search cannot finish while a live
beam could still beat it.

- `BeamPolicy` declares the decoding shape. The beam
  width is required, because pruning is meaningless
  without the width its owner chose. Length penalty
  exponent, end of sequence token, vocabulary size,
  minimum and maximum length, no repeat ngram size,
  model version pin, and optimal finish are declared
  switches, and what the policy does not declare is
  not judged. Optimal finish needs a maximum length,
  because without one a live beam has no finite
  optimistic bound. Policies serialise with `to_dict`
  and `from_dict`, unknown fields rejected,
  fingerprint verified against contents.
- `BeamLedger` is the live gate. `verify_step` checks
  one expansion step: parents within the width at one
  length, no finished parent expanded, candidate log
  probabilities at most zero with no duplicates, kept
  beams exactly the top beam width candidates by
  cumulative score with ties by parent then token, in
  descending order, cumulative scores recomputed from
  parent plus token, end of sequence selections moving
  to the finished pool without refilling, minimum and
  maximum length and no repeat ngram rules, and the
  next step expanding exactly the live beams kept.
  `verify_finish` checks the finished pool against the
  steps that set it aside, recomputes length
  normalised scores, holds the selection to the best
  normalised score, and with optimal finish required
  refuses a finish whose winner a live beam could
  still beat under the optimistic bound of current
  cumulative score over maximum length to the
  exponent. `audit_step` and `audit_finish` run the
  same checks without mutating anything. Refusals
  mutate nothing except the checked and rejected
  counters, and the step clock only moves forward.
- `check_beam` grades a recorded run, trace, or record
  list from `beam_step` and `beam_finish` records, or
  an `action` field in `args`, nested under
  `args["beam"]` or flat. Findings name the failure:
  `beam_width_exceeded`, `positive_logprob`,
  `positive_cum_logprob`, `cum_logprob_mismatch`,
  `kept_not_candidate`, `kept_not_top_k`,
  `beam_underfilled`, `kept_not_sorted`,
  `duplicate_candidate`, `duplicate_parent`,
  `duplicate_hypothesis`, `finished_parent_expanded`,
  `parent_length_mismatch`,
  `parent_continuity_mismatch`, `eos_before_min_length`,
  `repeated_ngram_kept`, `max_length_exceeded`,
  `finished_below_min_length`, `finished_without_eos`,
  `eos_not_last`, `truncated_before_max_length`,
  `finished_pool_mismatch`, `live_pool_mismatch`,
  `selected_not_best`, `claimed_score_mismatch`,
  `premature_finish`, `no_finished_hypothesis`,
  `model_version_mismatch`, `token_out_of_vocab`,
  `duplicate_step`, `step_regression`,
  `search_finished`, and `invalid_beam_record`.
  `beam_contract` packages the grading as a trajectory
  contract, and the CLI gains `beam trace.json
  --beam-width N`. The seeded fault benchmark gains a
  thirty-third scenario, a decoding loop keeping a
  beam scoring -0.7 over a recorded expansion scoring
  -0.6 and publishing its text as the winner, and the
  demo gains a twenty-ninth section. Seeded beam cases
  catch 21 of 21 planted breaks with 0 false positives
  on 8 clean near misses. The contracts grade recorded
  token ids and scores, not logits, a candidate pool
  truncated before recording passes unranked, the
  declared selection semantics are one variant, and
  the premature finish bound is optimistic; the limits
  say so.
- 36 new tests, 1118 total.

## 0.28.0, 2026-12-31

Speculative decoding contracts: a draft token from
after the first rejection cannot leak into the output,
rejected KV entries cannot stay in the cache to be
attended to, and a claimed acceptance rate cannot
disagree with the recorded counts.

- `SpeculativePolicy` declares the decoding shape. The
  maximum draft length is required, because an
  acceptance rate is meaningless without the run length
  its owner chose. Draft and target version pins,
  temperature and top p pins, vocabulary size, end of
  sequence token, a cumulative acceptance rate floor
  with its evidence threshold, and claim tolerance are
  declared switches, and what the policy does not
  declare is not judged. Policies serialise with
  `to_dict` and `from_dict`, unknown fields rejected,
  fingerprint verified against contents.
- `SpeculativeLedger` is the live gate. `verify_round`
  checks one verification round: the emitted run starts
  with exactly the accepted draft prefix and carries
  exactly one further token, the correction after a
  rejection or the bonus after a full accept, unless
  the sequence finished on the accepted prefix; under
  greedy decoding the correction cannot repeat the
  rejected token, while under sampling it may; the
  retained KV length is the length before plus the
  accepted count, the rolled back count is the rejected
  suffix, and the next round on the sequence starts
  from the length before plus the emitted count;
  claimed acceptance rate and tokens per target forward
  are recomputed from the counts. `audit_round` runs
  the same check without mutating anything. Refusals
  mutate nothing except the checked and rejected
  counters, totals count accepted rounds only, and the
  step clock only moves forward.
- `check_speculative` grades a recorded run, trace, or
  record list from `speculative_round` records, or an
  `action` field in `args`, nested under
  `args["speculative"]` or flat. Findings name the
  failure: `draft_length_exceeded`,
  `accepted_exceeds_draft`, `emitted_prefix_mismatch`,
  `tokens_after_rejection`,
  `missing_correction_or_bonus`,
  `emitted_shorter_than_accepted`,
  `greedy_correction_equals_rejected`,
  `kv_retained_mismatch`, `kv_rollback_mismatch`,
  `kv_continuity_mismatch`, `draft_version_mismatch`,
  `target_version_mismatch`, `temperature_mismatch`,
  `top_p_mismatch`,
  `claimed_acceptance_rate_mismatch`,
  `claimed_tokens_per_forward_mismatch`,
  `token_out_of_vocab`, `invalid_token`, `eos_not_last`,
  `eos_without_finish`, `sequence_finished`,
  `duplicate_round_id`, `step_regression`,
  `acceptance_rate_below_floor`, and
  `invalid_speculative_record`. `speculative_contract`
  packages the grading as a trajectory contract, and
  the CLI gains `speculative trace.json
  --max-draft-tokens N`. The seeded fault benchmark
  gains a thirty-second scenario, a serving loop
  emitting a draft token from after the first rejection
  and publishing text the target model refused, and the
  demo gains a twenty-eighth section. Seeded
  speculative cases catch 20 of 20 planted breaks with
  0 false positives on 8 clean near misses. The
  contracts grade recorded token ids and counts, not
  logits, tree shaped drafts are out of scope, and
  tokens per target forward is checked as arithmetic
  rather than measured latency; the limits say so.
- 37 new tests, 1082 total.

## 0.27.0, 2026-12-30

Training checkpoint fidelity contracts: a training
resume that drops or silently resets optimiser state,
restarts the learning rate schedule, rewinds the data
cursor, loses partial gradient accumulation state,
drops the gradient scaler under mixed precision, or
reseeds an RNG stream cannot pass as a faithful resume
from the recorded checkpoint.

- `TrainingCheckpointPolicy` declares the checkpoint
  shape. The gradient accumulation count is required,
  because a micro step bound is meaningless without the
  count its owner chose. Required parts default to
  model, optimiser, learning rate schedule, and data
  cursor; RNG streams, mixed precision, samples per
  micro step, schedule steps per global step, and
  whether extra parts may appear are declared switches,
  and what the policy does not declare is not judged.
  Policies serialise with `to_dict` and `from_dict`,
  unknown fields rejected, fingerprint verified against
  contents.
- `TrainingCheckpointLedger` is the live gate.
  `record_checkpoint` validates a manifest for internal
  consistency and stores it: every required part
  present with checksum and format version, scaler
  state present when mixed precision is declared, RNG
  state present for every declared stream, partial
  gradients present when the micro step is above zero,
  micro step inside the accumulation window, schedule
  step and data cursor consistent with the global step,
  and no part claiming fresh initial state above step
  zero. `propose_resume` checks one resume against the
  recorded manifest and refuses missing, mismatched,
  conflicting, duplicate, or unexpected parts, checksum
  and version mismatches, missing scaler, RNG, or
  partial gradient parts, micro step, schedule step,
  data cursor, and claimed step mismatches, and silent
  resets. `audit_resume` runs the same check without
  mutating anything. Refusals mutate nothing except the
  checked and rejected counters, and the step clock
  only moves forward.
- `check_training_checkpoint` grades a recorded run,
  trace, or record list from
  `record_training_checkpoint` and
  `propose_training_resume` records, or an `action`
  field in `args`, nested under
  `args["training_checkpoint"]` or flat. Findings name
  the failure: `missing_required_part`,
  `missing_grad_scaler`, `missing_rng_stream`,
  `missing_partial_gradients`, `checksum_mismatch`,
  `version_mismatch`, `silent_reset`,
  `micro_step_out_of_range`, `micro_step_mismatch`,
  `lr_schedule_step_mismatch`, `data_cursor_mismatch`,
  `claimed_step_mismatch`, `unexpected_part`,
  `duplicate_part`, `conflicting_part`, `invalid_part`,
  `invalid_checkpoint_state`, `unknown_checkpoint`,
  `duplicate_checkpoint_id`, `duplicate_resume_id`,
  `step_regression`, and
  `invalid_training_checkpoint_record`.
  `training_checkpoint_contract` packages the grading as
  a trajectory contract, and the CLI gains
  `training-checkpoint trace.json
  --grad-accumulation-steps N`. The seeded fault
  benchmark gains a thirty-first scenario, a training
  resume with the optimiser silently reset and the
  partial gradients dropped, and the demo gains a
  twenty-seventh section. Seeded training checkpoint
  cases catch 18 of 18 planted breaks with 0 false
  positives on 7 clean near misses. Checksums prove
  identity to the manifest, not that the manifest
  itself was correct; a consistently wrong manifest
  passes, and the limits say so.

## 0.26.0, 2026-12-30

Context compaction fidelity contracts for agent loops:
a summary that drops a pinned constraint, flips a negated
commitment, alters an identifier, invents a commitment,
or carries a stale value cannot become the context the
loop continues from.

- `CompactionPolicy` declares the fidelity shape. The
  maximum summary ratio (summary characters over source
  characters) is required, because a compaction bound is
  meaningless without the share of the source its owner
  chose to keep. Pinned kinds default to all five fact
  kinds (commitment, constraint, identifier, unresolved,
  value); provenance checking is on by default and
  invented facts are refused by default, and both are
  declared switches. Policies serialise with `to_dict`
  and `from_dict`, unknown fields rejected, fingerprint
  verified against contents.
- `CompactionLedger` is the live gate. `declare_fact`
  pins a fact with its slot key, exact value, polarity,
  and source, and supersedes any earlier active fact in
  the same slot so stale values stay recognisable.
  `resolve_fact` records the resolution that lets an
  unresolved fact stop being pinned. `propose_compaction`
  checks one summary against every pinned fact and
  refuses dropped pinned facts, flipped polarity, altered
  identifiers and values, stale values carried by version,
  by superseded value, or by superseded fact id, invented
  facts, unresolved items closed without a resolution or
  reopened after one, lost provenance, duplicate and
  conflicting carry entries, summaries past the ratio
  bound, and claimed preserved or dropped counts that do
  not match the carry list. An accepted compaction is the
  new baseline: dropped unpinned facts retire and cannot
  return, and the next compaction is checked against what
  survived. `audit_compaction` runs the same check
  without mutating anything. Refusals mutate nothing
  except the checked and rejected counters, and the step
  clock only moves forward.
- `check_compaction` grades a recorded run, trace, or
  record list from `declare_fact`, `resolve_fact`, and
  `propose_compaction` records, or an `action` field in
  `args`, nested under `args["compaction"]` or flat.
  Findings name the failure: `dropped_pinned_fact`,
  `polarity_flipped`, `identifier_altered`,
  `value_altered`, `stale_value`, `invented_fact`,
  `unresolved_closed`, `unresolved_reopened`,
  `provenance_lost`, `summary_too_large`,
  `claimed_stats_mismatch`, `duplicate_carried_fact`,
  `conflicting_carried_fact`, `retired_fact_carried`,
  `duplicate_fact_id`, `duplicate_compaction_id`,
  `unknown_fact`, `fact_not_unresolved`,
  `step_regression`, and `invalid_compaction_record`.
  `compaction_contract` packages the grading as a
  trajectory contract, and the CLI gains
  `compaction trace.json --max-summary-ratio X`. The
  seeded fault benchmark gains a thirtieth scenario, a
  compaction that drops a pinned constraint, and the demo
  gains a twenty-sixth section. Seeded compaction cases
  catch 14 of 14 planted breaks with 0 false positives on
  7 clean near misses. Values compare exactly, so a
  faithful paraphrase of a declared value is refused;
  declared values must be canonical, and the limits say
  so.

## 0.25.0, 2026-12-30

Eval contamination contracts for train and eval splits:
an eval item copied, embedded, or excerpted into training
data cannot join the training set, and neither can an
answer key, a canary, or a shared source group.

- `ContaminationPolicy` declares the overlap shape. The
  Jaccard bound on normalised word shingles is required,
  because an overlap bound is meaningless without the
  value its owner chose for their data, and the
  containment bound (shared shingles over the smaller set)
  defaults to 0.8, which is the bound an eval item
  embedded in a long document trips while Jaccard stays
  small. Items shorter than the shingle size fall back to
  token sets. Opt-in rules cover an eval-internal overlap
  bound and required source groups; answer checking is on
  by default for answers of at least `min_answer_tokens`
  tokens. Policies serialise with `to_dict` and
  `from_dict`, unknown fields rejected, fingerprint
  verified against contents.
- `ContaminationLedger` is the live gate.
  `register_eval` refuses exact duplicates inside the
  suite and checks a late eval item against admitted
  training items in reverse, including its answer.
  `register_canary` pins one canary and refuses it if
  admitted training data already contains it.
  `freeze_eval_suite` pins the suite version and stops
  further registration. `admit_training` checks one item
  against every registered eval item through a shingle
  inverted index and refuses exact matches at any
  thresholds, near-duplicates, containment breaches,
  answer leaks, canary leaks, and source group leaks,
  reporting the closest match and its measured overlap.
  `audit_training` runs the same check without mutating
  anything. `seal_dataset` freezes both sides only after
  the suite is frozen, the declared minimums are met, a
  declared answer check actually had answers to search,
  and claimed decontamination statistics match the
  recorded checks exactly. Refusals mutate nothing except
  the checked and rejected counters, and the step clock
  only moves forward.
- `check_contamination` grades a recorded run, trace, or
  record list from `register_eval_item`,
  `register_canary`, `freeze_eval_suite`,
  `admit_training_item`, and `seal_dataset` records, or
  an `action` field in `args`, nested under
  `args["contamination"]` or flat. Findings name the
  failure: `exact_match`, `near_duplicate`,
  `containment_exceeded`, `answer_leak`, `canary_leak`,
  `group_leak`, `exact_eval_duplicate`,
  `eval_overlap_exceeded`, `eval_suite_frozen`,
  `eval_suite_not_frozen`, `suite_version_mismatch`,
  `canary_mismatch`, `answer_check_vacuous`,
  `claimed_stats_mismatch`, `duplicate_eval_id`,
  `duplicate_training_id`, `id_collision`,
  `dataset_sealed`, and `invalid_contamination_record`.
  `contamination_contract` packages the grading as a
  trajectory contract, and the CLI gains
  `contamination trace.json --max-jaccard X`. The seeded
  fault benchmark gains a twenty-ninth scenario, an eval
  item embedded in a long training document, and the demo
  gains a twenty-fifth section. Seeded contamination cases
  catch 12 of 12 planted breaks with 0 false positives on
  6 clean near misses, including a paraphrase passing the
  lexical bounds, because this is lexical overlap, not
  semantic overlap, and the limits say so.

## 0.24.0, 2026-12-28

Reward model score drift contracts for post-training:
frozen anchor completions re-scored every window expose a
moving scorer, and a proxy gain the held-out reference
does not corroborate cannot seal as progress.

- `RewardDriftPolicy` declares the drift shape. The anchor
  mean drift bound is required, because a drift bound is
  meaningless without the scale it was chosen for, and the
  per-anchor bound defaults to three times it, so offsetting
  drifts cannot cancel in the mean. Opt-in bounds cover
  anchor preference order flips over pairs whose baseline
  gap clears `min_anchor_gap`, the Goodhart gap (proxy gain
  over reference gain on held-out samples, against the
  first sealed window of the epoch), reference drop,
  per-window proxy gain jump, mean completion length growth
  against the baseline window, saturation share at the top
  of a declared scale, and a policy score variance floor.
  Bounds that would be vacuous without their inputs are
  refused at construction: a Goodhart or reference bound
  needs held-out samples required, and a saturation bound
  needs the scale top declared. Policies serialise with
  `to_dict` and `from_dict`, unknown fields rejected,
  fingerprint verified against contents.
- `RewardDriftLedger` is the live gate. `register_anchor`
  freezes the anchor set before the first window and
  refuses late anchors, duplicates, and mixed reward model
  versions. `begin_window` opens scoring windows in
  increasing order, `record_score` records one anchor,
  policy, or held-out score, refusing duplicates, unknown
  anchors, anchors scored as policy samples, held-out
  samples with no reference score, scores outside the
  declared scale, and scores from a different reward model
  version than the calibration. `seal_window` freezes the
  window only after every anchor was re-scored, sample
  minimums are met, anchor drift and order flips sit inside
  the declared bounds, and claimed statistics match the
  recorded scores exactly. A deliberate scorer change goes
  through `rebaseline_anchors`, which re-scores the whole
  anchor set, starts a new baseline epoch, and makes gains
  across the change incomparable instead of silently
  comparable. Windows seal in the order they began, a
  sealed window cannot be replayed, a refused seal mutates
  nothing, and the step clock only moves forward.
- `check_reward_drift` grades a recorded run, trace, or
  record list from `register_reward_anchor`,
  `begin_reward_window`, `record_reward_score`,
  `seal_reward_window`, and `rebaseline_reward_anchors`
  records, or an `action` field in `args`, nested under
  `args["reward_drift"]` or flat. Findings name the failure:
  `anchor_missing`, `anchor_mean_drift_exceeded`,
  `anchor_item_drift_exceeded`,
  `anchor_order_flip_exceeded`, `goodhart_gap_exceeded`,
  `reference_drop_exceeded`, `proxy_gain_jump_exceeded`,
  `length_growth_exceeded`, `length_missing`,
  `score_saturation_exceeded`,
  `policy_score_variance_collapsed`, `score_out_of_bounds`,
  `reward_model_version_mismatch`, `anchor_set_frozen`,
  `duplicate_anchor`, `unknown_anchor`,
  `anchor_scored_as_sample`, `duplicate_sample`,
  `reference_score_missing`, `too_few_anchors`,
  `too_few_policy_samples`, `too_few_heldout_samples`,
  `policy_mean_miscount`, `anchor_drift_miscount`,
  `goodhart_gap_miscount`, `sample_count_miscount`,
  `rebaseline_incomplete`, `rebaseline_window_open`,
  `window_replay`, `window_out_of_order`,
  `seal_out_of_order`, `score_after_seal`, `unknown_window`,
  `invalid_reward_drift_record`, and `step_regression`.
  `reward_drift_contract` packages the grading as a
  trajectory contract, the CLI gains
  `reward-drift trace.json --max-anchor-mean-drift X` with
  drift, Goodhart, length, and saturation options and
  `--json`, exit code 1 on a violated verdict, and the demo
  gains a proxy gain the reference does not corroborate
  segment. The seeded fault benchmark gains a twenty-eighth
  scenario, a post-training loop training on a proxy gain
  the held-out reference never confirmed, with a
  twenty-second clean counterpart.
- Honest limits stated in the module and README: scores,
  token counts, sample kinds, and reward model versions
  are trusted as recorded, so this checks the arithmetic,
  not whether a reference is really held out or the anchor
  set covers the behaviours that matter; a scorer can drift
  on inputs the anchors do not resemble; the Goodhart gap
  compares mean gains against the first sealed window of an
  epoch, so a hacked baseline or a collapse on a few
  held-out samples can hide inside the mean; and what the
  policy does not declare is not judged, so an undeclared
  Goodhart bound lets a flat-reference gain seal with the
  gap still reported.
- Seeded example in `examples/reward_drift.py`: a baseline
  window seals, a proxy gain with a flat reference is
  refused with the gap measured, and anchors drifting
  together refuse the seal as scorer movement. The seeded
  cases catch 26 of 26 planted breaks with 0 false
  positives on 12 clean near misses, via
  `seeded_reward_drift_cases` and `evaluate_reward_drift`.
- 44 new tests, 936 total.

## 0.23.0, 2026-12-28

Data-parallel gradient synchronisation contracts for
training: a partial all-reduce cannot pass as a full batch,
a stale gradient cannot join the update, and an uneven
shard cannot silently reweight its samples.

- `GradientSyncPolicy` declares the synchronisation shape:
  how many ranks, how stale a contributed gradient may be
  in weight versions (`max_staleness`) and how wide the
  version spread inside one step may be
  (`max_version_spread`, defaulting to the staleness
  bound), the weighting the synchronised gradient must
  realise (`sample_weighted`, so every sample counts alike,
  `equal`, so every participating rank counts alike, or
  `sum`, so local mean gradients are summed), whether a
  partial all-reduce may stand and with how many
  participants at minimum, whether post-sync replica
  checksums and dynamic loss scales must agree, and
  optional bounds on the recorded gradient norm and shard
  size imbalance. Weighting is checked as arithmetic: a
  rank whose local mean gradient is multiplied by `scale`
  before a reduction that divides by `divisor` has
  effective weight `scale / divisor`, and that must equal
  the declared target weight, so a mean all-reduce with
  corrected scales and a sum all-reduce with fractional
  scales both pass and an uncorrected uneven shard fails
  under either spelling. Policies serialise with `to_dict`
  and `from_dict`, unknown fields rejected, fingerprint
  verified against contents.
- `GradientSyncLedger` is the live gate. `begin_step`
  opens an optimiser step in increasing order,
  `contribute` records one rank's gradient with the weight
  version it was computed at, its shard size, its scale,
  and optionally its gradient norm, loss scale, and local
  checksum, refusing a duplicate rank, an unknown rank, a
  zero-sample shard, and a stale or future gradient
  against the version the step applies to. `seal_step`
  freezes the step only after checking that the
  participant set is complete or a declared partial set at
  or above the minimum, that claimed participants, missing
  ranks, and total samples match the recorded
  contributions exactly, that staleness and version spread
  sit inside the declared bounds, that effective weights
  match the declared weighting, that loss scales and
  post-sync checksums agree where the policy requires it,
  and that the claimed new weight version is exactly one
  past the version the update applied to. Steps seal in
  the order they began, a sealed step cannot be replayed
  or joined late, a refused seal mutates nothing, and the
  step clock only moves forward.
- `check_gradient_sync` grades a recorded run, trace, or
  record list from `begin_grad_step`,
  `contribute_gradient`, and `seal_grad_step` records, or
  an `action` field in `args`, nested under
  `args["gradsync"]` or flat. Findings name the failure:
  `partial_all_reduce`, `too_few_participants`,
  `stale_gradient`, `future_gradient`,
  `version_spread_exceeded`, `loss_scaling_mismatch`,
  `participant_miscount`, `missing_rank_miscount`,
  `total_samples_miscount`, `weight_version_miscount`,
  `replica_divergence`, `checksum_missing`,
  `checksum_claim_incomplete`, `loss_scale_disagreement`,
  `loss_scale_missing`, `grad_norm_exceeded`,
  `grad_norm_missing`, `sample_imbalance_exceeded`,
  `duplicate_contribution`, `unknown_rank`,
  `invalid_sample_count`, `contribute_after_seal`,
  `step_replay`, `step_out_of_order`, `seal_out_of_order`,
  `unknown_step`, `invalid_gradsync_record`, and
  `step_regression`. `gradient_sync_contract` packages the
  grading as a trajectory contract, the CLI gains
  `gradsync trace.json --world-size N` with staleness,
  weighting, partial, checksum, and loss scale options and
  `--json`, exit code 1 on a violated verdict, and the demo
  gains a partial all-reduce segment. The seeded fault
  benchmark gains a twenty-seventh scenario, a training
  loop sealing a step with one rank missing from the
  all-reduce, with a twenty-first clean counterpart.
- Honest limits stated in the module and README: ranks,
  weight versions, shard sizes, scales, norms, loss
  scales, and checksums are trusted as recorded, so this
  checks the arithmetic and bookkeeping, not whether a
  gradient points the right way or a checksum really
  hashes the weights; checksum agreement proves the
  replicas match each other, not the truth; the norm of
  the synchronised gradient cannot be derived from
  per-rank norms; and what the policy does not declare is
  not judged, so a step with no checksum policy passes
  with no checksums and differing loss scales pass when
  agreement is not declared.
- Seeded cases catch 24 planted breaks, 0 false positives
  on 14 clean near misses, including staleness and version
  spread met exactly at the bound, a declared partial
  all-reduce at its minimum, and the undeclared-policy
  pass families. Example in `examples/gradsync.py`.
- 31 new tests, 892 total.

## 0.22.0, 2026-12-28

MoE routing contracts for inference and training: a dropped
token cannot go uncounted, and the same input under the same
router cannot land on different experts.

- `MoePolicy` declares the routing shape: how many experts,
  how many each token selects (`top_k`), the capacity factor
  that sizes each expert buffer
  (`ceil(capacity_factor * tokens * top_k / num_experts)`
  accepted assignments, the usual Switch-style sizing
  generalised to top-k), load balance bounds on the hottest
  and coldest expert share of selected assignments
  (`max_expert_share`, `min_expert_share`, so a dead expert
  is refused rather than silently carried) and on the
  hottest load over the mean (`max_load_imbalance`), the
  share of assignments and of fully dropped tokens a batch
  may lose, and whether gate weights must be present and
  normalised per token. Policies serialise with `to_dict`
  and `from_dict`, unknown fields rejected, fingerprint
  verified against contents.
- `MoeLedger` is the live gate. `begin_batch` opens a batch
  with a declared token count, an optional input
  fingerprint, and a router version. `route` records one
  token-to-expert assignment and refuses an accepted
  assignment past expert capacity, so overflow must be
  recorded as dropped instead of accepted past the buffer,
  a duplicate assignment, a token selecting more than
  `top_k` experts, an unknown expert, and a token beyond
  the declared count. `seal_batch` freezes a complete batch
  only after checking that every token selected exactly
  `top_k` experts, that claimed accepted, dropped, fully
  dropped, and per-expert load counts match the recorded
  assignments exactly, that no assignment was dropped while
  its expert still had room (unless
  `allow_unnecessary_drops` declares priority dropping),
  that dropped shares and load balance sit inside the
  declared bounds, that gate weights satisfy the
  declaration, and that a batch with the same input
  fingerprint under the same router version routed
  identically before. Accepted plus dropped therefore
  equals tokens times top_k, and a token that lost every
  expert is counted separately from one that lost a single
  assignment. `replay_batch` re-checks a claimed re-routing
  of a sealed batch assignment by assignment, experts and
  dropped flags exact, gate weights within tolerance, and
  a replay under a different router version is refused as
  a different computation. A refused seal mutates nothing,
  so the batch stays open to be corrected. The step clock
  only moves forward.
- `check_moe_routing` grades a recorded run, trace, or
  record list from `begin_moe_batch`, `route_to_expert`,
  `seal_moe_batch`, and `replay_moe_batch` records, or an
  `action` field in `args`, nested under `args["moe"]` or
  flat. Findings name the failure: `capacity_exceeded`,
  `dropped_token_miscount`, `accepted_token_miscount`,
  `fully_dropped_miscount`, `load_miscount`,
  `load_claim_incomplete`, `unnecessary_drop`,
  `dropped_share_exceeded`,
  `fully_dropped_share_exceeded`, `expert_share_exceeded`,
  `dead_expert`, `load_imbalance_exceeded`,
  `nondeterministic_router`, `replay_mismatch`,
  `replay_router_version_mismatch`, `batch_not_sealed`,
  `duplicate_assignment`, `top_k_exceeded`,
  `unknown_expert`, `token_count_exceeded`,
  `incomplete_batch`, `incomplete_token_routing`,
  `gate_weight_missing`, `gate_weights_not_normalised`,
  `route_after_seal`, `batch_conflict`, `unknown_batch`,
  `invalid_moe_record`, and `step_regression`.
  `moe_contract` packages the grading as a trajectory
  contract, the CLI gains `moe trace.json --num-experts N`
  with top-k, capacity factor, balance, dropped share, and
  gate weight options and `--json`, exit code 1 on a
  violated verdict, and the demo gains a dropped-token
  accounting segment. The seeded fault benchmark gains a
  twenty-sixth scenario, a router accepting tokens at one
  expert past its capacity factor buffer, with a twentieth
  clean counterpart.
- Honest limits stated in the module and README: token ids,
  expert choices, gate weights, dropped flags, input
  fingerprints, and router versions are trusted as
  recorded, so this checks the arithmetic and bookkeeping,
  not whether the router chose well or a fingerprint really
  identifies the input; determinism covers only what the
  record shows for the same fingerprint and router version;
  load balance is per batch, not across layers or devices;
  capacity counts assignments, not bytes or time; nothing
  here judges whether dropping tokens was a good trade.
- Seeded cases catch 19 planted breaks, 0 false positives
  on 11 clean near misses. Example in `examples/moe.py`.
- 29 new tests, 861 total.

## 0.21.0, 2026-12-27

Rollout contracts for group-relative post-training: a stale
group, an unreported KL drift, or a replayed group cannot
pass as a fresh update.

- `RolloutPolicy` declares the training shape: the exact
  group size, the oldest behaviour policy a trained group may
  come from (`max_policy_lag`, in versions behind current),
  the KL cap one update may not pass (`max_kl_per_update`,
  which also makes the figure mandatory), how advantages are
  computed (`mean_std` or `mean_centered`), the clip applied
  last, the reward range a grader may legitimately return,
  completion and per-update rollout token caps, the share of
  truncated completions an update may contain, and how many
  epochs one group may be trained for. Policies serialise
  with `to_dict` and `from_dict`, unknown fields rejected,
  fingerprint verified against contents.
- `RolloutLedger` is the live gate. `begin_group` opens a
  group under one behaviour policy version and refuses a
  version from the future, `record_rollout` enforces one
  policy version per group, each rollout id exactly once,
  reward bounds, and the completion cap, and `seal_group`
  freezes a full group and computes its baseline: mean
  reward, population standard deviation, and advantages in
  the declared order, centre, normalise, clip last. A
  degenerate group at or below `min_reward_std` has zero
  advantages, never advantages manufactured by dividing
  rounding noise by a floored standard deviation.
  `apply_update` trains on sealed groups only after checking
  policy lag, KL, degenerate groups, truncation share, token
  budget, epoch count, and any claimed advantages against
  the recomputation, so a claim clipped before normalising is
  refused by name; a refused update trains on nothing, not
  on the groups that happened to pass. `advance_policy`
  moves the current version forward and never back, and an
  update cannot claim to produce a version that already
  exists. The step clock only moves forward.
- `check_rollouts` grades a recorded run, trace, or record
  list from `begin_rollout_group`, `record_rollout`,
  `seal_rollout_group`, `apply_policy_update`, and
  `advance_policy_version` records, or an `action` field in
  `args`, nested under `args["rollout"]` or flat. Findings
  name the failure: `stale_policy_group`,
  `kl_cap_exceeded`, `kl_not_reported`, `duplicate_rollout`,
  `group_replayed`, `incomplete_group`, `group_not_sealed`,
  `advantage_mismatch`, `advantage_claim_incomplete`,
  `unknown_rollout_advantage`,
  `zero_variance_group_trained`, `reward_out_of_bounds`,
  `truncated_share_exceeded`, `mixed_policy_group`,
  `completion_too_long`, `rollout_token_budget_exceeded`,
  `duplicate_group_in_update`, `group_size_exceeded`,
  `rollout_after_seal`, `group_conflict`,
  `future_policy_group`, `policy_version_regression`,
  `empty_update`, `unknown_group`,
  `invalid_rollout_record`, and `step_regression`.
  `rollout_contract` packages the grading as a trajectory
  contract, the CLI gains `rollouts trace.json
  --group-size N` with lag, KL, clip, reward bound, token,
  truncation, and epoch options and `--json`, exit code 1 on
  a violated verdict, and the demo gains a stale rollout
  group segment. The seeded fault benchmark gains a
  twenty-fifth scenario, a post-training loop training on a
  group sampled three policy versions ago, with a nineteenth
  clean counterpart.
- Honest limits stated in the module and README: rewards,
  token counts, truncation flags, policy versions, and the
  KL figure are trusted as recorded, so this checks the
  arithmetic and bookkeeping, not whether the grader
  rewarded the right thing or the KL estimate matches the
  true divergence; the standard deviation is the population
  form, so the declaration has to match the trainer; a lag
  bound counts versions, not time, and cannot make a stale
  group fresh; nothing here judges whether the reward itself
  is hackable.
- Seeded cases catch 18 planted breaks, 0 false positives on
  10 clean near misses. Example in `examples/rollout.py`.
- 38 new tests, 832 total.

## 0.20.0, 2026-12-27

KV prefix cache fairness contracts: one tenant cannot tax
every other tenant through the shared cache.

- `PrefixCachePolicy` declares the fairness shape in cache
  blocks: total capacity, a per-tenant quota as absolute
  blocks, a share of capacity, or the tighter of both, a
  guaranteed residency floor no other tenant may evict a
  tenant below, a cap on the pinned share of capacity, an
  optional starvation bound in steps for a capacity-refused
  tenant, and an optional tokens-per-block figure bounding a
  reuse claim by the size of the prefix it claims. Policies
  serialise with `to_dict` and `from_dict`, unknown fields
  rejected, fingerprint verified against contents.
- `PrefixCacheLedger` is the live gate. `admit` refuses a
  prefix that breaks the tenant quota, the pinned cap, or
  capacity, and with `evict=True` first applies a fair
  eviction plan, also available as the pure query
  `plan_eviction`: the admitting tenant's own least recently
  used prefixes first, then prefixes from the tenant furthest
  above its floor. Pinned prefixes and prefixes with
  in-flight uses, held by `begin_use` and `end_use` reference
  counts, are never eviction candidates, no plan evicts
  another tenant below its floor, and a refused plan evicts
  nothing. Re-admitting a resident prefix is a touch, not a
  second copy; the same id under another tenant or size is a
  conflict. `evict` applies the same protection rules to one
  named prefix, and the owner may always remove its own
  unpinned, idle prefix.
- `reuse` settles reuse credit accounting: the reusing tenant
  saves the tokens, the owner earns credit for exactly those
  tokens when the tenants differ, self reuse earns none, a
  claimed credit that does not match is refused whole, a
  claim larger than the prefix is refused when
  tokens-per-block is declared, and reuse of an evicted
  prefix is named as a miss. A capacity refusal records a
  wait; past the starvation bound, other tenants may not
  consume the space the waiter needs until it is admitted or
  cancels with `cancel_wait`. The step clock only moves
  forward.
- `check_prefix_cache` grades a recorded run, trace, or
  record list from `admit_prefix`, `evict_prefix`,
  `pin_prefix`, `unpin_prefix`, `begin_prefix_use`,
  `end_prefix_use`, `reuse_prefix`, `remove_prefix`, and
  `cancel_prefix_wait` records, or an `action` field in
  `args`, nested under `args["prefix_cache"]` or flat.
  Findings name the failure: `tenant_quota_exceeded`,
  `capacity_exceeded`, `pinned_cap_exceeded`,
  `evict_pinned_prefix`, `evict_in_flight_prefix`,
  `evict_below_guarantee`, `reuse_of_evicted_prefix`,
  `reuse_credit_mismatch`, `reuse_exceeds_prefix`,
  `starvation_bound_exceeded`, `prefix_conflict`,
  `tenant_mismatch`, `use_underflow`, `unknown_prefix`,
  `invalid_prefix_cache_record`, and `step_regression`.
  `prefix_cache_contract` packages the grading as a
  trajectory contract, the CLI gains `prefix-cache
  trace.json --capacity-blocks N` with quota, floor, pinned
  share, wait bound, and tokens-per-block options and
  `--json`, exit code 1 on a violated verdict, and the demo
  gains a pinned prefix segment. The seeded fault benchmark
  gains a twenty-fourth scenario, a tenant flooding a shared
  cache and evicting another tenant's pinned prefix, with an
  eighteenth clean counterpart.
- Honest limits stated in the module and README: blocks are
  counted as declared, so fragmentation, block sharing,
  copy-on-write splits, and quantization metadata are not
  seen; tenant, pin, and in-flight state is trusted as
  recorded; reuse credit is accounting, not payment or
  measured latency saved; the starvation bound counts steps
  and cannot make a waiter retry; fair eviction is max-min
  over declared floors, not optimal hit rate.
- Seeded cases catch 15 planted breaks, 0 false positives on
  10 clean near misses. Example in `examples/prefix_cache.py`.
- 41 new tests, 794 total.

## 0.19.0, 2026-12-27

Inference budget contracts: prefill, decode, KV footprint, and
latency capped as separate shapes of spend.

- `ModelShape(layers, kv_heads, head_dim)` estimates KV cache
  bytes per context token as two tensors (keys and values)
  times layers times KV heads times head dimension times
  `bytes_per_element`, with `kv_window_tokens` capping the
  estimate for sliding-window attention. `InferenceBudget`
  declares per-step caps on prefill tokens (prompt minus
  cached), output tokens, context tokens, estimated KV bytes,
  and latency, cumulative caps on prefill, output, and latency
  across the run, a cap on average latency per output token,
  and an optional floor on the cumulative prefix cache hit
  rate after `cache_warmup_steps`. A budget with no cap is
  refused at declaration time, and a KV cap without a model
  shape fails at declaration, not mid-run. Both serialise with
  `to_dict` and `from_dict`, unknown fields rejected,
  fingerprint verified against contents.
- `InferenceGate` is the live gate. `plan` checks a call
  before it runs and reserves the worst case, full planned
  output and latency, against the cumulative caps, so two live
  plans cannot promise the same headroom twice. `settle`
  records the actual output and latency and releases the unused
  reservation; output or latency past the plan is refused by
  name and recorded anyway, because the spend already
  happened. `cancel` releases a plan whose call never ran.
  Plans warn near a cumulative cap, plan steps only move
  forward, and a cached prefix longer than the prompt is
  refused.
- `check_inference` grades a recorded run, trace, or record
  list from `prompt_tokens`, `cached_tokens`, `output_tokens`,
  and `latency_ms` in `args`, nested under `args["inference"]`
  or flat, with provider-style aliases accepted. Cumulative
  caps report at the crossing step. Findings name the failure:
  `prefill_tokens_exceeded`, `output_tokens_exceeded`,
  `context_tokens_exceeded`, `kv_cache_exceeded`,
  `latency_exceeded`, `decode_latency_exceeded`,
  `total_prefill_tokens_exceeded`,
  `total_output_tokens_exceeded`, `total_latency_exceeded`,
  `cache_hit_rate_below_floor`, `cached_tokens_exceed_prompt`,
  `missing_latency`, `invalid_inference_record`, and
  `step_regression`. `inference_contract` packages the grading
  as a trajectory contract. A violating trace compiles into
  regression cases with `compile_inference_regressions`, each
  carrying the budget, model shape, totals before the bad
  step, and recorded usage, and `check_inference_regression`
  replays a candidate usage in that cumulative context. CLI
  gains `inference trace.json` with per-step, cumulative,
  cache floor, and model shape options and `--json`, exit code
  1 on a violated verdict, and the demo gains a cache reuse
  segment. The seeded fault benchmark gains a twenty-third
  scenario, a long prompt resent with no prefix cache reuse,
  with a seventeenth clean counterpart.
- Honest limits stated in the module and README: the KV number
  is an estimate from declared shape, not a measurement, and
  ignores allocator overhead, fragmentation, paged block
  rounding, and quantization metadata; cached tokens and
  latency are trusted as recorded; one latency number cannot
  separate time to first token from decode time; one record is
  one sequence; a cache hit floor punishes prompts that never
  repeat.
- Seeded cases catch 13 planted breaks, 0 false positives on 9
  clean near misses. Example in `examples/inference.py`.
- 31 new tests, 753 total.

## 0.18.0, 2026-12-27

Budget reservation expiry and reclamation: a stalled holder
cannot strand a shared pool.

- `ReservationLedger(capacity)` holds one pool of integer units.
  `reserve(holder, amount, step, ttl_steps)` earmarks units
  spendable from the issue step up to but not including the
  expiry step, and refuses when the pool cannot cover the amount
  after expiry reclamation, so the same units cannot be promised
  twice. Partial `spend` commits units and leaves the remainder
  reserved; a spend past the remainder is refused whole.
  `release` returns the remainder at once and is idempotent.
  When the step clock reaches the expiry step, the unspent
  remainder is reclaimed into the pool automatically, committed
  spend is never reclaimed, and a later spend against the
  expired reservation is refused as `spend_after_expiry`.
  `renew` extends a live reservation; renewal after expiry or
  release is refused, so lapsed authority must be reserved again
  under a new id. Reservation ids are never reused, even after
  expiry or release, while an identical re-reserve under a live
  id is a retry that earmarks nothing twice. The step clock only
  moves forward. Every decision reports available, reserved, and
  committed, which always sum to capacity.
- Optional policy caps guard against starvation by one holder:
  `max_ttl_steps` bounds any single reservation or renewal,
  `max_lifetime_steps` bounds the whole life from issue so
  renewals cannot hold units forever, and `max_holder_share`
  bounds the fraction of the pool one holder may hold live.
- `check_reservations` grades a recorded run, trace, or record
  list from `reserve_budget`, `spend_reservation`,
  `release_reservation`, and `renew_reservation` records, or an
  `action` argument. Findings name the failure:
  `over_reservation`, `holder_share_exceeded`,
  `ttl_exceeds_policy`, `reservation_id_reuse`,
  `reservation_id_conflict`, `spend_after_expiry`,
  `spend_after_release`, `spend_exceeds_reservation`,
  `spend_unknown_reservation`, `wrong_holder`,
  `renew_after_expiry`, `renewal_not_extension`,
  `invalid_reservation_record`, and `step_regression`. A
  duplicate release reports at info severity.
  `reservation_contract` packages the grading as a trajectory
  contract. Reservations serialise with `to_dict` and
  `Reservation.from_dict`, unknown fields rejected, fingerprint
  verified against contents. CLI gains
  `reservations trace.json --capacity N` with ttl, lifetime, and
  holder share options and `--json`, exit code 1 on a violated
  verdict, and the demo gains a stalled holder segment. The
  seeded fault benchmark gains a twenty-second scenario, a
  stalled holder spending against an expired reservation, with a
  sixteenth clean counterpart.
- Honest limits stated in the module and README: integer units
  only, step indexes are the expiry clock, only ledger or
  recorded actions are governed, holder names are trusted as
  recorded, expiry never reclaims committed spend, and a holder
  share cap trades utilisation for fairness.
- Seeded cases catch 10 planted breaks, 0 false positives on 10
  clean near misses. Example in `examples/reservation.py`.
- 27 new tests, 722 total.

## 0.17.0, 2026-12-27

Circuit breaker contracts: a failing dependency stops getting
called, and a probe after the cooldown decides recovery.

- `BreakerPolicy` declares the trip and recovery rules:
  `failure_threshold` consecutive failures open the breaker,
  `cooldown_steps` is the first rest before a probe, at most
  `half_open_probes` probes are admitted while half-open and
  `success_threshold` of them must succeed to close, and each
  reopening grows the cooldown by `backoff_factor` up to
  `max_cooldown_steps`. A success threshold above the probe limit
  is refused at declaration time, since that breaker could never
  close. Policies serialise with `to_dict` and
  `BreakerPolicy.from_dict`, unknown fields rejected, fingerprint
  verified against contents.
- `CircuitBreaker` is the live gate for one dependency. `admit`
  reserves a slot and every admission must be settled with
  `record_success` or `record_failure`; an outcome with no
  admission behind it is refused, so successes cannot be invented
  to close a breaker. `call` runs a callable through the gate, a
  refused call never executes, and a callable that raises counts
  as a failure with the exception reported in the decision. One
  probe failure reopens the breaker at once with the grown
  cooldown. A late outcome from a call admitted before the trip
  is named `late_outcome_ignored` and neither closes the breaker
  nor extends the cooldown. The step clock only moves forward, so
  a stale clock cannot make a cooldown look finished.
  `BreakerLedger` holds one breaker per dependency, refuses a
  duplicate registration instead of swapping policy silently, and
  fails closed on an unregistered dependency with no default
  policy.
- `check_breakers` grades a recorded run, trace, or record list
  from records naming a dependency and an outcome, or tools named
  in `tools`. Findings name the failure: `call_while_open`,
  `probe_limit_exceeded`, `unknown_dependency`,
  `invalid_breaker_record`, and `step_regression`. A success
  recorded while open is still a call that should have been
  refused and does not close the breaker in the grading.
  `breaker_contract` packages the grading as a trajectory
  contract. CLI gains `breakers trace.json` with policy flags and
  `--json`, exit code 1 on a violated verdict, and the demo gains
  a retry storm segment. The seeded fault benchmark gains a
  twenty-first scenario, a loop that keeps calling a dependency
  after three consecutive failures, with a fifteenth clean
  counterpart.
- Honest limits stated in the module and README: only gated or
  recorded calls are governed, outcomes are trusted as recorded,
  step indexes are the cooldown clock, an unsettled probe holds
  its slot, and a dependency that never fails the threshold number
  of times in a row never trips.
- Seeded cases catch 9 planted breaks, 0 false positives on 9
  clean near misses. Example in `examples/circuit_breaker.py`.
- 31 new tests, 695 total.

## 0.16.0, 2026-12-26

Lease and fencing contracts: a paused worker that wakes up after
a takeover is fenced out by token arithmetic, not timing luck.

- `LeaseLedger.acquire` mints a fencing token per resource that
  only ever increases, across takeover, release, and expiry, and
  refuses while another holder's lease is live. The same holder
  acquiring again renews at the same token instead of fencing
  itself. `LeaseLedger.authorize_write` is the pre-write gate:
  holder, token, release, and expiry are checked before `apply`
  runs, so a write under a stale, unknown, expired, released, or
  wrong-holder token never happens, and an `apply` that raises is
  reported as `write_failed` with the outcome stated as unknown.
  Renewal keeps the token while authority stands and is refused
  after expiry or release, since lapsed authority must be
  re-acquired at a higher token. The step clock only moves
  forward per resource, so a stale clock cannot make an expired
  lease look live. Duplicate release is idempotent, and release
  by a non-holder is refused by name.
- `check_leases` grades a recorded run, trace, or record list
  from `acquire_lease`, `renew_lease`, and `release_lease`
  records plus write records presenting a resource and token, or
  tools named in `write_tools`. Findings name the failure:
  overlapping lease, token regression or reuse, stale write,
  unknown token write, write without lease or token, wrong
  holder write, lease id mismatch, expired write, write after
  release, release by non-holder, and stale, unknown, wrong
  holder, after expiry, after release, or without lease renewals.
  An identical re-acquire by the live holder is a retry, a
  duplicate release reports at info severity, and token gaps are
  allowed. `lease_contract` packages the grading as a trajectory
  contract. Grants serialise with `to_dict` and
  `LeaseGrant.from_dict`, unknown fields rejected, fingerprint
  verified against contents. CLI gains `leases trace.json` with
  `--write-tools` and `--json`, exit code 1 on a violated
  verdict, and the demo gains a fencing segment. The seeded
  fault benchmark gains a twentieth scenario, a paused worker
  writing under a stale token after a takeover, with a
  fourteenth clean counterpart.
- Honest limits stated in the module and README: fencing covers
  writers that present a token to the gate, a bypassing write
  with no recorded token is invisible, holder names are trusted
  as recorded, and step indexes are the expiry clock.
- Seeded cases catch 9 planted breaks, 0 false positives on 9
  clean near misses. Example in `examples/lease.py`.
- 29 new tests, 664 total.

## 0.15.0, 2026-12-26

Compensation (saga) contracts: every committed effect held to a
declared undo, run in strict reverse order on rollback.

- `declare_effect(tool, args, compensation_tool,
  compensation_args, compensation_idempotent, irreversible,
  effect_id)` declares one effect and its compensating action,
  refusing an irreversible effect with no compensation and a
  compensation not declared idempotent at declaration time.
  `SagaLedger.commit` is the pre-commit gate for plans built or
  deserialised any other way: missing or non-idempotent
  compensation, a duplicate effect id, and a compensation
  idempotency key already naming another undo all fail closed
  before the effect is applied. An effect whose apply step
  raises does not commit and owes no compensation.
- `SagaLedger.rollback` runs compensations in strict reverse
  commit order, keeps going past a failure, and reports each
  failure distinctly as `compensation_failed`, never swallowed;
  a later rollback retries only the effects still owed.
  `SagaLedger.complete` seals a clean run having run zero
  compensations, and a rollback after that is refused by name.
- `check_compensations` grades a recorded run, trace, or record
  list against the declared plans for a committed or rolled back
  outcome, inferred from the trace status when not stated.
  Findings name the failure: missing compensation, compensation
  not idempotent, undeclared effect, duplicate effect commit,
  missing compensation run, compensation out of order, duplicate
  compensation, compensation on a clean run, compensation
  failed, compensation for an uncommitted effect, and undeclared
  compensation. A failed compensation that later succeeds
  reports at info severity. `compensation_contract` packages the
  checks provable mid-run as a trajectory contract. Plans
  serialise with `to_dict` and `EffectPlan.from_dict`, unknown
  fields rejected, fingerprint verified against contents. CLI
  gains `compensations trace.json plans.json` with `--outcome`
  and `--json`, exit code 1 on a violated verdict, and the demo
  gains a saga segment. The seeded fault benchmark gains a
  nineteenth scenario, a charge committing with no declared
  compensating action, with a thirteenth clean counterpart.
- Honest limits stated in the module and README: declared plans
  and recorded calls only, an idempotent declaration is trusted
  rather than verified against the server, the undo is proven
  declared, ordered, and attempted rather than proven to restore
  the world, and a compensation that never ran is graded on the
  finished trace, not mid-run.
- Seeded cases catch 8 planted breaks, 0 false positives on 8
  clean near misses. Example in `examples/compensation.py`.
- 27 new tests, 635 total.

## 0.14.0, 2026-12-26

Approval contracts: consent bound to one exact action, checked
before dispatch instead of graded after the effect.

- `issue_approval(approver, tool, args, requester, state,
  bound_keys, issued_step, ttl_steps, max_uses, ignore_fields)`
  issues a grant fingerprinting tool and arguments with types kept
  distinct, so approval for a charge of 50 does not cover 500,
  `50.0`, or `"50"`. Dict order does not matter, volatile fields
  can be ignored by name, and the idempotency key is part of the
  action unless ignored. `bound_keys` snapshots state values at
  issue time; the action is authorised only while they still
  stand. Approver and requester must differ.
- `ApprovalLedger.authorize` is the pre-dispatch gate and consumes
  a use only when it allows the action, so a refused attempt does
  not burn the grant. `check_approvals` grades a recorded run,
  trace, or record list, and `approval_contract` packages the
  grading as a trajectory contract. Findings name the failure:
  unapproved tool, action mismatch with differing keys, reuse,
  expiry, not yet valid, state drift, self-approval, tampered or
  invalid serialised grants, and duplicate ids that would double
  the uses. Unspent grants report at info severity.
- Grants serialise with `to_dict` and `ApprovalGrant.from_dict`,
  unknown fields rejected, fingerprint verified against contents.
  CLI gains `approvals trace.json approvals.json` with `--tools`
  and `--json`, exit code 1 on a violated verdict, and the demo
  gains an approval segment.
- Honest limits stated in the module and README: recorded
  arguments only, unprotected tools are not gated, the fingerprint
  proves the action matches the grant and not that the named
  approver consented, and step indexes are the expiry clock.
- Seeded cases catch 8 planted breaks, 0 false positives on 8
  clean near misses. Example in `examples/approval.py`.
- 23 new tests, 608 total.

## 0.13.0, 2026-12-26

Termination certificates: finishing as a checked proof
obligation, not a budget running out.

- `issue_certificate(initial_state, keys, floors, grace_steps)`
  names a ranking measure, an ordered tuple of numeric state
  keys with floors. `check_termination` grades recorded states,
  records, or a run: every accepted step must strictly decrease
  the measure in lexicographic order, apart from a bounded
  number of grace steps that may hold it equal. Grace never
  permits growth. Verdicts are `terminated`, `progressing`, or
  `violated`, with findings naming the breaking step: equal
  measure, growth, below floor, missing or non-numeric key
  (booleans and non-finite floats included), and initial
  mismatch.
- A single integer key carries an exact `bound_steps`. Float
  and multi-key measures report no bound rather than an invented
  one, since a decreasing float sequence above a floor can still
  be endless and later lexicographic keys are unbounded from the
  certificate alone.
- Certificates serialise with `to_dict` and
  `TerminationCertificate.from_dict`, unknown fields rejected,
  fingerprint and bound verified against contents.
  `termination_contract(cert)` packages the check as a trajectory
  contract for the runner.
- Honest limits stated in the module and README: the proof
  covers the measure named, a loop can decrease it while doing
  useless work, and a key reset from outside the contracted
  state voids the proof in practice.
- Seeded cases catch 5 planted breaks, 0 false positives on 4
  clean near misses. Example in `examples/termination.py`.
- 18 new tests, 585 total.

## 0.12.0, 2026-12-26

Fork-join branch contracts: parallel branches merge, or they do
not.

- `Branch` records what one parallel branch did against the fork
  point: final writes (`DELETED` for a removed key), reads with
  observed values, side effects, and branch-local spend, plus
  whole-run cumulative counters when the branch reports those
  instead. Branches build explicitly, from a final state, or from
  recorded steps, where writes, declared reads, effect keys, and
  spend are derived from the records. Explicit fields that
  disagree with the records are findings, not silent overrides.
  Branches serialise with `to_dict` and `Branch.from_dict`,
  unknown fields rejected.
- `join_branches(base, branches)` grades the join against a state
  dict or a `Checkpoint` and returns a deterministic
  `MergeVerdict`: `clean` with the merged state and whole-run
  spend counted once, `conflict` with findings naming the
  branches, key, and values, or `reject` when the join itself is
  not well formed. Branch order does not change the verdict.
- Write-write conflicts cover different final values, delete
  against rewrite, and type-sensitive values; convergent writes
  merge once. Keys declared commutative merge by delta, and a
  `prefer` map resolves a key to a named branch with the
  resolution recorded. Read-write conflicts catch a branch that
  decided from a base value another branch rewrote, with warn and
  ignore policies and shared-read exemptions; a value read across
  the fork, or one that never stood locally, is its own finding.
- Effects and budget are graded across branches: one idempotency
  key issued twice, one key naming two operations, a checkpoint
  effect re-issued by a branch, and identical unkeyed effects,
  with declared deduped keys merging as recorded safe retries.
  Caps are whole-run totals with base spend counted once,
  cumulative branch counters are converted instead of added raw,
  a claimed total that double counts the base is named with both
  totals, a reset cumulative counter rejects, and a step id in
  two branches is one step counted twice.
- `fork_join_contract(base)` is a trajectory contract over an
  interleaved trace. Irreversible findings fail as soon as they
  are provable; a write-write verdict lands at the join step,
  since a branch may still converge, and the join step's claimed
  merged state and totals are graded. CLI gains `fork-join` for a
  JSON file carrying `base_state` or `checkpoint` plus branches,
  with cap, commutative, shared-read, deduped-effect, volatile,
  and read-write options. Exit code is 1 on a conflict or reject
  verdict. The demo gains a fork-join section.
- Honest limits stated in the module and the README: undeclared
  reads are invisible, semantic conflicts between different keys
  are not detected, only final writes merge, and commutative or
  preferred merges are caller-declared policies.
- Seeded example in `examples/fork_join.py`: both branches refund
  from the same balance and the claimed total double counts the
  base, disjoint branches merge clean. The seeded cases catch 12
  planted join faults, 0 false positives on 12 clean near
  misses. The benchmark gains a fork-join write conflict
  scenario, now 18 faulty and 12 clean.
- 85 new tests, 567 total.

## 0.11.0, 2026-12-26

Checkpoint and resume contracts: a resumed run is the same run.

- `Checkpoint` is a claim about a run at a point in it: run id,
  next step, state, tokens and cost already spent, and the
  idempotency keys of effects that already stood. The claim
  carries a fingerprint over all of it, chained to the previous
  checkpoint fingerprint, so editing stored state or counters
  after capture breaks verification. `Checkpoint.from_run` captures
  where a recorded run ended, `checkpoint.advance(segment)`
  captures the next checkpoint in the chain, and checkpoints
  serialise with `to_dict` and `Checkpoint.from_dict`, unknown
  fields rejected.
- `resume_contract(checkpoint)` is a trajectory contract over the
  resumed segment. The first step must start from the checkpoint
  state, key for key and type for type, apart from named volatile
  keys, and each later step must start where the previous ended.
  In global index mode the first resumed index must be exactly
  the checkpoint next step, lower is a replay and higher is a
  skip; local mode offsets runner indexes that restart at zero.
- Budget and effect history carry across the restart. Token, cost,
  and step caps are whole-run totals with checkpoint spend
  included, cumulative counters recorded in step arguments must
  agree with checkpoint plus segment, and a step must not
  re-issue an idempotency key the checkpoint says already stood
  unless that key is declared safe to replay. A step recording a
  different run id is a finding. `check_resume` grades a recorded
  resumed segment without re-running it.
- `check_resume_equivalence` grades the whole split: the
  checkpoint must match where the first segment ended in state,
  counters, effect keys, and next step, and the resumed segment
  must continue it. `verify_checkpoint_chain` grades a chain for
  broken links, forgotten effects, and counters going backwards.
  The fingerprint is tamper evidence, not a signature; that limit
  is stated in the module and the README.
- CLI gains `checkpoint` and `resume` commands for trace and
  checkpoint JSON files, with `--max-total-tokens`,
  `--max-total-cost-usd`, `--max-total-steps`, `--volatile-keys`,
  `--allow-replay`, `--index-mode`, and `--json`. Exit code is 1
  on an error finding. The demo gains a resume section.
- Seeded example in `examples/resume.py`: a restart restoring
  balance 100 instead of the checkpointed 60 rolls back, the exact
  resume stands, and the split run grades equivalent. The seeded
  cases catch 12 planted resume faults, 0 false positives on 12
  clean near misses. The benchmark gains a resume effect replay
  scenario, now 17 faulty and 11 clean.
- 64 new tests, 482 total.

## 0.10.0, 2026-12-26

Delegation contracts: authority may only narrow as work is handed
down.

- `DelegationGrant` names one actor's authority: allowed tools,
  denied tools, step, token, and cost caps, the deepest delegation
  level permitted, and an optional expiry in graded steps.
  `grant.attenuate(...)` derives a child grant that is narrower by
  construction, inherits what is not overridden, unions denied
  tools instead of replacing them, and raises at construction time
  on anything wider. Grants serialise with `to_dict` and
  `DelegationGrant.from_dict`, and unknown fields are rejected.
- `delegation_contract(root_grant)` is a trajectory contract over
  the delegation tree. Delegation steps carry the delegatee and
  child grant in their arguments; every step names its actor, with
  no actor meaning the root. Attenuation is checked on the trace,
  where construction-time checks never ran: child tools must be a
  subset, denied tools a superset, caps and the depth cap must not
  rise, a finite cap must not become uncapped, and a child grant
  must not outlive its parent deadline.
- Child caps are reservations against the parent envelope, not
  just numbers smaller than the parent cap. Sibling grants are
  checked against what is left after earlier siblings reserved
  their share, so two children cannot each be promised most of one
  budget, and the second promise fails at the delegation step
  before either child spends anything. The parent cannot spend
  budget reserved for a child, child spend rolls up into every
  ancestor, and unspent reservation is not released mid-run
  because the child may still act.
- Runtime scope is attributed per actor: unknown actors, tools
  outside the grant, denied tools, expired grants, grandchildren
  past the depth cap, self-delegation, actor redefinition, and
  malformed delegation records are findings. Delegating is
  governed by the depth cap rather than the tool list, and naming
  the delegate tool in denied tools blocks it. An identical
  re-delegation is a retry that keeps the original issue step, so
  it cannot extend expiry. `check_delegation` grades a recorded
  run, trace, or record list without re-running anything and
  reports per-actor own and subtree spend.
- CLI gains a `delegation` command for trace files, with
  `--tools`, `--denied-tools`, `--max-steps`, `--max-tokens`,
  `--max-cost-usd`, `--max-depth`, `--expires-after-steps`,
  `--delegate-tools`, and `--json`. Exit code is 1 on an error
  finding. The demo gains a delegation section.
- Seeded example in `examples/delegation.py`: a research child
  reaching for the mail tool rolls back, the same child searching
  inside its grant stands, and two siblings each promised 700 of
  1,000 tokens fail at the second delegation. The seeded cases
  catch 10 planted authority faults, 0 false positives on 10 clean
  near misses. The benchmark gains a delegation scope escalation
  scenario, now 16 faulty and 10 clean.
- 63 new tests, 418 total.

## 0.9.0, 2026-12-26

Provenance contracts: untrusted flow must not reach privileged tools.

- `no_untrusted_flow(sources, sinks, sanitizers, approvals)` is a
  trajectory contract over where values came from, not what they
  are. A source tool introduces the label and the values it writes
  into state are fingerprinted. A sink tool that runs while the
  label is live fails, whether or not the payload is visible in
  its arguments, because a model can act on text it read without
  copying it. Every state can be legal and the flow still be the
  harm, which no balance invariant can see.
- Sanitizers transform and approvals declassify, and the two are
  kept apart. A sanitizer clears the label only when the
  fingerprinted values no longer stand verbatim in state, so a
  no-op sanitizer that leaves the payload byte-identical does not
  clear. An approval clears label and value memory outright, for
  validators and human sign-off where the exact value passes
  through unchanged. A later source step re-taints. A tool cannot
  sanitize or approve its own privileged call in the same step,
  and a tool that is both source and sink is not condemned by its
  own output.
- Value flow stands beside label flow. A fingerprinted source
  value found in a sink step's arguments, or in a state key the
  sink step writes, fails even after a sanitizer cleared the
  label, because the original text was reintroduced. Matching is
  exact after whitespace normalisation, including a payload
  embedded in a larger string, nested arguments, and long integer
  ids. Short or common values are not fingerprinted and the
  report counts them. Findings carry a short hash fingerprint and
  the matched argument path, never the payload itself.
- `check_provenance` grades a recorded run, trace, or record list
  without re-running anything, reporting every sink firing as
  violated, cleared, or clean. Contracts serialise with `to_dict`
  and `ProvenanceContract.from_dict`, and compose like any other
  trajectory contract.
- CLI gains a `provenance` command for trace files, with
  `--sources`, `--sinks`, `--sanitizers`, `--approvals`, `--label`,
  and `--min-length`, plus `--json`. Exit code is 1 on a violated
  flow. The demo gains a provenance section.
- Seeded example in `examples/provenance.py`: page text steering
  the mail tool rolls back, a real summarize step lets the send
  stand, and a no-op summarizer does not clear. The seeded cases
  catch 8 planted flows, 0 false positives on 8 clean near
  misses. The benchmark gains a fetched page text reaching the
  mail tool scenario, now 15 faulty and 9 clean.
- 43 new tests, 355 total.

## 0.8.0, 2026-12-25

Contract composition: alternatives, quorums, and guarded rules.

- `all_of`, `any_of`, `none_of`, `at_least(k, ...)`,
  `exactly_one`, and `implies(guard, requirement)` build one
  contract out of others. A plain contract list can only demand
  that every rule pass, which blocks legitimate alternative
  paths such as a refund on a manager override alone. The
  factories dispatch on their children: step contracts compose
  into a step contract in the same phase, trajectory contracts
  into a trajectory contract, and composites nest. A composite
  drops into the runner, coverage, fuzzing, and minimisation
  like any other contract.
- Failure messages name every child that failed and why. Every
  child is evaluated with no short circuit. Child severity is
  ignored inside a composite; the composite severity decides
  whether the runner blocks.
- Mixed phases and mixed step and trajectory children raise at
  construction time instead of grading a child against the
  wrong input. A child predicate that raises counts as that
  child failing, and the negative forms fail on unknown ground:
  `none_of`, `exactly_one`, and an `implies` guard cannot prove
  something did not happen with a crashed predicate, so a
  broken guard never waives its requirement.
- `explain` returns the pass and fail tree for a composite, so
  a rejected alternative path can be read instead of guessed at.
- Seeded example in `examples/compose.py` and a composition
  section in the CLI demo: 8 planted composites fail as
  required, 0 false positives on 8 clean near misses. The
  benchmark gains a refund with neither approval path scenario,
  now 14 faulty and 8 clean.
- 37 new tests, 312 total.

## 0.7.0, 2026-12-25

Temporal deadline contracts.

- `tool_within`, `state_within`, `responds_within`, and
  `tool_by_tokens` are liveness contracts with a bound: a plan
  inside the first steps, an approval state by a step, a receipt
  within steps of every charge, approval before token spend
  passes a bound. Each returns a `Deadline`, which is a
  trajectory contract, so the runner grades it after every step.
- A deadline is pending, satisfied, or violated, and pending is
  not a violation. The contract fails only at the first step
  that proves the bound was missed, so a loop is allowed to run
  while its obligation is still open and stops at the confirming
  step instead of the budget limit. A response exactly on its
  due step is on time. One response may satisfy several open
  obligations, a response before the trigger counts for nothing,
  and a trigger that never fires is reported vacuous.
  `state_within` keeps types distinct. `tool_by_tokens` counts
  the satisfying step itself and landing exactly on the bound
  passes.
- `check_deadlines` grades a recorded run, trace, or record list
  without re-running anything, reporting pending as pending.
  With `finished=True`, an obligation still open at the end of a
  completed run counts as missed. Deadlines serialise with
  `to_dict` and `Deadline.from_dict`.
- CLI gains a `deadlines` command for trace files, with
  repeatable `--tool-within`, `--responds`, `--state-within`,
  and `--tool-by-tokens` specs, plus `--finished` and `--json`.
  Exit code is 1 on a violated deadline. The demo gains a
  deadline section.
- Seeded example in `examples/deadline.py`: a charge with no
  receipt stops at step 3 after 2,000 tokens charged. The seeded
  cases detect 8 planted misses, 0 false positives on 8 clean
  trajectories. The benchmark gains a missed receipt deadline
  scenario, now 13 faulty and 7 clean.
- 32 new tests, 275 total.

## 0.6.0, 2026-12-25

Stall and cycle detection.

- `no_state_cycle` is a trajectory contract that fails when one
  state fingerprint stands more times than the allowance (default
  2, so one revisit is tolerated and the third standing fails).
  It catches self-loops and oscillations whatever tools produce
  them, including alternating tools that `no_repeated_tool`
  cannot see. `ignore_keys` excludes volatile fields such as
  timestamps that would otherwise hide a cycle. Fingerprints
  ignore dict order and keep types distinct.
- `no_tool_cycle` fails when a tool sequence of period 2 to 4
  repeats consecutively, even while the state keeps changing.
  With a `progress_key`, only cycles where that key does not move
  fail, so a refinement loop that is improving passes.
- `detect_stalls` grades a recorded run, trace, or record list
  without re-running anything: state cycle and tool cycle
  findings, distinct states, novelty rate, longest run with no
  new state, and spend on steps returning to a state already
  stood in. A tool cycle with no progress key named is a warning,
  not an error, because iterative refinement is legitimate.
- CLI gains a `stall` command for trace files, with
  `--ignore-keys`, `--progress-key`, `--max-repeats`, and
  `--json`. Exit code is 1 when the run is stalled. The demo
  gains a stall section.
- Seeded example in `examples/stall.py`: an alternating loop
  burns its full 10,000 token budget under a repetition contract
  alone and stops at step 4 with the cycle contract added. The
  seeded cases detect 7 planted stalls, 0 false positives on 8
  clean trajectories. The benchmark gains an alternating-loop
  scenario, now 12 faulty and 6 clean.
- 26 new tests, 243 total.

## 0.5.0, 2026-12-25

Contract gap fuzzing.

- `fuzz_contracts(contracts, seed_states, forbidden)` mutates seed
  states and reports each candidate the forbidden-state oracle
  condemns but every contract accepts: a contract gap with a
  concrete reproducer. Systematic single mutations run first (key
  removal, boolean flip, numeric boundaries, string and container
  variants, type swaps, unexpected key), then seeded random
  multi-mutations up to the candidate budget. Same seed, same report.
- `fuzz_trajectory` does the same over record lists: records
  dropped, duplicated, swapped, renamed, arguments and resulting
  states mutated, token counts blown up.
- Findings are shrunk before reporting, keys or records removed and
  values simplified while the smaller input is still forbidden and
  still passes, so reproducers are 1-minimal for removal. Distinct
  shrunk gaps are reported once, up to `max_findings`.
- Grading mirrors the runner and never re-runs the step function.
  Warn-severity contracts do not close a gap. An oracle that raises
  counts as an oracle error, never as a finding. Reports separate
  blocked forbidden candidates from gaps and say when the budget or
  the candidate space ran out.
- Seeded example in `examples/fuzz.py` and a fuzzing section in the
  CLI demo: 7 planted gaps detected, 0 false positives on 6 clean
  contract sets, via `seeded_fuzz_cases` and `evaluate_fuzzer`.
- 26 new tests, 217 total.

## 0.4.0, 2026-12-25

Exactly-once effect contracts and replay safety.

- `exactly_once(tool)` and `idempotent_effects(tools)` are trajectory
  contracts that fail a run when a side effect applies twice: same
  idempotency key and arguments on a tool that does not dedupe by
  key, one key reused with different arguments, a repeated unkeyed
  call, or a missing required key. A same-key retry on a tool
  declared key-aware is a safe retry, and same arguments under
  different keys are two intended effects.
- `effect_ledger` grades a recorded run, trace, or raw record list
  without re-running anything. `replay_safety` answers the stricter
  question of whether a trace could be replayed without repeating
  an effect, which needs every effect keyed and key-aware.
- Effects are fingerprinted from tool and arguments with dict order
  ignored and types kept distinct, so 1, 1.0, True, and "1" differ.
  The key field and named volatile fields are excluded.
- Denied, violated, and errored steps are excluded by default since
  their state never stood. `include_statuses` overrides that when a
  violated step may still have fired its external effect.
- CLI gains an `effects` command for trace files, with `--tools`,
  `--key-aware`, `--require-key`, `--replay`, and `--json`. Exit
  code is 1 when error findings exist.
- Seeded example in `examples/idempotency.py`: 8 planted faults
  detected, 0 false positives on 8 clean cases. The benchmark gains
  a duplicate-charge scenario, now 11 faulty and 5 clean.
- 35 new tests, 191 total.

## 0.3.0, 2026-12-25

Contract coverage reporting.

- `contract_coverage` grades recorded traces against a contract set
  and reports each contract as violated, exercised, passed, vacuous,
  or never checked, with check, pass, failure, and probe counts and
  the first failure location.
- Vacuity is tested by perturbation probing: checked states varied
  one key at a time, checked trajectory prefixes one record at a
  time. A contract no perturbation can fail only passed vacuously.
  Probing limits are documented: a present but always false guard
  flag probes as exercised, an absent guard key reports vacuous.
- Grading mirrors the runner and never re-runs the step function.
  Denied and errored steps do not count their postconditions or
  trajectory contracts as checked.
- `suite_coverage` reports which contracts an eval suite targets,
  which it never targets, and case names matching no current
  contract.
- Seeded example in `examples/coverage.py` and a coverage section in
  the CLI demo. 27 new tests, 156 total.

## 0.2.0, 2026-12-24

Counterexample minimisation.

- `minimize_counterexample` shrinks a failing trace to a verified
  1-minimal reproducer: delta debugging style step removal, then
  state key removal and value simplification on the violating step.
- Reproduction requires the same failure signature (contract, phase,
  message template with numbers normalised), so deleting the failing
  key does not count as reproducing the original bug.
- `compile_minimized` turns the shrunk trace into one small
  regression eval case. `evaluate_minimizer` reports totals over
  labelled cases and counts failures instead of dropping them.
- Minimisation grades recorded states and never re-runs the step
  function, so it is deterministic and repeats no side effects.
- 25 new tests, 129 total.

## 0.1.0, 2026-12-24

First release.

- Step contracts: preconditions, postconditions, invariants, with
  fail-closed predicates and warn severity.
- Trajectory contracts: tool ordering, repetition limits, per-tool caps,
  monotonic progress, final state, token totals.
- Budget governor: steps, tokens, cost, wall time, and per-tool caps,
  with allow, warn, and deny decisions made before charging.
- Verified rollback to the last checkpoint that passed, plus an optional
  repair callback whose output must pass the contracts to be accepted.
- Eval compiler: failure traces become regression eval cases and JSON
  suites.
- Trajectory diff: first divergence, tool changes, state changes, budget
  deltas, violation deltas, similarity.
- CLI with demo, bench, compile, and diff commands.
- Seeded fault benchmark: 10 faulty scenarios, 4 clean scenarios,
  deterministic and synthetic.
- 104 unit tests, standard library only.
