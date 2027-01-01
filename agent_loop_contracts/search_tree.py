"""Search tree contracts.

Tree search over model proposals, the Monte Carlo tree
search family behind a large share of reasoning-time
compute, fails quietly. The exploration bonus is
recomputed from visit counts at every selection, so an
off-by-one in the parent count or a logarithm taken of
the wrong total changes which branch gets explored and
nothing downstream notices. A backup that writes the
maximum reward instead of the mean inflates a branch
every time it is visited. A child expanded under a
terminal node, a second child carrying the same action,
or a state that repeats an ancestor turns the tree into
a graph with a cycle in it. And the final choice is
often read off by a different rule than the one the run
declared, most visits in the write-up and highest mean
in the code, so the branch that ships is not the branch
the search actually preferred.

The mechanism here is an open, expand, select,
simulate, and finish record stream checked against a
declared policy. The policy requires the exploration
constant and the simulation budget, because a search
gate is meaningless without the rule that picks the
next branch and the budget that bounds the search.
Selection scores recompute from recorded visits and
value sums under the declared mode: UCB, where an
unvisited child scores infinity and must be taken
before any visited sibling, or PUCT, where a declared
prior weights the bonus and sibling priors must sum to
at most one. A select record must name the argmax
child under the declared tie break, must be based on
the current simulation count so a stale selection made
against older statistics is refused, and stays pending
until a simulation through that parent follows it, so
the branch that was selected is the branch that gets
the rollout. A simulation record carries the path from
the root and one reward; the path must follow parent
links, must take the argmax child at every expanded
node it passes, must stop at a leaf or a terminal node,
and the reward backs up along the path with the
declared discount, visits rising by one and value sums
by the discounted reward, so claimed visits, value
sums, and mean values recompute instead of being
trusted. Expansion refuses a terminal parent, a
duplicate action among siblings, a state hash that
repeats an ancestor, and any node past the declared
depth, branching, or node caps. Finish must name a
root child, after the declared minimum simulations and
with every root child visited, and the named child must
be the winner under the declared final rule, most
visits or highest mean value, with the claimed margin
recomputed against the runner-up. When the policy
requires a decisive finish, the winner must be out of
reach of the remaining budget: a visits leader the
runner-up could still catch, or a mean leader the
runner-up could still pass by taking every remaining
simulation at the maximum reward, is refused as not
decisive instead of reported as settled.

``SearchPolicy`` declares the gate. Policies serialise
with ``to_dict`` and ``from_dict``, unknown fields
rejected, fingerprint verified against contents.

``SearchLedger`` is the live gate. ``verify_open``,
``verify_expand``, ``verify_select``,
``verify_simulation``, and ``verify_finish`` check one
record and either accept it, advancing the tree, or
refuse it naming every break found. The ``audit_``
variants run the same checks without mutating anything,
pending selections included.

``check_search_tree`` grades a recorded run, trace, or
record list after the fact. Records name
``search_open``, ``search_expand``, ``search_select``,
``search_simulation``, or ``search_finish``, or carry an
``action`` of open, expand, select, simulate, or finish
in ``args``, nested under ``args["search"]`` or flat.
Findings name the failure, and ``search_tree_contract``
packages the grading as a trajectory contract.

Honest limits. These contracts grade recorded node ids,
actions, priors, paths, and rewards, not the states or
the model behind them. A reward inside the declared
bounds can still be wrong, a prior can be invented, and
a state hash only proves the record named the same
string, not that two states were equal. The selection
rule is one declared variant: searches that add virtual
loss for parallel rollouts, widen progressively, or
reuse a transposition table will not match, and the
argmax rule refuses exploration schemes that
deliberately sample a non-argmax child. The decisive
bound is optimistic for the runner-up, so it can refuse
a finish whose winner would in fact have held. Nothing
here judges whether the exploration constant, budget,
or reward shaping were well chosen, or whether the
chosen branch is good; finish means the recorded
evidence met the declared gate, not that the answer is
right.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass
from typing import Any, Optional

from .contracts import TrajectoryContract
from .idempotency import _canonical, _field, _records_of

SELECTION_MODES = ("ucb", "puct")
FINAL_RULES = ("most_visits", "highest_q")
TIE_BREAKS = ("first_expanded", "lowest_id")


def _is_number(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _fingerprint(contents: dict) -> str:
    return hashlib.sha256(
        repr(_canonical(contents)).encode("utf-8")
    ).hexdigest()[:16]


def ucb_score(q_value: float, child_visits: int,
              parent_visits: int,
              exploration_c: float) -> float:
    """The UCB score one child carries at selection.

    An unvisited child scores infinity, so it is taken
    before any visited sibling. Otherwise the score is
    the mean value plus the exploration constant times
    the square root of log parent visits over child
    visits.
    """
    if child_visits <= 0:
        return math.inf
    return q_value + exploration_c * math.sqrt(
        math.log(max(parent_visits, 1)) / child_visits)


def puct_score(q_value: float, child_visits: int,
               parent_visits: int, exploration_c: float,
               prior: float) -> float:
    """The PUCT score one child carries at selection.

    The mean value plus the exploration constant times
    the prior times the square root of parent visits,
    over one plus child visits. An unvisited child
    scores finitely, weighted by its prior.
    """
    return q_value + exploration_c * prior * math.sqrt(
        max(parent_visits, 0)) / (1 + child_visits)


@dataclass(frozen=True)
class SearchPolicy:
    """The declared search gate.

    ``exploration_c`` and ``max_simulations`` are
    required. ``selection_mode`` is ``ucb`` or ``puct``.
    ``reward_min`` and ``reward_max`` bound every
    simulation reward, and ``discount`` shrinks a reward
    as it backs up toward the root. ``max_depth``,
    ``max_nodes``, and ``max_branching`` cap the tree
    shape. ``final_rule`` is ``most_visits`` or
    ``highest_q``, ``tie_break`` is ``first_expanded`` or
    ``lowest_id``, and ``min_simulations_to_finish``
    floors the evidence a finish needs.
    ``require_decisive`` holds the winner out of reach
    of the remaining budget, and
    ``require_all_root_children_visited`` refuses a
    finish while a root child was never tried.
    ``enforce_selection`` holds every simulation path to
    the argmax child at each expanded node.
    ``allow_rollout_from_expanded`` permits a simulation
    to stop at an expanded non-terminal node.
    ``forbid_ancestor_state`` refuses a child whose
    state hash repeats an ancestor.
    ``claim_tolerance`` is the relative tolerance for
    recomputed claims.
    """

    exploration_c: float
    max_simulations: int
    selection_mode: str = "ucb"
    reward_min: float = 0.0
    reward_max: float = 1.0
    discount: float = 1.0
    max_depth: Optional[int] = None
    max_nodes: Optional[int] = None
    max_branching: Optional[int] = None
    final_rule: str = "most_visits"
    tie_break: str = "first_expanded"
    min_simulations_to_finish: int = 1
    require_decisive: bool = False
    require_all_root_children_visited: bool = True
    enforce_selection: bool = True
    allow_rollout_from_expanded: bool = False
    forbid_ancestor_state: bool = True
    claim_tolerance: float = 1e-6

    def __post_init__(self):
        if not _is_number(self.exploration_c) \
                or self.exploration_c <= 0:
            raise ValueError(
                "exploration_c must be a number > 0")
        if not _is_int(self.max_simulations) \
                or self.max_simulations < 1:
            raise ValueError(
                "max_simulations must be an integer >= 1")
        if self.selection_mode not in SELECTION_MODES:
            raise ValueError(
                "selection_mode must be one of %r"
                % (SELECTION_MODES,))
        for name in ("reward_min", "reward_max"):
            if not _is_number(getattr(self, name)):
                raise ValueError(
                    "%s must be a number" % name)
        if self.reward_min > self.reward_max:
            raise ValueError(
                "reward_min must not exceed reward_max")
        if not _is_number(self.discount) \
                or not 0 < self.discount <= 1:
            raise ValueError(
                "discount must be a number in (0, 1]")
        for name in ("max_depth", "max_nodes",
                     "max_branching"):
            value = getattr(self, name)
            if value is not None and (
                    not _is_int(value) or value < 1):
                raise ValueError(
                    "%s must be an integer >= 1 or None"
                    % name)
        if self.final_rule not in FINAL_RULES:
            raise ValueError(
                "final_rule must be one of %r"
                % (FINAL_RULES,))
        if self.tie_break not in TIE_BREAKS:
            raise ValueError(
                "tie_break must be one of %r"
                % (TIE_BREAKS,))
        if not _is_int(self.min_simulations_to_finish) \
                or self.min_simulations_to_finish < 1:
            raise ValueError(
                "min_simulations_to_finish must be an "
                "integer >= 1")
        for name in ("require_decisive",
                     "require_all_root_children_visited",
                     "enforce_selection",
                     "allow_rollout_from_expanded",
                     "forbid_ancestor_state"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError("%s must be a bool" % name)
        if not _is_number(self.claim_tolerance) \
                or self.claim_tolerance < 0:
            raise ValueError(
                "claim_tolerance must be a number >= 0")

    def _contents(self) -> dict:
        return {
            "exploration_c": self.exploration_c,
            "max_simulations": self.max_simulations,
            "selection_mode": self.selection_mode,
            "reward_min": self.reward_min,
            "reward_max": self.reward_max,
            "discount": self.discount,
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
            "max_branching": self.max_branching,
            "final_rule": self.final_rule,
            "tie_break": self.tie_break,
            "min_simulations_to_finish":
                self.min_simulations_to_finish,
            "require_decisive": self.require_decisive,
            "require_all_root_children_visited":
                self.require_all_root_children_visited,
            "enforce_selection": self.enforce_selection,
            "allow_rollout_from_expanded":
                self.allow_rollout_from_expanded,
            "forbid_ancestor_state":
                self.forbid_ancestor_state,
            "claim_tolerance": self.claim_tolerance,
        }

    def to_dict(self) -> dict:
        contents = self._contents()
        contents["fingerprint"] = _fingerprint(contents)
        return contents

    @classmethod
    def from_dict(cls, data: dict) -> "SearchPolicy":
        if not isinstance(data, dict):
            raise ValueError("policy must be a dict")
        defaults = cls(exploration_c=1.0,
                       max_simulations=1)._contents()
        unknown = set(data) - set(defaults) \
            - {"fingerprint"}
        if unknown:
            raise ValueError(
                "unknown policy field(s): %s"
                % ", ".join(sorted(unknown)))
        for name in ("exploration_c", "max_simulations"):
            if name not in data:
                raise ValueError("policy needs %s" % name)
        contents = {name: data.get(name, defaults[name])
                    for name in defaults}
        fingerprint = data.get("fingerprint")
        if fingerprint is not None and fingerprint != \
                _fingerprint(contents):
            raise ValueError(
                "policy fingerprint does not match its "
                "contents")
        return cls(**contents)


@dataclass(frozen=True)
class SearchFinding:
    kind: str
    message: str
    step_index: Optional[int] = None
    node_id: Optional[str] = None
    tool: Optional[str] = None
    severity: str = "error"

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "message": self.message,
                "step_index": self.step_index,
                "node_id": self.node_id,
                "tool": self.tool,
                "severity": self.severity}


@dataclass(frozen=True)
class SearchDecision:
    """The verdict for one search record."""

    allowed: bool
    kind: str
    message: str
    findings: tuple = ()
    at: Optional[int] = None
    node_id: Optional[str] = None
    root_id: Optional[str] = None
    nodes: int = 0
    simulations: int = 0
    depth: Optional[int] = None
    visits: Optional[int] = None
    q_value: Optional[float] = None
    score: Optional[float] = None
    chosen_child: Optional[str] = None
    margin: Optional[float] = None
    finished: bool = False
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0

    def to_dict(self) -> dict:
        return {"allowed": self.allowed,
                "kind": self.kind,
                "message": self.message,
                "findings": [f.to_dict()
                             for f in self.findings],
                "at": self.at,
                "node_id": self.node_id,
                "root_id": self.root_id,
                "nodes": self.nodes,
                "simulations": self.simulations,
                "depth": self.depth,
                "visits": self.visits,
                "q_value": self.q_value,
                "score": self.score,
                "chosen_child": self.chosen_child,
                "margin": self.margin,
                "finished": self.finished,
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected}


@dataclass
class SearchReport:
    verdict: str
    findings: tuple = ()
    records_checked: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    openings: int = 0
    expansions: int = 0
    selections: int = 0
    simulations: int = 0
    finishes: int = 0
    nodes: int = 0
    chosen_child: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.verdict == "ok" and not any(
            f.severity == "error" for f in self.findings)

    @property
    def errors(self) -> list:
        return [f for f in self.findings
                if f.severity == "error"]

    def kinds(self) -> list:
        return [f.kind for f in self.findings]

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "ok": self.ok,
                "findings": [f.to_dict()
                             for f in self.findings],
                "records_checked": self.records_checked,
                "records_accepted": self.records_accepted,
                "records_rejected": self.records_rejected,
                "openings": self.openings,
                "expansions": self.expansions,
                "selections": self.selections,
                "simulations": self.simulations,
                "finishes": self.finishes,
                "nodes": self.nodes,
                "chosen_child": self.chosen_child}

    def summary(self) -> str:
        lines = [
            "verdict: %s" % self.verdict,
            "records checked: %d, accepted: %d, "
            "rejected: %d" % (self.records_checked,
                               self.records_accepted,
                               self.records_rejected),
            "openings: %d, expansions: %d, selections: "
            "%d, simulations: %d, finishes: %d, nodes: "
            "%d, chosen child: %s"
            % (self.openings, self.expansions,
               self.selections, self.simulations,
               self.finishes, self.nodes,
               self.chosen_child),
        ]
        for finding in self.findings:
            lines.append("  step %s [%s/%s] %s" % (
                finding.step_index, finding.severity,
                finding.kind, finding.message))
        return "\n".join(lines)


def _empty_state() -> dict:
    return {"root": None, "nodes": {}, "simulations": 0,
            "pending": {}, "finished": False,
            "chosen": None}


def _q(node: dict) -> float:
    if node["visits"] <= 0:
        return 0.0
    return node["value_sum"] / node["visits"]


class SearchLedger:
    """The live gate for search tree records.

    Every method takes the current step index as ``at``;
    the clock only moves forward. The ledger holds the
    tree with each node's parent, action, prior, depth,
    visits, and value sum, the simulation count, any
    pending selections, and the finish state.
    """

    def __init__(self, policy: SearchPolicy):
        if not isinstance(policy, SearchPolicy):
            raise ValueError(
                "policy must be a SearchPolicy")
        self.policy = policy
        self._state = _empty_state()
        self._last_step: Optional[int] = None
        self.checked = 0
        self.accepted = 0
        self.rejected = 0
        self.openings = 0
        self.expansions = 0
        self.selections = 0
        self.simulations_done = 0
        self.finishes = 0

    def _decision(self, allowed, kind, message, state,
                  node_id=None, **kw):
        node = state["nodes"].get(node_id) \
            if node_id else None
        defaults = {
            "node_id": node_id,
            "root_id": state["root"],
            "nodes": len(state["nodes"]),
            "simulations": state["simulations"],
            "depth": node["depth"] if node else None,
            "visits": node["visits"] if node else None,
            "q_value": _q(node) if node else None,
            "chosen_child": state["chosen"],
            "finished": state["finished"],
            "records_checked": self.checked,
            "records_accepted": self.accepted,
            "records_rejected": self.rejected,
        }
        defaults.update(kw)
        return SearchDecision(
            allowed=allowed, kind=kind, message=message,
            **defaults)

    def _close(self, claimed, actual) -> bool:
        if isinstance(claimed, (int, float)) \
                and not isinstance(claimed, bool) \
                and math.isinf(claimed):
            return math.isinf(actual) \
                and (claimed > 0) == (actual > 0)
        return _is_number(claimed) and abs(
            claimed - actual) <= max(
                self.policy.claim_tolerance,
                self.policy.claim_tolerance * abs(actual))

    def _run(self, at, evaluate, counter, node_id=None,
             audit=False):
        """Gate one record through an evaluator.

        The evaluator works on a deep copy of the tree
        and returns findings and an info dict for the
        decision. Audit runs change nothing, counters
        and clock included.
        """
        if not _is_int(at) or at < 0:
            raise ValueError(
                "at must be an integer step >= 0")
        if audit:
            state = copy.deepcopy(self._state)
            findings, info = evaluate(state)
            info.pop("message", None)
            allowed = not findings
            return self._decision(
                allowed,
                "ok" if allowed else findings[0].kind,
                "audit: record would be %s"
                % ("accepted" if allowed else "refused"),
                state, node_id=node_id, at=at,
                findings=tuple(findings), **info)
        self.checked += 1
        if self._last_step is not None \
                and at < self._last_step:
            self.rejected += 1
            finding = SearchFinding(
                "step_regression",
                "step %d follows step %d; the clock only "
                "moves forward" % (at, self._last_step),
                step_index=at, node_id=node_id)
            return self._decision(
                False, finding.kind, finding.message,
                self._state, node_id=node_id, at=at,
                findings=(finding,))
        self._last_step = at
        state = copy.deepcopy(self._state)
        findings, info = evaluate(state)
        if findings:
            self.rejected += 1
            return self._decision(
                False, findings[0].kind,
                findings[0].message, self._state,
                node_id=node_id, at=at,
                findings=tuple(findings), **info)
        self._state = state
        self.accepted += 1
        setattr(self, counter, getattr(self, counter) + 1)
        return self._decision(
            True, "ok", info.pop("message", "accepted"),
            self._state, node_id=node_id, at=at, **info)

    def _score(self, state, parent_id, child_id) -> float:
        parent = state["nodes"][parent_id]
        child = state["nodes"][child_id]
        if self.policy.selection_mode == "puct":
            return puct_score(
                _q(child), child["visits"],
                parent["visits"],
                self.policy.exploration_c,
                child["prior"] or 0.0)
        return ucb_score(
            _q(child), child["visits"], parent["visits"],
            self.policy.exploration_c)

    def _argmax_child(self, state, parent_id):
        """The child selection must take, and its score."""
        children = state["nodes"][parent_id]["children"]
        if not children:
            return None, None
        scored = [(child, self._score(state, parent_id,
                                       child))
                  for child in children]
        best = max(score for _child, score in scored)
        tied = [child for child, score in scored
                if score == best]
        if self.policy.tie_break == "lowest_id":
            winner = sorted(tied)[0]
        else:
            winner = tied[0]
        return winner, best

    def _gate_open(self, add, state):
        """Common preconditions past the opening."""
        if state["root"] is None:
            add("search_not_opened",
                "record arrives before the search was "
                "opened; there is no tree to grade it "
                "against")
            return False
        if state["finished"]:
            add("search_finished",
                "record arrives after the search "
                "finished with child %r; a finished "
                "search does not grow"
                % (state["chosen"],))
            return False
        return True

    # Opening records.

    def _evaluate_open(self, at, root_id, meta):
        findings = []

        def add(kind, message, node_id=None):
            findings.append(SearchFinding(
                kind, message, step_index=at,
                node_id=node_id or root_id))

        def evaluate(state):
            if state["root"] is not None:
                add("duplicate_root",
                    "search already opened at root %r; a "
                    "second root would orphan the tree"
                    % (state["root"],))
            if not isinstance(root_id, str) or not root_id:
                add("invalid_node_id",
                    "root id %r is not a non-empty name"
                    % (root_id,))
            state_hash = meta.get("state_hash")
            if state_hash is not None and (
                    not isinstance(state_hash, str)
                    or not state_hash):
                add("invalid_state_hash",
                    "root state hash %r is not a "
                    "non-empty string" % (state_hash,))
            terminal = meta.get("terminal", False)
            if not isinstance(terminal, bool):
                add("invalid_terminal",
                    "root terminal flag %r is not a bool"
                    % (terminal,))
                terminal = False
            if findings:
                return findings, {}
            state["root"] = root_id
            state["nodes"][root_id] = {
                "parent": None, "action": None,
                "prior": None, "state_hash": state_hash,
                "terminal": terminal, "depth": 0,
                "children": [], "visits": 0,
                "value_sum": 0.0}
            return findings, {
                "message": "opened search at root %r"
                           % root_id}

        return evaluate

    def verify_open(self, at, root_id, **meta):
        return self._run(
            at, self._evaluate_open(at, root_id, meta),
            "openings", node_id=root_id)

    def audit_open(self, at, root_id, **meta):
        return self._run(
            at, self._evaluate_open(at, root_id, meta),
            "openings", node_id=root_id, audit=True)

    # Expansion records.

    def _evaluate_expand(self, at, parent_id, node_id,
                         action, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(SearchFinding(
                kind, message, step_index=at,
                node_id=node_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            parent = state["nodes"].get(parent_id)
            if parent is None:
                add("unknown_parent",
                    "parent %r is not in the tree"
                    % (parent_id,))
            if not isinstance(node_id, str) or not node_id:
                add("invalid_node_id",
                    "node id %r is not a non-empty name"
                    % (node_id,))
            elif node_id in state["nodes"]:
                add("duplicate_node",
                    "node %r already exists; expanding it "
                    "again would rewrite its statistics"
                    % node_id)
            if not isinstance(action, str) or not action:
                add("invalid_action",
                    "action %r is not a non-empty name"
                    % (action,))
            prior = meta.get("prior")
            if prior is not None and (
                    not _is_number(prior)
                    or not 0 <= prior <= 1):
                add("invalid_prior",
                    "node %r claims prior %r; it must be "
                    "a number in [0, 1]"
                    % (node_id, prior))
                prior = None
            if policy.selection_mode == "puct" \
                    and prior is None:
                add("missing_prior",
                    "node %r declares no prior under "
                    "PUCT selection; its bonus is "
                    "undefined" % (node_id,))
            state_hash = meta.get("state_hash")
            if state_hash is not None and (
                    not isinstance(state_hash, str)
                    or not state_hash):
                add("invalid_state_hash",
                    "node %r state hash %r is not a "
                    "non-empty string"
                    % (node_id, state_hash))
                state_hash = None
            terminal = meta.get("terminal", False)
            if not isinstance(terminal, bool):
                add("invalid_terminal",
                    "node %r terminal flag %r is not a "
                    "bool" % (node_id, terminal))
                terminal = False
            depth = None
            if parent is not None:
                depth = parent["depth"] + 1
                if parent["terminal"]:
                    add("expand_terminal_node",
                        "parent %r is terminal; a finished "
                        "branch does not grow children"
                        % (parent_id,))
                if parent_id in state["pending"]:
                    add("expand_after_pending_selection",
                        "parent %r has a pending selection "
                        "of %r; expanding now changes the "
                        "set that selection was made over"
                        % (parent_id,
                           state["pending"][parent_id]))
                siblings = [state["nodes"][child]
                            for child in parent["children"]]
                if isinstance(action, str) and any(
                        sib["action"] == action
                        for sib in siblings):
                    add("duplicate_action",
                        "parent %r already has a child "
                        "for action %r; one action, one "
                        "branch" % (parent_id, action))
                if policy.max_depth is not None \
                        and depth > policy.max_depth:
                    add("depth_exceeded",
                        "node %r would sit at depth %d "
                        "past the declared maximum %d"
                        % (node_id, depth,
                           policy.max_depth))
                if policy.max_branching is not None and \
                        len(parent["children"]) + 1 \
                        > policy.max_branching:
                    add("branching_exceeded",
                        "parent %r would carry %d children "
                        "past the declared maximum %d"
                        % (parent_id,
                           len(parent["children"]) + 1,
                           policy.max_branching))
                sibling_priors = [sib["prior"]
                                  for sib in siblings]
                if siblings and (
                        (prior is None and any(
                            p is not None
                            for p in sibling_priors))
                        or (prior is not None and any(
                            p is None
                            for p in sibling_priors))):
                    add("incomplete_priors",
                        "children of %r must all carry a "
                        "prior or none; a partial set "
                        "cannot be checked against one"
                        % (parent_id,))
                if prior is not None and all(
                        p is not None
                        for p in sibling_priors):
                    total = prior + sum(sibling_priors)
                    if total > 1.0 + max(
                            policy.claim_tolerance, 1e-9):
                        add("prior_sum_exceeded",
                            "priors under %r sum to %r, "
                            "past one; a prior is a share "
                            "of a distribution"
                            % (parent_id, total))
                if state_hash is not None and \
                        policy.forbid_ancestor_state:
                    cursor = parent_id
                    while cursor is not None:
                        node = state["nodes"][cursor]
                        if node["state_hash"] == state_hash:
                            add("ancestor_state_repeated",
                                "node %r repeats the state "
                                "of ancestor %r; the branch "
                                "loops back on itself"
                                % (node_id, cursor))
                            break
                        cursor = node["parent"]
            claimed_depth = meta.get("claimed_depth")
            if claimed_depth is not None and depth is not None \
                    and claimed_depth != depth:
                add("claimed_depth_mismatch",
                    "node %r claims depth %r against the "
                    "recomputed %d"
                    % (node_id, claimed_depth, depth))
            if policy.max_nodes is not None and \
                    len(state["nodes"]) + 1 \
                    > policy.max_nodes:
                add("node_budget_exceeded",
                    "expanding %r would take the tree to "
                    "%d nodes past the declared maximum "
                    "%d" % (node_id,
                            len(state["nodes"]) + 1,
                            policy.max_nodes))
            if findings:
                return findings, {}
            state["nodes"][node_id] = {
                "parent": parent_id, "action": action,
                "prior": prior, "state_hash": state_hash,
                "terminal": terminal, "depth": depth,
                "children": [], "visits": 0,
                "value_sum": 0.0}
            parent["children"].append(node_id)
            return findings, {
                "message": "expanded %r under %r at "
                           "depth %d"
                           % (node_id, parent_id, depth)}

        return evaluate

    def verify_expand(self, at, parent_id, node_id, action,
                      **meta):
        return self._run(
            at,
            self._evaluate_expand(at, parent_id, node_id,
                                  action, meta),
            "expansions", node_id=node_id)

    def audit_expand(self, at, parent_id, node_id, action,
                     **meta):
        return self._run(
            at,
            self._evaluate_expand(at, parent_id, node_id,
                                  action, meta),
            "expansions", node_id=node_id, audit=True)

    # Selection records.

    def _evaluate_select(self, at, parent_id, child_id,
                         meta):
        findings = []

        def add(kind, message):
            findings.append(SearchFinding(
                kind, message, step_index=at,
                node_id=child_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            parent = state["nodes"].get(parent_id)
            if parent is None:
                add("unknown_parent",
                    "parent %r is not in the tree"
                    % (parent_id,))
                return findings, {}
            if not parent["children"]:
                add("select_without_children",
                    "parent %r has no children to select "
                    "among" % (parent_id,))
                return findings, {}
            if child_id not in parent["children"]:
                add("child_not_under_parent",
                    "child %r is not a child of %r"
                    % (child_id, parent_id))
            if parent_id in state["pending"]:
                add("pending_selection_exists",
                    "parent %r already has a pending "
                    "selection of %r; run it or the "
                    "statistics it was made against go "
                    "stale" % (parent_id,
                               state["pending"][parent_id]))
            based_on = meta.get("based_on_simulations")
            if based_on is not None and \
                    based_on != state["simulations"]:
                add("stale_selection",
                    "selection under %r was based on %r "
                    "simulations against the current %d; "
                    "the statistics moved"
                    % (parent_id, based_on,
                       state["simulations"]))
            winner, best = self._argmax_child(
                state, parent_id)
            claimed_scores = meta.get("claimed_scores")
            if claimed_scores is not None:
                if not isinstance(claimed_scores, dict):
                    add("invalid_claimed_scores",
                        "claimed scores %r are not a "
                        "mapping of child to score"
                        % (claimed_scores,))
                else:
                    for name, claimed in \
                            claimed_scores.items():
                        if name not in parent["children"]:
                            add("claimed_score_unknown_child",
                                "claimed score names %r, "
                                "not a child of %r"
                                % (name, parent_id))
                        elif not self._close(
                                claimed,
                                self._score(state,
                                            parent_id,
                                            name)):
                            add("claimed_score_mismatch",
                                "child %r claims score %r "
                                "against the recomputed %r"
                                % (name, claimed,
                                   self._score(
                                       state, parent_id,
                                       name)))
            claimed_score = meta.get("claimed_score")
            if claimed_score is not None and \
                    child_id in parent["children"] and \
                    not self._close(
                        claimed_score,
                        self._score(state, parent_id,
                                    child_id)):
                add("claimed_score_mismatch",
                    "child %r claims score %r against "
                    "the recomputed %r"
                    % (child_id, claimed_score,
                       self._score(state, parent_id,
                                   child_id)))
            if child_id in parent["children"] \
                    and child_id != winner:
                add("selection_not_argmax",
                    "selection under %r takes %r at "
                    "score %r while %r scores %r under "
                    "the declared rule"
                    % (parent_id, child_id,
                       self._score(state, parent_id,
                                   child_id),
                       winner, best))
            if findings:
                return findings, {}
            state["pending"][parent_id] = child_id
            return findings, {
                "score": best,
                "message": "selected %r under %r at "
                           "score %r"
                           % (child_id, parent_id, best)}

        return evaluate

    def verify_select(self, at, parent_id, child_id, **meta):
        return self._run(
            at,
            self._evaluate_select(at, parent_id, child_id,
                                  meta),
            "selections", node_id=child_id)

    def audit_select(self, at, parent_id, child_id, **meta):
        return self._run(
            at,
            self._evaluate_select(at, parent_id, child_id,
                                  meta),
            "selections", node_id=child_id, audit=True)

    # Simulation records.

    def _evaluate_simulation(self, at, raw_path, reward, meta):
        policy = self.policy
        findings = []
        leaf_id = raw_path[-1] if isinstance(raw_path, (list, tuple)) \
            and raw_path else None

        def add(kind, message):
            findings.append(SearchFinding(
                kind, message, step_index=at,
                node_id=leaf_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            if state["simulations"] + 1 \
                    > policy.max_simulations:
                add("simulation_budget_exceeded",
                    "simulation %d passes the declared "
                    "budget of %d"
                    % (state["simulations"] + 1,
                       policy.max_simulations))
            if not _is_number(reward):
                add("invalid_reward",
                    "reward %r is not a number" % (reward,))
            elif reward < policy.reward_min \
                    or reward > policy.reward_max:
                add("reward_out_of_bounds",
                    "reward %r sits outside the declared "
                    "bounds [%r, %r]"
                    % (reward, policy.reward_min,
                       policy.reward_max))
            if not isinstance(raw_path, (list, tuple)) or not raw_path:
                add("invalid_path",
                    "path %r is not a non-empty list of "
                    "node ids" % (raw_path,))
                return findings, {}
            path = list(raw_path)
            if path[0] != state["root"]:
                add("path_not_from_root",
                    "path starts at %r against the root "
                    "%r" % (path[0], state["root"]))
            if len(set(path)) != len(path):
                add("path_cycle",
                    "path %r repeats a node; a simulation "
                    "does not visit one branch twice"
                    % (path,))
            unknown = [name for name in path
                       if name not in state["nodes"]]
            for name in unknown:
                add("unknown_node_in_path",
                    "path names %r, which is not in the "
                    "tree" % (name,))
            connected = not unknown
            for parent_id, child_id in zip(path, path[1:]):
                if child_id in state["nodes"] and \
                        state["nodes"][child_id]["parent"] \
                        != parent_id:
                    add("path_not_connected",
                        "path steps from %r to %r, which "
                        "is not its child"
                        % (parent_id, child_id))
                    connected = False
            if connected and path[0] == state["root"]:
                for parent_id, child_id in zip(path,
                                               path[1:]):
                    pending = state["pending"].get(parent_id)
                    if pending is not None \
                            and pending != child_id:
                        add("pending_selection_not_followed",
                            "simulation through %r takes "
                            "%r against the pending "
                            "selection of %r"
                            % (parent_id, child_id,
                               pending))
                    elif policy.enforce_selection:
                        winner, best = self._argmax_child(
                            state, parent_id)
                        if winner is not None \
                                and child_id != winner:
                            add("selection_not_argmax",
                                "simulation through %r "
                                "takes %r at score %r "
                                "while %r scores %r under "
                                "the declared rule"
                                % (parent_id, child_id,
                                   self._score(
                                       state, parent_id,
                                       child_id),
                                   winner, best))
                leaf = state["nodes"][path[-1]]
                if leaf["children"] and not leaf["terminal"] \
                        and not policy.allow_rollout_from_expanded:
                    add("simulation_stopped_at_expanded_node",
                        "simulation stops at %r, which "
                        "has children; selection should "
                        "have descended to a leaf"
                        % (path[-1],))
            # Backup arithmetic, checked against claims
            # whether or not the record is accepted.
            updated = {}
            if connected and _is_number(reward):
                leaf_depth = state["nodes"][path[-1]][
                    "depth"] if path[-1] in state["nodes"] \
                    else 0
                for name in path:
                    node = state["nodes"].get(name)
                    if node is None:
                        continue
                    gain = reward * policy.discount ** (
                        leaf_depth - node["depth"])
                    updated[name] = (
                        node["visits"] + 1,
                        node["value_sum"] + gain)
            for key, kind, index in (
                    ("claimed_visits",
                     "claimed_visits_mismatch", 0),
                    ("claimed_value_sums",
                     "claimed_value_sum_mismatch", 1)):
                claims = meta.get(key)
                if claims is None:
                    continue
                if not isinstance(claims, dict):
                    add("invalid_claims",
                        "%s %r is not a mapping of node "
                        "to value" % (key, claims))
                    continue
                for name, claimed in claims.items():
                    if name not in state["nodes"]:
                        add("claimed_unknown_node",
                            "%s names %r, which is not in "
                            "the tree" % (key, name))
                    elif name in updated and not self._close(
                            claimed, updated[name][index]):
                        add(kind,
                            "node %r claims %r against the "
                            "recomputed %r after backup"
                            % (name, claimed,
                               updated[name][index]))
            claimed_q = meta.get("claimed_q")
            if claimed_q is not None:
                if not isinstance(claimed_q, dict):
                    add("invalid_claims",
                        "claimed_q %r is not a mapping of "
                        "node to value" % (claimed_q,))
                else:
                    for name, claimed in claimed_q.items():
                        if name not in state["nodes"]:
                            add("claimed_unknown_node",
                                "claimed_q names %r, which "
                                "is not in the tree"
                                % (name,))
                        elif name in updated:
                            visits, total = updated[name]
                            actual = total / visits
                            if not self._close(claimed,
                                               actual):
                                add("claimed_q_mismatch",
                                    "node %r claims mean "
                                    "value %r against the "
                                    "recomputed %r; backup "
                                    "writes the mean, not "
                                    "the best reward seen"
                                    % (name, claimed,
                                       actual))
            claimed_root = meta.get("claimed_root_visits")
            if claimed_root is not None and \
                    state["root"] in updated and \
                    claimed_root != updated[state["root"]][0]:
                add("claimed_root_visits_mismatch",
                    "root claims %r visits against the "
                    "recomputed %d after backup"
                    % (claimed_root,
                       updated[state["root"]][0]))
            if findings:
                return findings, {}
            for name, (visits, total) in updated.items():
                state["nodes"][name]["visits"] = visits
                state["nodes"][name]["value_sum"] = total
            for parent_id in path[:-1]:
                state["pending"].pop(parent_id, None)
            state["simulations"] += 1
            return findings, {
                "message": "simulation %d backed up "
                           "reward %r along %r"
                           % (state["simulations"], reward,
                              path)}

        return evaluate

    def verify_simulation(self, at, path, reward, **meta):
        leaf = path[-1] if isinstance(path, (list, tuple)) \
            and path else None
        return self._run(
            at,
            self._evaluate_simulation(at, path, reward,
                                      meta),
            "simulations_done", node_id=leaf)

    def audit_simulation(self, at, path, reward, **meta):
        leaf = path[-1] if isinstance(path, (list, tuple)) \
            and path else None
        return self._run(
            at,
            self._evaluate_simulation(at, path, reward,
                                      meta),
            "simulations_done", node_id=leaf, audit=True)

    # Finish records.

    def _winner(self, state):
        """The root child the final rule picks, and margin."""
        root = state["nodes"][state["root"]]
        children = root["children"]
        if not children:
            return None, None, None
        if self.policy.final_rule == "highest_q":
            values = {child: _q(state["nodes"][child])
                      for child in children}
        else:
            values = {child: state["nodes"][child]["visits"]
                      for child in children}
        best = max(values.values())
        tied = [child for child in children
                if values[child] == best]
        if self.policy.tie_break == "lowest_id":
            winner = sorted(tied)[0]
        else:
            winner = tied[0]
        others = [values[child] for child in children
                  if child != winner]
        margin = best - max(others) if others else best
        return winner, margin, values

    def _evaluate_finish(self, at, child_id, meta):
        policy = self.policy
        findings = []

        def add(kind, message):
            findings.append(SearchFinding(
                kind, message, step_index=at,
                node_id=child_id))

        def evaluate(state):
            if not self._gate_open(add, state):
                return findings, {}
            root = state["nodes"][state["root"]]
            if not root["children"]:
                add("finish_without_children",
                    "root %r has no children to choose "
                    "among" % (state["root"],))
                return findings, {}
            if child_id not in root["children"]:
                add("chosen_not_root_child",
                    "chosen child %r is not a child of "
                    "the root %r"
                    % (child_id, state["root"]))
            if state["pending"]:
                add("pending_selection_at_finish",
                    "finish arrives with pending "
                    "selections %r unrun"
                    % (dict(state["pending"]),))
            if state["simulations"] \
                    < policy.min_simulations_to_finish:
                add("insufficient_simulations",
                    "finish after %d simulations against "
                    "the declared minimum %d"
                    % (state["simulations"],
                       policy.min_simulations_to_finish))
            if policy.require_all_root_children_visited:
                for child in root["children"]:
                    if state["nodes"][child]["visits"] == 0:
                        add("unvisited_root_child_at_finish",
                            "root child %r was never "
                            "visited; finishing now "
                            "discards it untried" % (child,))
            winner, margin, values = self._winner(state)
            if child_id in root["children"] \
                    and child_id != winner:
                add("chosen_not_winner",
                    "finish chooses %r while %r wins "
                    "under the declared %s rule at %r "
                    "against %r"
                    % (child_id, winner, policy.final_rule,
                       values[winner], values[child_id]))
            node = state["nodes"].get(child_id)
            if node is not None:
                claimed_visits = meta.get("claimed_visits")
                if claimed_visits is not None \
                        and claimed_visits != node["visits"]:
                    add("claimed_visits_mismatch",
                        "chosen child %r claims %r visits "
                        "against the recorded %d"
                        % (child_id, claimed_visits,
                           node["visits"]))
                claimed_q = meta.get("claimed_q")
                if claimed_q is not None and not self._close(
                        claimed_q, _q(node)):
                    add("claimed_q_mismatch",
                        "chosen child %r claims mean "
                        "value %r against the recomputed "
                        "%r" % (child_id, claimed_q,
                                _q(node)))
            claimed_margin = meta.get("claimed_margin")
            if claimed_margin is not None \
                    and child_id == winner \
                    and not self._close(claimed_margin,
                                        margin):
                add("claimed_margin_mismatch",
                    "finish claims margin %r against the "
                    "recomputed %r over the runner-up"
                    % (claimed_margin, margin))
            if policy.require_decisive \
                    and child_id == winner:
                remaining = policy.max_simulations \
                    - state["simulations"]
                runner = None
                for child in root["children"]:
                    if child == winner:
                        continue
                    if runner is None or values[child] \
                            > values[runner]:
                        runner = child
                if runner is not None and remaining > 0:
                    if policy.final_rule == "most_visits":
                        if values[winner] - values[runner] \
                                <= remaining:
                            add("finish_not_decisive",
                                "winner %r leads %r by %d "
                                "visits with %d simulations "
                                "left; the runner-up can "
                                "still catch it"
                                % (winner, runner,
                                   values[winner]
                                   - values[runner],
                                   remaining))
                    else:
                        node_r = state["nodes"][runner]
                        gain = policy.reward_max
                        if gain < 0:
                            depth_cap = policy.max_depth or 1
                            gain = gain * policy.discount ** (
                                max(depth_cap - 1, 0))
                        optimistic = (
                            node_r["value_sum"]
                            + remaining * gain) / (
                                node_r["visits"] + remaining)
                        if optimistic >= values[winner]:
                            add("finish_not_decisive",
                                "winner %r at mean %r can "
                                "still be passed by %r, "
                                "which reaches %r by taking "
                                "every remaining simulation "
                                "at the maximum reward"
                                % (winner, values[winner],
                                   runner, optimistic))
            if findings:
                return findings, {}
            state["finished"] = True
            state["chosen"] = child_id
            return findings, {
                "margin": margin,
                "message": "finished with child %r by "
                           "margin %r under %s"
                           % (child_id, margin,
                              policy.final_rule)}

        return evaluate

    def verify_finish(self, at, child_id, **meta):
        return self._run(
            at, self._evaluate_finish(at, child_id, meta),
            "finishes", node_id=child_id)

    def audit_finish(self, at, child_id, **meta):
        return self._run(
            at, self._evaluate_finish(at, child_id, meta),
            "finishes", node_id=child_id, audit=True)


def _args_of(record: Any) -> dict:
    args = _field(record, "args") or {}
    if not isinstance(args, dict):
        return {}
    merged = dict(args)
    nested = args.get("search")
    if isinstance(nested, dict):
        merged.update(nested)
    return merged


_META_KEYS = (
    "state_hash", "terminal", "prior", "claimed_depth",
    "claimed_score", "claimed_scores",
    "based_on_simulations", "claimed_visits",
    "claimed_value_sums", "claimed_q",
    "claimed_root_visits", "claimed_margin")


def check_search_tree(source: Any,
                      policy: SearchPolicy) -> SearchReport:
    """Grade a recorded run against search tree rules."""
    ledger = SearchLedger(policy)
    findings: list = []
    tools = {
        "search_open": "open",
        "search_expand": "expand",
        "search_select": "select",
        "search_simulation": "simulate",
        "search_finish": "finish",
    }
    for index, record in enumerate(_records_of(source)):
        tool = _field(record, "tool")
        args = _args_of(record)
        action = tools.get(tool, args.get("action"))
        if action not in ("open", "expand", "select",
                          "simulate", "finish"):
            continue
        at = args.get("at", args.get("step_index", index))
        meta = {key: args[key] for key in _META_KEYS
                if key in args}
        try:
            if action == "open":
                decision = ledger.verify_open(
                    at, args.get("root_id"), **meta)
            elif action == "expand":
                decision = ledger.verify_expand(
                    at, args.get("parent_id"),
                    args.get("node_id"),
                    args.get("action_name",
                             args.get("move")), **meta)
            elif action == "select":
                decision = ledger.verify_select(
                    at, args.get("parent_id"),
                    args.get("child_id"), **meta)
            elif action == "simulate":
                decision = ledger.verify_simulation(
                    at, args.get("path"),
                    args.get("reward"), **meta)
            else:
                # A scalar claimed_visits or claimed_q on
                # a finish record grades the chosen child;
                # the simulation form is a mapping.
                decision = ledger.verify_finish(
                    at, args.get("child_id"), **meta)
        except (ValueError, TypeError) as exc:
            findings.append(SearchFinding(
                "invalid_search_record",
                "record %d is not a valid search "
                "record: %s" % (index, exc),
                step_index=index, tool=tool))
            continue
        for finding in decision.findings:
            findings.append(SearchFinding(
                finding.kind, finding.message,
                step_index=index, node_id=finding.node_id,
                tool=tool, severity=finding.severity))
    verdict = "ok" if not any(
        f.severity == "error" for f in findings) \
        else "violation"
    return SearchReport(
        verdict=verdict, findings=tuple(findings),
        records_checked=ledger.checked,
        records_accepted=ledger.accepted,
        records_rejected=ledger.rejected,
        openings=ledger.openings,
        expansions=ledger.expansions,
        selections=ledger.selections,
        simulations=ledger.simulations_done,
        finishes=ledger.finishes,
        nodes=len(ledger._state["nodes"]),
        chosen_child=ledger._state["chosen"])


def search_tree_contract(policy: SearchPolicy,
                         name: str = "search-tree-contracts",
                         severity: str = "error"
                         ) -> TrajectoryContract:
    """Package search tree grading as a contract."""
    def predicate(records):
        report = check_search_tree(records, policy)
        if report.ok:
            return True
        first = report.errors[0]
        return ("search tree contract broken at step %s "
                "[%s]: %s"
                % (first.step_index, first.kind,
                   first.message))
    return TrajectoryContract(name, predicate,
                              severity=severity)


def _seed_policy(**overrides):
    kwargs = {
        "exploration_c": 1.0,
        "max_simulations": 20,
        "max_depth": 3,
        "max_nodes": 10,
        "max_branching": 3,
        "min_simulations_to_finish": 4,
    }
    kwargs.update(overrides)
    return SearchPolicy(**kwargs)


def _record(tool, at, **args):
    args["at"] = at
    return {"tool": tool, "args": args}


def _open(at=0, **extra):
    return _record("search_open", at, root_id="root",
                   state_hash="state-root", **extra)


def _expand(at, parent, node, action, **extra):
    return _record("search_expand", at, parent_id=parent,
                   node_id=node, action_name=action,
                   **extra)


def _sim(at, path, reward, **extra):
    return _record("search_simulation", at, path=path,
                   reward=reward, **extra)


def _base():
    """A clean search: a wins three visits to one."""
    return [
        _open(0),
        _expand(1, "root", "a", "go-a", prior=0.6,
                state_hash="state-a"),
        _expand(2, "root", "b", "go-b", prior=0.4,
                state_hash="state-b"),
        _sim(3, ["root", "a"], 1.0),
        _sim(4, ["root", "b"], 0.0),
        _sim(5, ["root", "a"], 1.0),
        _sim(6, ["root", "a"], 0.0),
    ]


def _finish(at=7, child="a", **extra):
    return _record("search_finish", at, child_id=child,
                   **extra)


def seeded_search_tree_cases() -> list:
    """Planted search breaks and clean near misses.

    Each entry carries records, the policy to grade them
    under, whether a break was planted, and the finding
    kind expected for planted breaks.
    """
    policy = _seed_policy()
    cases = []

    def planted(name, kind, records, pol=policy):
        cases.append({"name": name, "planted": True,
                      "kind": kind, "records": records,
                      "policy": pol})

    def clean(name, records, pol=policy):
        cases.append({"name": name, "planted": False,
                      "kind": None, "records": records,
                      "policy": pol})

    planted("expand-before-open", "search_not_opened",
            [_expand(0, "root", "a", "go-a")])
    planted("second-root", "duplicate_root",
            [_open(0), _open(1)])
    planted("unknown-parent", "unknown_parent",
            [_open(0), _expand(1, "ghost", "a", "go-a")])
    planted("node-expanded-twice", "duplicate_node",
            _base()[:3] + [_expand(3, "root", "a",
                                   "go-a-again")])
    planted("same-action-twice", "duplicate_action",
            _base()[:3] + [_expand(3, "root", "c",
                                   "go-a")])
    planted("terminal-branch-grows",
            "expand_terminal_node",
            [_open(0),
             _expand(1, "root", "a", "go-a",
                     terminal=True),
             _expand(2, "a", "a1", "deeper")])
    planted("depth-past-cap", "depth_exceeded",
            [_open(0),
             _expand(1, "root", "a", "go-a"),
             _expand(2, "a", "a1", "deeper")],
            _seed_policy(max_depth=1))
    planted("branching-past-cap", "branching_exceeded",
            _base()[:3] + [_expand(3, "root", "c",
                                   "go-c")],
            _seed_policy(max_branching=2))
    planted("node-budget-past-cap",
            "node_budget_exceeded",
            _base()[:3],
            _seed_policy(max_nodes=2))
    planted("priors-sum-past-one", "prior_sum_exceeded",
            [_open(0),
             _expand(1, "root", "a", "go-a", prior=0.7),
             _expand(2, "root", "b", "go-b", prior=0.5)])
    planted("prior-missing-under-puct", "missing_prior",
            [_open(0), _expand(1, "root", "a", "go-a")],
            _seed_policy(selection_mode="puct",
                       exploration_c=3.0))
    planted("partial-prior-set", "incomplete_priors",
            [_open(0),
             _expand(1, "root", "a", "go-a", prior=0.6),
             _expand(2, "root", "b", "go-b")])
    planted("state-repeats-ancestor",
            "ancestor_state_repeated",
            [_open(0),
             _expand(1, "root", "a", "go-a",
                     state_hash="state-a"),
             _expand(2, "a", "a1", "back",
                     state_hash="state-root")])
    planted("claimed-depth-wrong",
            "claimed_depth_mismatch",
            [_open(0),
             _expand(1, "root", "a", "go-a",
                     claimed_depth=2)])
    planted("unvisited-child-skipped",
            "selection_not_argmax",
            _base()[:3] + [_sim(3, ["root", "b"], 0.0)])
    planted("worse-child-selected",
            "selection_not_argmax",
            _base() + [_record(
                "search_select", 7, parent_id="root",
                child_id="b", based_on_simulations=4)])
    planted("stale-selection", "stale_selection",
            _base()[:5] + [_record(
                "search_select", 5, parent_id="root",
                child_id="a", based_on_simulations=1)])
    planted("claimed-score-inflated",
            "claimed_score_mismatch",
            _base() + [_record(
                "search_select", 7, parent_id="root",
                child_id="a", based_on_simulations=4,
                claimed_score=9.9)])
    planted("pending-selection-ignored",
            "pending_selection_not_followed",
            _base()[:5] + [
                _record("search_select", 5,
                        parent_id="root", child_id="a",
                        based_on_simulations=2),
                _sim(6, ["root", "b"], 0.0)],
            _seed_policy(enforce_selection=False))
    planted("expand-under-pending-selection",
            "expand_after_pending_selection",
            _base()[:5] + [
                _record("search_select", 5,
                        parent_id="root", child_id="a",
                        based_on_simulations=2),
                _expand(6, "root", "c", "go-c")])
    planted("reward-past-bounds", "reward_out_of_bounds",
            _base()[:3] + [_sim(3, ["root", "a"], 1.5)])
    planted("path-skips-a-level", "path_not_connected",
            [_open(0),
             _expand(1, "root", "a", "go-a"),
             _expand(2, "a", "a1", "deeper"),
             _sim(3, ["root", "a1"], 1.0)],
            _seed_policy(enforce_selection=False))
    planted("path-repeats-a-node", "path_cycle",
            _base()[:3] + [_sim(3, ["root", "a", "a"],
                                1.0)])
    planted("stops-at-expanded-node",
            "simulation_stopped_at_expanded_node",
            [_open(0),
             _expand(1, "root", "a", "go-a"),
             _expand(2, "a", "a1", "deeper"),
             _sim(3, ["root", "a"], 1.0)])
    planted("backup-writes-the-max",
            "claimed_q_mismatch",
            _base()[:6] + [_sim(
                6, ["root", "a"], 0.0,
                claimed_q={"a": 1.0})])
    planted("claimed-visits-inflated",
            "claimed_visits_mismatch",
            _base()[:3] + [_sim(
                3, ["root", "a"], 1.0,
                claimed_visits={"a": 5})])
    planted("simulation-past-budget",
            "simulation_budget_exceeded",
            _base()[:5],
            _seed_policy(max_simulations=1))
    planted("finish-chooses-the-loser",
            "chosen_not_winner",
            _base() + [_finish(child="b")])
    planted("finish-before-minimum",
            "insufficient_simulations",
            _base()[:5] + [_finish(at=5)])
    planted("finish-with-untried-child",
            "unvisited_root_child_at_finish",
            [_open(0),
             _expand(1, "root", "a", "go-a"),
             _expand(2, "root", "b", "go-b"),
             _sim(3, ["root", "a"], 1.0),
             _finish(at=4)],
            _seed_policy(min_simulations_to_finish=1))
    planted("claimed-margin-inflated",
            "claimed_margin_mismatch",
            _base() + [_finish(claimed_margin=9)])
    planted("finish-not-decisive", "finish_not_decisive",
            _base() + [_finish()],
            _seed_policy(require_decisive=True))
    planted("record-after-finish", "search_finished",
            _base() + [_finish(),
                       _expand(8, "root", "c", "go-c")])

    clean("base-search-finishes", _base() + [_finish(
        claimed_visits=3, claimed_margin=2)])
    clean("highest-q-finish", _base() + [_finish()],
          _seed_policy(final_rule="highest_q"))
    clean("puct-selection-by-prior",
          [_open(0),
           _expand(1, "root", "a", "go-a", prior=0.4),
           _expand(2, "root", "b", "go-b", prior=0.6),
           _sim(3, ["root", "a"], 1.0),
           _sim(4, ["root", "b"], 0.0),
           _sim(5, ["root", "a"], 1.0),
           _sim(6, ["root", "a"], 0.0),
           _finish()],
          _seed_policy(selection_mode="puct",
                       exploration_c=3.0))
    clean("select-then-simulate-the-selection",
          _base()[:5] + [
              _record("search_select", 5,
                      parent_id="root", child_id="a",
                      based_on_simulations=2),
              _sim(6, ["root", "a"], 1.0),
              _sim(7, ["root", "a"], 0.0),
              _finish(at=8)])
    clean("priors-sum-exactly-one", _base()[:3])
    clean("depth-exactly-at-cap",
          [_open(0),
           _expand(1, "root", "a", "go-a"),
           _expand(2, "a", "a1", "deeper"),
           _expand(3, "a1", "a2", "deepest")])
    clean("terminal-leaf-simulated",
          [_open(0),
           _expand(1, "root", "a", "go-a",
                   terminal=True),
           _sim(2, ["root", "a"], 1.0),
           _finish(at=3)],
          _seed_policy(min_simulations_to_finish=1))
    clean("discounted-backup-claims",
          [_open(0),
           _expand(1, "root", "a", "go-a"),
           _expand(2, "a", "a1", "deeper"),
           _sim(3, ["root", "a", "a1"], 1.0,
                claimed_q={"a1": 1.0, "a": 0.5,
                           "root": 0.25},
                claimed_root_visits=1)],
          _seed_policy(discount=0.5,
                       enforce_selection=False))
    clean("decisive-visits-finish",
          _base() + [_finish()],
          _seed_policy(require_decisive=True,
                       max_simulations=5))
    clean("budget-exactly-spent",
          _base() + [_finish()],
          _seed_policy(max_simulations=4))
    return cases


def evaluate_search_tree(cases: Optional[list] = None
                         ) -> dict:
    cases = seeded_search_tree_cases() \
        if cases is None else cases
    caught = missed = false_positives = clean = 0
    for entry in cases:
        report = check_search_tree(entry["records"],
                                   entry["policy"])
        if entry["planted"]:
            if report.ok:
                missed += 1
            else:
                caught += 1
        else:
            clean += 1
            if not report.ok:
                false_positives += 1
    return {"caught": caught, "missed": missed,
            "false_positives": false_positives,
            "clean": clean}
