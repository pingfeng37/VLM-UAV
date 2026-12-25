"""K-bounded-recovery FOND synthesis and exhaustive verification (Sections 3.3, 4.1).

SYNTHESIZEPOLICY of Algorithm 1 (line 3) runs three steps:

1. Construct the counter-augmented problem P_K of Theorem 1. Augmented states
   are (s, k), k in {0..K}. gamma_K resets the counter on success branches that
   reach a restored state, keeps it on other success branches, increments it on
   failure branches while k < K, and omits the failure branches that would be a
   (K+1)-th failure in the episode.
2. Two passes. A backward fixpoint computes the set of augmented states from
   which every execution reaches the goal (strong solutions, no cycles); a
   strong solution exists iff (s0, 0) is in this set. A ranking pass then
   chooses, in every covered state, among the admissible actions the one with
   the lowest outcome-frequency-weighted cost of Eq. (3). The weights only rank
   admissible actions; coverage and the bound do not depend on them.
3. Exhaustively check the table on P_K from every initial context, (s0, 0) and
   every (s, k), k >= 1, at which the policy may be entered in the middle of a
   recovery, and compute by one longest-path pass over G_pi the worst covered
   recovery time of Eq. (8): W_K at the design values of A3 and W_hat_K at the
   measured stage means (Proposition 1).
"""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .cost import CostModel
from .model import Action, Branch, Domain, Facts, Profile, State

AugState = Tuple[State, int]


class NoCoverageError(RuntimeError):
    """(s0, 0) is outside the covered set: no K-bounded-recovery policy exists."""


# ----------------------------------------------------------------------------
# Counter-augmented problem P_K (Theorem 1)
# ----------------------------------------------------------------------------
class AugmentedProblem:
    def __init__(self, domain: Domain, K: int):
        if type(K) is not int or K < 1:
            raise ValueError("K must be a positive integer")
        self.domain, self.K = domain, K
        self._app: Dict[State, List[Action]] = {}
        self._succ: Dict[Tuple[State, int, Action], List[Tuple[Branch, AugState]]] = {}

    def applicable(self, s: State) -> List[Action]:
        acts = self._app.get(s)
        if acts is None:
            acts = self._app[s] = self.domain.applicable(s)
        return acts

    def successors(self, s: State, k: int, a: Action) -> List[Tuple[Branch, AugState]]:
        """gamma_K((s, k), a), with the branch that produced each successor."""
        key = (s, k, a)
        out = self._succ.get(key)
        if out is None:
            out = []
            for b in self.domain.branches(s, a):
                if b.failure:
                    if k < self.K:
                        out.append((b, (b.state, k + 1)))
                    # k == K: a (K+1)-th failure is omitted from P_K
                elif b.state.is_goal():
                    out.append((b, (b.state, 0)))      # restored state: counter resets
                else:
                    out.append((b, (b.state, k)))
            self._succ[key] = out
        return out

    def reachable(self, s0: State) -> Set[AugState]:
        """All augmented states reachable from (s0, 0) under any action."""
        seen: Set[AugState] = set()
        stack = [(s0, 0)]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            s, k = x
            if s.is_goal():
                continue
            for a in self.applicable(s):
                for _, y in self.successors(s, k, a):
                    if y not in seen:
                        stack.append(y)
        return seen


# ----------------------------------------------------------------------------
# Policy table and verification report
# ----------------------------------------------------------------------------
@dataclass
class Verification:
    covered: bool        # every execution with <= K failures per episode reaches the goal
    W_K: float           # Eq. (8) at the design values c_bar (A3)
    W_hat_K: float       # Eq. (8) at the measured stage means
    fail_sequences: int  # distinct failure-label sequences expanded by the checker
    exec_paths: int      # outcome resolutions (paths of G_pi to a goal) expanded
    max_actions: int     # longest execution, in actions


@dataclass
class Policy:
    """pi*: S x {0..K} -> A for one profile episode, valid for ``facts`` only."""
    profile: str
    K: int
    facts: Facts
    s0: State
    table: Dict[AugState, Action] = field(default_factory=dict)
    report: Optional[Verification] = None
    n_states: int = 0            # reachable augmented states of P_K
    n_covered: int = 0           # covered augmented states
    synthesis_s: float = 0.0

    def lookup(self, s: State, k: int) -> Optional[Action]:
        """O(1) lookup a_t = pi*(s_t, k_fail); None if the state has no entry."""
        return self.table.get((s, k))


# ----------------------------------------------------------------------------
# Synthesis
# ----------------------------------------------------------------------------
class FondPlanner:
    def __init__(self, profiles: Dict[str, Profile], cost: CostModel, K: int,
                 outcome_weights: Optional[Dict[str, float]] = None):
        """``outcome_weights`` maps branch labels to observed outcome frequencies
        (Section 4.1); labels without a weight count as 1."""
        self.profiles, self.cost, self.K = profiles, cost, K
        self.weights = dict(outcome_weights or {})

    # -- pass 1: strong fixpoint ------------------------------------------------
    @staticmethod
    def covered_levels(P: AugmentedProblem, space: Set[AugState]) -> Dict[AugState, int]:
        """Backward pass: the states from which every execution reaches the goal.

        Least fixpoint C_0 = G, C_{i+1} = C_i U {x | exists a: gamma_K(x, a) <= C_i},
        computed with a worklist in time linear in the number of (state, action,
        successor) triples, i.e. polynomial in (K+1)|S||A| (Corollary 1). Returns
        the layer index of every covered state.
        """
        level: Dict[AugState, int] = {x: 0 for x in space if x[0].is_goal()}
        remaining: Dict[Tuple[AugState, int], int] = {}
        preds: Dict[AugState, List[Tuple[AugState, int]]] = {}
        for x in space:
            s, k = x
            if s.is_goal():
                continue
            for i, a in enumerate(P.applicable(s)):
                succ = {y for _, y in P.successors(s, k, a)}
                if not succ:
                    continue
                remaining[(x, i)] = len(succ)
                for y in succ:
                    preds.setdefault(y, []).append((x, i))
        layer, depth = list(level), 0
        while layer:
            nxt = []
            for y in layer:
                for key in preds.get(y, ()):
                    remaining[key] -= 1
                    x = key[0]
                    if remaining[key] == 0 and x not in level:
                        level[x] = depth + 1
                        nxt.append(x)
            layer, depth = nxt, depth + 1
        return level

    # -- pass 2: expected-cost ranking of admissible actions ---------------------
    def rank_policy(self, P: AugmentedProblem,
                    level: Dict[AugState, int]) -> Dict[AugState, Action]:
        """Choose, in every covered state, the admissible action of lowest cost.

        An action is admissible in x if all its gamma_K successors are covered and
        none of them is x itself. Every other branch of Table 1 adds a fluent
        (task_completed, task_queued, code_loaded, dead, network_congested,
        bs_exhausted) or raises the counter, and the counter only drops at the
        goal, so the augmented graph without self-loops is acyclic and every
        policy built from admissible actions is a strong solution.

        The cost of an outcome is its Eq. (3) cost plus the cost-to-go of the
        successor; outcomes are weighted by their observed frequencies. This is a
        greedy expected-cost ranking, not the exact worst-case minimizer of
        Eq. (7); coverage and the bound do not depend on it.
        """
        domain = P.domain
        value: Dict[AugState, float] = {}
        table: Dict[AugState, Action] = {}

        def v(x: AugState) -> float:
            if x[0].is_goal():
                return 0.0
            if x in value:
                return value[x]
            s, k = x
            p = self.profiles[s.profile]
            best, best_a = float("inf"), None
            for a in P.applicable(s):
                succ = P.successors(s, k, a)
                if not succ or any(y not in level or y == x for _, y in succ):
                    continue
                z = sum(self.weights.get(b.label, 1.0) for b, _ in succ) or 1.0
                q = sum(self.weights.get(b.label, 1.0) / z
                        * (self.cost.action_cost(domain.facts, p, s, k, a, b.label) + v(y))
                        for b, y in succ)
                if q < best:
                    best, best_a = q, a
            table[x], value[x] = best_a, best
            return best

        for x in sorted(level, key=level.get):          # earlier layers first: shallow recursion
            v(x)
        return table

    def synthesize(self, facts: Facts, s0: State) -> Policy:
        t0 = time.perf_counter()
        domain = Domain(self.profiles, facts)
        P = AugmentedProblem(domain, self.K)
        space = P.reachable(s0)
        level = self.covered_levels(P, space)
        if (s0, 0) not in level:
            raise NoCoverageError("no %d-bounded-recovery policy for profile %s"
                                  % (self.K, s0.profile))
        table = self.rank_policy(P, level)
        pol = Policy(s0.profile, self.K, facts, s0, table,
                     n_states=len(space), n_covered=len(level))
        pol.report = verify(pol, P, self.cost)
        pol.synthesis_s = time.perf_counter() - t0
        if not pol.report.covered:
            raise NoCoverageError("verification failed for profile %s" % s0.profile)
        return pol


# ----------------------------------------------------------------------------
# Step 3: exhaustive verification and recovery-time bound (Proposition 1)
# ----------------------------------------------------------------------------
def verify(pol: Policy, P: AugmentedProblem, cost: CostModel) -> Verification:
    domain, profile = P.domain, P.domain.profiles[pol.profile]
    root = (pol.s0, 0)
    # initial contexts: fresh dispatch (s0, 0) and every augmented state (s, k),
    # k >= 1, at which the policy may be entered in the middle of a recovery
    mid = [x for x in pol.table if x[1] >= 1 and not x[0].is_goal()]
    ok = True
    on_stack: Set[AugState] = set()
    checked: Set[AugState] = set()

    def edges(x: AugState):
        s, k = x
        a = pol.table[x]
        return a, P.successors(s, k, a)

    def dfs(x: AugState) -> None:
        """Every reachable non-goal state has an applicable entry, every execution
        is finite (G_pi acyclic) and ends in a goal state."""
        nonlocal ok
        if x[0].is_goal() or x in checked:
            return
        if x in on_stack or pol.table.get(x) is None:
            ok = False
            return
        a, succ = edges(x)
        if a not in P.applicable(x[0]) or not succ:
            ok = False
            return
        on_stack.add(x)
        for _, y in succ:
            dfs(y)
        on_stack.discard(x)
        checked.add(x)

    dfs(root)
    for x in mid:
        dfs(x)
    if not ok:
        inf = float("inf")
        return Verification(False, inf, inf, 0, 0, 0)

    # path enumeration from (s0, 0): outcome resolutions and failure sequences
    seqs: Set[Tuple[str, ...]] = set()
    n_paths, longest = 0, 0
    stack: List[Tuple[AugState, Tuple[str, ...], int]] = [(root, (), 0)]
    while stack:
        x, fails, depth = stack.pop()
        if x[0].is_goal():
            n_paths += 1
            seqs.add(fails)
            longest = max(longest, depth)
            continue
        _, succ = edges(x)
        for b, y in succ:
            stack.append((y, fails + ((b.label,) if b.failure else ()), depth + 1))

    # longest path in reverse topological order (memoized recursion on a DAG)
    def worst(design: bool) -> float:
        rec: Dict[AugState, float] = {}
        pre: Dict[AugState, float] = {}

        def v_rec(x: AugState) -> float:
            if x[0].is_goal():
                return 0.0
            if x not in rec:
                a, succ = edges(x)
                rec[x] = max(cost.recovery_time(domain.facts, profile, x[0], a, b.label, design)
                             + v_rec(y) for b, y in succ)
            return rec[x]

        def v_pre(x: AugState) -> float:
            # before the first failure nothing is charged; the failing action
            # contributes only its detection time
            if x[0].is_goal():
                return 0.0
            if x not in pre:
                a, succ = edges(x)
                pre[x] = max((cost.detection_time(design) + v_rec(y)) if b.failure
                             else v_pre(y) for b, y in succ)
            return pre[x]

        # a mid-recovery entry (s, k >= 1) is entered right after a failure; that
        # failure contributes its detection time and the sum runs from there
        det = cost.detection_time(design)
        return max([v_pre(root)] + [det + v_rec(x) for x in mid])

    return Verification(True, worst(True), worst(False), len(seqs), n_paths, longest)
