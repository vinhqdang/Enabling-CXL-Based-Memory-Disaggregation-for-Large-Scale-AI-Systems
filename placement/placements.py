"""Resident-set constructions, structural predicates and placement searches."""
import math
import random
import statistics
from itertools import combinations

from .model import cycle_time, cycle_time_exact


def contiguous_first(L, r):
    """Residents are the first r units."""
    return set(range(r))


def contiguous_last(L, r):
    """Residents are the last r units."""
    return set(range(L - r, L))


def balanced(L, r):
    """r residents spread evenly over the cycle: positions floor((j + 0.5) L / r)."""
    pos = {math.floor((j + 0.5) * L / r) for j in range(r)}
    assert len(pos) == r
    return pos


def random_placement(L, r, seed):
    """r residents chosen uniformly at random with the given seed."""
    return set(random.Random(seed).sample(range(L), r))


def gaps(L, resident):
    """Resident counts between consecutive streamed units, cyclic, starting at the first streamed unit."""
    res = set(resident)
    s = [i for i in range(L) if i not in res]
    return [(s[(t + 1) % len(s)] - s[t] - 1) % L for t in range(len(s))]


def is_balanced(L, resident):
    """True iff every cyclic window of q consecutive gaps holds floor or ceil of q r / m residents."""
    res = set(resident)
    r = len(res)
    m = L - r
    if m == 0:
        return True
    g = gaps(L, res)
    for t in range(m):
        total = 0
        for q in range(1, m + 1):
            total += g[(t + q - 1) % m]
            lo, hi = q * r // m, -(-q * r // m)
            if total not in (lo, hi):
                return False
    return True


def brute_force_optimal(c, f, r, k):
    """Minimum cycle_time over all resident sets of size r (L <= 16). Returns (period, set)."""
    L = len(c)
    assert L <= 16
    best = (math.inf, None)
    for comb in combinations(range(L), r):
        p = cycle_time(c, f, comb, k)
        if p < best[0]:
            best = (p, set(comb))
    return best


def local_search(c, f, sizes, budget, k, start=None, iters=2000, seed=0):
    """Resident set minimizing cycle_time subject to memory use within budget.

    Memory = sum of sizes of residents + k * max size of streamed units.
    Moves: swap a resident with a streamed unit, add a unit, remove a resident.
    Improvements are accepted; equal-period moves with probability 0.1. Returns (period, set).
    """
    L = len(c)
    rng = random.Random(seed)

    def cost(R):
        return memory_cost(sizes, k, R)

    if start is None:
        start = _default_start(L, cost, sizes, budget)
    cur = set(start)
    assert cost(cur) <= budget, "start placement exceeds the budget"
    cur_p = cycle_time(c, f, cur, k)
    best, best_p = set(cur), cur_p

    for _ in range(iters):
        out = [i for i in range(L) if i not in cur]
        kinds = (["swap"] if out and cur else []) + (["add"] if out else []) + (["remove"] if cur else [])
        if not kinds:
            break
        kind = rng.choice(kinds)
        R = set(cur)
        if kind == "swap":
            R.remove(rng.choice(sorted(cur)))
            R.add(rng.choice(out))
        elif kind == "add":
            R.add(rng.choice(out))
        else:
            R.remove(rng.choice(sorted(cur)))
        if cost(R) > budget:
            continue
        p = cycle_time(c, f, R, k)
        if p < cur_p * (1 - 1e-12) or (abs(p - cur_p) <= 1e-12 * cur_p and rng.random() < 0.1):
            cur, cur_p = R, p
            if cur_p < best_p * (1 - 1e-12):
                best, best_p = set(cur), cur_p
    return best_p, best


def memory_cost(sizes, k, resident):
    """Memory use: sum of resident sizes + k * max size of streamed units."""
    L = len(sizes)
    streamed = [sizes[i] for i in range(L) if i not in resident]
    return sum(sizes[i] for i in resident) + k * max(streamed, default=0.0)


def _default_start(L, cost, sizes, budget):
    """Balanced set with the most residents that fits, then greedily add large units that fit."""
    for t in range(L, -1, -1):
        start = balanced(L, t)
        if cost(start) <= budget:
            break
    else:
        raise ValueError("budget is infeasible even with no residents")
    for i in sorted(set(range(L)) - start, key=lambda i: -sizes[i]):
        if cost(start | {i}) <= budget:
            start = start | {i}
    return start


def _large_first_start(L, cost, sizes, budget):
    """Keep units larger than 1.5 x the median size resident if they fit, then fill the rest evenly."""
    med = statistics.median(sizes)
    big = sorted((i for i in range(L) if sizes[i] > 1.5 * med), key=lambda i: -sizes[i])
    R = set()
    for i in big:
        if cost(R | {i}) <= budget:
            R.add(i)
    rest = sorted(set(range(L)) - R)
    for t in range(len(rest), -1, -1):
        cand = R | {rest[p] for p in balanced(len(rest), t)}
        if cost(cand) <= budget:
            return cand
    return R


def _neighbours(L, cur):
    """Swaps (resident out, streamed in), then single adds, then single removals."""
    out = sorted(set(range(L)) - cur)
    ins = sorted(cur)
    for u in ins:
        for v in out:
            yield (cur - {u}) | {v}
    for v in out:
        yield cur | {v}
    for u in ins:
        yield cur - {u}


def local_search_steepest(c, f, sizes, budget, k, start=None, max_rounds=100):
    """Deterministic steepest-descent search over resident sets within the memory budget.

    Each round evaluates the whole neighbourhood of the current set (swaps, adds, removals that
    stay within budget with cycle_time_exact) and moves to the best neighbour if it improves the
    period by a relative 1e-9; otherwise the set is a local optimum. The start defaults to the
    same set as local_search. Returns (period, set, info) with info = dict(rounds, evaluations,
    converged, start_period); rounds counts neighbourhood sweeps.
    """
    L = len(c)

    def cost(R):
        return memory_cost(sizes, k, R)

    if start is None:
        start = _default_start(L, cost, sizes, budget)
    cur = set(start)
    assert cost(cur) <= budget, "start placement exceeds the budget"
    cur_p = cycle_time_exact(c, f, cur, k)
    start_p = cur_p
    evals = 1
    rounds = 0
    converged = False
    while rounds < max_rounds:
        rounds += 1
        best_p, best_R = None, None
        for R in _neighbours(L, cur):
            if cost(R) > budget:
                continue
            p = cycle_time_exact(c, f, R, k)
            evals += 1
            if best_p is None or p < best_p:
                best_p, best_R = p, R
        if best_R is None or not (best_p < cur_p * (1 - 1e-9)):
            converged = True
            break
        cur, cur_p = best_R, best_p
    info = dict(rounds=rounds, evaluations=evals, converged=converged, start_period=start_p)
    return cur_p, cur, info


def place(c, f, sizes, budget, tol=0.02, n_random=8, seed=0):
    """Resident set and slot count for a memory budget (sizes and budget in the same unit).

    Memory of a placement = sum of resident sizes + k * max streamed size.
      (a) everything fits: all resident, k = 0.
      (b) budget below the largest unit: infeasible (any placement with a streamed unit costs at
          least the largest unit), raises ValueError("infeasible").
      (c) uniform units (relative spread <= tol in c, f and sizes): M = floor(budget / max(sizes))
          units fit. M = 1: k = 1, r = 0. f <= c: k = 2, r = 0 (copies keep up with compute). Otherwise
          candidates k = 2 (and k = 3 unless f >= 2c), r = min(M - k, L - k) residents at balanced
          positions, evaluated with cycle_time_exact; the fastest is kept (ties to smaller k).
      (d) non-uniform: for k = 1..min(4, L), local_search_steepest from the default start and from
          the large-units-first start and n_random random feasible starts; the best (k, set) is
          returned (ties to smaller k).

    Returns dict(k, resident, period, case) with case in {all_resident, single_slot,
    uniform_copy_bound, uniform_balanced, nonuniform_search}.
    """
    L = len(c)
    assert len(f) == L and len(sizes) == L, "c, f and sizes must have the same length"
    if sum(sizes) <= budget:
        R = set(range(L))
        return dict(k=0, resident=R, period=cycle_time_exact(c, f, R, 1), case="all_resident")
    if budget < max(sizes):
        raise ValueError("infeasible")

    def spread(x):
        mu = sum(x) / len(x)
        return (max(x) - min(x)) / mu if mu > 0 else 0.0

    uniform = all(spread(x) <= tol for x in (c, f, sizes))
    if uniform:
        size = max(sizes)  # largest unit, so the budget holds for every placement
        cbar, fbar = sum(c) / L, sum(f) / L
        M = int(math.floor(budget / size * (1 + 1e-12)))
        if M == 1:
            R = set()
            return dict(k=1, resident=R, period=cycle_time_exact(c, f, R, 1), case="single_slot")
        if fbar <= cbar:
            k = min(2, L)
            R = set()
            return dict(k=k, resident=R, period=cycle_time_exact(c, f, R, k), case="uniform_copy_bound")
        ks = [2] if fbar >= 2 * cbar else [2, 3]
        best = None
        for k in ks:
            if k > M:
                continue
            r = min(M - k, L - k)
            R = balanced(L, r)
            p = cycle_time_exact(c, f, R, k)
            if best is None or p < best[0]:
                best = (p, k, R)
        if best is None:
            raise ValueError("infeasible")
        p, k, R = best
        return dict(k=k, resident=R, period=p, case="uniform_balanced")

    best = None
    for k in range(1, min(4, L) + 1):
        cost = lambda R, k=k: memory_cost(sizes, k, R)
        starts = []
        try:
            starts.append(_default_start(L, cost, sizes, budget))
        except ValueError:
            pass
        starts.append(_large_first_start(L, cost, sizes, budget))
        rng = random.Random(seed)
        for _ in range(n_random):
            st = set()
            for i in rng.sample(range(L), L):
                if cost(st | {i}) <= budget:
                    st.add(i)
            starts.append(st)
        for st in starts:
            if cost(st) > budget:
                continue
            p, R, _ = local_search_steepest(c, f, sizes, budget, k, start=st)
            if best is None or p < best[0]:
                best = (p, k, R)
    if best is None:
        raise ValueError("infeasible")
    p, k, R = best
    return dict(k=k, resident=R, period=p, case="nonuniform_search")
