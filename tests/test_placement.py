"""Checks for the placement package: lower bound, closed-form theorems, and helpers."""
import math
import random
from fractions import Fraction as Fr

import pytest

from placement import (
    balanced,
    brute_force_optimal,
    contiguous_first,
    contiguous_uniform,
    cycle_time,
    cycle_time_contention,
    cycle_time_exact,
    gaps,
    is_balanced,
    local_search,
    local_search_steepest,
    lower_bound,
    memory_cost,
    place,
    random_placement,
    schedule,
    schedule_contention,
)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_lower_bound_holds_nonuniform():
    rng = random.Random(1)
    for _ in range(300):
        L = rng.randint(2, 12)
        c = [rng.uniform(0.1, 5) for _ in range(L)]
        f = [rng.uniform(0.1, 5) for _ in range(L)]
        r = rng.randint(0, L)
        resident = random_placement(L, r, rng.randrange(10**6))
        k = rng.randint(1, 5)
        assert cycle_time(c, f, resident, k) >= lower_bound(c, f, resident) * (1 - 1e-9)


def test_T1_compute_bound_any_placement():
    rng = random.Random(2)
    for _ in range(500):
        L = rng.randint(2, 40)
        r = rng.randint(0, L - 1)
        k = rng.randint(2, 5)
        c = rng.uniform(0.5, 3)
        f = rng.uniform(0.1, 1) * c
        resident = random_placement(L, r, rng.randrange(10**6))
        p = cycle_time([c] * L, [f] * L, resident, k)
        assert close(p, L * c), (L, r, k, c, f, p)


def test_T2_balanced_is_optimal():
    rng = random.Random(3)
    for _ in range(500):
        L = rng.randint(4, 60)
        r = rng.randint(0, L - 1)
        k = rng.randint(3, 5)
        c = rng.uniform(0.5, 2)
        f = c * rng.uniform(1.0001, 4)
        p = cycle_time([c] * L, [f] * L, balanced(L, r), k)
        target = max(L * c, (L - r) * f)
        assert close(p, target), (L, r, k, c, f, p, target)


def test_single_streamed_unit_outside_theorem():
    # Theorems assume 2 <= k <= m. With m = 1 only one slot can be used and the
    # streamed unit is copied and computed back to back: period max(Lc, f + c).
    c, f = 1.0, 3.5
    p = cycle_time([c] * 4, [f] * 4, balanced(4, 3), 3)
    assert close(p, max(4 * c, f + c))


def test_T3_contiguous_closed_form():
    rng = random.Random(4)
    checked = 0
    while checked < 500:
        L = rng.randint(4, 60)
        r = rng.randint(0, L - 1)
        m = L - r
        if m < 2:
            continue
        k = rng.randint(2, m)
        c = rng.uniform(0.5, 2)
        f = c * rng.uniform(0.2, 4)
        p = cycle_time([c] * L, [f] * L, contiguous_first(L, r), k)
        assert close(p, contiguous_uniform(L, r, k, c, f)), (L, r, k, c, f, p)
        checked += 1


def test_balanced_satisfies_is_balanced():
    for L in range(1, 61):
        for r in range(L + 1):
            assert is_balanced(L, balanced(L, r)), (L, r)


def test_balanced_returns_r_distinct_units():
    for L in range(1, 61):
        for r in range(L + 1):
            assert len(balanced(L, r)) == r


def test_brute_force_optimum_attained_by_balanced():
    rng = random.Random(5)
    for L in range(4, 11):
        for _ in range(3):
            c = rng.uniform(0.5, 2)
            f = c * rng.uniform(1.0001, 4)
            for r in range(L):
                best, _ = brute_force_optimal([c] * L, [f] * L, r, 3)
                p = cycle_time([c] * L, [f] * L, balanced(L, r), 3)
                assert close(p, best), (L, r, c, f, p, best)


def test_k1_no_residents_is_serial():
    rng = random.Random(6)
    for L in range(2, 20):
        c = rng.uniform(0.5, 2)
        f = rng.uniform(0.5, 3)
        assert close(cycle_time([c] * L, [f] * L, set(), 1), L * (c + f))


def test_all_resident_returns_compute_sum():
    c = [1.0, 2.5, 0.5]
    assert cycle_time(c, [9.0] * 3, {0, 1, 2}, 2) == sum(c)
    assert lower_bound(c, [9.0] * 3, {0, 1, 2}) == sum(c)


def test_gaps_and_is_balanced_small_example():
    # L=6, residents {0, 3}: streamed 1,2,4,5; gaps after 1,2,4,5 are 0,1,0,1 (cyclic)
    assert gaps(6, {0, 3}) == [0, 1, 0, 1]
    assert is_balanced(6, {0, 3})
    assert not is_balanced(6, {0, 1})  # gaps 0,0,0,2: a single gap of 2 is not floor/ceil of r/m = 0.5


def test_schedule_shapes_and_compute_order():
    c = [1.0, 2.0, 1.5, 0.5]
    f = [2.0, 1.0, 3.0, 1.0]
    resident = {1}
    iters = 10
    s = schedule(c, f, resident, 2, iters)
    assert len(s["compute"]) == iters * len(c)
    assert len(s["transfer"]) == iters * (len(c) - len(resident))
    ends = [e for _, _, e in s["compute"]]
    assert all(b >= a for a, b in zip(ends, ends[1:]))
    assert all(e >= st for _, st, e in s["compute"])


def test_local_search_respects_budget_and_improves_start():
    rng = random.Random(7)
    L = 10
    c = [rng.uniform(0.5, 2) for _ in range(L)]
    f = [rng.uniform(0.5, 3) for _ in range(L)]
    sizes = [rng.uniform(1, 4) for _ in range(L)]
    k, budget = 2, 30.0
    start = contiguous_first(L, 2)
    period, best = local_search(c, f, sizes, budget, k, start=start, iters=300, seed=0)
    used = sum(sizes[i] for i in best) + k * max(sizes[i] for i in range(L) if i not in best)
    assert used <= budget
    assert period <= cycle_time(c, f, start, k) + 1e-12
    assert close(period, cycle_time(c, f, best, k))


def test_contention_equals_base_when_rates_equal():
    rng = random.Random(8)
    for _ in range(200):
        L = rng.randint(2, 30)
        r = rng.randint(0, L - 1)
        k = rng.randint(1, 5)
        c = [rng.uniform(0.2, 5) for _ in range(L)]
        f = [rng.uniform(0.2, 5) for _ in range(L)]
        resident = random_placement(L, r, rng.randrange(10**6))
        base = cycle_time(c, f, resident, k)
        cont = cycle_time_contention(c, c, f, resident, k)
        assert close(cont, base, 1e-9), (L, r, k, base, cont)


def test_contention_sandwiched_between_base_models():
    rng = random.Random(9)
    for _ in range(200):
        L = rng.randint(2, 30)
        r = rng.randint(0, L - 1)
        k = rng.randint(1, 5)
        c = [rng.uniform(0.2, 5) for _ in range(L)]
        c_conc = [x * rng.uniform(1.0, 2.5) for x in c]
        f = [rng.uniform(0.2, 5) for _ in range(L)]
        resident = random_placement(L, r, rng.randrange(10**6))
        cont = cycle_time_contention(c, c_conc, f, resident, k)
        lo = cycle_time(c, f, resident, k)
        hi = cycle_time(c_conc, f, resident, k)
        assert cont >= lo * (1 - 1e-9), (L, r, k, lo, cont)
        assert cont <= hi * (1 + 1e-9), (L, r, k, cont, hi)


def test_contention_all_resident_is_compute_sum():
    rng = random.Random(10)
    for _ in range(50):
        L = rng.randint(1, 12)
        c = [rng.uniform(0.2, 5) for _ in range(L)]
        c_conc = [x * rng.uniform(1.0, 3.0) for x in c]
        f = [rng.uniform(0.2, 5) for _ in range(L)]
        assert close(cycle_time_contention(c, c_conc, f, set(range(L)), 2), sum(c))


def test_contention_hand_example():
    # L=2, unit 0 resident, one slot. Copy of unit 1 runs during [0, 1]; unit 0 computes at
    # rate 1/2 for that interval (progress 0.5), then at rate 1 (ends at 1.5). Period 2.5.
    assert close(cycle_time_contention([1.0, 1.0], [2.0, 2.0], [1.0, 1.0], {0}, 1), 2.5)


def test_schedule_contention_intervals():
    c = [1.0, 2.0, 1.5, 0.5]
    c_conc = [1.2, 2.5, 1.5, 0.6]
    f = [2.0, 1.0, 3.0, 1.0]
    resident = {1}
    s = schedule_contention(c, c_conc, f, resident, 2, iters=10)
    assert [u for u, _, _ in s["compute"]] == [0, 1, 2, 3]
    starts = [st for _, st, _ in s["compute"]]
    assert starts[0] >= 0.0 and all(b >= a for a, b in zip(starts, starts[1:]))
    for _, st, en in s["compute"]:
        assert en >= st
    assert sorted(u for u, _, _ in s["copy"]) == [0, 2, 3]
    assert all(en >= st for _, st, en in s["copy"])


def test_balanced_is_balanced_up_to_130():
    # every L is covered; for large L a few residents counts per L (cost is quadratic in m)
    for L in range(1, 131):
        rs = range(L + 1) if L <= 40 else sorted({0, 1, L // 3, L // 2, L - 2, L - 1, L} & set(range(L + 1)))
        for r in rs:
            assert is_balanced(L, balanced(L, r)), (L, r)
            assert len(balanced(L, r)) == r


def test_brute_force_k2_uniform_balanced_optimal():
    for L in range(4, 13):
        for fc in (1.1, 1.3, 1.6, 1.9, 2.5, 4.0):
            c, f = 1.0, fc
            for r in range(L):
                best, _ = brute_force_optimal([c] * L, [f] * L, r, 2)
                p = cycle_time([c] * L, [f] * L, balanced(L, r), 2)
                assert close(p, best, 1e-9), (L, fc, r, p, best)


def test_proposition2_band_k2_balanced_bounds():
    rng = random.Random(11)
    done = 0
    while done < 1000:
        L = rng.randint(4, 40)
        r = rng.randint(0, L - 2)  # m >= 2
        m = L - r
        c = rng.uniform(0.5, 2.0)
        f = c * rng.uniform(1.0001, 1.9999)
        p = cycle_time([c] * L, [f] * L, balanced(L, r), 2)
        lo = max(L * c, m * f)
        hi = lo + (m / 2) * (2 * c - f)
        assert lo * (1 - 1e-9) <= p <= hi * (1 + 1e-9), (L, r, c, f, p, lo, hi)
        done += 1


def test_corollary_contiguous_balanced_ratio_bound():
    rng = random.Random(12)
    done = 0
    while done < 1000:
        k = rng.randint(2, 5)
        L = rng.randint(max(4, k), 40)
        r = rng.randint(0, L - k)  # m >= k
        c = rng.uniform(0.5, 2.0)
        f = c * rng.uniform(1.0001, 4.0)
        if (k - 1) * f < 2 * c:
            continue
        cf = cycle_time([c] * L, [f] * L, contiguous_first(L, r), k)
        bal = cycle_time([c] * L, [f] * L, balanced(L, r), k)
        assert cf / bal < 2 - c / f + 1e-9, (k, L, r, c, f, cf / bal)
        done += 1


# ---------------------------------------------------------------- exact steady-state period

def _fr(rng, lo, hi, den=10):
    """Random Fraction in [lo, hi] with denominator den."""
    return Fr(rng.randint(int(round(lo * den)), int(round(hi * den))), den)


def test_exact_matches_simulation_300_instances():
    rng = random.Random(2024)
    rels = []
    for t in range(300):
        L = rng.randint(2, 14)
        if t % 2 == 0:  # uniform compute and transfer times
            c = [_fr(rng, 0.2, 2.0)] * L
            f = [_fr(rng, 0.1, 6.0)] * L
        else:           # non-uniform
            c = [_fr(rng, 0.2, 3.0) for _ in range(L)]
            f = [_fr(rng, 0.1, 6.0) for _ in range(L)]
        res = set(rng.sample(range(L), rng.randint(0, L - 1)))
        k = rng.randint(1, 5)
        ex = cycle_time_exact(c, f, res, k)
        sim = cycle_time([float(x) for x in c], [float(x) for x in f], res, k)
        rels.append(abs(sim - float(ex)) / float(ex))
    mean_rel, max_rel = sum(rels) / len(rels), max(rels)
    zero = sum(1 for x in rels if x <= 1e-12) / len(rels)
    print(f"\nexact vs simulated (300 instances): max rel dev {max_rel:.3e}, mean {mean_rel:.3e}, "
          f"fraction with rel dev <= 1e-12: {zero:.3f}")
    # The simulator averages a finite window of iterations, so a bias of O(1/iters) would be
    # possible in principle; the observed deviation is float rounding (~1e-13). The bound 1e-9
    # leaves about four orders of magnitude of margin.
    assert max_rel <= 1e-9


def test_exact_contiguous_equals_closed_form():
    rng = random.Random(31)
    for _ in range(400):
        L = rng.randint(4, 14)
        r = rng.randint(1, L - 2)
        m = L - r
        k = rng.randint(2, m)
        c = _fr(rng, 0.2, 3.0)
        f = c * Fr(rng.randint(11, 40), 10)  # f > c
        p = cycle_time_exact([c] * L, [f] * L, contiguous_first(L, r), k)
        assert p == contiguous_uniform(L, r, k, c, f), (L, r, k, c, f, p)


def test_exact_balanced_hits_lower_bound_with_copy_slack():
    rng = random.Random(32)
    for _ in range(400):
        k = rng.randint(2, 5)
        L = rng.randint(k, 14)
        r = rng.randint(0, L - k)  # m >= k
        m = L - r
        c = _fr(rng, 0.2, 3.0)
        f = c * Fr(rng.randint(20, 60), 10)  # f >= 2c, so (k - 1) f >= 2c for every k >= 2
        p = cycle_time_exact([c] * L, [f] * L, balanced(L, r), k)
        assert p == max(L * c, m * f), (L, r, k, c, f, p)


def test_exact_all_resident_and_slot_cap():
    c = [Fr(1), Fr(5, 2), Fr(1, 2)]
    f = [Fr(9)] * 3
    assert cycle_time_exact(c, f, {0, 1, 2}, 2) == sum(c)
    # k larger than the number of streamed units is capped at m
    assert cycle_time_exact([Fr(1)] * 4, [Fr(7, 2)] * 4, {0, 1, 2}, 3) == Fr(9, 2)


def test_exact_single_streamed_unit_hand_value():
    # one streamed unit: its copy and compute alternate, period c + f
    assert cycle_time_exact([Fr(1)] * 4, [Fr(7, 2)] * 4, {0, 1, 2}, 3) == Fr(1) + Fr(7, 2)


def test_exact_float_inputs_use_tolerant_path():
    p = cycle_time_exact([1.0, 2.0], [2.0, 1.0], {0}, 1)
    assert isinstance(p, float)
    assert close(p, 3.0)


def test_exact_rejects_zero_slots():
    with pytest.raises(AssertionError):
        cycle_time_exact([Fr(1), Fr(1)], [Fr(1), Fr(1)], set(), 0)


# ---------------------------------------------------------------- place()

def _uniform(L, c, f, size):
    return [c] * L, [f] * L, [size] * L


def _cost_ok(sizes, budget, res_info):
    return memory_cost(sizes, res_info["k"], res_info["resident"]) <= budget * (1 + 1e-12)


def test_place_all_fits_is_all_resident():
    c, f, s = _uniform(5, 1.0, 2.5, 1.0)
    out = place(c, f, s, 7.0)
    assert out["case"] == "all_resident" and out["k"] == 0
    assert out["resident"] == set(range(5))
    assert close(out["period"], 5.0)


def test_place_budget_below_largest_unit_is_infeasible():
    c, f, s = _uniform(6, 1.0, 2.5, 1.0)
    with pytest.raises(ValueError, match="infeasible"):
        place(c, f, s, 0.5)  # M = 0


def test_place_one_unit_fits_single_slot():
    c, f, s = _uniform(6, 1.0, 2.5, 1.0)
    out = place(c, f, s, 1.0)  # M = 1
    assert out["case"] == "single_slot" and out["k"] == 1 and out["resident"] == set()
    assert close(out["period"], 6 * (1.0 + 2.5))  # serial copy then compute


def test_place_two_units_fit():
    c, f, s = _uniform(6, 1.0, 2.5, 1.0)  # f >= 2c, k = 3 excluded (k > M)
    out = place(c, f, s, 2.0)
    assert out["case"] == "uniform_balanced" and out["k"] == 2 and out["resident"] == set()
    assert close(out["period"], max(6 * 1.0, 6 * 2.5))
    assert _cost_ok(s, 2.0, out)


def test_place_respects_budget_when_sizes_differ_within_tolerance():
    c, f = [1.0] * 28, [2.0] * 28
    s = [1.0] * 14 + [1.019] * 14
    for budget in (1.019, 2.05, 3.06, 14.14, 20.3, 28.2):
        assert _cost_ok(s, budget, place(c, f, s, budget)), budget


def test_place_m_equals_L_minus_1():
    L = 6
    c, f, s = _uniform(L, 1.0, 1.5, 1.0)  # band: f < 2c, both k = 2 and k = 3 are candidates
    out = place(c, f, s, 5.0)  # M = 5 = L - 1
    assert out["case"] == "uniform_balanced"
    cands = [cycle_time_exact(c, f, balanced(L, min(5 - k, L - k)), k) for k in (2, 3)]
    assert close(out["period"], min(cands))
    assert _cost_ok(s, 5.0, out)


def test_place_few_streamed_units_when_k_slots_fill_memory():
    L = 8
    c, f, s = _uniform(L, 1.0, 3.0, 1.0)  # f >= 2c: only k = 2; M = 3 gives r = 1, m = 7
    out = place(c, f, s, 3.0)
    assert out["k"] == 2 and len(out["resident"]) == 1
    assert close(out["period"], max(L * 1.0, (L - 1) * 3.0))


def test_place_copy_faster_than_compute():
    c, f, s = _uniform(6, 2.0, 1.0, 1.0)  # f <= c: residents do not help
    out = place(c, f, s, 4.0)
    assert out["case"] == "uniform_copy_bound" and out["k"] == 2 and out["resident"] == set()
    assert close(out["period"], 6 * 2.0)


def test_place_band_picks_faster_of_k2_k3():
    L = 7
    c, f, s = _uniform(L, 1.0, 1.7, 1.0)
    out = place(c, f, s, 4.0)
    cands = []
    for k in (2, 3):
        r = min(4 - k, L - k)
        cands.append(cycle_time_exact(c, f, balanced(L, r), k))
    assert close(out["period"], min(cands))
    assert out["k"] == (2 if cands[0] <= cands[1] else 3)


def test_place_equal_sizes_heterogeneous_compute_goes_nonuniform():
    L = 8
    c = [1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0]
    f = [2.0] * L
    s = [1.0] * L
    out = place(c, f, s, 3.0)
    assert out["case"] == "nonuniform_search"
    assert _cost_ok(s, 3.0, out)


def test_place_random_feasible_and_bounded():
    rng = random.Random(33)
    for _ in range(200):
        L = rng.randint(3, 12)
        c = [rng.uniform(0.5, 2.0) for _ in range(L)]
        f = [rng.uniform(0.5, 4.0) for _ in range(L)]
        s = [rng.uniform(1.0, 4.0) for _ in range(L)]
        budget = rng.uniform(max(s), sum(s) * 1.2)
        out = place(c, f, s, budget)
        assert _cost_ok(s, budget, out), (c, f, s, budget, out)
        assert out["period"] >= lower_bound(c, f, out["resident"]) * (1 - 1e-9)
        if out["k"] > 0:
            assert close(out["period"], cycle_time_exact(c, f, out["resident"], out["k"]))


# ---------------------------------------------------------------- steepest search

def _budget_brute_force(c, f, sizes, budget, k):
    """Minimum exact period over all resident sets within the budget (L <= 10)."""
    L = len(c)
    best = (math.inf, None)
    for mask in range(1 << L):
        R = {i for i in range(L) if mask >> i & 1}
        if memory_cost(sizes, k, R) > budget:
            continue
        p = cycle_time_exact(c, f, R, k)
        if p < best[0]:
            best = (p, R)
    return best


def test_steepest_vs_brute_force_nonuniform():
    rng = random.Random(34)
    gaps_rel, reached, n, skipped = [], 0, 0, 0
    for _ in range(120):
        L = rng.randint(4, 9)
        c = [rng.uniform(0.3, 2.5) for _ in range(L)]
        f = [rng.uniform(0.3, 5.0) for _ in range(L)]
        s = [rng.uniform(1.0, 4.0) for _ in range(L)]
        k = rng.randint(1, 3)
        if k * max(s) >= sum(s) * 0.9:
            skipped += 1
            continue
        budget = rng.uniform(k * max(s), sum(s) * 0.9)  # k slots of the largest unit must fit
        p_s, R_s, info = local_search_steepest(c, f, s, budget, k)
        assert memory_cost(s, k, R_s) <= budget * (1 + 1e-12)
        assert p_s <= info["start_period"] * (1 + 1e-12)  # never worse than the start
        assert info["converged"]
        opt, _ = _budget_brute_force(c, f, s, budget, k)
        gap = p_s / opt - 1
        gaps_rel.append(gap)
        reached += gap <= 1e-9
        n += 1
        # local optimality: no neighbour within budget improves by more than 1e-9
        for Rn in [R_s - {u} for u in R_s] + [R_s | {v} for v in range(L) if v not in R_s] + [
            (R_s - {u}) | {v} for u in R_s for v in range(L) if v not in R_s
        ]:
            if memory_cost(s, k, Rn) <= budget:
                assert cycle_time_exact(c, f, Rn, k) >= p_s * (1 - 1e-9)
    worst = max(gaps_rel)
    print(f"\nsteepest vs budget brute force ({n} nonuniform instances, {skipped} skipped as "
          f"infeasible): reached optimum in {reached}/{n}, mean gap {sum(gaps_rel)/n:.3e}, "
          f"worst gap {worst:.3e}")
    assert n > 50
    assert worst < 1.0  # sanity bound; the reported numbers are the result
