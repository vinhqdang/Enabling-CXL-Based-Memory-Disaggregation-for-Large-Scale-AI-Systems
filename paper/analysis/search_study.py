"""Quality of the non-uniform search and accuracy of the evaluators (CPU only, under a minute).

Writes results/summary/search_study.json. Usage: python3 paper/analysis/search_study.py
"""
import itertools
import json
import multiprocessing as mp
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from placement import balanced, cycle_time, memory_cost, place, random_placement  # noqa: E402
from placement.model import cycle_time_exact  # noqa: E402

N_SEARCH, N_EVAL = 300, 3000


def search_case(seed):
    """Relative gap of place() to exhaustive search on one random non-uniform instance."""
    rng = random.Random(seed)
    L = rng.randint(5, 9)
    c = [rng.uniform(0.3, 3) for _ in range(L)]
    z = [rng.choice([1, 1, 1, 2, 4]) for _ in range(L)]
    f = [x * rng.uniform(1, 2.5) for x in z]
    B = rng.uniform(max(z), sum(z) * 0.95)
    best = min(cycle_time_exact(c, f, set(R), k) for k in range(1, 5) for q in range(L)
               for R in itertools.combinations(range(L), q) if memory_cost(z, k, set(R)) <= B)
    return [place(c, f, z, B, n_random=n)["period"] / best - 1 for n in (0, 8)]


def eval_case(seed):
    """Relative deviation of the 200-iteration simulation from the exact circuit mean."""
    rng = random.Random(10_000 + seed)
    L = rng.randint(4, 32)
    r, k = rng.randint(0, L - 3), rng.choice([2, 2, 3])
    if seed % 2:
        c, f = [1.0] * L, [rng.uniform(1.01, 2.6)] * L
    else:
        c, f = [rng.uniform(0.3, 3) for _ in range(L)], [rng.uniform(0.3, 5) for _ in range(L)]
    R = balanced(L, r) if rng.random() < 0.5 else random_placement(L, r, seed)
    return abs(cycle_time(c, f, R, k) / cycle_time_exact(c, f, R, k) - 1)


def main():
    with mp.Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        gaps = pool.map(search_case, range(N_SEARCH))
        dev = pool.map(eval_case, range(N_EVAL), chunksize=50)
    out = {"n_search": N_SEARCH, "n_eval": N_EVAL, "eval_max_dev": max(dev), "eval_mean_dev": sum(dev) / len(dev)}
    for j, name in enumerate(("two_starts", "ten_starts")):
        g = [x[j] for x in gaps]
        out[name] = {"optimal": sum(x < 1e-9 for x in g), "mean_gap_pct": 100 * sum(g) / len(g),
                     "max_gap_pct": 100 * max(g)}
    json.dump(out, open(os.path.join(ROOT, "results", "summary", "search_study.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
