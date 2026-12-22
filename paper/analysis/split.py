"""Whole-layer placements against a split of every layer (runtime/split_bench.py).

Input : results/raw/t4_split_S*.log
Output: results/summary/split.json

With r of L layers' worth of resident weights, "split" keeps the fraction r/L of every layer
resident and streams the rest, so the model sees L streamed units with the copy time of the
streamed part. Sessions (separate virtual machines) are the independent unit.
"""
import collections
import glob
import json
import os
import statistics as st

from robust import RAW, ROOT, ci, cycle_time, err_stats, f_of, load_session, recs, scaled_c


def part_times(path, s):
    """(workload key, r) -> median copy time of the streamed part, and the outcome of the output checks."""
    d, checks = collections.defaultdict(list), []
    for r in recs(path):
        if r["kind"] == "h2d_part":
            d[(r["workload"], r["r"])].append(r["f_ms"])
        elif r["kind"] == "split_check":
            checks.append((r["equal"], r["finite"]))
    names = {w.split("@")[0]: w for w in s["c"]}
    return {(names[w], r): st.median(v) for (w, r), v in d.items() if w in names}, checks


def main():
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    err, lost, checks, cvs, slow, dips, steady = collections.defaultdict(list), [], [], [], [], [], []
    ratio = collections.defaultdict(list)
    paths = sorted(glob.glob(os.path.join(RAW, "t4_split_S*.log")))
    for path in paths:
        s = load_session(path)
        fp, ch = part_times(path, s)
        checks += ch
        for wl, runs in s["runs"].items():
            if not s["held"][wl]:
                lost.append((s["name"], wl, len(runs)))
                continue
            c, f = scaled_c(s, wl), f_of(s, wl)
            L = len(c)
            ratio[wl].append(st.mean(f) / st.mean(c))
            per = collections.defaultdict(list)
            lock = float(wl.split("@")[1])
            for r in runs:
                split = r["placement"] == "split"
                p = (cycle_time(c, [fp[(wl, r["r"])]] * L, set(), r["k"]) if split
                     else cycle_time(c, f, set(r["resident"]), r["k"]))
                e = r["period_ms"] / p - 1
                err[r["placement"]].append(e)
                if r["sm_clock_min"] < lock:  # power limit reached during the run
                    dips.append({"session": s["name"], "workload": wl, "placement": r["placement"], "r": r["r"], "k": r["k"],
                                 "clock_min": r["sm_clock_min"], "clock_mean": r["sm_clock_mean"], "err_pct": 100 * e})
                else:
                    steady.append(e)
                per[(r["r"], r["k"], r["placement"])].append((r["period_ms"], p))
            for (r, k, pl), v in per.items():
                xs = [a for a, _ in v]
                if len(xs) > 1:
                    cvs.append(100 * st.stdev(xs) / st.mean(xs))
                bound = max(sum(c), sum(f[r:]))
                cells[(wl, r, k)][pl].append((st.mean(xs), v[0][1], bound))
            for r in (7, 14, 21):
                if (wl, r) in fp:
                    slow.append(100 * (fp[(wl, r)] / (st.mean(f) * (L - r) / L) - 1))
    rows = []
    for (wl, r, k), d in sorted(cells.items(), key=lambda x: (x[0][0][0] != "p", int(x[0][0].split("@")[0].split(":")[1]), x[0][1:])):
        row = {"workload": wl, "r": r, "k": k, "sessions": len(d["split"]),
               "bound_ms": st.mean(b for _, _, b in d["split"])}
        for pl, v in d.items():
            m, h = ci([a / b for a, _, b in v])
            row[pl] = {"ms": st.mean(a for a, _, _ in v), "over_bound": m, "ci": h,
                       "model_over_bound": st.mean(p / b for _, p, b in v)}
        rows.append(row)
    out = {"sessions": [os.path.basename(p)[:-4] for p in paths], "runs": sum(map(len, err.values())), "rows": rows,
           "err": {k: err_stats(v) for k, v in err.items()}, "err_all": err_stats([x for v in err.values() for x in v]),
           "f_over_c": {w: st.mean(v) for w, v in ratio.items()}, "lost_lock": lost, "clock_dips": dips, "err_steady_clock": err_stats(steady),
           "checks": len(checks), "checks_equal": sum(e for e, _ in checks), "finite_min": min(f for _, f in checks),
           "cv_max_pct": max(cvs), "part_copy_excess_pct": [min(slow), max(slow)]}
    json.dump(out, open(os.path.join(ROOT, "results", "summary", "split.json"), "w"), indent=1)
    print({k: v for k, v in out.items() if k != "rows"})
    for x in rows:
        print(x["workload"], x["r"], x["k"], x["sessions"], *(f"{p}={x[p]['over_bound']:.3f}/{x[p]['model_over_bound']:.3f}"
              for p in ("contiguous_first", "balanced", "split") if p in x))


if __name__ == "__main__":
    main()
