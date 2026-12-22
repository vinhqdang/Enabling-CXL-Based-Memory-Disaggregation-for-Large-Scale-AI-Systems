"""Statistics of the repeated-run study and of the complete-model runs.

Inputs : results/raw/*_robust_*.log (runtime/robust_bench.py), results/raw/*_llm_*.log (runtime/full_llm.py),
         results/summary/search_study.json
Outputs: results/summary/robust.json, results/summary/robust_table.csv,
         paper/numbers_robust.tex, paper/tab_robust.tex, paper/tab_llm.tex, paper/figs/fig_robust.pdf

Sessions (separate virtual machines) are the independent unit. Confidence intervals are Student t
intervals over session means.
"""
import collections
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from placement import cycle_time  # noqa: E402

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}
RAW = os.path.join(ROOT, "results", "raw")


def recs(path):
    out = []
    for line in open(path, "rb"):
        if line.startswith(b"REC "):
            try:
                out.append(json.loads(line[4:].decode("utf-8", "replace")))
            except ValueError:
                pass
    return out


def ci(xs):
    """mean and half-width of the 95% t interval (None for a single value)."""
    m = st.mean(xs)
    if len(xs) < 2:
        return m, None
    return m, T975[len(xs) - 1] * st.stdev(xs) / math.sqrt(len(xs))


def load_session(path):
    """One log: per-unit times, all-resident time and stream runs per workload."""
    rs = recs(path)
    dev = next((r for r in rs if r["kind"] == "device"), {})
    f = {r["unit_index"]: r["f_ms"] for r in rs if r["kind"] == "h2d"}
    floaded = collections.defaultdict(dict)  # copy times measured after each workload's warm-up, if recorded
    for r in rs:
        if r["kind"] == "h2d_loaded":
            floaded[r["workload"]][r["unit_index"]] = r["f_ms"]
    c, allres, end, runs = collections.defaultdict(dict), {}, {}, collections.defaultdict(list)
    for r in rs:
        if r["kind"] == "compute":
            c[r["workload"]][r["unit_index"]] = r["c_ms"]
        elif r["kind"] == "stream":
            wl = r["workload"]
            if r["placement"] == "all_resident":
                (end if r["exp"].endswith("end") else allres)[wl] = r["period_ms"]
            else:
                runs[wl].append(r)
    # workload key = name@lock; a lock is "held" if the clock never fell below it during calibration
    lock = {r["workload"]: r["target_mhz"] for r in rs if r["kind"] == "clock" and r.get("workload") and r.get("locked")}
    low = collections.defaultdict(lambda: 1e9)
    for r in rs:
        if r["kind"] == "compute" and r.get("sm_clock_min"):
            low[r["workload"]] = min(low[r["workload"]], r["sm_clock_min"])
    ren = {w: f"{w}@{lock[w]}" if w in lock else w for w in c}
    held = {ren[w]: (w not in lock or low[w] >= lock[w]) for w in c}
    c, allres, end, runs, floaded = ({ren[w]: v for w, v in d.items() if w in ren} for d in (c, allres, end, runs, floaded))
    name = os.path.basename(path)[:-4]
    return {"name": name, "gpu": dev.get("name"), "model": next((r["model"] for r in rs if r["kind"] == "model"), None),
            "f": [f[u] for u in sorted(f)], "c": {w: [v[u] for u in sorted(v)] for w, v in c.items()},
            "allres": allres, "allres_end": end, "runs": runs, "held": held,
            "f_wl": {w: [v[u] for u in sorted(v)] for w, v in floaded.items()}}


def f_of(s, wl):
    """Per-unit copy times for a workload: loaded-state values when the log has them.

    All units have the same size, so the median over the units is used; a short disturbance of the
    shared path during the calibration then does not enter the prediction.
    """
    v = s.get("f_wl", {}).get(wl)
    return [st.median(v)] * len(v) if v else s["f"]


def scaled_c(s, wl):
    c = s["c"][wl]
    a = s["allres"].get(wl)
    k = a / sum(c) if a else 1.0
    return [k * x for x in c]


def predict(s, wl, resident, k, cache={}):
    key = (s["name"], wl, tuple(sorted(resident)), k)
    if key not in cache:
        cache[key] = cycle_time(scaled_c(s, wl), f_of(s, wl), set(resident), k)
    return cache[key]


def err_stats(e):
    a = sorted(abs(x) * 100 for x in e)
    return {"n": len(a), "mean": st.mean(a), "median": st.median(a), "p95": a[min(len(a) - 1, int(0.95 * len(a)))],
            "max": a[-1], "bias": 100 * st.mean(e)}


def restrict(s, want):
    """The part of a session whose clock lock was held (want=True) or lost (want=False)."""
    keep = [w for w, h in s["held"].items() if h == want]
    out = dict(s)
    for k in ("c", "allres", "allres_end", "runs"):
        out[k] = {w: v for w, v in s[k].items() if w in keep}
    return out


def study(sessions):
    """Per-configuration statistics and model errors for a group of sessions with one setting."""
    cells = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    within, cross, seq = [], [], []
    per = collections.defaultdict(list)
    for i, s in enumerate(sessions):
        for wl, runs in s["runs"].items():
            for r in runs:
                cells[(wl, r["r"], r["k"])][r["placement"]][i].append(r["period_ms"])
                within.append(r["period_ms"] / predict(s, wl, r["resident"], r["k"]) - 1)
                per[s["name"]].append(within[-1])
                for j, o in enumerate(sessions):
                    if j != i and wl in o["c"]:
                        cross.append(r["period_ms"] / predict(o, wl, r["resident"], r["k"]) - 1)
            if wl in s["allres_end"]:
                seq.append(s["allres_end"][wl] / s["allres"][wl] - 1)
    rows, cv = [], []
    for (wl, r, k), pl in sorted(cells.items(), key=lambda x: (x[0][0].split(":")[0] != "pre", int(re.split("[:@]", x[0][0])[1]), x[0][1], x[0][2])):
        n = len(sessions)
        bal = [st.mean(pl["balanced"][i]) for i in range(n) if pl["balanced"][i]]
        ok = [i for i in range(n) if pl["balanced"][i]]
        for p in ("balanced", "contiguous_first"):
            cv += [st.stdev(v) / st.mean(v) for v in pl[p].values() if len(v) > 1]
        con = [st.mean(pl["contiguous_first"][i]) / st.mean(pl["balanced"][i]) for i in ok]
        rnd = {p: st.mean([st.mean(pl[p][i]) / st.mean(pl["balanced"][i]) for i in ok if pl[p][i]])
               for p in pl if p.startswith("random")}
        rm = [st.mean([st.mean(pl[p][i]) for p in rnd if pl[p][i]]) / st.mean(pl["balanced"][i]) for i in ok] if rnd else []
        row = {"workload": wl, "r": r, "k": k, "balanced_ms": st.mean(bal), "sessions": len(ok), "n_random": len(rnd)}
        row["contig"], row["contig_ci"] = ci(con)
        if rnd:
            row["rand"], row["rand_ci"] = ci(rm)
            row["rand_min"], row["rand_max"] = min(rnd.values()), max(rnd.values())
            row["rand_sd"] = st.stdev(rnd.values()) if len(rnd) > 1 else 0.0
            row["rand_all"] = sorted(rnd.values())
        s0 = [sessions[i] for i in ok]
        row["contig_model"] = st.mean([predict(s, wl, range(r), k) / predict(
            s, wl, next(x["resident"] for x in s["runs"][wl] if x["placement"] == "balanced" and x["r"] == r), k) for s in s0])
        rows.append(row)
    out = {"sessions": [s["name"] for s in sessions], "gpu": sessions[0]["gpu"], "model": sessions[0]["model"],
           "runs": len(within), "within": err_stats(within), "per_session": {n: err_stats(e) for n, e in per.items()}, "rows": rows,
           "cv_mean_pct": 100 * st.mean(cv) if cv else None, "cv_max_pct": 100 * max(cv) if cv else None,
           "drift_max_pct": 100 * max(map(abs, seq)) if seq else None,
           "f_over_c": {w: st.mean([st.mean(f_of(s, w)) / st.mean(scaled_c(s, w)) for s in sessions if w in s["c"]])
                        for w in dict.fromkeys(w for s in sessions for w in s["c"])}}
    if cross:
        out["cross"] = err_stats(cross)
    return out


if __name__ == "__main__":
    groups = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RAW, "*_robust_*.log"))):
        groups[re.sub(r"_?S\d+$", "", os.path.basename(p)[:-4])].append(load_session(p))
    res = {}
    for g, v in groups.items():
        res[g] = study([restrict(s, True) for s in v])
        res[g]["all_runs"] = study(v)["within"]
        bad = [restrict(s, False) for s in v if not all(s["held"].values())]
        res[g]["lost_lock"] = [{"session": s["name"], "workload": w, **{k: x for k, x in study([dict(s, runs={w: r})])["within"].items()}}
                               for s in bad for w, r in s["runs"].items()]
    json.dump(res, open(os.path.join(ROOT, "results", "summary", "robust.json"), "w"), indent=1)
    for g, s in res.items():
        print(f"== {g}: {s['gpu']} sessions={len(s['sessions'])} runs={s['runs']}")
        print("  within", {k: round(v, 2) for k, v in s["within"].items()}, "cross",
              {k: round(v, 2) for k, v in s.get("cross", {}).items()})
        print("  all", s["all_runs"], "lost", s["lost_lock"])
        print("  cv mean/max", s["cv_mean_pct"], s["cv_max_pct"], "drift", s["drift_max_pct"], "f/c", s["f_over_c"])
        for r in s["rows"]:
            print("  ", r["workload"], r["r"], r["k"], f"bal {r['balanced_ms']:.1f} contig {r['contig']:.3f}±{r['contig_ci'] or 0:.3f} "
                  f"(model {r['contig_model']:.3f}) rand {r.get('rand', 0):.3f}±{r.get('rand_ci') or 0:.3f} "
                  f"[{r.get('rand_min', 0):.3f},{r.get('rand_max', 0):.3f}]")
    # ------------------------------------------------------------ macros
    import make_robust_tex
    make_robust_tex.write(res)
