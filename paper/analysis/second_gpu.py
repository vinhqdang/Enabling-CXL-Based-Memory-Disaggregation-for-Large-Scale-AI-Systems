"""Second GPU architecture (RTX 5000 Ada laptop, default clocks): placement ratios and model errors.

Reported session: S2, in which every timed run follows 4 s of untimed streaming. S1 lacked this phase and
is summarised only by its errors. Writes results/summary/second_gpu.json.
"""
import collections
import json
import os
import statistics as st

from robust import RAW, ROOT, err_stats, f_of, load_session, predict, recs
from placement import cycle_time


def analyse(path):
    s = load_session(path)
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    err, cal, cin, clk = [], [], collections.defaultdict(list), collections.defaultdict(list)
    for r in recs(path):
        if r["kind"] != "stream" or not r["m"]:
            continue
        wl, f = r["workload"], f_of(s, r["workload"])
        c = [0.0] * len(f)
        for u, a, b in r["timeline_compute"]:
            c[u] = b - a
        p = cycle_time(c, f, set(r["resident"]), r["k"])
        err.append(r["period_ms"] / p - 1)
        cal.append(r["period_ms"] / predict(s, wl, r["resident"], r["k"]) - 1)
        cin[wl].append(st.mean(c))
        clk[wl].append(r["sm_clock_mean"])
        cells[wl, r["r"], r["k"]][r["placement"]].append((r["period_ms"], p))
    rows = []
    for (wl, r, k), pl in sorted(cells.items(), key=lambda x: (int(x[0][0].split(":")[1]), x[0][1:])):
        ms = {q: st.mean(x[0] for x in v) for q, v in pl.items()}
        pr = {q: st.mean(x[1] for x in v) for q, v in pl.items()}
        rnd = [ms[q] / ms["balanced"] for q in ms if q.startswith("random")]
        rows.append(dict(workload=wl, r=r, k=k, balanced_ms=ms["balanced"], contig=ms["contiguous_first"] / ms["balanced"],
                         contig_model=pr["contiguous_first"] / pr["balanced"], rand=st.mean(rnd), rand_min=min(rnd), rand_max=max(rnd)))
    cv = [st.stdev(x[0] for x in v) / st.mean(x[0] for x in v) for pl in cells.values() for v in pl.values() if len(v) > 1]
    return dict(gpu=s["gpu"], n=len(err), inrun=err_stats(err), calibrated=err_stats(cal), rows=rows,
                f_idle_ms=st.mean(s["f"]), f_ms={w: f_of(s, w)[0] for w in cin}, c_ms={w: st.mean(v) for w, v in cin.items()},
                fc={w: f_of(s, w)[0] / st.mean(v) for w, v in cin.items()},
                clock={w: [min(v), st.mean(v), max(v)] for w, v in clk.items()},
                cv_mean_pct=100 * st.mean(cv), cv_max_pct=100 * max(cv))


if __name__ == "__main__":
    out = {n: analyse(os.path.join(RAW, f"rtx5000ada_robustdef_{n}.log")) for n in ("S1", "S2")}
    json.dump(out, open(os.path.join(ROOT, "results", "summary", "second_gpu.json"), "w"), indent=1)
    s = out["S2"]
    print({k: v for k, v in s.items() if k != "rows"})
    for r in s["rows"]:
        print(r["workload"], r["r"], r["k"], "bal %.1f contig %.3f (model %.3f) rand %.3f [%.3f, %.3f]" % (
            r["balanced_ms"], r["contig"], r["contig_model"], r["rand"], r["rand_min"], r["rand_max"]))
