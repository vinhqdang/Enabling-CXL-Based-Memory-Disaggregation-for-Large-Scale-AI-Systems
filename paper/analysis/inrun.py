"""Default clocks: does the pipeline model hold when c_i is taken from the streaming run itself?

After the timed iterations of a configuration the runtime executes two more and records the start and end
of every computation and copy of the second. The model evaluated with these times predicts the mean of the
timed iterations. Compared with the usual calibration (c_i measured with all layers resident).
Writes results/summary/inrun.json.
"""
import collections
import glob
import json
import os
import statistics as st

from robust import RAW, ROOT, err_stats, f_of, load_session, predict, recs
from placement import cycle_time


TOL = 0.05  # isolated and recorded copies must be this close to the loaded copy time


def study(path):
    s = load_session(path)
    out = []
    for r in recs(path):
        if r["kind"] != "stream" or not r["m"] or not r.get("timeline_compute"):
            continue
        wl = next((w for w in s["c"] if w.split("@")[0] == r["workload"]), None)
        if wl is None:
            continue
        N = len(s["c"][wl])
        c = [0.0] * N
        for u, a, b in r["timeline_compute"]:
            c[u] = b - a
        f = list(f_of(s, wl))
        for u in {u for u, _, _ in r["timeline_copy"]}:
            f[u] = st.mean(b - a for v, a, b in r["timeline_copy"] if v == u)
        probe = (r.get("link_pre_ms") or []) + (r.get("link_post_ms") or [])
        seen = probe + [b - a for _, a, b in r["timeline_copy"]]
        f0 = st.mean(f_of(s, wl))
        stable = all(abs(x / f0 - 1) <= TOL for x in seen) if probe else None  # does not use the iteration time
        out.append(dict(workload=wl, stable=stable, placement=r["placement"], r=r["r"], k=r["k"], ms=r["period_ms"],
                        inrun=cycle_time(c, f, set(r["resident"]), r["k"]),
                        inrun_c=cycle_time(c, f_of(s, wl), set(r["resident"]), r["k"]),
                        calibrated=predict(s, wl, r["resident"], r["k"])))
    return s, out


if __name__ == "__main__":
    res = {}
    for p in sorted(glob.glob(os.path.join(RAW, "*unlocked*.log")) + glob.glob(os.path.join(RAW, "*robustdef*.log"))):
        s, rows = study(p)
        if not rows:
            continue
        name = s["name"]
        res[name] = {"gpu": s["gpu"], "n": len(rows)}
        if rows[0]["stable"] is not None:
            for flag, label in ((True, "stable"), (False, "unstable")):
                v = [x for x in rows if x["stable"] is flag]
                for key in ("calibrated", "inrun_c"):
                    res[name][f"{label}_{key}"] = err_stats([x["ms"] / x[key] - 1 for x in v]) if v else None
                print(name, label, len(v), {k: round(q, 2) for k, q in (res[name][label + "_inrun_c"] or {}).items()})
        for key in ("calibrated", "inrun_c", "inrun"):
            res[name][key] = err_stats([x["ms"] / x[key] - 1 for x in rows])
            for q in ("contiguous_first", "balanced"):
                e = [x["ms"] / x[key] - 1 for x in rows if x["placement"] == q]
                res[name][f"{key}_{q}"] = err_stats(e) if e else None
        print(name, s["gpu"], len(rows))
        for key in ("calibrated", "inrun_c", "inrun"):
            print("  %-10s" % key, {k: round(v, 2) for k, v in res[name][key].items()},
                  "| contig", round((res[name][key + "_contiguous_first"] or {"mean": 0})["mean"], 2),
                  "bal", round((res[name][key + "_balanced"] or {"mean": 0})["mean"], 2))
    json.dump(res, open(os.path.join(ROOT, "results", "summary", "inrun.json"), "w"), indent=1)
