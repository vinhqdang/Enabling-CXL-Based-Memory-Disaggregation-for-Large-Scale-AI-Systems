"""Error of the model at default clocks by placement, and prediction intervals from two clock states.

Reads results/summary/stream_table.csv (group "unlocked") and results/raw/t4_unlocked_G.log.
Writes results/summary/default_clock.json. Usage: python3 paper/analysis/default_clock.py
"""
import collections
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from placement import cycle_time  # noqa: E402
from robust import RAW, load_session, recs, scaled_c  # noqa: E402

F_MAX = 1590.0  # maximum SM clock of the T4, MHz


def main():
    path = os.path.join(RAW, "t4_unlocked_G.log")
    s = load_session(path)
    clk = collections.defaultdict(list)
    for r in recs(path):
        if r["kind"] == "compute" and r.get("sm_clock_mean"):
            clk[r["workload"]].append(r["sm_clock_mean"])
    rows, wclk = [], {}
    for wl, runs in s["runs"].items():
        c = scaled_c(s, wl)
        cal_clock = st.mean(clk[wl])
        wclk[wl] = {"calibration_mhz": cal_clock, "stream_mhz": st.mean([r["sm_clock_mean"] for r in runs if r["sm_clock_mean"]])}
        fast = [x * cal_clock / F_MAX for x in c]
        for r in runs:
            hi = cycle_time(c, s["f"], set(r["resident"]), r["k"])
            lo = cycle_time(fast, s["f"], set(r["resident"]), r["k"])
            rows.append(dict(wl=wl, pl=r["placement"], r=r["r"], k=r["k"], t=r["period_ms"], lo=lo, hi=hi,
                             err=r["period_ms"] / hi - 1, clock=r["sm_clock_mean"]))
    out = {"clocks": wclk, "n": len(rows)}
    grp = {"balanced": ("balanced",), "contiguous": ("contiguous_first", "contiguous_last"), "random": ("random0",), "none": ("none",)}
    for g, names in grp.items():
        e = [100 * x["err"] for x in rows if x["pl"] in names]
        out[g] = {"n": len(e), "mape": st.mean(map(abs, e)), "bias": st.mean(e), "max": max(map(abs, e))}
    for tol in (0.0, 0.01, 0.03, 0.05):
        out[f"inside_tol{tol}"] = sum(x["lo"] * (1 - tol) <= x["t"] <= x["hi"] * (1 + tol) for x in rows)
    out["worst_above_pct"] = 100 * max(x["t"] / x["hi"] - 1 for x in rows)
    out["worst_below_pct"] = 100 * max(1 - x["t"] / x["lo"] for x in rows)
    out["interval_width_mean_pct"] = 100 * st.mean(x["hi"] / x["lo"] - 1 for x in rows)
    json.dump(out, open(os.path.join(ROOT, "results", "summary", "default_clock.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
