"""Complete-model runs (runtime/full_llm.py): model accuracy and placement ratios.

A run counts as "link-stable" when the isolated copies taken directly before and after it, outside the
timed region, are all within 5% of the unloaded copy time. The criterion does not use the measured
iteration time. Logs without these copies are reported without the split.
Writes results/summary/llm.json.
"""
import collections
import glob
import json
import os
import statistics as st

from robust import RAW, ROOT, cycle_time, err_stats, recs

TOL = 0.05


def load(path):
    R = recs(path)
    dev = next(r for r in R if r["kind"] == "device")
    mod = next(r for r in R if r["kind"] == "model")
    L = mod["L"]
    f = collections.defaultdict(list)
    for r in R:
        if r["kind"] == "h2d":
            f[r["unit_index"]].append(r)
    best = [min(min(x["durations_ms"][1:]) for x in f[u]) for u in range(L)]  # unloaded copy time
    streams = [r for r in R if r["kind"] == "stream" and r["m"]]
    settled = bool(streams) and all((r.get("settle_s") or 0) > 0 for r in streams)
    if settled:  # the link speed follows the power state: use the copy time in the loaded state
        fl = st.median(x for r in streams for x in r["link_pre_ms"][1:])
        best = [fl] * L
    allres = {}
    # compute records carry no repetition index: assign it from the preceding workload record
    c, key = {}, None
    for r in R:
        if r["kind"] == "workload":
            key = (r["workload"], r["rep"])
            c[key] = {}
        elif r["kind"] == "compute":
            c[key][r["unit_index"]] = r["c_ms"]
        elif r["kind"] == "stream" and r["placement"] == "all_resident":
            allres[r["workload"], r["rep"]] = r["period_ms"]
    runs = []
    for r in R:
        if r["kind"] != "stream" or not r["m"]:
            continue
        key = (r["workload"], r["rep"])
        cc = [c[key][u] for u in range(L)] + [c[key][None]]
        k = allres[key] / sum(cc) if key in allres else 1.0
        cc = [x * k for x in cc]
        p = cycle_time(cc, best + [0.0], set(r["resident"]) | {L}, r["k"])  # last unit: head etc., always resident
        inrun = None
        if r.get("layer_run_ms"):  # compute times scaled by those of the resident layers during this very run
            q = st.median(r["layer_run_ms"][u] / c[key][u] for u in r["resident"] if u)
            raw = [c[key][u] * q for u in range(L)] + [c[key][None] * q]
            inrun = r["period_ms"] / cycle_time(raw, best + [0.0], set(r["resident"]) | {L}, r["k"]) - 1
        ok = None
        if r.get("link_pre_ms"):
            probe = r["link_pre_ms"][1:] + r["link_post_ms"][1:]
            ok = max(probe) <= (1 + TOL) * best[r["link_unit"]]
        runs.append(dict(workload=r["workload"], rep=r["rep"], placement=r["placement"], r=r["r"], k=r["k"],
                         ms=r["period_ms"], pred=p, err=r["period_ms"] / p - 1, ok=ok, inrun=inrun,
                         fc=st.mean(best) / st.mean(cc[:L]), clock=r.get("sm_clock_mean"), low=r.get("sm_clock_min")))
    checks = [r for r in R if r["kind"] == "check"]
    return dict(name=os.path.basename(path)[:-4], gpu=dev["name"], model=mod["model"], L=L, f_ms=st.mean(best),
                gbps=mod["layer_bytes"] / st.mean(best) / 1e6, runs=runs,
                checks=[(x["config"], x["token_match"], x["max_logit_diff"], x["n_new"]) for x in checks])


def summarise(s):
    R = s["runs"]
    probed = any(r["ok"] is not None for r in R)
    use = [r for r in R if r["ok"]] if probed else R
    rows = []
    for key in dict.fromkeys((r["workload"], r["r"], r["k"]) for r in use):
        by = collections.defaultdict(list)
        pred = {}
        for r in use:
            if (r["workload"], r["r"], r["k"]) == key:
                by[r["placement"]].append(r["ms"])
                pred.setdefault(r["placement"], []).append(r["pred"])
        if "balanced" not in by or "contiguous_first" not in by:
            continue
        b, pb = st.mean(by["balanced"]), st.mean(pred["balanced"])
        rnd = [st.mean(v) / b for p, v in by.items() if p.startswith("random")]
        rows.append(dict(workload=key[0], r=key[1], k=key[2], n=min(len(by["balanced"]), len(by["contiguous_first"])),
                         balanced_ms=b, contig=st.mean(by["contiguous_first"]) / b,
                         contig_model=st.mean(pred["contiguous_first"]) / pb,
                         rand=rnd, fc=st.mean(r["fc"] for r in use if r["workload"] == key[0])))
    wl = {}
    for w in dict.fromkeys(r["workload"] for r in R):
        a = [r["err"] for r in use if r["workload"] == w]
        wl[w] = dict(total=sum(r["workload"] == w for r in R), used=len(a), fc=st.mean(r["fc"] for r in R if r["workload"] == w),
                     **(err_stats(a) if a else {}))
    out = {k: s[k] for k in ("name", "gpu", "model", "L", "f_ms", "gbps", "checks")}
    lock = max((r["clock"] or 0) for r in R)
    dip = [r["clock"] for r in R if r["low"] and r["low"] < lock - 1]
    ir = [r["inrun"] for r in R if r["inrun"] is not None]
    out["inrun"] = err_stats(ir) if ir else None
    out.update(dip_n=len(dip), dip_mhz=st.mean(dip) if dip else None, total=len(R), probed=probed, used=len(use), all=err_stats([r["err"] for r in R]),
               stable=err_stats([r["err"] for r in use]) if use else None,
               unstable=err_stats([r["err"] for r in R if not r["ok"]]) if probed and any(not r["ok"] for r in R) else None,
               workloads=wl, rows=rows)
    return out


if __name__ == "__main__":
    res = [summarise(load(p)) for p in sorted(glob.glob(os.path.join(RAW, "*_llm_*.log")))]
    json.dump(res, open(os.path.join(ROOT, "results", "summary", "llm.json"), "w"), indent=1)
    for s in res:
        print("==", s["name"], s["gpu"], s["model"], "f %.2f ms %.1f GB/s" % (s["f_ms"], s["gbps"]), "used", s["used"], "/", s["total"])
        print("  checks", s["checks"])
        print("  all", s["all"], "\n  stable", s["stable"], "\n  unstable", s["unstable"])
        for w, v in s["workloads"].items():
            print("  ", w, {k: round(x, 2) for k, x in v.items()})
        for r in s["rows"]:
            print("    ", r["workload"], r["r"], r["k"], "n", r["n"], "bal %.1f contig %.3f model %.3f" % (r["balanced_ms"], r["contig"], r["contig_model"]), "rand", [round(x, 2) for x in r["rand"]])
