"""LaTeX macros for the revision: search study, default-clock study and repeated-run study."""
import json
import math
import os
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUM = os.path.join(ROOT, "results", "summary")


def load(name):
    p = os.path.join(SUM, name)
    return json.load(open(p)) if os.path.exists(p) else None


def sci(x):
    e = math.floor(math.log10(x))
    return f"${math.ceil(x / 10 ** e)}\\times10^{{{e}}}$"


def mhz(x):
    s = f"{x:.0f}"
    return s if len(s) < 4 else s[:-3] + "\\," + s[-3:]


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def wname(w):
    kind, a = w.split("@")[0].split(":")[:2]
    return f"prefill $T={a}$" if kind == "pre" else f"decode $B={a}$" if a != "16" or "@" in w else "decode $B=16$"


def robust_macros(m, s):
    order = {}  # keep the clocks of one workload together, higher clock first
    for w in dict.fromkeys(r["workload"] for r in s["rows"]):
        base, _, lock = w.partition("@")
        order.setdefault(base, []).append((-float(lock or 0), w))
    order = {w: (i, j) for i, v in enumerate(order.values()) for j, (_, w) in enumerate(sorted(v))}
    rows = sorted(s["rows"], key=lambda r: (order[r["workload"]], r["r"], r["k"]))
    three = [r for r in rows if r["k"] == 3]
    m.update(nRobSess=WORDS[len(s["sessions"])], nRobN=s["runs"], nRobCvMean=f"{s['cv_mean_pct']:.2f}", nRobCvMax=f"{s['cv_max_pct']:.2f}",
             nRobDrift=f"{s['drift_max_pct']:.2f}", nRobWithin=f"{s['within']['mean']:.2f}", nRobWithinMax=f"{s['within']['max']:.2f}",
             nRobAllN=s["all_runs"]["n"], nRobAll=f"{s['all_runs']['mean']:.2f}", nRobAllMax=f"{s['all_runs']['max']:.2f}",
             nRobRandThree=f"{100 * (max(r['rand'] for r in three) - 1):.1f}",
             nRobRandWorst=f"{100 * (max(r['rand_max'] for r in rows) - 1):.0f}",
             nRobRandBest=f"{100 * (1 - min(r['rand_min'] for r in rows)):.1f}")
    per = dict(s["per_session"])
    worst = per.pop(max(per, key=lambda n: per[n]["max"]))  # session with bandwidth dips
    m.update(nRobDipMean=f"{worst['mean']:.2f}", nRobDipMax=f"{worst['max']:.2f}",
             nRobRestMax=f"{max(v['max'] for v in per.values()):.2f}")
    if "cross" in s:
        m.update(nRobCross=f"{s['cross']['mean']:.2f}", nRobCrossMax=f"{s['cross']['max']:.2f}", nRobCrossN=s["cross"]["n"])
    top = max(rows, key=lambda r: r["contig"])
    m.update(nRobTop=f"{top['contig']:.2f}", nRobTopCi=f"{top['contig_ci'] or 0:.3f}")
    lost = s["lost_lock"]
    if lost:
        x = lost[0]
        w, mhz_ = x["workload"].split("@")
        m["nRobLostText"] = (f"In {'one session' if len(lost) == 1 else WORDS[len(lost)] + ' cases'} the card reached its power limit during the "
                             f"{wname(x['workload'])} and the clock fell below the {mhz_}~MHz lock during calibration. "
                             f"The mean error of the {x['n']} runs concerned is {x['mean']:.1f}\\% and the maximum {x['max']:.1f}\\%.")
    body, last = [], None
    for r in rows:
        w, lock = r["workload"].split("@")
        if last and last != r["workload"]:
            body.append("\\addlinespace")
        n = r["sessions"]
        ci = lambda v, c: f"${v:.3f}\\pm{c:.3f}$" if c is not None else f"${v:.3f}$"
        body.append(f"{wname(r['workload']) if last != r['workload'] else ''} & {lock if last != r['workload'] else ''} & {r['r']} & {r['k']} & {n} & "
                    f"{r['balanced_ms']:.1f} & {ci(r['contig'], r['contig_ci'])} & {r['contig_model']:.3f} & {ci(r['rand'], r['rand_ci'])} & "
                    f"{r['rand_min']:.3f}--{r['rand_max']:.3f}\\\\")
        last = r["workload"]
    open(os.path.join(ROOT, "paper", "tab_robust.tex"), "w").write(r"""\begin{table*}[t]
\centering
\caption{Repeated sessions on the Tesla T4 (Llama-3.2-3B layer kernels, locked clock in MHz). $n$: sessions in which the lock held. Balanced: iteration time in ms, mean over sessions. Contiguous and random: iteration time relative to the balanced placement, mean over sessions with 95\% $t$ interval (no interval for one session). Model: prediction for the contiguous ratio. Range: fastest and slowest of the ten random placements, each averaged over the sessions.}
\label{tab:robust}
\small
\begin{tabular}{lrrrrrrrrr}
\toprule
Workload & Clock & $r$ & $k$ & $n$ & Balanced & Contiguous & Model & Random (mean) & Random (range)\\
\midrule
""" + "\n".join(body) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def tex_t(w):
    a = f"{int(w.split(':')[1]):,}".replace(",", "\\,")
    return a


def ada_tex(m, d):
    s, first = d["S2"], d["S1"]
    top = max(s["rows"], key=lambda r: r["contig"])
    wl = list(dict.fromkeys(r["workload"] for r in s["rows"]))
    lo, hi = min(v[0] for v in s["clock"].values()), max(v[2] for v in s["clock"].values())
    m.update(nAdaN=s["n"], nAdaFidle=f"{s['f_idle_ms']:.1f}", nAdaF=f"{st.mean(s['f_ms'].values()):.1f}",
             nAdaMape=f"{s['inrun']['mean']:.2f}", nAdaMax=f"{s['inrun']['max']:.1f}",
             nAdaCal=f"{s['calibrated']['mean']:.1f}", nAdaCalMax=f"{s['calibrated']['max']:.1f}",
             nAdaTop=f"{top['contig']:.2f}", nAdaTopModel=f"{top['contig_model']:.2f}",
             nAdaRandWorst=f"{100 * (max(r['rand_max'] for r in s['rows']) - 1):.0f}",
             nAdaRandBest=f"{100 * (1 - min(r['rand_min'] for r in s['rows'])):.0f}",
             nAdaRev=f"{100 * (1 - min(r['contig'] for r in s['rows'])):.1f}",
             nAdaClkLo=mhz(lo), nAdaClkHi=mhz(hi), nAdaCv=f"{s['cv_mean_pct']:.1f}", nAdaCvMax=f"{s['cv_max_pct']:.1f}",
             nAdaFirst=f"{first['inrun']['mean']:.1f}", nAdaFirstMax=f"{first['inrun']['max']:.0f}")
    cells = {(r["workload"], r["r"], r["k"]): r for r in s["rows"]}
    body = []
    for w in wl:
        for k in (2, 3):
            row = [f"prefill $T={tex_t(w)}$" if k == 2 else "", f"{s['fc'][w]:.2f}" if k == 2 else "", str(k)]
            for r in (7, 14, 21):
                x = cells[w, r, k]
                row += [f"{x['balanced_ms']:.1f}", f"{x['contig']:.3f}", f"{x['contig_model']:.3f}"]
            body.append(" & ".join(row) + "\\\\")
        body.append("\\addlinespace")
    open(os.path.join(ROOT, "paper", "tab_ada.tex"), "w").write(r"""\begin{table*}[t]
\centering
\caption{Second GPU architecture: NVIDIA RTX 5000 Ada (laptop), default clocks, Llama-3.2-3B layer kernels. Columns as in Table~\ref{tab:llm}; $f/c$ and the predictions use the compute times recorded during streaming.}
\label{tab:ada}
\small
\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & & & \multicolumn{3}{c}{$r=7$} & \multicolumn{3}{c}{$r=14$} & \multicolumn{3}{c}{$r=21$}\\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}
Workload & $f/c$ & $k$ & Bal. & Cont. & Model & Bal. & Cont. & Model & Bal. & Cont. & Model\\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def llm_macros(m, s):
    if s["name"] == "t4_llm_llama3b_default":
        top = max(s["rows"], key=lambda r: r["contig"])
        m.update(nLlmDefN=s["total"], nLlmDef=f"{s['all']['mean']:.1f}", nLlmDefMax=f"{s['all']['max']:.1f}",
                 nLlmDefIn=f"{s['inrun']['mean']:.1f}", nLlmDefInMax=f"{s['inrun']['max']:.1f}",
                 nLlmDefTop=f"{top['contig']:.2f}", nLlmDefTopModel=f"{top['contig_model']:.2f}")
        return
    if s["name"] == "rtx5000ada_llm_llama3b_default_S2":
        top = max(s["rows"], key=lambda r: r["contig"])
        m.update(nAdaLlmN=s["total"], nAdaLlmCal=f"{s['all']['mean']:.1f}", nAdaLlmCalMax=f"{s['all']['max']:.1f}",
                 nAdaLlmIn=f"{s['inrun']['mean']:.1f}", nAdaLlmInMax=f"{s['inrun']['max']:.1f}",
                 nAdaLlmTop=f"{top['contig']:.2f}", nAdaLlmTopModel=f"{top['contig_model']:.2f}")
        return
    if s["name"] == "rtx5000ada_llm_llama3b_default":  # link changed speed during the runs
        m.update(nAdaLlmFirst=f"{s['all']['mean']:.0f}")
        return
    if s["name"] == "t4_llm_llama3b_lock450":  # session without copy tests
        m.update(nLlmDistN=s["total"], nLlmDist=f"{s['all']['mean']:.1f}")
        return
    if s["name"] != "t4_llm_llama3b_lock450_B":
        return
    top = max(s["rows"], key=lambda r: r["contig"])
    cb = [r for r in s["rows"] if r["fc"] < 1]
    dev = max(abs(x - 1) for r in cb for x in [r["contig"], *r["rand"]])
    used = (f"All {s['total']} runs met it." if s["used"] == s["total"] else f"Of the {s['total']} runs, {s['used']} met it.")
    m.update(nLlmN=s["total"], nLlmUsedText=used, nLlmMape=f"{s['stable']['mean']:.2f}", nLlmMax=f"{s['stable']['max']:.2f}",
             nLlmTop=f"{top['contig']:.2f}", nLlmTopModel=f"{top['contig_model']:.2f}", nLlmCbDev=f"{100 * dev:.1f}", nLlmDipN=s["dip_n"], nLlmDipMhz=f"{s['dip_mhz']:.0f}")
    wl = list(dict.fromkeys(r["workload"] for r in s["rows"]))
    cells = {(r["workload"], r["r"], r["k"]): r for r in s["rows"]}
    body = []
    for w in wl:
        kind, a = w.split(":")[:2]
        a = f"{int(a):,}".replace(",", "\\,")
        name = f"prefill $T={a}$" if kind == "pre" else f"decode $B={a}$"
        for k in (2, 3):
            fc = s["workloads"][w]["fc"]
            row = [name if k == 2 else "", f"{fc:.2f}" if k == 2 else "", str(k)]
            for r in (7, 14, 21):
                x = cells[w, r, k]
                row += [f"{x['balanced_ms']:.1f}", f"{x['contig']:.3f}", f"{x['contig_model']:.3f}"]
            body.append(" & ".join(row) + "\\\\")
        body.append("\\addlinespace")
    open(os.path.join(ROOT, "paper", "tab_llm.tex"), "w").write(r"""\begin{table*}[t]
\centering
\caption{Complete Llama-3.2-3B-Instruct on the Tesla T4 (450~MHz). For each number of resident layers $r$: iteration time of the balanced placement (Bal., ms) and iteration time of the contiguous-first placement relative to it, measured (Cont.) and predicted (Model).}
\label{tab:llm}
\small
\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & & & \multicolumn{3}{c}{$r=7$} & \multicolumn{3}{c}{$r=14$} & \multicolumn{3}{c}{$r=21$}\\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}
Workload & $f/c$ & $k$ & Bal. & Cont. & Model & Bal. & Cont. & Model & Bal. & Cont. & Model\\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def split_tex(m, s):
    """Table and macros for the comparison with a split of every layer."""
    cells = {(r["workload"], r["r"], r["k"]): r for r in s["rows"]}
    body = []
    for w in dict.fromkeys(r["workload"] for r in s["rows"]):
        for i, r in enumerate((7, 14, 21)):
            v = [f"{cells[(w, r, k)][p]['over_bound']:.3f}" for k in (2, 3) for p in ("contiguous_first", "balanced", "split")]
            head = [wname(w), mhz(float(w.split("@")[1])), f"{s['f_over_c'][w]:.2f}"] if i == 0 else ["", "", ""]
            body.append(" & ".join(head + [str(r)] + v) + "\\\\")
        body.append("\\addlinespace")
    open(os.path.join(ROOT, "paper", "tab_split.tex"), "w").write(r"""\begin{table*}[t]
\centering
\caption{Whole-layer placements and a split of every layer (Llama-3.2-3B layer kernels, Tesla T4, locked clock in MHz): measured iteration time relative to the lower bound $\max(Lc,mf)$, mean over \nSplitSess{} sessions with three runs each. All three schemes keep the same amount of weights resident.}
\label{tab:split}
\small
\begin{tabular}{lrrrrrrrrr}
\toprule
 & & & & \multicolumn{3}{c}{$k=2$} & \multicolumn{3}{c}{$k=3$}\\
\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Workload & Clock & $f/c$ & $r$ & Contiguous & Balanced & Split & Contiguous & Balanced & Split\\
\midrule
""" + "\n".join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
    diff = {k: 100 * (v["balanced"]["over_bound"] / v["split"]["over_bound"] - 1) for k, v in cells.items()}
    top = max(diff, key=diff.get)
    assert top == ("pre:768@450", 7, 2), top
    rest = [abs(v) for k, v in diff.items() if k != top]
    m.update(nSplitSess=WORDS[len(s["sessions"])], nSplitN=s["runs"], nSplitErr=f"{s['err_all']['mean']:.2f}",
             nSplitErrMax=f"{s['err_all']['max']:.2f}", nSplitOwnErr=f"{s['err']['split']['mean']:.2f}",
             nSplitBalExcess=f"{100 * (cells[top]['balanced']['over_bound'] - 1):.1f}",
             nSplitBalPred=f"{100 * (cells[top]['balanced']['model_over_bound'] - 1):.1f}",
             nSplitOver=f"{100 * (cells[top]['split']['over_bound'] - 1):.1f}",
             nSplitMax=f"{100 * (max(v['split']['over_bound'] for v in cells.values()) - 1):.1f}",
             nSplitRest=f"{math.ceil(100 * max(rest)) / 100:.2f}", nSplitCells=len(rest), nSplitAll=len(cells), nSplitPart=f"{math.ceil(10 * s['part_copy_excess_pct'][1]) / 10:.1f}")
    dips = s["clock_dips"]
    assert not s["lost_lock"]
    top_e = max(dips, key=lambda d: abs(d["err_pct"]), default=None)
    assert dips and abs(abs(top_e["err_pct"]) - s["err_all"]["max"]) < 1e-9  # the text says the largest error is among them
    m.update(nSplitDips=len(dips), nSplitDipMin=f"{min(d['clock_min'] for d in dips):.0f}",
             nSplitDipMean=f"{min(d['clock_mean'] for d in dips):.0f}", nSplitSteadyMax=f"{s['err_steady_clock']['max']:.2f}")


def write(res):
    m = {}
    s = load("search_study.json")
    if s:
        t, u = s["ten_starts"], s["two_starts"]
        m.update(nEvalN=f"{s['n_eval']:,}".replace(",", "\\,"), nEvalMaxDev=sci(s["eval_max_dev"]), nSearchN=s["n_search"],
                 nSearchOpt=t["optimal"], nSearchMeanGap=f"{t['mean_gap_pct']:.2f}", nSearchMaxGap=f"{t['max_gap_pct']:.0f}",
                 nSearchOptTwo=u["optimal"])
    d = load("default_clock.json")
    if d:
        m.update(nDefBalMape=f"{d['balanced']['mape']:.1f}", nDefNoneMape=f"{d['none']['mape']:.1f}",
                 nDefConMape=f"{d['contiguous']['mape']:.1f}", nDefConBias=f"{d['contiguous']['bias']:.1f}",
                 nDefInOne=d["inside_tol0.01"], nDefWidth=f"{d['interval_width_mean_pct']:.0f}",
                 nDefAbove=f"{d['worst_above_pct']:.1f}")
        for tag, wl in (("A", "pre:256"), ("B", "pre:512"), ("C", "pre:1024")):
            m["nDefCal" + tag] = mhz(d["clocks"][wl]["calibration_mhz"])
            m["nDefStr" + tag] = mhz(d["clocks"][wl]["stream_mhz"])
    r = load("inrun.json")
    if r:
        u = r["t4_unlocked_G"]
        m.update(nInrunMape=f"{u['inrun_c']['mean']:.2f}", nInrunMax=f"{u['inrun_c']['max']:.2f}",
                 nInrunCon=f"{u['inrun_c_contiguous_first']['mean']:.2f}")
    a = load("second_gpu.json")
    if a:
        ada_tex(m, a)
    if res:
        robust_macros(m, res["t4_robust"])
    s = load("split.json")
    if s:
        split_tex(m, s)
    for s in load("llm.json") or []:
        llm_macros(m, s)
    with open(os.path.join(ROOT, "paper", "numbers_robust.tex"), "w") as fh:
        fh.write("% Generated by paper/analysis/robust.py.\n")
        for k, v in m.items():
            fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("wrote paper/numbers_robust.tex", len(m), "macros")
